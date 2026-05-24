import os
import math
from typing import List, Tuple, Optional, Literal

import torch
from swift.llm import (
    PtEngine,
    VllmEngine,
    RequestConfig,
    safe_snapshot_download,
    get_model_tokenizer,
    get_template,
    InferRequest,
)
from swift.tuners import Swift


class MMReranker:
    SYSTEM_PROMPT = (
        "You are a multi-modal relevance judge. Given a question and a document layout region "
        "(text/table/figure), determine whether this layout contains enough information to answer the question. "
        "Respond only with 'yes' or 'no'."
    )

    def __init__(
        self,
        base_model: str = "Qwen/Qwen3-VL-8B-Instruct",
        lora_checkpoint_path: Optional[str] = None,
        backend: Literal["pt", "vllm"] = "vllm",
        max_batch_size: int = 8,
        request_max_tokens: int = 1,   # 生成 yes/no 足够，减少无用生成
        template_type: Optional[str] = None,
        default_system: Optional[str] = None,
        max_model_len: Optional[int] = 8192,
        limit_mm_per_prompt: Optional[dict] = None,
        device_map: Optional[str] = "auto",
    ):
        self.backend = backend
        self.base_model = base_model
        self.lora_checkpoint_path = lora_checkpoint_path
        self.request_max_tokens = request_max_tokens

        os.environ.setdefault("MAX_PIXELS", "1003520")
        os.environ.setdefault("VIDEO_MAX_PIXELS", "50176")
        os.environ.setdefault("FPS_MAX_FRAMES", "12")

        _, tokenizer = get_model_tokenizer(base_model)
        self.tokenizer = tokenizer

        model_meta = tokenizer.model_meta
        template_type = template_type or model_meta.template
        self.template = get_template(
            template_type,
            tokenizer,
            default_system=default_system or self.SYSTEM_PROMPT,
        )

        # 这里的 yes/no token_id 只用于 pt 风格 logprobs（list[dict[id,lp]]）时的备用
        self.yes_token_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_token_id = self.tokenizer.convert_tokens_to_ids("no")

        if backend == "pt":
            self._init_pt_engine(max_batch_size=max_batch_size, device_map=device_map)
        elif backend == "vllm":
            self._init_vllm_engine(
                base_model,
                max_model_len=max_model_len,
                limit_mm_per_prompt=limit_mm_per_prompt,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        # 生成 yes/no，不需要太长；logprobs 必须开启，top_logprobs 要足够大确保包含 yes/no
        self.request_config = RequestConfig(
            max_tokens=request_max_tokens,
            temperature=0.0,
            logprobs=True,
            top_logprobs=10,
        )

    def _init_pt_engine(self, max_batch_size: int, device_map: Optional[str]):
        model, tokenizer = get_model_tokenizer(self.base_model, device_map=device_map)
        if self.lora_checkpoint_path:
            lora_checkpoint = safe_snapshot_download(self.lora_checkpoint_path)
            model = Swift.from_pretrained(model, lora_checkpoint)
        self.engine = PtEngine.from_model_template(
            model,
            self.template,
            max_batch_size=max_batch_size,
        )

    def _init_vllm_engine(
        self,
        model_path: str,
        max_model_len: Optional[int],
        limit_mm_per_prompt: Optional[dict],
    ):
        if limit_mm_per_prompt is None:
            limit_mm_per_prompt = {"image": 5}
        self.engine = VllmEngine(
            model_path,
            template=self.template,
            max_model_len=max_model_len or 8192,
            limit_mm_per_prompt=limit_mm_per_prompt,
        )

    # ---------------- 打分接口 ----------------
    @torch.inference_mode()
    def score(self, inputs: List[Tuple[str, str, Optional[List[str]]]]) -> List[float]:
        if not inputs:
            return []

        infer_requests: List[InferRequest] = []
        for query, doc_part, images in inputs:
            user_content = f"<QUERY>: {query}\n<DOCUMENT>:\n{doc_part}"
            msgs = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            req = InferRequest(messages=msgs)
            if images:
                req.images = images
            infer_requests.append(req)

        responses = self.engine.infer(infer_requests, self.request_config)

        scores: List[float] = []
        for i, resp in enumerate(responses):
            choice = resp.choices[0]
            logprobs = choice.logprobs
            score = self._extract_score_from_logprobs(logprobs, idx=i)

            # 回退：直接看文本内容
            if score is None:
                ans = (choice.message.content or "").strip().lower()
                if ans.startswith("yes"):
                    score = 1.0
                elif ans.startswith("no"):
                    score = 0.0
                else:
                    score = 0.5
            scores.append(score)

        return scores

    # ---------------- 工具函数 ----------------
    @staticmethod
    def _softmax_ratio(lp_yes: float, lp_no: float) -> float:
        try:
            yes_p, no_p = math.exp(lp_yes), math.exp(lp_no)
            denom = yes_p + no_p
            return yes_p / denom if denom > 0 else 0.5
        except OverflowError:
            return 1.0 if lp_yes > lp_no else 0.0

    def _match_yes_no_from_top_tokens(self, top_lp_list):
        """
        给定 vLLM 风格的 top_logprobs 列表，尝试从 token 字符串里找 yes/no。
        token 形如: 'yes', ' Yes', 'Ġyes', etc.
        """
        lp_yes = lp_no = None
        for item in top_lp_list:
            tok = item.get("token", "")
            lp = item.get("logprob", -10.0)
            t = tok.strip().lower()
            if t.startswith("yes"):
                lp_yes = lp if lp_yes is None else max(lp_yes, lp)
            if t.startswith("no"):
                lp_no = lp if lp_no is None else max(lp_no, lp)
        return lp_yes, lp_no

    def _extract_score_from_logprobs(self, logprobs, idx: int = -1) -> Optional[float]:
        """
        关键修改点：
        - 对 vLLM/PtEngine 均使用 InferEngine._get_logprobs 的输出格式：
          logprobs = {"content": [ {token, logprob, top_logprobs:[...]}, ... ]}
        - 我们取 content[0]（第一个生成 token），而不是最后一个。
        - 从 top_logprobs 里，用字符串匹配 'yes' / 'no'（strip + lower + startswith）。
        """
        if logprobs is None:
            # print(f"[DEBUG #{idx}] logprobs is None")
            return None

        # 情形：dict(content=[...]) —— 这是 PtEngine / VllmEngine 都通过 InferEngine._get_logprobs 返回的结构
        if isinstance(logprobs, dict) and "content" in logprobs:
            token_info_list = logprobs["content"]
            if not token_info_list:
                return None

            # 只看第一个生成 token
            first_token_info = token_info_list[0]
            top_lp_list = first_token_info.get("top_logprobs", [])

            # 调试输出可以保留或注释掉
            # print(f"\n[DEBUG #{idx}] first_token_info token={repr(first_token_info.get('token'))}")
            # print("  top_logprobs (first 10):",
            #       [(it['token'], it['logprob']) for it in top_lp_list[:10]])

            lp_yes, lp_no = self._match_yes_no_from_top_tokens(top_lp_list)
            if lp_yes is None and lp_no is None:
                # 如果 top_logprobs 中完全没有类似 'yes'/'no' 的 token，返回 None 让上层回退到文本判断
                return None
            if lp_yes is None:
                lp_yes = -10.0
            if lp_no is None:
                lp_no = -10.0
            return self._softmax_ratio(lp_yes, lp_no)

        # 少见的情况：logprobs 是 list[dict[token_id, lp]]（直接来自 PtEngine.preprocess_logits）
        if isinstance(logprobs, list) and len(logprobs) > 0 and isinstance(logprobs[0], dict):
            # 同样取第一个 token 的分布
            first_logprob_dict = logprobs[0]
            lp_yes = first_logprob_dict.get(self.yes_token_id, None)
            lp_no = first_logprob_dict.get(self.no_token_id, None)
            if lp_yes is None and lp_no is None:
                return None
            if lp_yes is None:
                lp_yes = -10.0
            if lp_no is None:
                lp_no = -10.0
            return self._softmax_ratio(lp_yes, lp_no)

        # print(f"[DEBUG #{idx}] Unrecognized logprobs format: {type(logprobs)}")
        return None
