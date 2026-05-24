#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import pickle
from typing import List, Tuple, Dict, Any, Set, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from metric_eval import pad_tok_len, colbert_score
from rerankers.mm_reranker import MMReranker


# -----------------------------
# IO / utils
# -----------------------------
def load_pickle(file_in: str):
    with open(file_in, "rb") as f:
        return pickle.load(f)


def batch_dot_product(query_vec, passage_vecs):
    return passage_vecs @ query_vec


def topk_indices(scores: np.ndarray, k: int) -> List[int]:
    if k >= len(scores):
        return np.argsort(-scores).tolist()
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist()


def min_max_norm(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    if xmax - xmin < 1e-12:
        return np.zeros_like(x)
    return (x - xmin) / (xmax - xmin)


def fuse_scores(
    original: np.ndarray,
    top_idx: List[int],
    rerank_scores: np.ndarray,
    mode: str = "ce_only",
    alpha: float = 0.3,
) -> np.ndarray:
    """
    Same behavior as eval_reranker/rerank_debug.py
    """
    M = len(original)
    new_scores = np.array(original, dtype=np.float64, copy=True)

    if mode == "ce_only":
        new_scores[:] = -1e9
        new_scores[np.asarray(top_idx, dtype=np.int64)] = rerank_scores
        return new_scores

    if mode == "late_fuse":
        order = np.argsort(-rerank_scores)
        top_ordered = [top_idx[i] for i in order]
        mask = np.ones(M, dtype=bool)
        mask[np.asarray(top_ordered, dtype=np.int64)] = False
        rest = np.argsort(-original[mask])
        rest_idx = np.arange(M)[mask][rest]
        final_rank = top_ordered + rest_idx.tolist()
        rank_scores = np.linspace(1.0, 0.0, num=M, endpoint=False)
        out = np.zeros_like(new_scores)
        out[final_rank] = rank_scores
        return out

    if mode == "weighted":
        rer_full = np.zeros(M, dtype=np.float64)
        rer_full[np.asarray(top_idx, dtype=np.int64)] = rerank_scores
        r1 = min_max_norm(original)
        r2 = min_max_norm(rer_full)
        return alpha * r1 + (1 - alpha) * r2

    return new_scores


# -----------------------------
# metrics (match eval_retrieval/search.py)
# -----------------------------
def ndcg_at_k(ranked: List[int], gt: Set[int], k: int) -> float:
    if not gt:
        return 0.0
    k = min(k, len(ranked))
    dcg = 0.0
    for i in range(k):
        rel = 1.0 if ranked[i] in gt else 0.0
        if rel > 0:
            dcg += rel / np.log2(i + 2)
    ideal_hits = min(k, len(gt))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def recall_at_k(ranked: List[int], gt: Set[int], k: int) -> float:
    if not gt:
        return 0.0
    k = min(k, len(ranked))
    hit = any(ranked[i] in gt for i in range(k))
    return 1.0 if hit else 0.0


def mrr(ranked: List[int], gt: Set[int]) -> float:
    if not gt:
        return 0.0
    for i, idx in enumerate(ranked):
        if idx in gt:
            return 1.0 / (i + 1)
    return 0.0


# -----------------------------
# GT matching
# -----------------------------
def build_gt_layout_set_exact(layout_indices: List[Tuple], layout_mapping: List[Dict[str, Any]]) -> Set[int]:
    """
    layout_indices entry: (row_index, page_id, x1,y1,x2,y2)
    layout_mapping entry: {"page": int, "bbox":[top,left,bottom,right]}
    """
    key_to_idx = {}
    for local_idx, item in enumerate(layout_indices):
        _, page_id, x1, y1, x2, y2 = item
        key = (int(page_id), float(x1), float(y1), float(x2), float(y2))
        key_to_idx[key] = local_idx

    gt = set()
    for gt_item in layout_mapping:
        page = int(gt_item["page"])
        top, left, bottom, right = gt_item["bbox"]
        key = (page, float(top), float(left), float(bottom), float(right))
        if key in key_to_idx:
            gt.add(key_to_idx[key])
    return gt


def build_gt_layout_set_tol(layout_indices: List[Tuple], layout_mapping: List[Dict[str, Any]], tol: float) -> Set[int]:
    gt = set()
    for local_idx, item in enumerate(layout_indices):
        _, page_id, x1, y1, x2, y2 = item
        cand = (float(x1), float(y1), float(x2), float(y2))
        for gt_item in layout_mapping:
            if int(gt_item["page"]) != int(page_id):
                continue
            top, left, bottom, right = gt_item["bbox"]
            ref = (float(top), float(left), float(bottom), float(right))
            if all(abs(a - b) <= tol for a, b in zip(cand, ref)):
                gt.add(local_idx)
                break
    return gt


# -----------------------------
# layout -> UniRank input
# -----------------------------
def layout_to_mm_input(layout_row: Dict[str, Any]) -> Tuple[str, Optional[List[str]]]:
    """
    Same logic as your hard_negative_mining / rerank_debug:
    - text/equation: prefer text/ocr_text/vlm_text; if empty and has image_path => <image>
    - others: prefer image_path; else fallback to vlm/ocr/text
    Return:
      doc_part: str (text or "<image>")
      images: Optional[List[str]]
    """
    ltype = str(layout_row.get("type", "")).lower()

    if ("text" in ltype) or ("equation" in ltype):
        txt = (
            (layout_row.get("text") or "").strip()
            or (layout_row.get("ocr_text") or "").strip()
            or (layout_row.get("vlm_text") or "").strip()
        )
        if txt:
            return txt, None
        img_path = layout_row.get("image_path")
        if img_path:
            return "<image>", [str(img_path)]
        return "", None

    img_path = layout_row.get("image_path")
    if img_path:
        return "<image>", [str(img_path)]

    txt = (
        (layout_row.get("vlm_text") or "").strip()
        or (layout_row.get("ocr_text") or "").strip()
        or (layout_row.get("text") or "").strip()
    )
    return txt, None


# -----------------------------
# args
# -----------------------------
def initialize_args():
    ap = argparse.ArgumentParser()

    # stage1 retrieval embeddings
    ap.add_argument("--retriever", type=str, default="ColQwen", help="must match encode.py model name")
    ap.add_argument("--retr_bs", type=int, default=8)
    ap.add_argument("--retr_mode", choices=["vlm_text", "ocr_text", "image_binary", "image_hybrid"], default="image_binary")
    ap.add_argument("--encode_path", type=str, default="KDD/eval_retrieval/encode")
    ap.add_argument("--anno_path", type=str, default="dataset/MMDocIR/MMDocIR_annotations_for_test.jsonl")

    # unirank (MMReranker)
    ap.add_argument("--base_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--mm_reranker", type=str, help="model dir of lora ckpt (pt)")
    ap.add_argument("--backend", choices=["vllm", "pt"], default="vllm")
    ap.add_argument("--rerank_bs", type=int, default=8)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--limit_image", type=int, default=5)

    # rerank strategy
    ap.add_argument("--rerank_k", type=int, default=100)
    ap.add_argument("--rerank_fusion", choices=["ce_only", "late_fuse", "weighted"], default="ce_only")
    ap.add_argument("--rerank_alpha", type=float, default=0.3)

    # metrics
    ap.add_argument("--ks", type=str, default="1,3,5,10")
    ap.add_argument("--gt_tol", type=float, default=0.0)
    ap.add_argument("--limit_queries", type=int, default=-1)

    # save
    ap.add_argument("--save_scored", type=str, default="", help="optional save per-query jsonl")

    return ap.parse_args()


# -----------------------------
# main
# -----------------------------
def main():
    args = initialize_args()

    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    ks = sorted(list(set(ks)))

    # load retrieval embeddings
    encoded_query, query_indices = load_pickle(
        f"{args.encode_path}/encoded_query_{args.retriever}_{args.retr_mode}_{args.retr_bs}.pkl"
    )

    layout_pkl = f"{args.encode_path}/encoded_layout_{args.retriever}_{args.retr_mode}_{args.retr_bs}.pkl"
    if not os.path.exists(layout_pkl):
        alt = f"{args.encode_path}/encoded_layout_{args.retriever}_{args.retr_mode}_{args.retr_bs}_hybrid.pkl"
        if os.path.exists(alt):
            layout_pkl = alt
        else:
            raise FileNotFoundError(f"Cannot find layout embedding pickle: {layout_pkl} (or {alt})")

    encoded_layout, layout_indices_all = load_pickle(layout_pkl)

    # load annotations (question list)
    gt_list = []
    with open(args.anno_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            for qa in item["questions"]:
                qa["domain"] = item.get("domain")
                gt_list.append(qa)

    if len(gt_list) != len(query_indices):
        raise ValueError(f"Mismatch: gt_list={len(gt_list)} vs query_indices={len(query_indices)}")

    # load layouts parquet (for building mm inputs)
    layouts_df = pd.read_parquet("dataset/MMDocIR/MMDocIR_layouts.parquet")

    # init UniRank reranker
    mm_reranker = MMReranker(
        base_model=args.base_model,
        lora_checkpoint_path=args.mm_reranker,
        backend=args.backend,
        max_batch_size=args.rerank_bs,
        request_max_tokens=1,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": args.limit_image},
    )

    is_col = args.retriever.startswith("Col")

    # metrics accumulators
    recall_sum = {k: 0.0 for k in ks}
    ndcg_sum = {k: 0.0 for k in ks}
    mrr_sum = 0.0
    valid_cnt = 0

    scored_out = []

    # loop queries
    for qi, (query_id, start_pid, end_pid, start_lid, end_lid) in enumerate(
        tqdm(query_indices, desc="[Eval] retrieve + UniRank")
    ):
        if args.limit_queries and args.limit_queries > 0 and qi >= args.limit_queries:
            break

        query_vec = encoded_query[query_id]

        # candidate layouts within this doc slice
        layout_vecs = encoded_layout[start_lid:end_lid + 1]
        layout_indices = layout_indices_all[start_lid:end_lid + 1]

        # stage1 retrieval scores
        if not is_col:
            scores = batch_dot_product(np.asarray(query_vec), np.asarray(layout_vecs))
        else:
            layout_vecs_pad, masks_layout = pad_tok_len(layout_vecs)
            scores = colbert_score(query_vec, layout_vecs_pad, masks_layout, use_gpu=True)
            scores = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
        scores = np.asarray(scores, dtype=np.float64)

        # GT
        layout_mapping = gt_list[query_id].get("layout_mapping", []) or []
        if args.gt_tol and args.gt_tol > 0:
            gt_set = build_gt_layout_set_tol(layout_indices, layout_mapping, tol=float(args.gt_tol))
        else:
            gt_set = build_gt_layout_set_exact(layout_indices, layout_mapping)

        if not gt_set:
            continue

        # pick topN for rerank
        topN = topk_indices(scores, k=min(args.rerank_k, len(scores)))

        # build mm inputs (query text is always qa["Q"])
        query_text = gt_list[query_id].get("Q", "")
        mm_inputs: List[Tuple[str, str, Optional[List[str]]]] = []
        for local_idx in topN:
            row_idx, page_id, x1, y1, x2, y2 = layout_indices[local_idx]
            row = layouts_df.iloc[int(row_idx)].to_dict()
            doc_part, images = layout_to_mm_input(row)
            mm_inputs.append((query_text, doc_part, images))

        # rerank scores for topN
        rerank_scores = np.asarray(mm_reranker.score(mm_inputs), dtype=np.float64)

        # fuse with retrieval scores
        fused_scores = fuse_scores(
            original=scores,
            top_idx=topN,
            rerank_scores=rerank_scores,
            mode=args.rerank_fusion,
            alpha=args.rerank_alpha,
        )

        ranked_all = topk_indices(fused_scores, k=min(max(ks), len(fused_scores)))

        # metrics
        for k in ks:
            recall_sum[k] += recall_at_k(ranked_all, gt_set, k)
            ndcg_sum[k] += ndcg_at_k(ranked_all, gt_set, k)
        mrr_sum += mrr(ranked_all, gt_set)
        valid_cnt += 1

        if args.save_scored:
            scored_out.append({
                "query_id": int(query_id),
                "Q": query_text,
                "ranked_indices": ranked_all,
                "gt_local_indices": sorted(list(gt_set)),
                "topN": topN,
            })

    if valid_cnt == 0:
        raise RuntimeError(
            "No valid queries found (gt empty). Check bbox/page matching or try --gt_tol 3.0."
        )

    # summary
    print("\n===== Layout Reranking (retrieve + UniRank/MMReranker) =====")
    print(f"Retriever={args.retriever} retr_mode={args.retr_mode} retr_bs={args.retr_bs}")
    print(f"MMReranker={args.mm_reranker} backend={args.backend} rerank_k={args.rerank_k} rerank_bs={args.rerank_bs}")
    print(f"fusion={args.rerank_fusion} alpha={args.rerank_alpha} valid_queries={valid_cnt}")

    for k in ks:
        print(f"Recall@{k}: {recall_sum[k]/valid_cnt:.4f}  NDCG@{k}: {ndcg_sum[k]/valid_cnt:.4f}")
    print(f"MRR: {mrr_sum/valid_cnt:.4f}")

    if args.save_scored:
        os.makedirs(os.path.dirname(args.save_scored), exist_ok=True)
        with open(args.save_scored, "w", encoding="utf-8") as f:
            for row in scored_out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[Saved] {args.save_scored}")


if __name__ == "__main__":
    main()
