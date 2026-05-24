# UniRank

This is the official implementation of our KDD'26 accepted paper: **[End-to-End Domain-Specific Reranking of Hybrid Text-Image Candidates](https://arxiv.org/pdf/2603.29897)**.

<p align="center">
  <img src="./asset/unirank_framework.png" alt="UniRank Framework" width="800"/>
</p>

## Installation

This project is built upon the [ms-swift](https://github.com/modelscope/ms-swift) framework. To install:

```bash
git clone https://github.com/CMACH508/UniRank.git
cd UniRank
pip install -e .
```

For more details on the underlying framework, please refer to [ms-swift](https://github.com/modelscope/ms-swift).

## Data Preparation

Prepare SFT, RM (preference), and GRPO datasets according to the [ms-swift custom dataset format](https://swift.readthedocs.io/zh-cn/latest/Customization/Custom-dataset.html).

### SFT Data

```json
{"messages": [{"role": "system", "content": "<SYSTEM_PROMPT>"}, {"role": "user", "content": "<QUERY>: <QUERY_TEXT>\n<DOCUMENT>:\n<image>"}, {"role": "assistant", "content": "<ANSWER>"}], "images": ["<IMAGE_PATH>"]}
```

### RM (Preference) Data

```json
{"messages": [{"role": "system", "content": "<SYSTEM_PROMPT>"}, {"role": "user", "content": "<QUERY>: <QUERY_TEXT>\n<DOCUMENT>:\n<image>"}, {"role": "assistant", "content": "<CHOSEN_RESPONSE>"}], "rejected_response": "<REJECTED_RESPONSE>", "images": ["<IMAGE_PATH>"]}
```

### GRPO Data

```json
{"messages": [{"role": "system", "content": "<SYSTEM_PROMPT>"}, {"role": "user", "content": "<QUERY>: <QUERY_TEXT>\n<DOCUMENT>:\n<image>"}, {"role": "assistant", "content": "<RESPONSE>"}], "images": ["<IMAGE_PATH>"], "query_id": "<QUERY_ID>", "group_id": "<GROUP_ID>", "cand_id": "<CAND_ID>", "prompt_id": "<PROMPT_ID>", "request_id": "<REQUEST_ID>", "query_text": "<QUERY_TEXT>"}
```

> Note: `group_id` is required for **query-level GRPO**. For standard GRPO, this field is not needed.

## Training

For more details on training and fine-tuning, please refer to the [ms-swift training documentation](https://swift.readthedocs.io/zh-cn/latest/Instruction/Pre-training-and-Fine-tuning.html).

### SFT

```bash
# sh examples/custom/sft.sh
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --custom_register_path examples/custom/dataset.py \
                           examples/custom/model.py \
    --model <MODEL_NAME> \
    --train_type lora \
    --dataset <DATASET_PATH> \
    --split_dataset_ratio 0.01 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 16 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --max_length 2048 \
    --output_dir output \
    --dataset_num_proc 4
```

### RM (Reward Modeling)

```bash
# 2 * 70GiB
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=2 \
MAX_PIXELS=1003520 \
CUDA_VISIBLE_DEVICES=0,1 \
megatron rlhf \
    --rlhf_type rm \
    --load <MODEL_PATH> \
    --dataset '<DATASET_PATH>' \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --tensor_model_parallel_size 2 \
    --packing true \
    --micro_batch_size 1 \
    --global_batch_size 4 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --max_epochs 1 \
    --finetune true \
    --cross_entropy_loss_fusion true \
    --lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-6 \
    --save megatron_output/<MODEL_NAME> \
    --eval_interval 200 \
    --save_interval 200 \
    --max_length 8192 \
    --num_workers 8 \
    --dataset_num_proc 8 \
    --no_save_optim true \
    --no_save_rng true \
    --sequence_parallel true \
    --attention_backend flash \
    --center_rewards_coefficient 0.01
```

### GRPO

```bash
# 8 * 80G (6 for training, 2 for rollout)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
NPROC_PER_NODE=6 \
swift rlhf \
    --rlhf_type grpo \
    --model <MODEL_NAME> \
    --reward_funcs accuracy \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host 127.0.0.1 \
    --vllm_server_port 8000 \
    --train_type full \
    --torch_dtype bfloat16 \
    --dataset <DATASET_PATH> \
    --load_from_cache_file true \
    --split_dataset_ratio 0 \
    --max_completion_length 2048 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --learning_rate 1e-6 \
    --gradient_accumulation_steps 2 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --num_generations 8 \
    --temperature 1.0 \
    --top_p 0.9 \
    --top_k 50 \
    --deepspeed zero2 \
    --log_completions true \
    --num_iterations 1 \
    --report_to tensorboard wandb \
    --beta 0.04
```

## Evaluation

Since UniRank is a reranker, evaluation requires retrieval results from a first-stage retriever. We use [MMDocIR](https://github.com/MMDocRAG/MMDocIR) as an example below — adapt the paths and parameters to your own setting.

### Step 1: Retrieval

First, encode documents and queries using an embedding model, then perform retrieval. Refer to the MMDocIR scripts for encoding and search:

- Encoding: [encode.py](https://github.com/MMDocRAG/MMDocIR/blob/main/encode.py)
- Search: [search.py](https://github.com/MMDocRAG/MMDocIR/blob/main/search.py)

### Step 2: Reranking Evaluation

```bash
export VLLM_USE_DEEP_GEMM=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

CUDA_VISIBLE_DEVICES=0,1,2,3 python examples/eval/eval_reranker/eval_unirank.py \
  --retriever ColQwen \
  --retr_bs 8 \
  --retr_mode image_binary \
  --encode_path <ENCODE_DIR> \
  --anno_path <ANNOTATIONS_PATH> \
  --base_model <MODEL_PATH> \
  --backend vllm \
  --rerank_bs 8 \
  --rerank_k 100 \
  --rerank_fusion ce_only \
  --limit_image 5 \
  --max_model_len 8192 \
  --ks 1,3,5,10
```

### Citation

```bibtex
@article{yang2026unirank,
  title={UniRank: End-to-End Domain-Specific Reranking of Hybrid Text-Image Candidates},
  author={Yang, Yupei and Yang, Lin and Deng, Wanxi and Qu, Lin and Tu, Shikui and Xu, Lei},
  journal={arXiv preprint arXiv:2603.29897},
  year={2026}
}
```