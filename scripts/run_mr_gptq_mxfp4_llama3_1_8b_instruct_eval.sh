#!/usr/bin/env bash
set -euo pipefail

cd /home/yaobc/FP4-quant/methods/mr_gptq_mxfp4

export HF_ENDPOINT='https://hf-mirror.com'
export HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_ALLOW_CODE_EVAL=1
export CUDA_VISIBLE_DEVICES=0

conda run --no-capture-output -n flatquant_mxfp4 python -u mr_gptq_eval.py \
  --model_name_or_path /home/yaobc/model/Llama-3.1-8B-Instruct \
  --dataset_name_or_path c4 \
  --sequence_length 2048 \
  --num_sequences 128 \
  --format mxfp \
  --w_bits 4 \
  --a_bits 4 \
  --w_observer minmax \
  --quantization_order default \
  --gptq \
  --transform_class hadamard \
  --hadamard_group_size 128 \
  --dtype auto \
  --lm_eval_batch_size 4 \
  --lm_eval_tasks arc_easy arc_challenge boolq hellaswag winogrande lambada_openai piqa openbookqa \
  --fuse_global_scale \
  --amp
