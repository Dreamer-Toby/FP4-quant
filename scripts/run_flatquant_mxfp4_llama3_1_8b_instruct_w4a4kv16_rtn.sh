#!/usr/bin/env bash
set -euo pipefail

cd /home/yaobc/FP4-quant/methods/flatquant_mxfp4

export HF_ENDPOINT='https://hf-mirror.com'
export HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_ALLOW_CODE_EVAL=1
export CUDA_VISIBLE_DEVICES=0

conda run --no-capture-output -n flatquant_mxfp4 python main.py \
  --model /home/yaobc/model/Llama-3.1-8B-Instruct \
  --quant_format mxfp4 --mx_block_size 32 --mx_scale_bits 8 --mx_round nearest \
  --w_bits 4 --a_bits 4 --k_bits 16 --v_bits 16 --q_bits 16 \
  --epochs 15 --cali_bsz 4 --nsamples 128 --cali_dataset wikitext2 \
  --cali_trans --add_diag --lwc --lac \
  --output_dir /home/yaobc/FP4-quant/outputs/flatquant_mxfp4 \
  --exp_name llama3_1_8b_instruct_mxfp4_w4a4kv16_rtn_full \
  --lm_eval \
  --tasks arc_easy arc_challenge boolq hellaswag lambada_openai winogrande piqa openbookqa \
  --lm_eval_batch_size 4
