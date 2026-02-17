import json
import os
from glob import glob
import random

import datasets
import lm_eval
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lm_eval.models.huggingface import HFLM

from model_quant import parse_args
from src.metrics.perplexity import compute_perplexity
from src.quantization import gptq_quantization, rtn_quantization
from src.utils.common_utils import fix_seed
from src.utils.data_utils import get_data, get_wikitext2


def get_c4_calibration_data(tokenizer, sequence_length, num_sequences, seed):
    random.seed(seed)
    try:
        train_dataset = datasets.load_dataset(
            "allenai/c4",
            data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
            split="train",
        )
    except Exception:
        cache_root = os.path.expanduser(
            os.getenv("HF_DATASETS_CACHE", "~/.cache/huggingface/datasets")
        )
        pattern = os.path.join(
            cache_root,
            "allenai___c4",
            "default-*",
            "0.0.0",
            "*",
            "c4-train-*.arrow",
        )
        files = sorted(glob(pattern))
        if not files:
            raise RuntimeError(
                "Cannot load c4 calibration set: no HF online access and no local c4-train arrow cache."
            )
        train_dataset = datasets.concatenate_datasets(
            [datasets.Dataset.from_file(path) for path in files]
        )

    calibration_data = []
    for _ in range(num_sequences):
        while True:
            idx = random.randint(0, len(train_dataset) - 1)
            tokenized = tokenizer(train_dataset[idx]["text"], return_tensors="pt")
            if tokenized.input_ids.shape[1] >= sequence_length:
                break
        start = random.randint(0, tokenized.input_ids.shape[1] - sequence_length)
        calibration_data.append(tokenized.input_ids[:, start : start + sequence_length])
    return calibration_data


def get_c4_new_eval(tokenizer, sequence_length):
    try:
        valdata = datasets.load_dataset(
            "allenai/c4",
            data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
            split="validation",
        )
    except Exception:
        cache_root = os.path.expanduser(
            os.getenv("HF_DATASETS_CACHE", "~/.cache/huggingface/datasets")
        )
        pattern = os.path.join(
            cache_root,
            "allenai___c4",
            "default-*",
            "0.0.0",
            "*",
            "c4-validation.arrow",
        )
        candidates = sorted(glob(pattern), key=os.path.getmtime, reverse=True)
        if not candidates:
            raise RuntimeError(
                "Cannot load c4-new validation set: no HF online access and no local arrow cache."
            )
        valdata = datasets.Dataset.from_file(candidates[0])

    input_ids = tokenizer(" ".join(valdata[:1100]["text"]), return_tensors="pt").input_ids
    input_ids = input_ids[:, : (256 * sequence_length)]
    nseq = input_ids.shape[1] // sequence_length
    return [input_ids[:, i * sequence_length : (i + 1) * sequence_length] for i in range(nseq)]


def extract_task_score(task_result):
    preferred = [
        "acc_norm,none",
        "acc,none",
        "exact_match,strict-match",
        "exact_match,none",
    ]
    for key in preferred:
        if key in task_result:
            return float(task_result[key]) * 100.0
    for key, value in task_result.items():
        if ",stderr" in key:
            continue
        if isinstance(value, (int, float)):
            return float(value) * 100.0
    return None


def main():
    args = parse_args()
    fix_seed(args.seed)

    device = (
        torch.accelerator.current_accelerator().type
        if hasattr(torch, "accelerator")
        else "cuda"
    )
    if args.dtype != "auto":
        args.dtype = getattr(torch, args.dtype)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=args.dtype,
        device_map=None if args.cpu_offload_modules else device,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    if args.dataset_name_or_path == "c4":
        calibration_data = get_c4_calibration_data(
            tokenizer, args.sequence_length, args.num_sequences, args.seed
        )
    else:
        calibration_data = get_data(
            args.dataset_name_or_path,
            tokenizer,
            args.sequence_length,
            args.num_sequences,
            args.seed,
        )

    if args.w_bits < 16 or args.a_bits < 16:
        if args.gptq:
            gptq_quantization(model, calibration_data, args, device)
        else:
            rtn_quantization(model, calibration_data, args, device)

    if args.compile:
        model = torch.compile(model)

    model = model.to(device)
    model.eval()

    wikitext2_eval_data = get_wikitext2(tokenizer, args.sequence_length)
    wikitext2_ppl = compute_perplexity(model, wikitext2_eval_data)
    print(f"WIKITEXT2 PPL: {wikitext2_ppl:.6f}", flush=True)

    c4_new_eval_data = get_c4_new_eval(tokenizer, args.sequence_length)
    c4_new_ppl = compute_perplexity(model, c4_new_eval_data)
    print(f"C4-NEW PPL: {c4_new_ppl:.6f}", flush=True)

    hflm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=args.lm_eval_batch_size,
        max_length=4096,
    )
    results = {}
    for task_name in args.lm_eval_tasks:
        print(f"Evaluating {task_name}...", flush=True)
        task_result = lm_eval.simple_evaluate(
            model=hflm,
            tasks=[task_name],
            batch_size=args.lm_eval_batch_size,
        )["results"][task_name]
        score = extract_task_score(task_result)
        results[task_name] = None if score is None else round(score, 2)
        print(f"TASK_RAW {task_name}: {task_result}", flush=True)

    print("FINAL_RESULTS_JSON:", json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
