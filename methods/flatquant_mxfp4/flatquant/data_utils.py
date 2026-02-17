import os
import pickle
import datasets
import random
import transformers
from glob import glob

class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def _load_dataset_with_fallback(local_path, hf_path, *args, **kwargs):
    # Prefer local cached datasets if present, otherwise use HF hub path.
    if local_path and os.path.exists(local_path):
        return datasets.load_dataset(local_path, *args, **kwargs)
    return datasets.load_dataset(hf_path, *args, **kwargs)


def _load_c4_validation_from_arrow_cache():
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
        raise FileNotFoundError(
            f"No cached c4-validation.arrow found under {cache_root}"
        )
    return datasets.Dataset.from_file(candidates[0])


def get_wikitext2(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = _load_dataset_with_fallback(
            "./datasets/wikitext",
            "wikitext",
            "wikitext-2-raw-v1",
            split="test",
        )
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
        return testenc
    else:
        traindata = _load_dataset_with_fallback(
            "./datasets/wikitext",
            "wikitext",
            "wikitext-2-raw-v1",
            split="train",
        )
        traindata = traindata.filter(lambda x: len(x) > 0)
        traindata = traindata.map(lambda x : {'text': x['text'].strip()})
        trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')    
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_c4_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        try:
            valdata = _load_dataset_with_fallback(
                "./datasets/allenai/c4",
                "allenai/c4",
                data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
                split="validation",
            )
        except Exception:
            # Offline/cached mode may reject regenerated config hashes; use cached Arrow directly.
            valdata = _load_c4_validation_from_arrow_cache()
        valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
        valenc = valenc.input_ids[:, :(256 * seqlen)]
        valenc = TokenizerWrapper(valenc)
        return valenc
    else:
        traindata = _load_dataset_with_fallback(
            "./datasets/allenai/c4",
            "allenai/c4",
            data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
            split="train",
        )
        trainloader = []
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_ptb_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = _load_dataset_with_fallback(
            "./datasets/ptb_text_only",
            "ptb_text_only",
            "penn_treebank",
            split="test",
        )
        testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')
        return testenc
    else:
        traindata = _load_dataset_with_fallback(
            "./datasets/ptb_text_only",
            "ptb_text_only",
            "penn_treebank",
            split="train",
        )
        trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_pile(nsamples, seqlen, tokenizer):
    if os.path.exists("./datasets/pile-val-backup"):
        traindata = datasets.load_dataset("./datasets/pile-val-backup", split="validation")
    else:
        traindata = datasets.load_dataset("monology/pile-uncopyrighted", split="validation")
    trainenc = tokenizer("\n\n".join(traindata['text'][:1000]), return_tensors='pt')
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader


def get_loaders(
    args, name, tokenizer, nsamples=128, seqlen=2048, eval_mode=False
):
    if 'wikitext2' in name:
        dataset = get_wikitext2(nsamples, seqlen, tokenizer, eval_mode)
    elif 'ptb' in name:
        dataset = get_ptb_new(nsamples, seqlen, tokenizer, eval_mode)
    elif 'c4' in name:
        dataset = get_c4_new(nsamples, seqlen, tokenizer, eval_mode)
    elif 'pile' in name:
        dataset = get_pile(nsamples, seqlen, tokenizer)

    if 'c4' in name and eval_mode:
        dataset = dataset.input_ids
        dataset = TokenizerWrapper(dataset)
    return dataset
