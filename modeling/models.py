"""Model registry: one interface over three seq2seq backbones.

* nllb600m  - NLLB-200 distilled 600M (subword, 200 languages incl. Bangla) + LoRA adapters
* banglat5  - BanglaT5 (subword, Bangla-specific T5-base, csebuetnlp) full fine-tuning
* byt5small - ByT5-small (byte-level, multilingual) full fine-tuning

All models are trained as ONE any-to-any multi-view translator: the source is prefixed
with a control tag "[Cs->Ct]" naming the source and target views (proposal idea A).
For NLLB we additionally set the language code by script (ben_Beng / eng_Latn).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

from modeling import config as C  # noqa: E402
from modeling.textutils import normalize  # noqa: E402


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- loading
def load_tokenizer(name: str, path=None):
    spec = C.MODELS[name]
    tok = AutoTokenizer.from_pretrained(str(path or spec["hf_id"]))
    return tok


def load_for_training(name: str):
    spec = C.MODELS[name]
    tok = load_tokenizer(name)
    if spec["family"] == "nllb":
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["hf_id"], torch_dtype=torch.bfloat16)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["hf_id"], torch_dtype=torch.float32)
    if spec.get("lora"):
        from peft import LoraConfig, TaskType, get_peft_model
        lcfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=spec["lora_r"], lora_alpha=spec["lora_alpha"],
                          lora_dropout=spec["lora_dropout"],
                          target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
        model = get_peft_model(model, lcfg)
    if spec.get("grad_checkpointing"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model.to(device()), tok


def checkpoint_dir(name: str, run: str = "multiview") -> Path:
    return C.CKPT_DIR / f"{name}__{run}" / "best"


def load_trained(name: str, run: str = "multiview", path=None):
    spec = C.MODELS[name]
    path = Path(path or checkpoint_dir(name, run))
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Train first: python modeling/train.py --model {name}")
    tok = load_tokenizer(name, path)
    if spec.get("lora"):
        from peft import PeftModel
        base = AutoModelForSeq2SeqLM.from_pretrained(spec["hf_id"], torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, str(path))
        model = model.merge_and_unload()
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(str(path), torch_dtype=torch.float32)
    model.eval()
    model.config.use_cache = True
    return model.to(device()), tok


# ----------------------------------------------------------------------------- encoding
def _lang_id(tok, view: str) -> int:
    return tok.convert_tokens_to_ids(C.NLLB_LANG[C.VIEWS[view]["script"]])


def format_source(text: str, src: str, tgt: str) -> str:
    return f"{C.tag_for(src, tgt)} {normalize(text)}"


def encode_sources(tok, name: str, texts: Sequence[str], srcs: Sequence[str], tgts: Sequence[str],
                   max_len: int) -> List[List[int]]:
    spec = C.MODELS[name]
    out = []
    for text, s, t in zip(texts, srcs, tgts):
        s_txt = format_source(text, s, t)
        if spec["family"] == "nllb":
            ids = tok(s_txt, add_special_tokens=False)["input_ids"][: max_len - 2]
            ids = [_lang_id(tok, s)] + ids + [tok.eos_token_id]
        else:
            ids = tok(s_txt, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
        out.append(ids)
    return out


def encode_targets(tok, name: str, texts: Sequence[str], tgts: Sequence[str], max_len: int) -> List[List[int]]:
    spec = C.MODELS[name]
    out = []
    for text, t in zip(texts, tgts):
        text = normalize(text)
        if spec["family"] == "nllb":
            ids = tok(text, add_special_tokens=False)["input_ids"][: max_len - 2]
            ids = [_lang_id(tok, t)] + ids + [tok.eos_token_id]
        else:
            ids = tok(text, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
        out.append(ids)
    return out


def pad(seqs: List[List[int]], value: int) -> torch.Tensor:
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (m - len(s)) for s in seqs], dtype=torch.long)


def collate(tok, src_ids, tgt_ids=None):
    pad_id = tok.pad_token_id
    x = pad(src_ids, pad_id)
    batch = dict(input_ids=x, attention_mask=(x != pad_id).long())
    if tgt_ids is not None:
        batch["labels"] = pad(tgt_ids, -100)
    return batch


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, name: str, texts: Sequence[str], src: str, tgt: str, batch_size: int = 32,
             num_beams: int = None, max_len: int = None) -> List[str]:
    """Translate `texts` from view `src` to view `tgt` (one direction per call)."""
    spec = C.MODELS[name]
    num_beams = num_beams or spec["num_beams"]
    max_len = max_len or spec["max_tgt_len"]
    dev = device()
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # length-sorted batches
    hyps = [None] * len(texts)
    gen_kw = dict(num_beams=num_beams, max_new_tokens=max_len, early_stopping=num_beams > 1)
    if spec["family"] == "nllb":
        gen_kw["forced_bos_token_id"] = _lang_id(tok, tgt)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        ids = encode_sources(tok, name, [texts[i] for i in idx], [src] * len(idx), [tgt] * len(idx),
                             spec["max_src_len"])
        batch = {k: v.to(dev) for k, v in collate(tok, ids).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model.generate(**batch, **gen_kw)
        dec = tok.batch_decode(out, skip_special_tokens=True)
        for i, h in zip(idx, dec):
            hyps[i] = normalize(h)
    return hyps
