"""Frozen encoders and cached, greedy topic descriptions."""
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def read_config():
    return json.loads((HERE / "config.json").read_text())


def load_encoder(config, models, device):
    from sentence_transformers import SentenceTransformer

    spec = config["minilm"]
    encoder = SentenceTransformer(
        str(models / "minilm") if models else spec["id"],
        revision=None if models else spec["revision"], device=device,
        trust_remote_code=False,
    )
    encoder.max_seq_length = config["embedding_tokens"]
    return encoder


def encode_news(rows, model, cache, config, device):
    # Categories, split identifiers and URLs are excluded from model input and the cache key.
    texts = [f'{row["title"]}. {row["text"]}' for row in rows]
    key = hashlib.sha256(json.dumps([config["minilm"], config["embedding_tokens"], device, texts]).encode()).hexdigest()
    directory = cache / "embeddings"
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / f"{key}.npz"
    if not file.exists():
        start = perf_counter()
        vectors = model.encode(texts, batch_size=24, normalize_embeddings=True, show_progress_bar=True)
        pending = file.with_suffix(".pending.npz")
        np.savez(pending, vectors=vectors, elapsed=perf_counter() - start)
        pending.replace(file)
    with np.load(file) as data:
        return data["vectors"], float(data["elapsed"])


def validate_phrase(value):
    phrase = value.strip().strip('"').strip("'.")
    if "\n" in phrase or not re.fullmatch(r"[A-Za-z][A-Za-z &/-]{4,85}", phrase):
        return None
    return phrase if 3 <= len(phrase.split()) <= 10 else None


class Describer:
    def __init__(self, config, models, cache, device):
        self.spec = config["qwen"]
        self.models = models
        self.cache = cache / "descriptions"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.limit = config["generation_tokens"]
        self.system = (HERE / "description_prompt.txt").read_text().strip()
        self.tokenizer = self.model = None

    def _load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = str(self.models / "qwen") if self.models else self.spec["id"]
        revision = None if self.models else self.spec["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, revision=revision, padding_side="left", trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, revision=revision, dtype=torch.float16 if self.device == "mps" else torch.float32,
            trust_remote_code=False,
        ).to(self.device).eval()

    def __call__(self, groups):
        keys = [
            hashlib.sha256(json.dumps([self.spec, self.device, self.limit, self.system, titles]).encode()).hexdigest()
            for titles in groups
        ]
        for offset in range(0, len(groups), 8):
            items = [
                (key, titles) for key, titles in zip(keys[offset:offset+8], groups[offset:offset+8])
                if not (self.cache / f"{key}.json").exists()
            ]
            if not items:
                continue
            if self.model is None:
                self._load()
            chats = [[{"role": "system", "content": self.system},
                      {"role": "user", "content": json.dumps(titles, ensure_ascii=False)}]
                     for _, titles in items]
            inputs = self.tokenizer.apply_chat_template(
                chats, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt", padding=True,
            ).to(self.device)
            start = perf_counter()
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs, do_sample=False, max_new_tokens=self.limit,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            texts = self.tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            elapsed = (perf_counter() - start) / len(texts)
            for (key, _), raw in zip(items, texts):
                file = self.cache / f"{key}.json"
                pending = file.with_suffix(".pending")
                pending.write_text(json.dumps({"raw": raw, "phrase": validate_phrase(raw), "seconds": elapsed}))
                pending.replace(file)
        return [json.loads((self.cache / f"{key}.json").read_text()) for key in keys]
