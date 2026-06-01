from __future__ import annotations
import hashlib
import json
import re
import urllib.request
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from transformers import AutoTokenizer


def config_to_dict(obj):
    if isinstance(obj, NS):
        return {k: config_to_dict(v) for k, v in vars(obj).items()}
    if isinstance(obj, dict):
        return {k: config_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [config_to_dict(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


@lru_cache(maxsize=4)
def get_tokenizer(model_name, local_files_only=False):
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
    except Exception as e:
        if local_files_only:
            raise RuntimeError(f"Tokenizer not found in local HuggingFace cache: {model_name}") from e
        raise
    if hasattr(tokenizer, "backend_tokenizer"):
        tokenizer.backend_tokenizer.no_truncation()
        tokenizer.backend_tokenizer.no_padding()
    return tokenizer


def count_token_batch(texts, model_name, local_files_only=False):
    if not texts:
        return []
    tokenizer = get_tokenizer(model_name, local_files_only)
    encoded = tokenizer(
        [str(x or "") for x in texts],
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )
    return [len(ids) for ids in encoded["input_ids"]]


def count_tokens(text, model_name, local_files_only=False):
    return count_token_batch([text], model_name, local_files_only)[0] if text else 0


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def stable_hash(text, n=16):
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def normalize_for_hash(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()[:2000]


def make_excerpt(text, max_chars=900):
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


class OllamaEmbeddingClient:
    def __init__(self, model_name, host, timeout):
        self.model_name = model_name
        self.host = host.rstrip("/")
        self.timeout = timeout

    def encode(self, texts, batch_size):
        rows = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            payload = json.dumps({"model": self.model_name, "input": batch}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.host}/api/embed",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows.extend(data["embeddings"])
        arr = np.asarray(rows, dtype=np.float32)
        norm = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norm, 1e-12, None)


class HuggingFaceEmbeddingClient:
    def __init__(
        self,
        model_name,
        device="cuda",
        dtype="auto",
        max_length=8192,
        local_files_only=True,
        cache_dir=None,
    ):
        import torch
        from transformers import AutoModel

        self.model_name = model_name
        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        self.max_length = int(max_length)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        model_kwargs = {
            "trust_remote_code": True,
            "local_files_only": local_files_only,
        }
        if dtype == "auto":
            model_kwargs["torch_dtype"] = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        elif dtype in {"float16", "fp16"}:
            model_kwargs["torch_dtype"] = torch.float16
        elif dtype in {"bfloat16", "bf16"}:
            model_kwargs["torch_dtype"] = torch.bfloat16

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=local_files_only,
            padding_side="left",
        )
        self.model = AutoModel.from_pretrained(model_name, **model_kwargs).to(self.device)
        self.model.eval()

    def cache_path(self, text):
        if not self.cache_dir:
            return None
        key = stable_hash(f"{self.model_name}\n{text}", 32)
        return self.cache_dir / f"{key}.npy"

    def encode(self, texts, batch_size):
        texts = [str(x or "") for x in texts]
        rows = [None] * len(texts)
        pending = []
        for i, text in enumerate(texts):
            path = self.cache_path(text)
            if path and path.exists():
                rows[i] = np.load(path)
            else:
                pending.append((i, text, path))

        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            batch_texts = [x[1] for x in batch]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with self.torch.inference_mode():
                output = self.model(**encoded)
                emb = last_token_pool(output.last_hidden_state, encoded["attention_mask"])
                emb = self.torch.nn.functional.normalize(emb, p=2, dim=1)
            arr = emb.detach().float().cpu().numpy().astype(np.float32)
            for (row_idx, _, path), vec in zip(batch, arr):
                rows[row_idx] = vec
                if path:
                    np.save(path, vec)

        return np.stack(rows, axis=0)


def last_token_pool(last_hidden_states, attention_mask):
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    row_ids = last_hidden_states.new_tensor(range(batch_size), dtype=sequence_lengths.dtype).long()
    return last_hidden_states[row_ids, sequence_lengths]


def make_embedding_client(config):
    backend = getattr(config, "embedding_backend", "ollama")
    if backend == "hf":
        return HuggingFaceEmbeddingClient(
            model_name=config.embedding_model,
            device=getattr(config, "embedding_device", "cuda"),
            dtype=getattr(config, "embedding_dtype", "auto"),
            max_length=getattr(config, "embedding_max_length", 8192),
            local_files_only=getattr(config, "embedding_local_files_only", True),
            cache_dir=getattr(config, "embedding_cache_dir", None),
        )
    if backend == "ollama":
        return OllamaEmbeddingClient(
            config.embedding_model,
            getattr(config, "ollama_host", getattr(config, "ollama_base_url", "")),
            getattr(config, "embedding_timeout", getattr(config, "ollama_timeout", 300)),
        )
    raise ValueError(f"Unknown embedding backend: {backend}")
