from __future__ import annotations
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
from .chunk import CHUNK_DEFAULTS
from .retrieval import RETRIEVAL_DEFAULTS
from .scoring import SCORING_DEFAULTS
from .tree import TREE_DEFAULTS
from .utils import config_to_dict


DEFAULTS = dict(
    run=dict(
        name="cnnsum_L16k_raptor_collapsed",
        method="ours",
        root="results/cnnsum_L16k",
        stages=["chunk", "tree", "retrieve", "score", "evaluate"],
        resume=True,
        force=False,
    ),
    data=dict(input="data/cnnsum_L_16k.jsonl", split="L_16k"),
    models=dict(
        embedding="Qwen/Qwen3-Embedding-4B",
        embedding_backend="hf",
        summarizer="Qwen/Qwen3-4B-Instruct-2507",
        scorer="Qwen/Qwen3-4B-Instruct-2507",
        host="http://127.0.0.1:11435",
        sglang_host="http://127.0.0.1:30000",
    ),
    chunk=dict(max_tokens=1200, overlap_tokens=120),
    tree=dict(num_layers=3, summary_tokens=180, context_tokens=3000, cluster_threshold=0.25, reduction_dim=10),
    retrieval=dict(selection_mode="collapsed", layers=[1, 2], candidate_k=120, top_k=12, mmr=0.72, context_tokens=5000),
    scoring=dict(backend="sglang", prompt="evidence_cot", evidence_top_k=6),
    direct=dict(max_context_tokens=12000),
    evaluation=dict(human_scores=None, evidence_labels=None, k=[3, 5, 8]),
)

METHOD_TO_SELECTION_MODE = {
    "ours": "collapsed",
    "flat_rag": "flat_leaf",
    "summary_only_rag": "summary_only",
}
METHOD_TO_STAGES = {
    "direct_llm": ["direct_score", "evaluate"],
    "flat_rag": ["chunk", "retrieve", "score", "evaluate"],
    "summary_only_rag": ["chunk", "tree", "retrieve", "score", "evaluate"],
    "ours": ["chunk", "tree", "retrieve", "score", "evaluate"],
}
SELECTION_MODE_TO_METHOD = {v: k for k, v in METHOD_TO_SELECTION_MODE.items()}
EXPERIMENT_METHODS = set(METHOD_TO_SELECTION_MODE) | {"direct_llm"}
RETRIEVAL_SELECTION_MODES = {"collapsed", "flat_leaf", "summary_only"}
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
DATASET = "CNNSum"
RUNTIME_DEFAULTS = dict(
    embedding_batch_size=16,
    embedding_timeout=300,
    embedding_device="cuda",
    embedding_dtype="auto",
    embedding_max_length=8192,
    embedding_local_files_only=True,
    embedding_cache_dir="results/.embedding_cache",
    summary_timeout=600,
    summary_retries=2,
    scoring_timeout=900,
    scoring_retries=1,
    temperature=0.0,
    tokenizer_local_files_only=True,
    ollama_num_ctx=8192,
    ollama_num_predict=1536,
    sglang_max_tokens=1536,
)


def merge_known(base, updates, path="config"):
    if updates is None:
        return copy.deepcopy(base)
    if not isinstance(updates, dict):
        raise TypeError(f"{path} must be a dict, got {type(updates).__name__}")
    out = copy.deepcopy(base)
    for key, value in updates.items():
        if key not in out:
            raise ValueError(f"Unknown config field: {path}.{key}")
        if isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = merge_known(out[key], value, f"{path}.{key}")
        else:
            out[key] = value
    return out


def namespace(data):
    if isinstance(data, dict):
        return NS(**{k: namespace(v) for k, v in data.items()})
    if isinstance(data, list):
        return [namespace(v) for v in data]
    return data


def normalize_experiment_config(data, updates=None):
    updates = updates or {}
    run_updates = updates.get("run") if isinstance(updates.get("run"), dict) else {}
    retrieval_updates = updates.get("retrieval") if isinstance(updates.get("retrieval"), dict) else {}
    method_from_user = "method" in run_updates
    stages_from_user = "stages" in run_updates
    selection_from_user = "selection_mode" in retrieval_updates
    method = data["run"].get("method", "ours")
    if method not in EXPERIMENT_METHODS:
        raise ValueError(f"Unknown experiment method: {method}")
    if selection_from_user and not method_from_user:
        data["run"]["method"] = SELECTION_MODE_TO_METHOD.get(data["retrieval"]["selection_mode"], method)
        method = data["run"]["method"]
    if method in METHOD_TO_SELECTION_MODE and (method_from_user or not selection_from_user):
        data["retrieval"]["selection_mode"] = METHOD_TO_SELECTION_MODE[method]
    if not stages_from_user:
        data["run"]["stages"] = METHOD_TO_STAGES[method]
    selection_mode = data["retrieval"].get("selection_mode", "collapsed")
    if selection_mode not in RETRIEVAL_SELECTION_MODES:
        raise ValueError(f"Unknown retrieval.selection_mode: {selection_mode}")
    return data


def run_paths(root):
    root = Path(root)
    return NS(
        chunks=root / "chunks",
        tree=root / "summary_tree",
        retrieval=root / "retrieval_collapsed",
        profiles=root / "hbsvs_profiles",
        evaluation=root / "evaluation",
    )


class HBSVSExperimentConfig(NS):
    def __init__(self, **updates):
        data = normalize_experiment_config(merge_known(DEFAULTS, updates), updates)
        super().__init__(**vars(namespace(data)))

    def to_dict(self):
        return config_to_dict(self)

    @property
    def run_name(self):
        return self.run.name

    @property
    def run_root(self):
        return self.run.root

    @property
    def pipeline(self):
        return self.run.stages

    def log_config(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def chunk_config(self):
        p = run_paths(self.run.root)
        runtime = RUNTIME_DEFAULTS
        return NS(
            dataset_name=DATASET,
            split=self.data.split,
            input=self.data.input,
            limit=None,
            output_dir=str(p.chunks),
            target_chunk_tokens=int(self.chunk.max_tokens * 0.75),
            max_chunk_tokens=self.chunk.max_tokens,
            chunk_overlap_tokens=self.chunk.overlap_tokens,
            build_parent_nodes=self.run.method in {"ours", "summary_only_rag"},
            embedding_model=self.models.embedding,
            embedding_backend=self.models.embedding_backend,
            embedding_batch_size=runtime["embedding_batch_size"],
            embedding_device=runtime["embedding_device"],
            embedding_dtype=runtime["embedding_dtype"],
            embedding_max_length=runtime["embedding_max_length"],
            embedding_local_files_only=runtime["embedding_local_files_only"],
            embedding_cache_dir=runtime["embedding_cache_dir"],
            ollama_base_url=self.models.host,
            ollama_timeout=runtime["embedding_timeout"],
            tokenizer_model=TOKENIZER,
            tokenizer_local_files_only=runtime["tokenizer_local_files_only"],
            inspect_only=False,
            **CHUNK_DEFAULTS,
        )

    def tree_config(self):
        p = run_paths(self.run.root)
        runtime = RUNTIME_DEFAULTS
        return NS(
            chunk_dir=str(p.chunks),
            output_dir=str(p.tree),
            summary_length=self.tree.summary_tokens,
            max_context_tokens=self.tree.context_tokens,
            temperature=runtime["temperature"],
            timeout=runtime["summary_timeout"],
            retries=runtime["summary_retries"],
            force=self.run.force,
            llm_backend=self.scoring.backend,
            llm_model=self.models.summarizer,
            llm_host=self.models.sglang_host if self.scoring.backend == "sglang" else self.models.host,
            sglang_host=self.models.sglang_host,
            sglang_model=self.models.summarizer,
            sglang_max_tokens=runtime["sglang_max_tokens"],
            ollama_host=self.models.host,
            ollama_model=self.models.summarizer,
            num_layers=self.tree.num_layers,
            embedding_model=self.models.embedding,
            embedding_backend=self.models.embedding_backend,
            embedding_batch_size=runtime["embedding_batch_size"],
            embedding_timeout=runtime["embedding_timeout"],
            embedding_device=runtime["embedding_device"],
            embedding_dtype=runtime["embedding_dtype"],
            embedding_max_length=runtime["embedding_max_length"],
            embedding_local_files_only=runtime["embedding_local_files_only"],
            embedding_cache_dir=runtime["embedding_cache_dir"],
            tokenizer_model=TOKENIZER,
            tokenizer_local_files_only=runtime["tokenizer_local_files_only"],
            cluster_threshold=self.tree.cluster_threshold,
            reduction_dim=self.tree.reduction_dim,
            cache_dir=None,
            **TREE_DEFAULTS,
        )

    def retrieval_config(self):
        p = run_paths(self.run.root)
        runtime = RUNTIME_DEFAULTS
        return NS(
            chunk_dir=str(p.chunks),
            tree_dir=str(p.tree),
            output_dir=str(p.retrieval),
            embedding_model=self.models.embedding,
            embedding_backend=self.models.embedding_backend,
            batch_size=runtime["embedding_batch_size"],
            ollama_host=self.models.host,
            embedding_timeout=runtime["embedding_timeout"],
            embedding_device=runtime["embedding_device"],
            embedding_dtype=runtime["embedding_dtype"],
            embedding_max_length=runtime["embedding_max_length"],
            embedding_local_files_only=runtime["embedding_local_files_only"],
            embedding_cache_dir=runtime["embedding_cache_dir"],
            tokenizer_model=TOKENIZER,
            tokenizer_local_files_only=runtime["tokenizer_local_files_only"],
            selection_mode=self.retrieval.selection_mode,
            retrieval_layers=self.retrieval.layers,
            limit_books=None,
            candidate_k=self.retrieval.candidate_k,
            top_k=self.retrieval.top_k,
            mmr_lambda=self.retrieval.mmr,
            max_context_tokens=self.retrieval.context_tokens,
            **RETRIEVAL_DEFAULTS,
        )

    def scoring_config(self):
        p = run_paths(self.run.root)
        runtime = RUNTIME_DEFAULTS
        return NS(
            evidence_path=str(p.retrieval / "hbsvs_evidence.jsonl"),
            output_dir=str(p.profiles),
            limit_books=None,
            temperature=runtime["temperature"],
            timeout=runtime["scoring_timeout"],
            retries=runtime["scoring_retries"],
            num_ctx=runtime["ollama_num_ctx"],
            num_predict=runtime["ollama_num_predict"],
            force=self.run.force,
            cache_dir=None,
            prompt_method=self.scoring.prompt,
            evidence_top_k=self.scoring.evidence_top_k,
            llm_backend=self.scoring.backend,
            llm_model=self.models.scorer,
            llm_host=self.models.sglang_host if self.scoring.backend == "sglang" else self.models.host,
            sglang_host=self.models.sglang_host,
            sglang_model=self.models.scorer,
            sglang_max_tokens=runtime["sglang_max_tokens"],
            ollama_host=self.models.host,
            ollama_model=self.models.scorer,
            **SCORING_DEFAULTS,
        )

    def direct_scoring_config(self):
        p = run_paths(self.run.root)
        runtime = RUNTIME_DEFAULTS
        return NS(
            dataset_name=DATASET,
            split=self.data.split,
            input=self.data.input,
            output_dir=str(p.profiles),
            limit_books=None,
            max_context_tokens=self.direct.max_context_tokens,
            temperature=runtime["temperature"],
            timeout=runtime["scoring_timeout"],
            retries=runtime["scoring_retries"],
            num_ctx=runtime["ollama_num_ctx"],
            num_predict=runtime["ollama_num_predict"],
            force=self.run.force,
            cache_dir=None,
            prompt_method="direct_llm",
            tokenizer_model=TOKENIZER,
            tokenizer_local_files_only=runtime["tokenizer_local_files_only"],
            llm_backend=self.scoring.backend,
            llm_model=self.models.scorer,
            llm_host=self.models.sglang_host if self.scoring.backend == "sglang" else self.models.host,
            sglang_host=self.models.sglang_host,
            sglang_model=self.models.scorer,
            sglang_max_tokens=runtime["sglang_max_tokens"],
            ollama_host=self.models.host,
            ollama_model=self.models.scorer,
            **SCORING_DEFAULTS,
        )

    def evaluation_config(self):
        p = run_paths(self.run.root)
        is_direct = self.run.method == "direct_llm"
        return NS(
            run_name=self.run.name,
            method=self.run.method,
            split=self.data.split,
            pred_scores=str(p.profiles / "hbsvs_scores_flat.jsonl"),
            human_scores=self.evaluation.human_scores,
            evidence_path=None if is_direct else str(p.retrieval / "hbsvs_evidence.jsonl"),
            evidence_labels=self.evaluation.evidence_labels,
            chunk_dir=None if is_direct else str(p.chunks),
            tree_dir=None if is_direct else str(p.tree),
            scoring_manifest=str(p.profiles / "manifest.json"),
            output_dir=str(p.evaluation),
            k_values=",".join(str(x) for x in self.evaluation.k),
            max_chunk_tokens=self.chunk.max_tokens,
        )


def load_experiment_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return HBSVSExperimentConfig(**raw)
