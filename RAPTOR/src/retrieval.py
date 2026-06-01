from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .schemas import VALUE_DIMENSIONS
from .structures import EvidenceDoc, EvidenceItem, RetrievalCandidate
from .utils import (
    config_to_dict,
    count_tokens,
    get_tokenizer,
    make_embedding_client,
    make_excerpt,
    normalize_for_hash,
    read_jsonl,
    stable_hash,
    write_json,
    write_jsonl,
)

RETRIEVAL_DEFAULTS = dict(
    dedup_threshold=0.92,
    score_threshold=-1.0,
    excerpt_chars=900,
    summary_score_bonus=0.01,
    level_score_bonus=0.005,
    type_coverage_bonus=0.015,
)


def load_evidence_docs(
    chunk_dir, tree_dir, retrieval_layers, tokenizer_model, tokenizer_local_files_only, selection_mode,
):
    doc_types = allowed_doc_types(selection_mode) or {"leaf_chunk", "summary_node"}
    docs = []
    if "leaf_chunk" in doc_types:
        for c in read_jsonl(chunk_dir / "chunks.jsonl"):
            text = c.get("text", "")
            if not text:
                continue
            docs.append(EvidenceDoc(
                doc_id=c.get("chunk_id"),
                book_id=c.get("book_id", ""),
                doc_type="leaf_chunk",
                level=0,
                title=c.get("title") or "",
                text=text,
                token_count=int(c.get("token_count") or count_tokens(text, model_name=tokenizer_model, local_files_only=tokenizer_local_files_only)),
                chapter_id=c.get("chapter_id"),
                chapter_index=c.get("chapter_index"),
            ))
    if "summary_node" in doc_types:
        for n in read_jsonl(tree_dir / "summary_nodes.jsonl"):
            level = int(n.get("level", 1))
            if retrieval_layers is not None and level not in retrieval_layers:
                continue
            text = n.get("summary", "")
            if not text:
                continue
            meta = n.get("metadata") or {}
            docs.append(EvidenceDoc(
                doc_id=n.get("node_id"),
                book_id=n.get("book_id", ""),
                doc_type="summary_node",
                level=level,
                title=n.get("title") or "",
                text=text,
                token_count=int(n.get("summary_token_count") or count_tokens(text, model_name=tokenizer_model, local_files_only=tokenizer_local_files_only)),
                chapter_id=n.get("chapter_id"),
                chapter_index=meta.get("chapter_index"),
            ))
    return docs


class EmbeddingIndex:
    def __init__(self, docs, config):
        self.docs = docs
        self.config = config
        self.model_name = config.embedding_model
        self.batch_size = config.batch_size
        self.backend = "unknown"
        self.client = make_embedding_client(config)
        self.embeddings = None
        self.book_to_indices = {}
        for i, d in enumerate(docs):
            self.book_to_indices.setdefault(d.book_id, []).append(i)

    def build(self):
        texts = [d.text for d in self.docs]
        self.embeddings = self.client.encode(texts, self.batch_size)
        self.backend = f"{self.config.embedding_backend}:{self.model_name}"

    def encode_queries(self, queries):
        return self.client.encode(queries, self.batch_size)

    def similarity_to_queries(self, doc_indices, query_emb):
        if not doc_indices:
            return np.array([], dtype=np.float32)
        doc_emb = self.embeddings[doc_indices]
        sim = doc_emb @ query_emb.T
        return np.max(sim, axis=1).astype(np.float32)

    def pairwise_doc_similarity(self, idx_a, idx_b):
        emb_a = self.embeddings[idx_a]
        emb_b = self.embeddings[idx_b]
        return float(np.dot(emb_a, emb_b))


class RaptorCollapsedRetriever:
    def __init__(self, config, docs):
        self.config = config
        self.index = EmbeddingIndex(
            docs,
            config=config,
        )
        self.index.build()

    @property
    def backend(self):
        return self.index.backend

    def retrieve_book_dimension(self, book_id, dim):
        queries = build_dimension_queries(dim)
        q_emb = self.index.encode_queries(queries)
        candidates = collapsed_candidates(book_id, q_emb, self.index, self.config)
        selected = mmr_select(candidates, self.index, self.config)
        evidence_items = []
        for rank, (cand, mmr_score) in enumerate(selected, start=1):
            doc = cand.doc
            evidence_items.append(asdict(EvidenceItem(
                book_id=book_id,
                dimension_id=dim["dimension_id"],
                rank=rank,
                doc_id=doc.doc_id,
                doc_type=doc.doc_type,
                level=doc.level,
                title=doc.title,
                chapter_id=doc.chapter_id,
                chapter_index=doc.chapter_index,
                semantic_score=float(cand.semantic_score),
                retrieval_score=float(cand.retrieval_score),
                mmr_score=float(mmr_score),
                evidence_text=make_excerpt(doc.text, self.config.excerpt_chars),
            )))
        return {
            "book_id": book_id,
            "dimension_id": dim["dimension_id"],
            "num_candidates_before_mmr": len(candidates),
            "evidence": evidence_items,
        }


def build_dimension_queries(dim):
    return [
        f"{dim['name']}：{dim['question']}",
        "叙事证据：" + "；".join(dim["evidence_cues"]),
        "关键词：" + "，".join(dim["keywords"]),
    ]


def is_near_duplicate_text(a, b):
    if a.doc_id == b.doc_id:
        return True
    return stable_hash(normalize_for_hash(a.text)) == stable_hash(normalize_for_hash(b.text))


def allowed_doc_types(mode):
    if mode == "collapsed":
        return None
    if mode == "flat_leaf":
        return {"leaf_chunk"}
    if mode == "summary_only":
        return {"summary_node"}
    raise ValueError(f"Unknown retrieval selection_mode: {mode}")


def level_prior(doc, config):
    if doc.doc_type != "summary_node":
        return 0.0
    return config.summary_score_bonus + config.level_score_bonus * max(0, doc.level - 1)


def make_candidate(idx, semantic_score, index, config):
    doc = index.docs[idx]
    retrieval_score = float(semantic_score + level_prior(doc, config))
    return RetrievalCandidate(
        idx=idx,
        doc=doc,
        semantic_score=float(semantic_score),
        retrieval_score=float(retrieval_score),
    )


def collapsed_candidates(book_id, q_emb, index, config):
    doc_indices = index.book_to_indices.get(book_id, [])
    allowed_types = allowed_doc_types(config.selection_mode)
    if allowed_types is not None:
        doc_indices = [i for i in doc_indices if index.docs[i].doc_type in allowed_types]
    if not doc_indices:
        return []
    scores = index.similarity_to_queries(doc_indices, q_emb)
    out = []
    for local_i, global_idx in enumerate(doc_indices):
        sem = float(scores[local_i])
        if sem < config.score_threshold:
            continue
        out.append(make_candidate(global_idx, sem, index, config))
    return sorted(out, key=lambda c: c.retrieval_score, reverse=True)[:config.candidate_k]


def excerpt_token_count(doc, max_chars, tokenizer_model, tokenizer_local_files_only):
    return min(
        doc.token_count,
        count_tokens(
            make_excerpt(doc.text, max_chars),
            model_name=tokenizer_model,
            local_files_only=tokenizer_local_files_only,
        ),
    )


def mmr_select(candidates, index, config):
    selected = []
    pool = sorted(candidates, key=lambda c: c.retrieval_score, reverse=True)
    used_tokens = 0
    while pool and len(selected) < config.top_k:
        best_i = None
        best_score = -1e9
        selected_types = {x[0].doc.doc_type for x in selected}
        for i, cand in enumerate(pool):
            duplicate = False
            for selected_cand, _ in selected:
                if is_near_duplicate_text(cand.doc, selected_cand.doc):
                    duplicate = True
                    break
                if index.pairwise_doc_similarity(cand.idx, selected_cand.idx) >= config.dedup_threshold:
                    duplicate = True
                    break
            if duplicate:
                continue
            cand_tokens = excerpt_token_count(
                cand.doc,
                config.excerpt_chars,
                config.tokenizer_model,
                config.tokenizer_local_files_only,
            )
            if selected and config.max_context_tokens > 0 and used_tokens + cand_tokens > config.max_context_tokens:
                continue
            diversity_penalty = 0.0 if not selected else max(
                index.pairwise_doc_similarity(cand.idx, s[0].idx) for s in selected
            )
            coverage_bonus = config.type_coverage_bonus if cand.doc.doc_type not in selected_types else 0.0
            mmr_score = config.mmr_lambda * cand.retrieval_score - (1.0 - config.mmr_lambda) * diversity_penalty + coverage_bonus
            if mmr_score > best_score:
                best_score = mmr_score
                best_i = i
        if best_i is None:
            break
        cand = pool.pop(best_i)
        used_tokens += excerpt_token_count(
            cand.doc,
            config.excerpt_chars,
            config.tokenizer_model,
            config.tokenizer_local_files_only,
        )
        selected.append((cand, float(best_score)))
    return selected


def retrieve_evidence(config):
    # 路径设置
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tree_dir = Path(config.tree_dir)
    # 设置分词器
    get_tokenizer(config.tokenizer_model, config.tokenizer_local_files_only)
    docs = load_evidence_docs(
        Path(config.chunk_dir),
        tree_dir,
        config.retrieval_layers,
        config.tokenizer_model,
        config.tokenizer_local_files_only,
        config.selection_mode,
    )
    if not docs:
        raise RuntimeError("No evidence documents loaded. Please check chunk_dir and tree_dir.")
    book_ids = sorted({d.book_id for d in docs})
    if config.limit_books is not None:
        book_ids = book_ids[:config.limit_books]
        keep = set(book_ids)
        docs = [d for d in docs if d.book_id in keep]

    retriever = RaptorCollapsedRetriever(config, docs)

    all_grouped_results, flat_rows = [], []
    try:
        from tqdm import tqdm
        book_iter = tqdm(book_ids, desc="Retrieving HBSVS evidence by book")
    except Exception:
        book_iter = book_ids

    for book_id in book_iter:
        for dim in VALUE_DIMENSIONS:
            result = retriever.retrieve_book_dimension(
                book_id=book_id,
                dim=dim,
            )
            all_grouped_results.append(result)
            flat_rows.extend(result["evidence"])

    evidence_path = out_dir / "hbsvs_evidence.jsonl"
    flat_path = out_dir / "hbsvs_evidence_flat.jsonl"
    manifest_path = out_dir / "manifest.json"

    write_jsonl(evidence_path, all_grouped_results)
    write_jsonl(flat_path, flat_rows)

    by_type, by_level = {}, {}
    for d in docs:
        by_type[d.doc_type] = by_type.get(d.doc_type, 0) + 1
        by_level[str(d.level)] = by_level.get(str(d.level), 0) + 1

    manifest = {
        "module": "src.retrieval",
        "method_name": "raptor_collapsed_retrieval",
        "method": {
            "pipeline": [
                "leaf chunks and/or summary nodes selected by retrieval.selection_mode",
                "RAPTOR collapsed-tree embedding index",
                "Chinese HBSVS value query construction",
                "within-book collapsed retrieval over all selected tree levels",
                "small summary-level prior",
                "MMR diversity selection with token and evidence-type coverage",
                "near-duplicate filtering",
            ],
            "hbsvs_dimensions": [
                {"dimension_id": d["dimension_id"], "name": d["name"], "short_name": d["short_name"], "layer": d["layer"], "question": d["question"]}
                for d in VALUE_DIMENSIONS
            ],
        },
        "config": config_to_dict(config),
        "counts": {
            "books": len(book_ids),
            "evidence_docs": len(docs),
            "evidence_docs_by_type": by_type,
            "evidence_docs_by_level": by_level,
            "grouped_results": len(all_grouped_results),
            "flat_evidence_rows": len(flat_rows),
        },
        "embedding_backend": retriever.backend,
        "tokenizer": f"HuggingFace AutoTokenizer:{config.tokenizer_model}",
        "outputs": {
            "hbsvs_evidence": str(evidence_path),
            "hbsvs_evidence_flat": str(flat_path),
        },
        "next_component": "HBSVS scoring from retrieved evidence.",
    }
    write_json(manifest_path, manifest)
    return manifest
