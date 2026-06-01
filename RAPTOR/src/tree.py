from __future__ import annotations
import json
import re
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
from .structures import SummaryNode, TreeEdge
from .utils import (
    config_to_dict,
    count_token_batch,
    count_tokens,
    get_tokenizer,
    make_embedding_client,
    read_jsonl,
    stable_hash,
    write_json,
    write_jsonl,
)

SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？!?])\s*|(?<=[.!?])(?=[\"'”’]?\s+[A-Z0-9])"
)

TREE_DEFAULTS = dict(
    prompt_language="zh",
    min_nodes_to_split=3,
    summarize_singletons=False,
    max_clusters_per_layer=8,
    min_cluster_nodes=5,
    max_clusters=12,
    cluster_covariance_type="diag",
    cluster_reg_covar=1e-6,
    max_cluster_assignments=2,
    reduction_neighbors=10,
    reduction_metric="cosine",
    random_state=42,
)


def safe_node_id(*parts, prefix="node"):
    raw = "_".join(str(p) for p in parts if p is not None)
    raw = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", raw, flags=re.UNICODE).strip("_")
    if len(raw) > 120:
        raw = stable_hash(raw)
    return f"{prefix}_{raw}"


def split_paragraphs(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) <= 1:
        paras = [p.strip() for p in text.split("\n") if p.strip()]
    return paras


def regex_sentence_split(text):
    text = text.strip()
    if not text:
        return []
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return parts if parts else [text]


def truncate_by_tokens(text, max_tokens, tokenizer_model, tokenizer_local_files_only=False):
    if count_tokens(text, model_name=tokenizer_model, local_files_only=tokenizer_local_files_only) <= max_tokens:
        return text.strip()
    tokenizer = get_tokenizer(tokenizer_model, tokenizer_local_files_only)
    encoded = tokenizer(
        str(text),
        add_special_tokens=False,
        truncation=True,
        max_length=max_tokens,
        return_offsets_mapping=True,
    )
    offsets = encoded.get("offset_mapping") or []
    if offsets:
        return str(text)[: offsets[-1][1]].strip()
    ids = encoded["input_ids"][:max_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


def clean_summary(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json|text)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    text = re.sub(r"^(Summary|摘要)\s*[:：]\s*", "", text, flags=re.I).strip()
    return text


class LLMClient:
    def __init__(self, config):
        self.config = config
        self.backend = getattr(config, "llm_backend", "ollama")
        self.model = getattr(config, "llm_model", getattr(config, "ollama_model", ""))
        self.host = getattr(config, "llm_host", getattr(config, "ollama_host", ""))
        self.cache_dir = Path(config.cache_dir) if config.cache_dir else Path(config.output_dir) / ".summary_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def summarize(self, prompt, cache_key_extra=""):
        prompt_hash = stable_hash(prompt + "\n" + cache_key_extra, 24)
        cache_path = self.cache_dir / f"{prompt_hash}.json"
        if cache_path.exists() and not self.config.force:
            try:
                obj = json.loads(cache_path.read_text(encoding="utf-8"))
                if obj.get("summary"):
                    return obj["summary"]
            except Exception:
                pass

        if self.backend == "sglang":
            summary = call_sglang_summary(
                prompt=prompt,
                model=getattr(self.config, "sglang_model", self.model),
                host=getattr(self.config, "sglang_host", self.host),
                temperature=self.config.temperature,
                timeout=self.config.timeout,
                retries=self.config.retries,
                max_tokens=getattr(self.config, "sglang_max_tokens", None),
            )
        elif self.backend == "ollama":
            summary = call_ollama(
                prompt=prompt,
                model=self.config.ollama_model,
                host=self.config.ollama_host,
                temperature=self.config.temperature,
                timeout=self.config.timeout,
                retries=self.config.retries,
            )
        else:
            raise ValueError(f"Unknown summary LLM backend: {self.backend}")
        summary = clean_summary(summary)
        cache_path.write_text(
            json.dumps(
                {
                    "backend": self.backend,
                    "model": self.model,
                    "summary": summary,
                    "created_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return summary


def call_ollama(prompt, model, host, temperature, timeout, retries):
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    data = json.dumps(payload).encode("utf-8")

    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8")).get("response", "").strip()
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Ollama request failed: {last_err}")


def call_sglang_summary(prompt, model, host, temperature, timeout, retries, max_tokens=None):
    base = host.rstrip("/")
    url = base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一个忠实、简洁的中文长文档摘要模型。只输出摘要正文。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                data = json.loads(raw)
            message = data["choices"][0].get("message", {})
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join([x.get("text", "") if isinstance(x, dict) else str(x) for x in content])
            content = str(content or "").strip()
            if content:
                return content
            last_err = RuntimeError(f"SGLang returned empty summary: {raw[:800]}")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"SGLang summary request failed: {last_err}")


def build_summary_prompt(title, input_text, level, summary_length, language):
    if language == "zh":
        return f"""你正在为一个层次化 RAG 检索树生成父节点摘要。请严格依据给定文本，不要编造原文没有的信息。

标题：{title}
树层级：L{level}

任务要求：
1. 用不超过 {summary_length} 个英文词等量长度的中文内容概括该组文本。
2. 保留人物、事件、冲突、动机、结果和主题线索。
3. 摘要要适合作为后续检索节点，避免空泛评价。
4. 不要输出列表、标题或解释过程，只输出摘要正文。

文本：
{input_text}
"""

    return f"""You are building a parent summary node for a hierarchical RAG retrieval tree. Be strictly faithful to the provided text. Do not invent details.

Title: {title}
Tree level: L{level}

Requirements:
1. Summarize the given text in no more than {summary_length} words.
2. Preserve key characters, events, conflicts, motivations, outcomes, and thematic clues.
3. Make the summary useful as a retrieval node, not as a generic review.
4. Do not output bullets, labels, or analysis. Output only the summary paragraph.

Text:
{input_text}
"""


def load_chunking_output(chunk_dir):
    chunks_path = chunk_dir / "chunks.jsonl"
    parents_path = chunk_dir / "semantic_parents_l1.jsonl"
    return read_jsonl(chunks_path), read_jsonl(parents_path)


def reconstruct_l1_parent_input(parent, chunk_by_id, max_context_tokens, tokenizer_model, tokenizer_local_files_only=False):
    child_ids = list(parent.get("child_chunk_ids", []))
    if not child_ids:
        raise ValueError(f"Semantic parent {parent.get('group_id')} has no child_chunk_ids")
    missing = [cid for cid in child_ids if cid not in chunk_by_id]
    if missing:
        raise ValueError(
            f"Semantic parent {parent.get('group_id')} references missing child chunks: {missing[:5]}"
        )

    all_pieces = [f"[{cid}] {chunk_by_id[cid].get('text', '')}".strip() for cid in child_ids]
    piece_token_counts = count_token_batch(all_pieces, model_name=tokenizer_model, local_files_only=tokenizer_local_files_only)
    pieces = []
    total = 0
    for text, t in zip(all_pieces, piece_token_counts):
        if pieces and total + t > max_context_tokens:
            break
        pieces.append(text)
        total += t

    if not pieces:
        return truncate_by_tokens(all_pieces[0], max_context_tokens, tokenizer_model=tokenizer_model, tokenizer_local_files_only=tokenizer_local_files_only)
    return "\n\n".join(pieces)


def summarize_l1_parents(parents_l1, chunks, llm, config):
    if not parents_l1:
        raise ValueError(
            "semantic_parents_l1.jsonl is empty. Enable build_parent_nodes before building the summary tree."
        )
    # LLM摘要总结L1节点
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    nodes = []
    edges = []
    for parent in tqdm(parents_l1, desc="Summarizing L1 parents"):
        input_text = reconstruct_l1_parent_input(
            parent,
            chunk_by_id,
            config.max_context_tokens,
            config.tokenizer_model,
            config.tokenizer_local_files_only,
        )
        title = parent.get("title") or parent.get("chapter_id") or "untitled"
        prompt = build_summary_prompt(
            title=title,
            input_text=input_text,
            level=1,
            summary_length=config.summary_length,
            language=config.prompt_language,
        )
        summary = llm.summarize(prompt, cache_key_extra=parent.get("group_id", ""))
        node_id = safe_node_id(parent.get("group_id"), "summary", prefix="node")
        child_ids = list(parent.get("child_chunk_ids", []))
        node = SummaryNode(
            node_id=node_id,
            book_id=parent.get("book_id", ""),
            chapter_id=parent.get("chapter_id"),
            level=1,
            title=title,
            summary=summary,
            summary_token_count=count_tokens(summary, model_name=config.tokenizer_model, local_files_only=config.tokenizer_local_files_only),
            child_ids=child_ids,
            metadata={
                "group_id": parent.get("group_id"),
                "num_children": len(child_ids),
                "chapter_index": parent.get("chapter_index"),
                "group_index": parent.get("group_index"),
                "avg_adjacent_similarity_inside": parent.get("metadata", {}).get("avg_adjacent_similarity_inside"),
            },
        )
        nodes.append(node)
        # L1节点和chunks间加边
        for cid in child_ids:
            edges.append(TreeEdge(
                parent_id=node.node_id,
                child_id=cid,
                parent_level=1,
                child_level=0,
                book_id=node.book_id,
                cluster_probability=None,
            ))
    return nodes, edges


_EMBEDDING_MODEL_CACHE = {}


def embed_texts(texts, config):
    key = (
        config.embedding_backend,
        config.embedding_model,
        getattr(config, "embedding_device", ""),
        getattr(config, "embedding_dtype", ""),
        getattr(config, "embedding_max_length", 0),
        getattr(config, "embedding_cache_dir", ""),
    )
    if key not in _EMBEDDING_MODEL_CACHE:
        _EMBEDDING_MODEL_CACHE[key] = make_embedding_client(config)
    emb = _EMBEDDING_MODEL_CACHE[key].encode(texts, config.embedding_batch_size)
    return emb, f"{config.embedding_backend}:{config.embedding_model}"


# UMAP降维
def reduce_with_umap(
    x, n_neighbors, n_components, metric, random_state,
):
    n = x.shape[0] # 节点数
    if n <= 4:
        return x, "umap_skipped_too_few_nodes"
    try:
        import umap
    except Exception as e:
        raise RuntimeError(
            "UMAP is required for GMM-BIC recursive clustering. "
            "Please install it with: pip install umap-learn"
        ) from e
    nn = min(max(2, n_neighbors), n - 1) # 邻居数
    nc = min(max(2, n_components), max(2, n - 2), x.shape[1]) # 降维数
    reducer = umap.UMAP(
        n_neighbors=nn,
        n_components=nc,
        metric=metric,
        random_state=random_state,
        init="random",
    )
    reduced = reducer.fit_transform(x)
    return reduced.astype(np.float32), f"UMAP(n_neighbors={nn}, n_components={nc}, metric={metric})"


# 根据BIC选择簇数
def choose_gmm_by_bic(
    x, max_clusters, covariance_type, reg_covar, random_state,
):
    n = x.shape[0] # 节点数
    max_k = max(1, min(max_clusters, max(1, n // 2)))
    candidates = []
    best_model = None
    best_k = 1
    best_bic = float("inf") # BIC越小越好
    # 遍历簇数
    for k in range(1, max_k + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            reg_covar=reg_covar,
            random_state=random_state,
            n_init=3,
        )
        try:
            gmm.fit(x)
        except ValueError:
            continue
        bic = float(gmm.bic(x)) # 计算BIC分数
        candidates.append({"k": float(k), "bic": bic})
        if bic < best_bic:
            best_bic = bic
            best_k = k
            best_model = gmm

    if best_model is None:
        gmm = GaussianMixture(
            n_components=1,
            covariance_type=covariance_type,
            reg_covar=max(reg_covar, 1e-4),
            random_state=random_state,
            n_init=3,
        )
        gmm.fit(x)
        return gmm, 1, [{"k": 1.0, "bic": float(gmm.bic(x))}]
    return best_model, best_k, candidates

# 为每个节点软分配簇
def soft_assign_gmm(
    probs, threshold, max_cluster_assignments,
):
    cluster_to_items = {}
    # 遍历每一个节点
    for node_idx in range(probs.shape[0]):
        row = probs[node_idx] # 节点对应所有簇的概率
        order = np.argsort(row)[::-1] # 从大到小排序
        assigned = []
        for cid in order:
            p = float(row[cid])
            if p >= threshold:
                assigned.append((int(cid), p))
            if len(assigned) >= max_cluster_assignments:
                break
        if not assigned:
            cid = int(order[0])
            assigned = [(cid, float(row[cid]))]
        for cid, p in assigned:
            cluster_to_items.setdefault(cid, []).append((node_idx, p))
    return cluster_to_items


def get_sort_key(node):
    chapter_index = 999999
    group_index = 999999
    if node.metadata:
        if node.metadata.get("chapter_index") is not None:
            chapter_index = int(node.metadata.get("chapter_index"))
        if node.metadata.get("group_index") is not None:
            group_index = int(node.metadata.get("group_index"))
        if node.metadata.get("recursive_group_index") is not None:
            group_index = int(node.metadata.get("recursive_group_index"))
    return chapter_index, group_index, node.node_id


def cluster_nodes_gmm_bic(
    nodes, embedding_model, config, level,
):
    if not nodes:
        return []
    if len(nodes) == 1:
        return [(nodes, {nodes[0].node_id: 1.0})]
    if len(nodes) <= config.min_cluster_nodes:
        return [(nodes, {n.node_id: 1.0 for n in nodes})]
    
    texts = [n.summary for n in nodes]
    x, _ = embed_texts(texts, config)
    x_reduced, _ = reduce_with_umap(
        x,
        n_neighbors=config.reduction_neighbors,
        n_components=config.reduction_dim,
        metric=config.reduction_metric,
        random_state=config.random_state + level,
    )
    max_clusters = min(config.max_clusters, config.max_clusters_per_layer, len(nodes))
    gmm, best_k, _ = choose_gmm_by_bic(
        x_reduced,
        max_clusters=max_clusters,
        covariance_type=config.cluster_covariance_type,
        reg_covar=config.cluster_reg_covar,
        random_state=config.random_state + level,
    )
    probs = gmm.predict_proba(x_reduced)
    cluster_to_items = soft_assign_gmm(
        probs,
        threshold=config.cluster_threshold,
        max_cluster_assignments=config.max_cluster_assignments,
    )

    clusters = []
    for _, items in cluster_to_items.items():
        child_nodes = [nodes[i] for i, _ in items]
        prob_map = {nodes[i].node_id: float(p) for i, p in items}
        clusters.append((child_nodes, prob_map))
    clusters.sort(key=lambda item: min(get_sort_key(n)[0] for n in item[0]))
    return clusters


def build_cluster_input(nodes, max_context_tokens, tokenizer_model, tokenizer_local_files_only=False):
    ordered = sorted(nodes, key=get_sort_key)
    all_parts = [f"[{n.node_id}] {n.summary}" for n in ordered]
    part_token_counts = count_token_batch(all_parts, model_name=tokenizer_model, local_files_only=tokenizer_local_files_only)
    parts = []
    total = 0
    for piece, t in zip(all_parts, part_token_counts):
        if parts and total + t > max_context_tokens:
            break
        parts.append(piece)
        total += t

    if not parts and all_parts:
        return truncate_by_tokens(all_parts[0], max_context_tokens, tokenizer_model=tokenizer_model, tokenizer_local_files_only=tokenizer_local_files_only)
    return "\n\n".join(parts)


def min_chapter_index(nodes):
    vals = []
    for n in nodes:
        if n.metadata and n.metadata.get("chapter_index") is not None:
            vals.append(int(n.metadata.get("chapter_index")))
    return min(vals) if vals else 999999


def recursive_build_summary_tree(
    l1_nodes, llm, config,
):
    all_new_nodes = []
    all_edges = []
    # 将L1节点按照书分类
    current_by_book = {}
    for node in l1_nodes:
        current_by_book.setdefault(node.book_id, []).append(node)
    # 从Level2开始建树
    for level in range(2, config.num_layers + 1):
        next_by_book = {}
        level_created = 0
        book_items = tqdm(list(current_by_book.items()), desc=f"Building L{level} summary tree")
        for book_id, current_nodes in book_items:
            current_nodes = sorted(current_nodes, key=get_sort_key)
            if len(current_nodes) <= config.min_nodes_to_split:
                continue
            clusters = cluster_nodes_gmm_bic(
                current_nodes,
                embedding_model=config.embedding_model,
                config=config,
                level=level,
            )
            for cluster_index, (child_nodes, prob_map) in enumerate(clusters):
                child_nodes = sorted(child_nodes, key=get_sort_key)
                if len(child_nodes) == 1 and not config.summarize_singletons:
                    next_by_book.setdefault(book_id, []).append(child_nodes[0])
                    continue
                input_text = build_cluster_input(
                    child_nodes,
                    config.max_context_tokens,
                    config.tokenizer_model,
                    config.tokenizer_local_files_only,
                )
                title = child_nodes[0].title if child_nodes else book_id
                prompt = build_summary_prompt(
                    title=title,
                    input_text=input_text,
                    level=level,
                    summary_length=config.summary_length,
                    language=config.prompt_language,
                )
                cache_extra = (
                    f"{book_id}_L{level}_G{cluster_index}_"
                    + "_".join(n.node_id for n in child_nodes)
                    + "_"
                    + stable_hash(json.dumps(prob_map, sort_keys=True), 8)
                )
                summary = llm.summarize(prompt, cache_key_extra=cache_extra)
                node_id = safe_node_id(book_id, f"L{level}", cluster_index, stable_hash(cache_extra, 8), prefix="node")
                ch_index = min_chapter_index(child_nodes)
                parent_node = SummaryNode(
                    node_id=node_id,
                    book_id=book_id,
                    chapter_id=None,
                    level=level,
                    title=title,
                    summary=summary,
                    summary_token_count=count_tokens(summary, model_name=config.tokenizer_model, local_files_only=config.tokenizer_local_files_only),
                    child_ids=[n.node_id for n in child_nodes],
                    metadata={
                        "num_children": len(child_nodes),
                        "recursive_group_index": cluster_index,
                        "chapter_index": ch_index,
                    },
                )
                all_new_nodes.append(parent_node)
                next_by_book.setdefault(book_id, []).append(parent_node)
                level_created += 1

                for child in child_nodes:
                    all_edges.append(TreeEdge(
                        parent_id=parent_node.node_id,
                        child_id=child.node_id,
                        parent_level=level,
                        child_level=child.level,
                        book_id=book_id,
                        cluster_probability=float(prob_map.get(child.node_id, 1.0)),
                    ))

        if level_created == 0:
            break
        current_by_book = next_by_book
    return all_new_nodes, all_edges


def build_summary_tree(config):
    # 设置路径
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    get_tokenizer(config.tokenizer_model, config.tokenizer_local_files_only)
    chunk_dir = Path(config.chunk_dir)
    chunks, parents_l1 = load_chunking_output(chunk_dir)
    nodes_path = out_dir / "summary_nodes.jsonl"
    edges_path = out_dir / "tree_edges.jsonl"
    manifest_path = out_dir / "manifest.json"
    for path in [nodes_path, edges_path]:
        if path.exists():
            path.unlink()

    llm = LLMClient(config)
    # 构建摘要树
    l1_nodes, l1_edges = summarize_l1_parents(parents_l1, chunks, llm, config)
    recursive_nodes, recursive_edges = recursive_build_summary_tree(l1_nodes, llm, config)
    
    all_nodes = l1_nodes + recursive_nodes
    all_edges = l1_edges + recursive_edges
    write_jsonl(nodes_path, (asdict(n) for n in all_nodes))
    write_jsonl(edges_path, (asdict(e) for e in all_edges))

    by_level = {}
    for n in all_nodes:
        by_level[str(n.level)] = by_level.get(str(n.level), 0) + 1

    manifest = {
        "module": "src.tree",
        "method_name": "raptor_summary_tree",
        "chunk_dir": str(chunk_dir),
        "operations": [
            "llm_summary_for_l1_narrative_parent_nodes",
            "book_level_recursive_embedding",
            "umap_dimensionality_reduction",
            "gmm_model_selection_by_bic",
            "soft_cluster_assignment",
            "recursive_parent_summary_generation",
            "tree_edge_construction",
            "summary_cache",
        ],
        "method_boundary": (
            "Chunking performs chapter-level narrative-order-constrained aggregation. "
            "Summary tree construction performs book-level RAPTOR-style recursive soft clustering and summarization."
        ),
        "config": config_to_dict(config),
        "tokenizer": f"HuggingFace AutoTokenizer:{config.tokenizer_model}",
        "embedding_backend": f"{config.embedding_backend}:{config.embedding_model}",
        "recursive_cluster_method": "gmm_bic",
        "counts": {
            "input_leaf_chunks": len(chunks),
            "input_semantic_parents_l1": len(parents_l1),
            "summary_nodes_total": len(all_nodes),
            "tree_edges_total": len(all_edges),
            "summary_nodes_by_level": by_level,
        },
        "stats": {
            "avg_summary_tokens": float(np.mean([n.summary_token_count for n in all_nodes])) if all_nodes else 0.0,
        },
        "outputs": {
            "summary_nodes": str(nodes_path),
            "tree_edges": str(edges_path),
            "cache_dir": str(llm.cache_dir),
        },
        "note": "Formal path: HuggingFace embedding + SGLang/HF summary LLM.",
    }
    write_json(manifest_path, manifest)
    return manifest
