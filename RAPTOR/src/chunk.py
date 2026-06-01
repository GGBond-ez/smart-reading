from __future__ import annotations
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Tuple
import numpy as np
from tqdm import tqdm
from .structures import ChapterDoc, LeafChunk, SemanticParent
from .utils import (
    config_to_dict,
    count_token_batch,
    count_tokens,
    get_tokenizer,
    make_embedding_client,
    stable_hash,
    write_json,
)


_EMBEDDING_CLIENT_CACHE = {}


SENTENCE_RE = re.compile(
    r".+?(?:[。！？!?][”’\"'）)]?|[.!?][”’\"')\]]?(?=\s|$)|$)",
    flags=re.S,
)

CHUNK_DEFAULTS = dict(
    min_parent_chunks=2,
    max_parent_nodes_per_doc=8,
    max_parent_tokens=4000,
    target_parent_tokens=None,
    min_parent_tokens=800,
    boundary_percentile=35.0,
)


def slugify(value, prefix="id", max_len=90):
    value = "" if value is None else str(value).strip()
    value = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", value, flags=re.UNICODE).strip("_")
    if not value:
        value = stable_hash(str(value), 12)
    if len(value) > max_len:
        value = stable_hash(value, 12)
    if not value.startswith(prefix + "_"):
        value = f"{prefix}_{value}"
    return value


def normalize_text(text):
    if not text:
        return ""
    text = str(text).replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", " ").replace("\u3000", " ")
    lines = [re.sub(r"[ ]{2,}", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraphs(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) <= 1:
        paras = [p.strip() for p in text.split("\n") if p.strip()]
    return paras


def regex_sentence_split(paragraph):
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    parts = [m.group(0).strip() for m in SENTENCE_RE.finditer(paragraph) if m.group(0).strip()]
    return parts if parts else [paragraph]


# 记录每个句子相对原文的起止位置
def flatten_sentences(text):
    out = []
    cursor = 0 # 游标
    for para in split_paragraphs(text):
        p_start = text.find(para, cursor) # 找到句子起始位置
        if p_start < 0:
            p_start = cursor

        local = p_start
        for sent in regex_sentence_split(para): # 正则匹配后的干净文本
            s_start = text.find(sent, local)
            if s_start < 0:
                s_start = local
            s_end = s_start + len(sent)
            out.append((sent, s_start, s_end))
            local = s_end

        cursor = p_start + len(para)
    return out


def chunk_chapter(chapter, target_chunk_tokens, max_chunk_tokens, chunk_overlap_tokens, tokenizer_model, tokenizer_local_files_only=False):
    sents = flatten_sentences(chapter.text)
    if not sents:
        return []
    sent_token_counts = count_token_batch(
        [x[0] for x in sents],
        model_name=tokenizer_model,
        local_files_only=tokenizer_local_files_only,
    )
    sents = [(sent, start, end, tok) for (sent, start, end), tok in zip(sents, sent_token_counts)]
    chunks = []
    current = []
    current_tokens = 0
    chunk_idx = 0

    def make_chunk(items, idx):
        text = " ".join(x[0] for x in items).strip()
        return LeafChunk(
            book_id=chapter.book_id,
            chapter_id=chapter.chapter_id,
            chunk_id=f"{chapter.chapter_id}_ck{idx:04d}",
            chapter_index=chapter.chapter_index,
            chunk_index=idx,
            title=chapter.title,
            text=text,
            token_count=count_tokens(text, model_name=tokenizer_model, local_files_only=tokenizer_local_files_only),
            char_start=items[0][1],
            char_end=items[-1][2],
        )

    def tail_overlap(items):
        tail = []
        total = 0
        for item in reversed(items):
            t = item[3]
            if tail and total + t > chunk_overlap_tokens:
                break
            tail.insert(0, item)
            total += t
        return tail, total

    for sent in sents:
        count = sent[3]
        if current and current_tokens + count > max_chunk_tokens:
            chunks.append(make_chunk(current, chunk_idx))
            chunk_idx += 1
            current, current_tokens = tail_overlap(current)
        current.append(sent)
        current_tokens += count
        if current_tokens >= target_chunk_tokens:
            chunks.append(make_chunk(current, chunk_idx))
            chunk_idx += 1
            current, current_tokens = tail_overlap(current)

    if current:
        chunk = make_chunk(current, chunk_idx)
        if chunk.token_count > max(30, chunk_overlap_tokens // 2) and (not chunks or chunks[-1].text != chunk.text):
            chunks.append(chunk)
    return chunks


# 原始数据转ChapterDoc
def record_to_chapter_docs(record, record_index, split, tokenizer_model, tokenizer_local_files_only=False):
    # 检测数据是否有context和summary字段
    required = ["context", "summary"]
    missing = [field for field in required if record.get(field) in (None, "")]
    if missing:
        raise ValueError(f"CNNSum record {record_index} missing required fields: {missing}")
    text = normalize_text(record["context"])
    summary = normalize_text(record["summary"])
    if not text: # 无text抛出错误
        raise ValueError(f"CNNSum record {record_index} has empty context after normalization")
    # 分配ID
    base_id = str(record.get("id") or f"cnnsum_{split}_{record_index:06d}")
    book_id = slugify(base_id, prefix="book")
    # 分配标题
    title = str(record.get("title") or f"CNNSum {split} #{record_index:06d}")
    # 分配章节ID
    chapter_id = slugify(f"{book_id}_doc", prefix="ch")
    return [ChapterDoc(
        book_id=book_id,
        chapter_id=chapter_id,
        chapter_index=record_index,
        title=title,
        text=text,
        token_count=count_tokens(text, model_name=tokenizer_model, local_files_only=tokenizer_local_files_only),
        original_summary=summary,
    )]


def build_embeddings(chunks, config):
    texts = [c.text for c in chunks]
    key = (
        config.embedding_backend,
        config.embedding_model,
        getattr(config, "embedding_device", ""),
        getattr(config, "embedding_dtype", ""),
        getattr(config, "embedding_max_length", 0),
        getattr(config, "embedding_cache_dir", ""),
    )
    if key not in _EMBEDDING_CLIENT_CACHE:
        _EMBEDDING_CLIENT_CACHE[key] = make_embedding_client(config)
    emb = _EMBEDDING_CLIENT_CACHE[key].encode(texts, config.embedding_batch_size)
    return emb, f"{config.embedding_backend}:{config.embedding_model}"


def adjacent_similarities(emb):
    if emb.shape[0] <= 1:
        return []
    sims = np.sum(emb[:-1] * emb[1:], axis=1).tolist() # 计算相邻两个向量的余弦相似度
    return [float(x) for x in sims]


def group_token_count(group):
    return sum(c.token_count for c in group)


# 合并过小的group
def merge_tiny_groups(groups, min_parent_tokens, max_parent_tokens):
    if len(groups) <= 1:
        return groups
    merged = []
    i = 0
    while i < len(groups):
        cur = groups[i]
        if group_token_count(cur) < min_parent_tokens and len(groups) > 1:
            if i + 1 < len(groups):
                nxt = groups[i + 1]
                if group_token_count(cur) + group_token_count(nxt) <= max_parent_tokens:
                    merged.append(cur + nxt)
                    i += 2
                    continue
            if merged and group_token_count(merged[-1]) + group_token_count(cur) <= max_parent_tokens:
                merged[-1].extend(cur)
                i += 1
                continue
        merged.append(cur)
        i += 1
    return merged


# 合并相似的group
def cap_group_count(groups, adjacent_sims, max_groups, max_parent_tokens):
    if max_groups <= 0:
        return groups
    sim_map = {i: adjacent_sims[i] for i in range(len(adjacent_sims))}
    while len(groups) > max_groups:
        best_pair = None
        best_score = -1e9
        for i in range(len(groups) - 1):
            left = groups[i]
            right = groups[i + 1]
            combined_tokens = group_token_count(left) + group_token_count(right)
            boundary_idx = left[-1].chunk_index
            boundary_sim = sim_map.get(boundary_idx, 0.0)
            penalty = 0.0 if combined_tokens <= max_parent_tokens else -0.2 # 超出最大token惩罚
            score = boundary_sim + penalty
            if score > best_score: # 选择最相似的相邻group
                best_score = score
                best_pair = i

        if best_pair is None:
            break
        groups[best_pair] = groups[best_pair] + groups[best_pair + 1]
        del groups[best_pair + 1]
    return groups


def narrative_constrained_group_chapter(
    chunks,
    config,
    min_parent_chunks,
    max_parent_nodes_per_doc,
    max_parent_tokens,
    target_parent_tokens,
    min_parent_tokens,
    boundary_percentile,
):
    chunks = sorted(chunks, key=lambda c: c.chunk_index)
    if not chunks:
        return [], "empty", "none", []
    if len(chunks) == 1:
        return [chunks], "single_chunk_parent", "none", []

    emb, emb_name = build_embeddings(
        chunks=chunks,
        config=config,
    )
    sims = adjacent_similarities(emb)
    if not sims:
        return [chunks], "single_group_no_adjacent_similarity", emb_name, sims

    boundary_threshold = float(np.percentile(sims, boundary_percentile))
    groups = []
    cur = []
    cur_tokens = 0
    for i, chunk in enumerate(chunks):
        cur.append(chunk)
        cur_tokens += chunk.token_count
        is_last = i == len(chunks) - 1
        if is_last:
            groups.append(cur)
            break
        next_chunk = chunks[i + 1]
        exceed_max = cur_tokens + next_chunk.token_count > max_parent_tokens
        reach_target = cur_tokens >= target_parent_tokens
        low_similarity_boundary = sims[i] <= boundary_threshold
        enough_chunks = len(cur) >= max(1, min_parent_chunks)
        if exceed_max or (reach_target and low_similarity_boundary and enough_chunks):
            groups.append(cur)
            cur = []
            cur_tokens = 0

    groups = merge_tiny_groups(groups, min_parent_tokens, max_parent_tokens)
    groups = cap_group_count(groups, sims, max_parent_nodes_per_doc, max_parent_tokens)
    method = (
        "NarrativeConstrainedAdjacentAggregation("
        f"target_parent_tokens={target_parent_tokens}, "
        f"max_parent_tokens={max_parent_tokens}, "
        f"min_parent_tokens={min_parent_tokens}, "
        f"boundary_percentile={boundary_percentile}, "
        f"boundary_threshold={boundary_threshold:.4f})"
    )
    return groups, method, emb_name, sims


def semantic_cluster_chapter(
    chunks,
    config,
    min_parent_chunks,
    max_parent_nodes_per_doc,
    max_parent_tokens,
    target_parent_tokens=None,
    min_parent_tokens=800,
    boundary_percentile=35.0,
):
    if not chunks:
        return []
    if target_parent_tokens is None:
        target_parent_tokens = max(800, int(max_parent_tokens * 0.75))
    groups, method, emb_name, sims = narrative_constrained_group_chapter(
        chunks=chunks,
        config=config,
        min_parent_chunks=min_parent_chunks,
        max_parent_nodes_per_doc=max_parent_nodes_per_doc,
        max_parent_tokens=max_parent_tokens,
        target_parent_tokens=target_parent_tokens,
        min_parent_tokens=min_parent_tokens,
        boundary_percentile=boundary_percentile,
    )

    parents = []
    for group_idx, members in enumerate(groups):
        members = sorted(members, key=lambda c: c.chunk_index)
        child_indices = [m.chunk_index for m in members]
        local_sims = [sims[idx] for idx in child_indices[:-1] if idx < len(sims)]
        parents.append(SemanticParent(
            book_id=members[0].book_id,
            chapter_id=members[0].chapter_id,
            group_id=f"{members[0].chapter_id}_grp{group_idx:03d}",
            chapter_index=members[0].chapter_index,
            group_index=group_idx,
            title=members[0].title,
            child_chunk_ids=[m.chunk_id for m in members],
            token_count=group_token_count(members),
            clustering_method=method,
            embedding_model=emb_name,
            metadata={
                "avg_adjacent_similarity_inside": float(np.mean(local_sims)) if local_sims else 0.0,
            },
        ))
    return parents


def resolve_input_path(input_path, split):
    if input_path:
        return Path(input_path)
    name = split if str(split).startswith("cnnsum_") else f"cnnsum_{split}"
    return Path("data") / f"{name}.jsonl"


def load_local_records(path, limit):
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in {".jsonl", ".jl"}:
        raise ValueError("CNNSum input must be JSONL/JL with one record per line.")

    count = 0
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f"Line {i} is not a JSON object.")
            yield i, rec
            count += 1
            if limit is not None and count >= limit:
                break


def append_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def mean_or_zero(xs):
    return float(np.mean(xs)) if xs else 0.0


def build_chunks(config):
    # 加载tokenizer
    if not config.inspect_only:
        get_tokenizer(config.tokenizer_model, config.tokenizer_local_files_only)
    # 路径设置
    input_path = resolve_input_path(config.input, config.split)
    out_dir = Path(config.output_dir)
    chapters_path = out_dir / "chapters.jsonl"
    chunks_path = out_dir / "chunks.jsonl"
    parents_path = out_dir / "semantic_parents_l1.jsonl"
    manifest_path = out_dir / "manifest.json"
    preview_path = out_dir / "dataset_preview.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in [chapters_path, chunks_path, parents_path]:
        if path.exists():
            path.unlink()

    n_records = 0
    n_chapters = 0
    n_chunks = 0
    n_parents = 0
    chapter_tokens = []
    chunk_tokens_list = []
    parent_tokens = []
    preview_records = []

    iterator = tqdm(load_local_records(input_path, config.limit), desc="Processing CNNSum")
    for rec_idx, rec in iterator:
        n_records += 1
        if len(preview_records) < 3:
            preview_records.append({
                "record_index": rec_idx,
                "keys": list(rec.keys()),
                "field_lengths": {
                    "context": len(str(rec.get("context") or "")),
                    "summary": len(str(rec.get("summary") or "")),
                },
                "field_samples": {
                    "context": str(rec.get("context") or "")[:300],
                    "summary": str(rec.get("summary") or "")[:300],
                },
            })

        if config.inspect_only:
            continue

        chapters = record_to_chapter_docs(
            rec,
            record_index=rec_idx,
            split=config.split,
            tokenizer_model=config.tokenizer_model,
            tokenizer_local_files_only=config.tokenizer_local_files_only,
        )
        append_jsonl(chapters_path, (asdict(c) for c in chapters))
        n_chapters += len(chapters)
        chapter_tokens.extend(c.token_count for c in chapters)

        for ch in chapters:
            chunks = chunk_chapter(
                ch,
                target_chunk_tokens=config.target_chunk_tokens,
                max_chunk_tokens=config.max_chunk_tokens,
                chunk_overlap_tokens=config.chunk_overlap_tokens,
                tokenizer_model=config.tokenizer_model,
                tokenizer_local_files_only=config.tokenizer_local_files_only,
            )
            append_jsonl(chunks_path, (asdict(c) for c in chunks))
            n_chunks += len(chunks)
            chunk_tokens_list.extend(c.token_count for c in chunks)

            if config.build_parent_nodes:
                parents = semantic_cluster_chapter(
                    chunks,
                    config=config,
                    min_parent_chunks=config.min_parent_chunks,
                    max_parent_nodes_per_doc=config.max_parent_nodes_per_doc,
                    max_parent_tokens=config.max_parent_tokens,
                    target_parent_tokens=config.target_parent_tokens,
                    min_parent_tokens=config.min_parent_tokens,
                    boundary_percentile=config.boundary_percentile,
                )
                append_jsonl(parents_path, (asdict(p) for p in parents))
                n_parents += len(parents)
                parent_tokens.extend(p.token_count for p in parents)

    preview = {
        "dataset_name": config.dataset_name,
        "split": config.split,
        "input_path": str(input_path),
        "note": "CNNSum JSONL uses `context` as source text and `summary` as reference summary.",
        "preview_records": preview_records,
    }
    write_json(preview_path, preview)

    manifest = {
        "module": "src.chunk",
        "method_name": "cnnsum_semantic_chunking",
        "operations": [
            "strict_cnnsum_schema_parsing",
            "sentence_aware_leaf_chunking",
            "narrative_constrained_semantic_parent_nodes" if config.build_parent_nodes else "semantic_grouping_disabled",
        ],
        "important_column_mapping": {
            "source_text": "context for local CNNSum JSONL",
            "human_summary": "summary for local CNNSum JSONL",
        },
        "config": config_to_dict(config),
        "tokenizer": f"HuggingFace AutoTokenizer:{config.tokenizer_model}",
        "embedding_backend": f"{config.embedding_backend}:{config.embedding_model}",
        "sentence_splitter": "custom_regex_only",
        "counts": {
            "records": n_records,
            "chapters": n_chapters,
            "leaf_chunks": n_chunks,
            "semantic_parent_l1": n_parents,
        },
        "stats": {
            "avg_chapter_tokens": mean_or_zero(chapter_tokens),
            "avg_chunk_tokens": mean_or_zero(chunk_tokens_list),
            "avg_parent_tokens": mean_or_zero(parent_tokens),
            "max_chapter_tokens": max(chapter_tokens) if chapter_tokens else 0,
            "max_chunk_tokens": max(chunk_tokens_list) if chunk_tokens_list else 0,
            "max_parent_tokens": max(parent_tokens) if parent_tokens else 0,
        },
        "outputs": {
            "dataset_preview": str(preview_path),
            "chapters": str(chapters_path),
            "chunks": str(chunks_path),
            "semantic_parents_l1": str(parents_path) if config.build_parent_nodes else None,
        },
    }
    write_json(manifest_path, manifest)
    return manifest
