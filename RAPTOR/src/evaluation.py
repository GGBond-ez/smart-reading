from __future__ import annotations
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .utils import config_to_dict, read_jsonl, write_json, write_jsonl


DIMENSIONS = [
    "social_justice",
    "cultural_identity",
    "global_awareness",
    "empathy",
    "integrity",
    "cooperation",
    "self_growth",
    "moral_judgment",
    "emotional_regulation",
]


def read_table(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, list) else [obj]
    if suffix in {".csv", ".tsv"}:
        dialect = "excel-tab" if suffix == ".tsv" else "excel"
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, dialect=dialect))
    raise ValueError(f"Unsupported table format: {path}. Use jsonl/json/csv/tsv.")


def iter_human_score_rows(rows):
    for row in rows:
        scores = row.get("scores")
        if isinstance(scores, list):
            for score in scores:
                if not isinstance(score, dict):
                    continue
                yield {
                    "book_id": row.get("book_id"),
                    "dimension_id": score.get("dimension_id"),
                    "score": score.get("score"),
                    "annotator_id": row.get("annotator_id", row.get("rater_id", "human")),
                    "confidence": score.get("confidence"),
                    "rationale": score.get("rationale", ""),
                }
        else:
            yield row


def iter_evidence_label_rows(rows):
    for row in rows:
        labels = row.get("labels")
        if isinstance(labels, list):
            for label in labels:
                if not isinstance(label, dict):
                    continue
                yield {
                    "book_id": row.get("book_id"),
                    "dimension_id": row.get("dimension_id"),
                    "doc_id": label.get("doc_id", label.get("evidence_doc_id")),
                    "relevance": label.get("relevance", label.get("label", 1)),
                    "annotator_id": row.get("annotator_id", row.get("rater_id", "human")),
                }
        else:
            yield row


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value, default=None):
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def score_category(score):
    score = max(1.0, min(5.0, float(score)))
    return int(round((score - 1.0) * 2))


def weighted_kappa(y_true, y_pred):
    if not y_true or not y_pred or len(y_true) != len(y_pred):
        return 0.0
    n_cat = 9  # 1.0, 1.5, ..., 5.0
    observed = np.zeros((n_cat, n_cat), dtype=np.float64)
    for a, b in zip(y_true, y_pred):
        observed[score_category(a), score_category(b)] += 1.0
    if observed.sum() == 0:
        return 0.0
    observed /= observed.sum()
    row = observed.sum(axis=1)
    col = observed.sum(axis=0)
    expected = np.outer(row, col)
    weights = np.zeros((n_cat, n_cat), dtype=np.float64)
    for i in range(n_cat):
        for j in range(n_cat):
            weights[i, j] = ((i - j) ** 2) / ((n_cat - 1) ** 2)
    numerator = float((weights * observed).sum())
    denominator = float((weights * expected).sum())
    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return float(1.0 - numerator / denominator)


def rankdata(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(x, y):
    if len(x) < 2 or len(y) < 2:
        return 0.0
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if float(np.std(xa)) == 0.0 or float(np.std(ya)) == 0.0:
        return 0.0
    return float(np.corrcoef(xa, ya)[0, 1])


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def mae(x, y):
    if not x:
        return 0.0
    return float(np.mean([abs(a - b) for a, b in zip(x, y)]))


def load_score_rows(path, score_col="score"):
    rows = read_table(path)
    out = {}
    for row in rows:
        book_id = row.get("book_id")
        dim = row.get("dimension_id")
        score = as_float(row.get(score_col, row.get("score")))
        if book_id and dim and score is not None:
            out[(str(book_id), str(dim))] = score
    return out


def load_human_scores(path, score_col="score"):
    grouped = defaultdict(list)
    for row in iter_human_score_rows(read_table(path)):
        book_id = row.get("book_id")
        dim = row.get("dimension_id")
        score = as_float(row.get(score_col, row.get("score")))
        if not book_id or not dim or score is None:
            continue
        grouped[(str(book_id), str(dim))].append({
            "score": score,
            "annotator_id": str(row.get("annotator_id", row.get("rater_id", "human_mean"))),
        })
    return grouped


def aggregate_human_scores(grouped):
    return {
        key: float(np.mean([x["score"] for x in rows]))
        for key, rows in grouped.items()
        if rows
    }


def score_metrics_for_pairs(pairs):
    if not pairs:
        return {"n": 0, "qwk": 0.0, "spearman": 0.0, "mae": 0.0}
    human = [p[0] for p in pairs]
    pred = [p[1] for p in pairs]
    return {
        "n": len(pairs),
        "qwk": round(weighted_kappa(human, pred), 4),
        "spearman": round(spearman(human, pred), 4),
        "mae": round(mae(human, pred), 4),
    }


def evaluate_score_alignment(pred_path, human_path):
    pred = load_score_rows(pred_path)
    human_grouped = load_human_scores(human_path)
    human = aggregate_human_scores(human_grouped)
    common = sorted(set(pred) & set(human))
    overall = score_metrics_for_pairs([(human[k], pred[k]) for k in common])

    by_dim = []
    for dim in DIMENSIONS:
        keys = [k for k in common if k[1] == dim]
        row = {"dimension_id": dim, **score_metrics_for_pairs([(human[k], pred[k]) for k in keys])}
        by_dim.append(row)

    human_human_rows = evaluate_human_human_agreement(human_grouped)
    overall["human_human_pairwise"] = human_human_rows
    return overall, by_dim


def evaluate_human_human_agreement(grouped):
    annotators = sorted({x["annotator_id"] for rows in grouped.values() for x in rows})
    rows = []
    for i, a in enumerate(annotators):
        for b in annotators[i + 1:]:
            pairs = []
            for values in grouped.values():
                a_scores = [x["score"] for x in values if x["annotator_id"] == a]
                b_scores = [x["score"] for x in values if x["annotator_id"] == b]
                if a_scores and b_scores:
                    pairs.append((float(np.mean(a_scores)), float(np.mean(b_scores))))
            rows.append({"annotator_a": a, "annotator_b": b, **score_metrics_for_pairs(pairs)})
    return rows


def parse_k_values(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def load_evidence_predictions(path):
    rows = read_jsonl(path)
    out = {}
    for row in rows:
        key = (str(row.get("book_id")), str(row.get("dimension_id")))
        evidence = row.get("evidence", [])
        out[key] = evidence if isinstance(evidence, list) else []
    return out


def load_evidence_labels(path):
    out: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)
    for row in iter_evidence_label_rows(read_table(path)):
        book_id = row.get("book_id")
        dim = row.get("dimension_id")
        doc_id = row.get("doc_id") or row.get("evidence_doc_id")
        if not book_id or not dim or not doc_id:
            continue
        rel = as_float(row.get("relevance", row.get("label", 1)), default=1.0)
        out[(str(book_id), str(dim))][str(doc_id)] = float(rel or 0.0)
    return out


def dcg(scores):
    return float(sum((2.0 ** rel - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(scores)))


def evidence_ref_to_index(ref):
    text = str(ref or "").strip().upper()
    if not text.startswith("E"):
        return None
    try:
        return int(text[1:]) - 1
    except Exception:
        return None


def is_tree_grounded(item):
    if item.get("doc_type") == "leaf_chunk":
        return True
    try:
        return int(item.get("level") or 0) > 0
    except Exception:
        return False


def evaluate_rag(evidence_path, labels_path, score_path, k_values):
    pred = load_evidence_predictions(evidence_path)
    labels = load_evidence_labels(labels_path) if labels_path else {}
    score_rows = read_table(score_path) if score_path and score_path.exists() else []
    score_by_key = {(str(r.get("book_id")), str(r.get("dimension_id"))): r for r in score_rows}

    rows = []
    for key, evidence in pred.items():
        label_map = labels.get(key, {})
        relevant_docs = {doc for doc, rel in label_map.items() if rel > 0}
        row = {"book_id": key[0], "dimension_id": key[1], "num_evidence": len(evidence)}
        for k in k_values:
            top = evidence[:k]
            pred_docs = [str(x.get("doc_id")) for x in top]
            if label_map:
                hits = [doc for doc in pred_docs if doc in relevant_docs]
                row[f"precision@{k}"] = round(len(hits) / max(1, len(top)), 4)
                row[f"recall@{k}"] = round(len(set(hits)) / max(1, len(relevant_docs)), 4) if relevant_docs else 0.0
                gains = [float(label_map.get(doc, 0.0)) for doc in pred_docs]
                ideal = sorted([float(v) for v in label_map.values() if v > 0], reverse=True)[:k]
                row[f"ndcg@{k}"] = round(dcg(gains) / max(1e-9, dcg(ideal)), 4) if ideal else 0.0
            else:
                row[f"precision@{k}"] = None
                row[f"recall@{k}"] = None
                row[f"ndcg@{k}"] = None
            row[f"tree_grounding_rate@{k}"] = round(sum(1 for x in top if is_tree_grounded(x)) / max(1, len(top)), 4)

        cited_rels = []
        score_row = score_by_key.get(key, {})
        refs = score_row.get("evidence_refs", [])
        if isinstance(refs, str):
            try:
                refs = json.loads(refs)
            except Exception:
                refs = [x.strip() for x in refs.split(";") if x.strip()]
        if isinstance(refs, list):
            for ref in refs:
                idx = evidence_ref_to_index(ref)
                if idx is not None and 0 <= idx < len(evidence):
                    cited_rels.append(float(label_map.get(str(evidence[idx].get("doc_id")), 0.0)))
        row["citation_support_rate"] = round(sum(1 for x in cited_rels if x > 0) / max(1, len(cited_rels)), 4) if cited_rels and label_map else None
        rows.append(row)

    aggregate = aggregate_metric_rows(rows)
    return aggregate, rows


def aggregate_metric_rows(rows):
    out = {"n": len(rows)}
    if not rows:
        return out
    keys = sorted({k for row in rows for k in row if k not in {"book_id", "dimension_id"}})
    for key in keys:
        vals = [as_float(row.get(key)) for row in rows]
        vals = [v for v in vals if v is not None]
        if vals:
            out[key] = round(float(np.mean(vals)), 4)
    return out


def empty_rag_metrics(k_values):
    out = {"n": 0}
    for k in k_values:
        out[f"precision@{k}"] = None
        out[f"recall@{k}"] = None
        out[f"ndcg@{k}"] = None
        out[f"tree_grounding_rate@{k}"] = None
    return out


def load_scoring_diagnostics(path):
    defaults = {
        "avg_valid_ref_rate": None,
        "avg_quote_support_rate": None,
        "validation_warning_count": None,
    }
    if not path:
        return defaults
    path = Path(path)
    if not path.exists():
        return defaults
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return defaults
    stats = manifest.get("stats") or {}
    return {
        "avg_valid_ref_rate": stats.get("avg_valid_ref_rate"),
        "avg_quote_support_rate": stats.get("avg_quote_support_rate"),
        "validation_warning_count": stats.get("validation_warning_count"),
    }


def evaluate_decomposition(chunk_dir, tree_dir, max_chunk_tokens):
    metrics = {}
    if chunk_dir and (chunk_dir / "chunks.jsonl").exists():
        chunks = read_jsonl(chunk_dir / "chunks.jsonl")
        chunk_tokens = [as_float(c.get("token_count"), 0.0) or 0.0 for c in chunks]
        metrics.update({
            "leaf_chunks": len(chunks),
            "books_in_chunks": len({c.get("book_id") for c in chunks}),
            "avg_chunk_tokens": round(float(np.mean(chunk_tokens)), 2) if chunk_tokens else 0.0,
            "max_chunk_tokens": int(max(chunk_tokens)) if chunk_tokens else 0,
            "chunk_oversize_rate": round(sum(1 for t in chunk_tokens if t > max_chunk_tokens) / max(1, len(chunk_tokens)), 4),
        })
    if chunk_dir and (chunk_dir / "semantic_parents_l1.jsonl").exists():
        parents = read_jsonl(chunk_dir / "semantic_parents_l1.jsonl")
        parent_tokens = [as_float(p.get("token_count"), 0.0) or 0.0 for p in parents]
        metrics.update({
            "semantic_parent_l1": len(parents),
            "avg_parent_tokens": round(float(np.mean(parent_tokens)), 2) if parent_tokens else 0.0,
        })
    if tree_dir and (tree_dir / "summary_nodes.jsonl").exists():
        nodes = read_jsonl(tree_dir / "summary_nodes.jsonl")
        levels = [int(n.get("level", 0) or 0) for n in nodes]
        summary_tokens = [as_float(n.get("summary_token_count"), 0.0) or 0.0 for n in nodes]
        child_counts = [len(n.get("child_ids") or []) for n in nodes]
        metrics.update({
            "summary_nodes": len(nodes),
            "tree_depth": max(levels) if levels else 0,
            "avg_summary_tokens": round(float(np.mean(summary_tokens)), 2) if summary_tokens else 0.0,
            "avg_summary_children": round(float(np.mean(child_counts)), 2) if child_counts else 0.0,
        })
    if tree_dir and (tree_dir / "tree_edges.jsonl").exists():
        edges = read_jsonl(tree_dir / "tree_edges.jsonl")
        leaf_children = set()
        for e in edges:
            child_level = e.get("child_level")
            if child_level is not None and int(child_level) == 0:
                leaf_children.add(e.get("child_id"))
        metrics.update({
            "tree_edges": len(edges),
            "leaf_parent_coverage": round(len(leaf_children) / max(1, metrics.get("leaf_chunks", len(leaf_children))), 4),
        })
    return metrics


def evaluate_experiment(config):
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k_values = parse_k_values(config.k_values)

    report = {
        "module": "src.evaluation",
        "config": config_to_dict(config),
        "scoring_diagnostics": load_scoring_diagnostics(getattr(config, "scoring_manifest", None)),
        "expected_formats": {
            "human_scores": "raw jsonl with scores[] or flat rows: book_id, dimension_id, score, annotator_id(optional)",
            "evidence_labels": "raw jsonl with labels[] or flat rows: book_id, dimension_id, doc_id, relevance(0/1/2/3)",
        },
    }

    if config.pred_scores and config.human_scores:
        score_overall, score_by_dim = evaluate_score_alignment(Path(config.pred_scores), Path(config.human_scores))
        report["score_alignment"] = score_overall
        write_csv(out_dir / "score_alignment_by_dimension.csv", score_by_dim)
        write_jsonl(out_dir / "human_human_pairwise.jsonl", score_overall.get("human_human_pairwise", []))

    evidence_path = Path(config.evidence_path) if config.evidence_path else None
    if evidence_path and evidence_path.exists():
        rag_overall, rag_rows = evaluate_rag(
            evidence_path=evidence_path,
            labels_path=Path(config.evidence_labels) if config.evidence_labels else None,
            score_path=Path(config.pred_scores) if config.pred_scores else None,
            k_values=k_values,
        )
        report["rag_quality"] = rag_overall
        write_csv(out_dir / "rag_quality_by_book_dimension.csv", rag_rows)
    else:
        report["rag_quality"] = empty_rag_metrics(k_values)
        write_csv(out_dir / "rag_quality_by_book_dimension.csv", [])

    if config.chunk_dir or config.tree_dir:
        report["decomposition_quality"] = evaluate_decomposition(
            chunk_dir=Path(config.chunk_dir) if config.chunk_dir else None,
            tree_dir=Path(config.tree_dir) if config.tree_dir else None,
            max_chunk_tokens=config.max_chunk_tokens,
        )

    write_json(out_dir / "evaluation_metrics.json", report)
    return report
