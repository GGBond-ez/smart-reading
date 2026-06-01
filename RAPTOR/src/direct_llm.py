from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
from tqdm import tqdm

from .chunk import record_to_chapter_docs
from .schemas import DIMENSION_BY_ID, VALUE_RUBRICS
from .scoring import (
    LLMClient,
    aggregate_self_consistency_results,
    build_profile_prompt,
    extract_json_object,
    hbsvs_dimension_schema,
    hbsvs_profile_schema,
    json_retry_prompt,
    normalize_dimension_result,
    normalize_profile_result,
)
from .utils import (
    config_to_dict,
    count_tokens,
    get_tokenizer,
    read_jsonl,
    write_json,
    write_jsonl,
)


def truncate_by_tokens(text, max_tokens, tokenizer_model, local_files_only):
    if count_tokens(text, model_name=tokenizer_model, local_files_only=local_files_only) <= max_tokens:
        return text.strip()
    tokenizer = get_tokenizer(tokenizer_model, local_files_only)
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
    return tokenizer.decode(encoded["input_ids"][:max_tokens], skip_special_tokens=True).strip()


def build_direct_dimension_prompt(book_id, title, context_text, dim, config):
    rubric_text = "\n".join([f"{score}分：{desc}" for score, desc in sorted(dim["rubric"].items(), reverse=True)])
    no_think = "/no_think\n" if config.no_think else ""
    return f"""{no_think}你正在为中小学生课外读物构建 HBSVS 九维书籍价值画像。请直接阅读给定文本片段，根据评分标准判断该维度得分。不要使用外部知识，不要编造文本中没有的情节。

评分方法: Direct LLM baseline
book_id: {book_id}
标题: {title}
维度: {dim['name']} ({dim['dimension_id']})
层面: {dim['layer']}
核心问题: {dim['question']}
评分标准:
{rubric_text}

文本片段:
{context_text}

内部评分流程（只在内部执行，不要输出过程）:
1. 判断文本是否真实呈现该维度，而不是只出现相关词语。
2. 同时考虑正向证据、反向证据和缺失信息。
3. 将文本中的价值呈现强度映射到 1-5 分 rubric。
4. 校准 confidence：文本被截断越多、证据越间接，confidence 越低。

请输出严格 JSON，不要输出 Markdown，不要输出解释性前后缀。JSON schema 如下:
{{
  "dimension_id": "{dim['dimension_id']}",
  "score": 1-5 的整数或 0.5 间隔小数,
  "confidence": 0-1 的小数,
  "evidence_sufficiency": "not_applicable",
  "rubric_level": "简短说明最接近哪个评分档位",
  "reason": "中文解释，说明为什么给这个分数",
  "reasoning_summary": "不超过40字的简短判断摘要，不要写逐步推理链",
  "evidence_refs": [],
  "evidence_quotes": [],
  "counter_evidence_or_missing": "若文本不足或存在反向信息，说明；否则写'未见明显反向证据'"
}}
"""


def score_one_direct_book(chapter, llm, config):
    context_text = truncate_by_tokens(
        chapter.text,
        max_tokens=config.max_context_tokens,
        tokenizer_model=config.tokenizer_model,
        local_files_only=config.tokenizer_local_files_only,
    )
    dim_results = []
    raw_responses = {}
    for dim in VALUE_RUBRICS:
        dim_id = dim["dimension_id"]
        prompt = build_direct_dimension_prompt(chapter.book_id, chapter.title, context_text, dim, config)
        sample_results = []
        sample_raw = []
        for sample_i in range(max(1, config.num_samples)):
            sample = None
            response = ""
            schema = hbsvs_dimension_schema(dim_id)
            for retry_i in range(config.json_repair_retries + 1):
                retry_prompt = prompt if retry_i == 0 else json_retry_prompt(prompt)
                response = llm.complete(
                    retry_prompt,
                    cache_key_extra=f"{chapter.book_id}_{dim_id}_direct_sample{sample_i}_jsonretry{retry_i}",
                    schema=schema,
                    schema_name=f"hbsvs_direct_dimension_{dim_id}",
                )
                try:
                    sample = normalize_dimension_result(extract_json_object(response), dim)
                    break
                except ValueError:
                    sample = None
            if sample is None:
                snippet = re.sub(r"\s+", " ", response or "")[:300]
                raise ValueError(f"LLM returned invalid JSON for direct dimension {dim_id}; response_prefix={snippet}")
            sample["evidence_refs"] = []
            sample["evidence_quotes"] = []
            sample["evidence_sufficiency"] = sample.get("evidence_sufficiency") or "not_applicable"
            sample["citation_validation"] = {
                "valid_evidence_refs": [],
                "invalid_evidence_refs": [],
                "valid_ref_rate": None,
                "supported_quote_count": 0,
                "unsupported_quote_count": 0,
                "quote_support_rate": None,
                "warnings": [],
            }
            sample_results.append(sample)
            sample_raw.append(response)
        result = aggregate_self_consistency_results(sample_results)
        result["evidence_refs"] = []
        result["evidence_quotes"] = []
        result["num_retrieved_evidence"] = 0
        result["prompt_method"] = "direct_llm"
        result["source_context_tokens"] = chapter.token_count
        result["prompt_context_tokens"] = count_tokens(
            context_text,
            model_name=config.tokenizer_model,
            local_files_only=config.tokenizer_local_files_only,
        )
        raw_responses[dim_id] = sample_raw if config.save_raw_responses else ""
        dim_results.append(result)

    prompt = build_profile_prompt(chapter.book_id, dim_results, config)
    profile_summary = None
    response = ""
    for retry_i in range(config.json_repair_retries + 1):
        retry_prompt = prompt if retry_i == 0 else json_retry_prompt(prompt)
        response = llm.complete(
            retry_prompt,
            cache_key_extra=f"{chapter.book_id}_direct_overall_jsonretry{retry_i}",
            schema=hbsvs_profile_schema(),
            schema_name="hbsvs_direct_overall_profile",
        )
        try:
            profile_summary = normalize_profile_result(extract_json_object(response), dim_results)
            break
        except ValueError:
            profile_summary = None
    if profile_summary is None:
        snippet = re.sub(r"\s+", " ", response or "")[:300]
        raise ValueError(f"LLM returned invalid JSON for direct overall profile; response_prefix={snippet}")

    vector = {r["dimension_id"]: r["score"] for r in dim_results}
    confidence_vector = {r["dimension_id"]: r["confidence"] for r in dim_results}
    return {
        "book_id": chapter.book_id,
        "hbsvs_vector": vector,
        "confidence_vector": confidence_vector,
        "dimension_results": dim_results,
        "profile_summary": profile_summary,
        "raw_responses": raw_responses if config.save_raw_responses else {},
        "profile_raw_response": response if config.save_raw_responses else "",
    }


def load_direct_chapters(config):
    records = read_jsonl(config.input)
    if config.limit_books is not None:
        records = records[: config.limit_books]
    chapters = []
    for i, record in enumerate(records):
        chapters.extend(record_to_chapter_docs(
            record,
            i,
            config.split,
            config.tokenizer_model,
            tokenizer_local_files_only=config.tokenizer_local_files_only,
        ))
    return chapters


def score_direct_llm_profiles(config):
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    get_tokenizer(config.tokenizer_model, config.tokenizer_local_files_only)

    chapters = load_direct_chapters(config)
    llm = LLMClient(config)
    profiles = []
    flat_scores = []
    for chapter in tqdm(chapters, desc="Scoring Direct LLM HBSVS profiles"):
        profile = score_one_direct_book(chapter, llm, config)
        profiles.append(profile)
        for result in profile["dimension_results"]:
            flat_scores.append({"book_id": profile["book_id"], **result})

    profiles_path = out_dir / "hbsvs_profiles.jsonl"
    flat_path = out_dir / "hbsvs_scores_flat.jsonl"
    manifest_path = out_dir / "manifest.json"
    write_jsonl(profiles_path, profiles)
    write_jsonl(flat_path, flat_scores)

    score_matrix = [list(p["hbsvs_vector"].values()) for p in profiles if p.get("hbsvs_vector")]
    confidence_values = [c for p in profiles for c in p.get("confidence_vector", {}).values()]
    manifest = {
        "module": "src.direct_llm",
        "method_name": "direct_llm_hbsvs_scoring",
        "method": {
            "input": "raw CNNSum context truncated by tokenizer",
            "output": "HBSVS nine-dimensional score vector and overall profile",
            "retrieval": None,
            "dimensions": [
                {
                    "dimension_id": d["dimension_id"],
                    "name": DIMENSION_BY_ID[d["dimension_id"]]["name"],
                    "layer": d["layer"],
                    "question": d["question"],
                }
                for d in VALUE_RUBRICS
            ],
        },
        "config": config_to_dict(config),
        "counts": {
            "books": len(profiles),
            "flat_score_rows": len(flat_scores),
        },
        "llm_backend": llm.backend,
        "llm_model": llm.model,
        "stats": {
            "avg_score_all_dimensions": float(np.mean(score_matrix)) if score_matrix else 0.0,
            "avg_confidence_all_dimensions": float(np.mean(confidence_values)) if confidence_values else 0.0,
            "avg_valid_ref_rate": None,
            "avg_quote_support_rate": None,
            "validation_warning_count": 0,
        },
        "outputs": {
            "hbsvs_profiles": str(profiles_path),
            "hbsvs_scores_flat": str(flat_path),
            "cache_dir": str(llm.cache_dir),
        },
    }
    write_json(manifest_path, manifest)
    return manifest
