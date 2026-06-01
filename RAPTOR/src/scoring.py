from __future__ import annotations
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from .schemas import DIMENSION_BY_ID, VALUE_RUBRICS
from .utils import config_to_dict, read_jsonl, stable_hash, write_json, write_jsonl


SCORING_DEFAULTS = dict(
    no_think=True,
    num_samples=1,
    ollama_json_mode=True,
    json_repair_retries=2,
    max_evidence_chars=700,
    max_output_quotes=4,
    keep_unsupported_quotes=False,
    max_score_without_evidence=2.0,
    max_score_with_weak_evidence=3.5,
    max_score_without_valid_refs=3.0,
    max_confidence_with_validation_warnings=0.65,
    save_raw_responses=False,
    ollama_think=False,
    allow_thinking_fallback=True,
)


class LLMClient:
    def __init__(self, config):
        self.config = config
        self.backend = getattr(config, "llm_backend", "ollama")
        self.model = getattr(config, "llm_model", getattr(config, "ollama_model", ""))
        self.host = getattr(config, "llm_host", getattr(config, "ollama_host", ""))
        self.cache_dir = Path(config.cache_dir) if config.cache_dir else Path(config.output_dir) / ".score_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def complete(self, prompt, cache_key_extra="", schema=None, schema_name="hbsvs_score"):
        schema_key = stable_hash(json.dumps(schema or {}, sort_keys=True, ensure_ascii=False), 12)
        prompt_hash = stable_hash(f"{self.backend}|{self.model}|{schema_name}|{schema_key}|{prompt}|{cache_key_extra}", 24)
        cache_path = self.cache_dir / f"{prompt_hash}.json"
        if cache_path.exists() and not self.config.force:
            try:
                obj = json.loads(cache_path.read_text(encoding="utf-8"))
                if obj.get("response"):
                    return obj["response"]
            except Exception:
                pass
        if self.backend == "sglang":
            response = call_sglang(
                prompt=prompt,
                model=getattr(self.config, "sglang_model", self.model),
                host=getattr(self.config, "sglang_host", self.host),
                temperature=self.config.temperature,
                timeout=self.config.timeout,
                retries=self.config.retries,
                max_tokens=getattr(self.config, "sglang_max_tokens", getattr(self.config, "num_predict", None)),
                schema=schema,
                schema_name=schema_name,
            )
        elif self.backend == "ollama":
            response = call_ollama(
                prompt=prompt,
                model=self.config.ollama_model,
                host=self.config.ollama_host,
                temperature=self.config.temperature,
                timeout=self.config.timeout,
                retries=self.config.retries,
                json_mode=self.config.ollama_json_mode,
                num_ctx=getattr(self.config, "num_ctx", None),
                num_predict=getattr(self.config, "num_predict", None),
                think=getattr(self.config, "ollama_think", False),
                allow_thinking_fallback=getattr(self.config, "allow_thinking_fallback", True),
            )
        else:
            raise ValueError(f"Unknown LLM backend: {self.backend}")
        cache_path.write_text(
            json.dumps({"backend": self.backend, "model": self.model, "response": response}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return response


def call_ollama(
    prompt,
    model,
    host,
    temperature,
    timeout,
    retries,
    json_mode,
    num_ctx=None,
    num_predict=None,
    think=False,
    allow_thinking_fallback=True,
):
    url = host.rstrip("/") + "/api/generate"
    options = {"temperature": temperature}
    if num_ctx:
        options["num_ctx"] = int(num_ctx)
    if num_predict:
        options["num_predict"] = int(num_predict)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    if json_mode:
        payload["format"] = "json"
    if think is not None:
        payload["think"] = bool(think)
    payload_bytes = json.dumps(payload).encode("utf-8")

    last_err: Optional[Exception] = None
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
                response_json = json.loads(raw)
                response = response_json.get("response", "").strip()
                if response:
                    return response
                thinking = str(response_json.get("thinking") or "").strip()
                if allow_thinking_fallback and "{" in thinking and "}" in thinking:
                    return thinking
                last_err = RuntimeError(f"Ollama returned empty response: {raw[:800]}")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Ollama request failed: {last_err}")


def call_sglang(prompt, model, host, temperature, timeout, retries, max_tokens=None, schema=None, schema_name="hbsvs_score"):
    base = host.rstrip("/")
    url = base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一个只输出 JSON 的 HBSVS 评分器。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    if schema:
        # SGLang 在生成阶段用 JSON Schema 约束下一个 token，而不是生成后再修 JSON。
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema,
            },
        }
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
            reasoning = str(message.get("reasoning_content") or "").strip()
            if reasoning and "{" in reasoning:
                return reasoning
            last_err = RuntimeError(f"SGLang returned empty response: {raw[:800]}")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"SGLang request failed: {last_err}")


def hbsvs_dimension_schema(dim_id):
    return {
        "type": "object",
        "properties": {
            "dimension_id": {"type": "string"},
            "score": {"type": "number"},
            "confidence": {"type": "number"},
            "evidence_sufficiency": {"type": "string"},
            "rubric_level": {"type": "string"},
            "reason": {"type": "string"},
            "reasoning_summary": {"type": "string"},
            "evidence_refs": {"type": "array", "items": {"type": "string"}},
            "evidence_quotes": {"type": "array", "items": {"type": "string"}},
            "counter_evidence_or_missing": {"type": "string"},
        },
        "required": [
            "dimension_id",
            "score",
            "confidence",
            "evidence_sufficiency",
            "rubric_level",
            "reason",
            "reasoning_summary",
            "evidence_refs",
            "evidence_quotes",
            "counter_evidence_or_missing",
        ],
    }


def hbsvs_profile_schema():
    return {
        "type": "object",
        "properties": {
            "overall_summary": {"type": "string"},
            "dominant_dimensions": {"type": "array", "items": {"type": "string"}},
            "weak_dimensions": {"type": "array", "items": {"type": "string"}},
            "recommended_reader_match": {"type": "string"},
            "profile_confidence": {"type": "number"},
        },
        "required": [
            "overall_summary",
            "dominant_dimensions",
            "weak_dimensions",
            "recommended_reader_match",
            "profile_confidence",
        ],
    }


def load_evidence_grouped(evidence_path, limit_books=None):
    rows = read_jsonl(evidence_path)
    grouped = {}
    for row in rows:
        book_id = row.get("book_id")
        dim_id = row.get("dimension_id")
        if not book_id or not dim_id:
            continue
        grouped.setdefault(book_id, {})[dim_id] = row
    if limit_books is not None:
        keep = sorted(grouped.keys())[:limit_books]
        grouped = {k: grouped[k] for k in keep}
    return grouped


def trim_evidence(evidence, top_n, max_chars):
    out = []
    for item in evidence[:top_n]:
        evidence_text = re.sub(r"\s+", " ", item.get("evidence_text", item.get("excerpt", ""))).strip()
        if len(evidence_text) > max_chars:
            evidence_text = evidence_text[:max_chars].rstrip() + "..."
        retrieval_score = item.get("retrieval_score", 0.0)
        out.append({
            "evidence_id": f"E{len(out)+1}",
            "doc_id": item.get("doc_id"),
            "doc_type": item.get("doc_type"),
            "level": item.get("level"),
            "chapter_index": item.get("chapter_index"),
            "semantic_score": round(float(item.get("semantic_score", 0.0)), 4),
            "retrieval_score": round(float(retrieval_score or 0.0), 4),
            "mmr_score": round(float(item.get("mmr_score", 0.0)), 4),
            "evidence_text": evidence_text,
        })
    return out


def normalize_text_for_match(text):
    return re.sub(r"\s+", "", (text or "").lower())


def evidence_by_id(evidence):
    return {item.get("evidence_id", f"E{i+1}"): item for i, item in enumerate(evidence)}

# 解析“E + 数字”
def parse_evidence_ref(ref):
    if ref is None:
        return None
    text = str(ref).strip().upper()
    m = re.search(r"E\s*(\d+)", text)
    return f"E{int(m.group(1))}" if m else None

# 检查引用是否真的存在，防止出现幻觉
def quote_supported_by_evidence(quote, evidence_items):
    q = normalize_text_for_match(quote)
    if len(q) < 4:
        return False
    for item in evidence_items:
        evidence_text = normalize_text_for_match(item.get("evidence_text", item.get("excerpt", "")))
        if q in evidence_text:
            return True
        if len(q) >= 20:
            window = max(8, int(len(q) * 0.8))
            for start in range(0, max(1, len(q) - window + 1)):
                if q[start:start + window] in evidence_text:
                    return True
    return False


def infer_evidence_sufficiency(evidence):
    if not evidence:
        return "none"
    if len(evidence) == 1:
        return "weak"
    if len(evidence) <= 3:
        return "moderate"
    return "strong"


def cap_evidence_sufficiency(value, evidence):
    order = {"none": 0, "weak": 1, "moderate": 2, "strong": 3}
    inferred = infer_evidence_sufficiency(evidence)
    normalized = (value or inferred).strip().lower()
    if normalized not in order:
        return inferred, normalized != inferred
    if order[normalized] > order[inferred]:
        return inferred, True
    return normalized, False


def validate_and_gate_dimension_result(result, evidence, config):
    lookup = evidence_by_id(evidence)
    warnings = []
    raw_refs = result.get("evidence_refs", [])
    if not isinstance(raw_refs, list):
        raw_refs = []
    refs = []
    invalid_refs = []
    for ref in raw_refs:
        parsed = parse_evidence_ref(ref)
        # 检测Refs是否合法
        if parsed and parsed in lookup and parsed not in refs:
            refs.append(parsed)
        elif ref not in (None, ""):
            invalid_refs.append(str(ref))
    if invalid_refs:
        warnings.append("invalid_evidence_refs:" + ",".join(invalid_refs[:5]))

    raw_quotes = result.get("evidence_quotes", [])
    if not isinstance(raw_quotes, list):
        raw_quotes = []
    supported_quotes = []
    unsupported_quotes = []
    for quote in raw_quotes:
        quote_text = re.sub(r"\s+", " ", str(quote or "")).strip()
        if not quote_text:
            continue
        # 审查引用是否真的存在
        if quote_supported_by_evidence(quote_text, evidence):
            supported_quotes.append(quote_text[:220])
        else:
            unsupported_quotes.append(quote_text[:120])
            if not config.keep_unsupported_quotes:
                continue
            supported_quotes.append(quote_text[:220])
    if unsupported_quotes:
        warnings.append(f"unsupported_quotes:{len(unsupported_quotes)}")

    if not refs and evidence:
        refs = [item["evidence_id"] for item in evidence[: min(2, len(evidence))]]
        warnings.append("auto_filled_missing_evidence_refs")

    score = clamp_score(result.get("score", 3.0)) # 初始分数
    raw_sufficiency = str(result.get("evidence_sufficiency") or infer_evidence_sufficiency(evidence))
    evidence_sufficiency, sufficiency_capped = cap_evidence_sufficiency(raw_sufficiency, evidence)
    if sufficiency_capped:
        warnings.append("evidence_sufficiency_capped_by_available_evidence")

    if not evidence and score > config.max_score_without_evidence:
        score = config.max_score_without_evidence
        warnings.append("score_capped_no_evidence")
    elif evidence_sufficiency == "weak" and score > config.max_score_with_weak_evidence:
        score = config.max_score_with_weak_evidence
        warnings.append("score_capped_weak_evidence")
    elif not refs and score > config.max_score_without_valid_refs:
        score = config.max_score_without_valid_refs
        warnings.append("score_capped_no_valid_refs")

    ref_rate = len(refs) / max(1, len(raw_refs)) if raw_refs else (1.0 if not evidence else 0.0)
    quote_rate = len(supported_quotes) / max(1, len(raw_quotes)) if raw_quotes else 1.0
    confidence = clamp_conf(result.get("confidence", 0.5))
    if warnings:
        confidence = min(confidence, config.max_confidence_with_validation_warnings)
    if evidence_sufficiency in {"none", "weak"}:
        confidence = min(confidence, 0.55 if evidence_sufficiency == "weak" else 0.35)

    result = dict(result)
    result["score"] = score
    result["confidence"] = confidence
    result["evidence_refs"] = refs
    result["evidence_quotes"] = supported_quotes[: config.max_output_quotes]
    result["evidence_sufficiency"] = evidence_sufficiency
    result["citation_validation"] = {
        "valid_evidence_refs": refs,
        "invalid_evidence_refs": invalid_refs,
        "valid_ref_rate": round(ref_rate, 3),
        "supported_quote_count": len(supported_quotes),
        "unsupported_quote_count": len(unsupported_quotes),
        "quote_support_rate": round(quote_rate, 3),
        "warnings": warnings,
    }
    return result


def build_dimension_prompt(book_id, dim, evidence_row, config):
    evidence = trim_evidence(evidence_row.get("evidence", []), config.evidence_top_k, config.max_evidence_chars)
    evidence_text = json.dumps(evidence, ensure_ascii=False, indent=2)
    rubric_text = "\n".join([f"{score}分：{desc}" for score, desc in sorted(dim["rubric"].items(), reverse=True)])
    prompt_method_note = {
        "direct": "直接依据评分标准和证据给出判断。",
        "evidence_cot": "先在内部判断证据相关性、反向证据、rubric 档位和置信度，再只输出最终 JSON；不要输出逐步推理链。",
        "self_critique": "先在内部完成评分，再自检是否存在证据不足、引用不合法或分数过高，最后只输出修正后的 JSON；不要输出逐步推理链。",
    }.get(config.prompt_method, "先在内部完成证据校验和评分，再只输出最终 JSON。")

    no_think = "/no_think\n" if config.no_think else ""
    return f"""{no_think}你正在为中小学生课外读物构建 HBSVS 九维书籍价值画像。请只根据给定 evidence 评分，不要使用外部知识，不要编造情节。

评分方法: {config.prompt_method}
方法要求: {prompt_method_note}

book_id: {book_id}
维度: {dim['name']} ({dim['dimension_id']})
层面: {dim['layer']}
核心问题: {dim['question']}
评分标准:
{rubric_text}

检索到的证据 evidence:
{evidence_text}

内部评分流程（只在内部执行，不要输出过程）:
1. 判断 evidence 是否真正支持该维度，而不是只出现关键词。
2. 查找证据不足、反向证据或价值呈现较弱的地方。
3. 将证据强度映射到 1-5 分 rubric；没有强证据时不要给高分。
4. 校准 confidence：证据越少、引用越弱、反向证据越明显，confidence 越低。
5. 自检 evidence_refs 必须来自 evidence_id，evidence_quotes 必须能在 evidence_text 中找到。

请输出严格 JSON，不要输出 Markdown，不要输出解释性前后缀。JSON schema 如下:
{{
  "dimension_id": "{dim['dimension_id']}",
  "score": 1-5 的整数或 0.5 间隔小数,
  "confidence": 0-1 的小数,
  "evidence_sufficiency": "none|weak|moderate|strong",
  "rubric_level": "简短说明最接近哪个评分档位",
  "reason": "中文解释，说明为什么给这个分数",
  "reasoning_summary": "不超过40字的简短判断摘要，不要写逐步推理链",
  "evidence_refs": ["E1", "E2"],
  "evidence_quotes": ["必须从 evidence_text 中摘取的短句"],
  "counter_evidence_or_missing": "若证据不足或存在反向证据，说明；否则写'未见明显反向证据'"
}}
"""


def build_profile_prompt(book_id, dim_results, config):
    brief = []
    for r in dim_results:
        brief.append({
            "dimension_id": r.get("dimension_id"),
            "name": DIMENSION_BY_ID.get(r.get("dimension_id"), {}).get("name", r.get("dimension_id")),
            "score": r.get("score"),
            "confidence": r.get("confidence"),
            "reason": r.get("reason"),
        })
    no_think = "/no_think\n" if config.no_think else ""
    return f"""{no_think}你正在汇总一本书的 HBSVS 九维书籍价值画像。请根据九个维度的评分与解释，生成一个简洁的中文总体画像。

book_id: {book_id}
九维评分结果:
{json.dumps(brief, ensure_ascii=False, indent=2)}

请输出严格 JSON:
{{
  "overall_summary": "100-180字中文总结该书的主要价值特征",
  "dominant_dimensions": ["得分最高且证据较强的2-3个dimension_id"],
  "weak_dimensions": ["得分较低或证据不足的1-3个dimension_id"],
  "recommended_reader_match": "简要说明适合什么阅读引导目标",
  "profile_confidence": 0-1的小数
}}
"""


def extract_json_object(text):
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    decoder = json.JSONDecoder()
    for start in [i for i, ch in enumerate(text) if ch == "{"]:
        try:
            obj, _ = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    repaired = repair_truncated_json_object(text)
    if repaired is not None:
        return repaired
    salvaged = salvage_flat_dimension_json(text)
    if salvaged is not None:
        return salvaged
    return None


def decode_json_string_fragment(value):
    try:
        return json.loads(f'"{value}"')
    except Exception:
        return value.replace('\\"', '"').replace("\\n", "\n").strip()


def extract_quoted_field(text, key):
    marker = f'"{key}"'
    start = text.find(marker)
    if start < 0:
        return None
    colon = text.find(":", start + len(marker))
    if colon < 0:
        return None
    quote = text.find('"', colon + 1)
    if quote < 0:
        return None
    chars = []
    escaped = False
    for ch in text[quote + 1:]:
        if escaped:
            chars.append("\\" + ch)
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            return decode_json_string_fragment("".join(chars))
        chars.append(ch)
    return decode_json_string_fragment("".join(chars).rstrip(",} \n\r\t"))


def extract_numeric_field(text, key):
    m = re.search(rf'"{re.escape(key)}"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def extract_list_field(text, key):
    marker = f'"{key}"'
    start = text.find(marker)
    if start < 0:
        return None
    colon = text.find(":", start + len(marker))
    bracket = text.find("[", colon + 1)
    if colon < 0 or bracket < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(text[bracket:], start=bracket):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[bracket:i + 1])
                    return value if isinstance(value, list) else []
                except Exception:
                    break
    return re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', text[bracket:])


def salvage_flat_dimension_json(text):
    obj = {}
    for key in [
        "dimension_id",
        "evidence_sufficiency",
        "rubric_level",
        "reason",
        "reasoning_summary",
        "counter_evidence_or_missing",
    ]:
        value = extract_quoted_field(text, key)
        if value is not None:
            obj[key] = value
    for key in ["score", "confidence"]:
        value = extract_numeric_field(text, key)
        if value is not None:
            obj[key] = value
    for key in ["evidence_refs", "evidence_quotes"]:
        value = extract_list_field(text, key)
        if value is not None:
            obj[key] = value
    if obj.get("dimension_id") and "score" in obj:
        return obj
    return None


def repair_truncated_json_object(text):
    start = text.find("{")
    if start < 0:
        return None
    fragment = text[start:].strip()
    last_comma = fragment.rfind(",")
    candidates = []
    if last_comma > 0:
        candidates.append(fragment[:last_comma] + "}")
    last_quote_comma = fragment.rfind('",')
    if last_quote_comma > 0:
        candidates.append(fragment[:last_quote_comma + 1] + "}")
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def clamp_score(x):
    try:
        v = float(x)
    except Exception:
        return 3.0
    v = max(1.0, min(5.0, v))
    return round(v * 2) / 2


def clamp_conf(x):
    try:
        v = float(x)
    except Exception:
        return 0.5
    return round(max(0.0, min(1.0, v)), 3)


def normalize_dimension_result(obj, dim):
    if not isinstance(obj, dict):
        raise ValueError(f"LLM returned invalid JSON for dimension {dim['dimension_id']}")
    return {
        "dimension_id": dim["dimension_id"],
        "name": dim["name"],
        "short_name": dim["short_name"],
        "layer": dim["layer"],
        "question": dim["question"],
        "score": clamp_score(obj.get("score")),
        "confidence": clamp_conf(obj.get("confidence")),
        "evidence_sufficiency": str(obj.get("evidence_sufficiency", "")).strip(),
        "rubric_level": str(obj.get("rubric_level", "")).strip(),
        "reason": str(obj.get("reason", "")).strip(),
        "reasoning_summary": str(obj.get("reasoning_summary", "")).strip(),
        "evidence_refs": obj.get("evidence_refs", []) if isinstance(obj.get("evidence_refs", []), list) else [],
        "evidence_quotes": obj.get("evidence_quotes", []) if isinstance(obj.get("evidence_quotes", []), list) else [],
        "counter_evidence_or_missing": str(obj.get("counter_evidence_or_missing", "")).strip(),
    }


def normalize_profile_result(obj, dim_results):
    if not isinstance(obj, dict):
        raise ValueError("LLM returned invalid JSON for overall HBSVS profile")
    return {
        "overall_summary": str(obj.get("overall_summary", "")).strip(),
        "dominant_dimensions": obj.get("dominant_dimensions", []) if isinstance(obj.get("dominant_dimensions", []), list) else [],
        "weak_dimensions": obj.get("weak_dimensions", []) if isinstance(obj.get("weak_dimensions", []), list) else [],
        "recommended_reader_match": str(obj.get("recommended_reader_match", "")).strip(),
        "profile_confidence": clamp_conf(obj.get("profile_confidence", 0.5)),
    }


def json_retry_prompt(prompt):
    return prompt + """

上一轮输出无法被程序解析为合法 JSON。请重新输出一个且仅一个 JSON object：
- 不要输出 Markdown
- 不要输出代码块
- 不要输出解释性文字
- 字符串内部如需使用引号，必须正确转义
"""


def aggregate_self_consistency_results(results):
    if not results:
        return {}
    if len(results) == 1:
        out = dict(results[0])
        out["self_consistency"] = {
            "n": 1,
            "scores": [out.get("score")],
            "score_std": 0.0,
        }
        return out

    scores = [float(r.get("score", 3.0)) for r in results]
    confidences = [float(r.get("confidence", 0.5)) for r in results]
    median_score = clamp_score(float(np.median(scores))) # 计算中位数
    score_std = float(np.std(scores)) # 计算标准差
    best = sorted(
        results,
        key=lambda r: (abs(float(r.get("score", 3.0)) - median_score), -float(r.get("confidence", 0.0))),
    )[0]
    ref_counts = {}
    quote_seen = set()
    quotes = []
    warnings = []
    for r in results:
        # 统计每一个证据标签提及次数
        for ref in r.get("evidence_refs", []):
            ref_counts[ref] = ref_counts.get(ref, 0) + 1
        # 所有引用
        for quote in r.get("evidence_quotes", []):
            q = str(quote)
            if q and q not in quote_seen:
                quote_seen.add(q)
                quotes.append(q)
        val = r.get("citation_validation", {})
        if isinstance(val, dict):
            warnings.extend(val.get("warnings", []))
    # 取引用最多的top-k个合法证据标签
    refs = [ref for ref, _ in sorted(ref_counts.items(), key=lambda x: (-x[1], x[0]))[:4]]
    out = dict(best)
    out["score"] = median_score
    out["confidence"] = clamp_conf(min(float(np.mean(confidences)), 1.0 - min(0.5, score_std / 2.0)))
    out["evidence_refs"] = refs or best.get("evidence_refs", [])
    out["evidence_quotes"] = quotes[:4] or best.get("evidence_quotes", [])
    out["self_consistency"] = {
        "n": len(results),
        "scores": scores,
        "score_std": round(score_std, 4),
        "confidence_mean": round(float(np.mean(confidences)), 4),
        "warnings": sorted(set(warnings)),
    }
    return out


def score_one_book(book_id, dim_rows, llm, config):
    dim_results = []
    raw_responses = {}
    # 遍历HBSVS9维评分标准
    for dim in VALUE_RUBRICS:
        dim_id = dim["dimension_id"]
        evidence_row = dim_rows.get(dim_id, {"book_id": book_id, "dimension_id": dim_id, "evidence": []})
        trimmed_evidence = trim_evidence(evidence_row.get("evidence", []), config.evidence_top_k, config.max_evidence_chars)
        prompt = build_dimension_prompt(book_id, dim, evidence_row, config)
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
                    cache_key_extra=f"{book_id}_{dim_id}_sample{sample_i}_jsonretry{retry_i}",
                    schema=schema,
                    schema_name=f"hbsvs_dimension_{dim_id}",
                )
                try:
                    sample = normalize_dimension_result(extract_json_object(response), dim)
                    break
                except ValueError:
                    sample = None
            if sample is None:
                snippet = re.sub(r"\s+", " ", response or "")[:300]
                raise ValueError(f"LLM returned invalid JSON for dimension {dim_id}; response_prefix={snippet}")
            sample = validate_and_gate_dimension_result(sample, trimmed_evidence, config)
            sample_results.append(sample)
            sample_raw.append(response)
        result = aggregate_self_consistency_results(sample_results)
        raw_responses[dim_id] = sample_raw if config.save_raw_responses else ""
        result["num_retrieved_evidence"] = len(evidence_row.get("evidence", []))
        result["prompt_method"] = config.prompt_method
        dim_results.append(result)
    # 对总体画像进行评分
    prompt = build_profile_prompt(book_id, dim_results, config)
    profile_summary = None
    response = ""
    for retry_i in range(config.json_repair_retries + 1):
        retry_prompt = prompt if retry_i == 0 else json_retry_prompt(prompt)
        response = llm.complete(
            retry_prompt,
            cache_key_extra=f"{book_id}_overall_profile_jsonretry{retry_i}",
            schema=hbsvs_profile_schema(),
            schema_name="hbsvs_overall_profile",
        )
        try:
            profile_summary = normalize_profile_result(extract_json_object(response), dim_results)
            break
        except ValueError:
            profile_summary = None
    if profile_summary is None:
        snippet = re.sub(r"\s+", " ", response or "")[:300]
        raise ValueError(f"LLM returned invalid JSON for overall HBSVS profile; response_prefix={snippet}")
    profile_raw = response if config.save_raw_responses else ""

    vector = {r["dimension_id"]: r["score"] for r in dim_results}
    confidence_vector = {r["dimension_id"]: r["confidence"] for r in dim_results}

    return {
        "book_id": book_id,
        "hbsvs_vector": vector,
        "confidence_vector": confidence_vector,
        "dimension_results": dim_results,
        "profile_summary": profile_summary,
        "raw_responses": raw_responses if config.save_raw_responses else {},
        "profile_raw_response": profile_raw,
    }


def score_hbsvs_profiles(config):
    # 设置路径
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = Path(config.evidence_path)
    grouped = load_evidence_grouped(evidence_path, config.limit_books)

    llm = LLMClient(config)
    profiles = []
    flat_scores = []

    book_items = sorted(grouped.items(), key=lambda x: x[0])
    try:
        from tqdm import tqdm
        iterator = tqdm(book_items, desc="Scoring HBSVS profiles")
    except Exception:
        iterator = book_items

    for book_id, dim_rows in iterator:
        profile = score_one_book(book_id, dim_rows, llm, config)
        profiles.append(profile)
        for r in profile["dimension_results"]:
            row = {
                "book_id": book_id,
                **r,
            }
            flat_scores.append(row)

    profiles_path = out_dir / "hbsvs_profiles.jsonl"
    flat_path = out_dir / "hbsvs_scores_flat.jsonl"
    manifest_path = out_dir / "manifest.json"

    write_jsonl(profiles_path, profiles)
    write_jsonl(flat_path, flat_scores)

    score_matrix = [list(p["hbsvs_vector"].values()) for p in profiles if p.get("hbsvs_vector")]
    validation_warnings = [
        warning
        for p in profiles
        for r in p.get("dimension_results", [])
        for warning in r.get("citation_validation", {}).get("warnings", [])
    ]
    ref_rates = [
        r.get("citation_validation", {}).get("valid_ref_rate")
        for p in profiles
        for r in p.get("dimension_results", [])
        if isinstance(r.get("citation_validation", {}).get("valid_ref_rate"), (int, float))
    ]
    quote_rates = [
        r.get("citation_validation", {}).get("quote_support_rate")
        for p in profiles
        for r in p.get("dimension_results", [])
        if isinstance(r.get("citation_validation", {}).get("quote_support_rate"), (int, float))
    ]
    manifest = {
        "module": "src.scoring",
        "method_name": "evidence_constrained_hbsvs_scoring",
        "method": {
            "input": "hbsvs_evidence.jsonl from the evidence retriever",
            "output": "HBSVS nine-dimensional score vector, explanation, and evidence references",
            "prompting": [
                "rubric-grounded evidence scoring",
                "private evidence-constrained reasoning / self-check",
                "JSON-only public output without verbose chain-of-thought",
                "programmatic citation and quote validation",
                "optional self-consistency aggregation",
            ],
            "dimensions": [
                {
                    "dimension_id": d["dimension_id"],
                    "name": d["name"],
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
            "avg_confidence_all_dimensions": float(np.mean([
                c for p in profiles for c in p.get("confidence_vector", {}).values()
            ])) if profiles else 0.0,
            "avg_valid_ref_rate": float(np.mean(ref_rates)) if ref_rates else 0.0,
            "avg_quote_support_rate": float(np.mean(quote_rates)) if quote_rates else 0.0,
            "validation_warning_count": len(validation_warnings),
        },
        "outputs": {
            "hbsvs_profiles": str(profiles_path),
            "hbsvs_scores_flat": str(flat_path),
            "cache_dir": str(llm.cache_dir),
        },
    }
    write_json(manifest_path, manifest)
    return manifest
