import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

# FastAPI只在Web接口模式使用
try:
    from fastapi import FastAPI, Request
except ImportError:
    FastAPI = None
    Request = None

# Agent目录
AGENT_DIR = Path(__file__).resolve().parent

# 项目根目录
PROJECT_DIR = AGENT_DIR.parent

# Agent运行数据目录
DEFAULT_DATA_DIR = AGENT_DIR / "data"

# 优先使用Agent目录内的数据文件
LOCAL_PLATFORM_SQL = DEFAULT_DATA_DIR / "halcyon.sql"

# 当前项目中的平台SQL位置
PROJECT_PLATFORM_SQL = PROJECT_DIR / "smart-reading-platform-master" / "sql" / "halcyon.sql"

# 平台SQL默认路径
DEFAULT_PLATFORM_SQL = LOCAL_PLATFORM_SQL if LOCAL_PLATFORM_SQL.exists() else PROJECT_PLATFORM_SQL

# RAPTOR结果默认路径
LOCAL_RAPTOR_ROOT = AGENT_DIR / "RAPTOR"
PROJECT_RAPTOR_ROOT = PROJECT_DIR / "RAPTOR"
DEFAULT_RAPTOR_ROOT = LOCAL_RAPTOR_ROOT if LOCAL_RAPTOR_ROOT.exists() else PROJECT_RAPTOR_ROOT

# HBSVS九维价值体系
DIMENSIONS = {
    "empathy": {
        "name": "关怀与同理",
        "short": "同理",
        "layer": "人际与社会层面",
        "student_hint": "学生是否能理解他人处境，并在阅读中形成关怀意识",
    },
    "integrity": {
        "name": "责任与诚信",
        "short": "诚信",
        "layer": "人际与社会层面",
        "student_hint": "学生是否重视承诺、责任和道德勇气",
    },
    "cooperation": {
        "name": "合作与社会连接",
        "short": "合作",
        "layer": "人际与社会层面",
        "student_hint": "学生是否具备协作意识、友谊意识和群体支持意识",
    },
    "self_growth": {
        "name": "自我导向与成长",
        "short": "成长",
        "layer": "个体内在层面",
        "student_hint": "学生是否有目标感、自我反思和持续成长意识",
    },
    "moral_judgment": {
        "name": "道德判断复杂度",
        "short": "道德判断",
        "layer": "个体内在层面",
        "student_hint": "学生是否能理解复杂道德情境，而不是停留在简单对错",
    },
    "social_justice": {
        "name": "社会正义与公民责任",
        "short": "社会责任",
        "layer": "宏观社会层面",
        "student_hint": "学生是否关注规则、公平、责任和公共利益",
    },
    "global_awareness": {
        "name": "全球与生态意识",
        "short": "生态意识",
        "layer": "宏观社会层面",
        "student_hint": "学生是否理解人与自然、世界和多元文化的关系",
    },
    "cultural_identity": {
        "name": "文化认同与家国情怀",
        "short": "文化认同",
        "layer": "宏观社会层面",
        "student_hint": "学生是否能理解文化传承、家国情感和共同体记忆",
    },
    "emotional_regulation": {
        "name": "情绪理解与调节",
        "short": "情绪调节",
        "layer": "个体内在层面",
        "student_hint": "学生是否能理解情绪成因，并形成健康的调节策略",
    },
}

DIMENSION_ALIASES = {
    "关怀与同理": "empathy",
    "共情": "empathy",
    "同理": "empathy",
    "关怀": "empathy",
    "empathy": "empathy",
    "责任与诚信": "integrity",
    "诚信": "integrity",
    "担当": "integrity",
    "integrity": "integrity",
    "合作与社会连接": "cooperation",
    "合作": "cooperation",
    "协作": "cooperation",
    "团队": "cooperation",
    "cooperation": "cooperation",
    "自我导向与成长": "self_growth",
    "自我成长": "self_growth",
    "成长": "self_growth",
    "自律": "self_growth",
    "self_growth": "self_growth",
    "道德判断复杂度": "moral_judgment",
    "道德判断": "moral_judgment",
    "思辨": "moral_judgment",
    "道德困境": "moral_judgment",
    "moral_judgment": "moral_judgment",
    "社会正义与公民责任": "social_justice",
    "社会责任感": "social_justice",
    "社会责任": "social_justice",
    "社会正义": "social_justice",
    "公共责任": "social_justice",
    "公平": "social_justice",
    "公民": "social_justice",
    "social_justice": "social_justice",
    "全球与生态意识": "global_awareness",
    "生态意识": "global_awareness",
    "生态": "global_awareness",
    "全球": "global_awareness",
    "环保": "global_awareness",
    "global_awareness": "global_awareness",
    "文化认同与家国情怀": "cultural_identity",
    "文化认同": "cultural_identity",
    "文化": "cultural_identity",
    "家国": "cultural_identity",
    "传统": "cultural_identity",
    "cultural_identity": "cultural_identity",
    "情绪理解与调节": "emotional_regulation",
    "情绪调节": "emotional_regulation",
    "情绪": "emotional_regulation",
    "心理韧性": "emotional_regulation",
    "emotional_regulation": "emotional_regulation",
}

# 图书价值证据片段
class EvidenceItem():
    def __init__(self, evidence_id="", book_id="", dimension_id="", evidence_text="",
            doc_id="", doc_type="assessment_reason", level=0, title="",
            chapter_index=None, semantic_score=0.0, retrieval_score=0.0, mmr_score=0.0):
        self.evidence_id = str(evidence_id or "")
        self.book_id = str(book_id or "")
        self.dimension_id = str(dimension_id or "")
        self.evidence_text = str(evidence_text or "")
        self.doc_id = str(doc_id or "")
        self.doc_type = str(doc_type or "assessment_reason")
        self.level = safe_int(level, 0)
        self.title = str(title or "")
        self.chapter_index = chapter_index
        self.semantic_score = safe_float(semantic_score, 0.0)
        self.retrieval_score = safe_float(retrieval_score, 0.0)
        self.mmr_score = safe_float(mmr_score, 0.0)

    # 压缩证据
    def short_text(self, max_chars=160):
        text = normalize_spaces(self.evidence_text)
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + "..."

    # 合并不同来源的证据分数
    def score_hint(self):
        score = max(self.retrieval_score, self.semantic_score, self.mmr_score)
        if score <= 1.5:
            return clamp(score, 0.0, 1.0)
        return score

    # 转成字典
    def to_dict(self):
        return {
            "evidence_id": self.evidence_id,
            "book_id": self.book_id,
            "dimension_id": self.dimension_id,
            "evidence_text": self.evidence_text,
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "level": self.level,
            "title": self.title,
            "chapter_index": self.chapter_index,
            "semantic_score": self.semantic_score,
            "retrieval_score": self.retrieval_score,
            "mmr_score": self.mmr_score,
        }

# 图书基础信息
class BookInfo():
    def __init__(self, book_id="", title="", author="", category="", recommended_grade="",
            description="", publisher="", isbn=""):
        self.book_id = str(book_id or "")
        self.title = str(title or "")
        self.author = str(author or "")
        self.category = str(category or "")
        self.recommended_grade = str(recommended_grade or "")
        self.description = str(description or "")
        self.publisher = str(publisher or "")
        self.isbn = str(isbn or "")

    # 返回展示名称
    def display_name(self):
        if self.title:
            return self.title
        return "图书 " + self.book_id

    # 转成字典
    def to_dict(self):
        return {
            "book_id": self.book_id,
            "title": self.title,
            "author": self.author,
            "category": self.category,
            "recommended_grade": self.recommended_grade,
            "description": self.description,
            "publisher": self.publisher,
            "isbn": self.isbn,
        }

# 书籍九维价值画像
class BookValueProfile():
    def __init__(self, book_id="", hbsvs_vector=None, confidence_vector=None,
            dimension_reasons=None, profile_summary="", source="unknown"):
        self.book_id = str(book_id or "")
        self.hbsvs_vector = dict(hbsvs_vector or {})
        self.confidence_vector = dict(confidence_vector or {})
        self.dimension_reasons = dict(dimension_reasons or {})
        self.profile_summary = str(profile_summary or "")
        self.source = str(source or "unknown")

    # 读取某个维度的价值分
    def score(self, dim_id, default=0.0):
        return safe_float(self.hbsvs_vector.get(dim_id), default)

    # 读取某个维度的置信度
    def confidence(self, dim_id, default=0.5):
        return safe_float(self.confidence_vector.get(dim_id), default)

    # 返回这本书最突出的价值维度
    def dominant_dimensions(self, limit=3):
        pairs = []
        for dim, score in self.hbsvs_vector.items():
            if dim in DIMENSIONS and safe_float(score) > 0:
                pairs.append((dim, safe_float(score)))
        pairs.sort(key=lambda x: x[1], reverse=True)  # 从大到小排序
        return [dim for dim, score in pairs[:limit]]

    # 转成字典
    def to_dict(self):
        return {
            "book_id": self.book_id,
            "hbsvs_vector": self.hbsvs_vector,
            "confidence_vector": self.confidence_vector,
            "dimension_reasons": self.dimension_reasons,
            "profile_summary": self.profile_summary,
            "source": self.source,
        }

# 学生画像
class StudentProfile():
    def __init__(self, student_token="", grade="", class_group="", reading_index=None,
            dimension_scores=None, interest_categories=None, recent_book_ids=None, source="unknown"):
        self.student_token = str(student_token or "")  # 脱敏处理
        self.grade = str(grade or "")
        self.class_group = str(class_group or "")
        self.reading_index = dict(reading_index or {})
        self.dimension_scores = dict(dimension_scores or {})
        self.interest_categories = list(interest_categories or [])
        self.recent_book_ids = list(recent_book_ids or [])
        self.source = str(source or "unknown")

    # 读取某个维度的学生得分
    def score(self, dim_id, default=0.0):
        return safe_float(self.dimension_scores.get(dim_id), default)

    # 读取学生阅读总指数
    def total_index(self):
        return safe_float(self.reading_index.get("total"), 0.0)

    # 返回学生价值短板维度
    def weak_dimensions(self, limit=3):
        pairs = []
        for dim, score in self.dimension_scores.items():
            if dim in DIMENSIONS and safe_float(score) > 0:
                pairs.append((dim, safe_float(score)))
        pairs.sort(key=lambda x: x[1])
        return [dim for dim, score in pairs[:limit]]

    # 返回学生表现较强的价值维度
    def strong_dimensions(self, limit=3):
        pairs = []
        for dim, score in self.dimension_scores.items():
            if dim in DIMENSIONS and safe_float(score) > 0:
                pairs.append((dim, safe_float(score)))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return [dim for dim, score in pairs[:limit]]

    # 转成字典
    def to_dict(self):
        return {
            "student_token": self.student_token,
            "grade": self.grade,
            "class_group": self.class_group,
            "reading_index": self.reading_index,
            "dimension_scores": self.dimension_scores,
            "interest_categories": self.interest_categories,
            "recent_book_ids": self.recent_book_ids,
            "source": self.source,
        }

# 隐私扫描命中项
class PrivacyFinding():
    def __init__(self, kind="", value="", start=-1, end=-1, action="detect"):
        self.kind = str(kind or "")  # 敏感信息类型
        self.value = str(value or "")  # 原始值
        self.start = safe_int(start, -1)  # 起始位置
        self.end = safe_int(end, -1)  # 结束位置
        self.action = str(action or "detect")  # 采取动作（detect、tokenize、redact、redact_output）

    # 转成字典
    def to_public_dict(self):
        return {
            "kind": self.kind,
            "value": "***" if self.value else "",
            "start": self.start,
            "end": self.end,
            "action": self.action,
        }

# 一次请求的隐私处理报告
class PrivacyReport():
    def __init__(self):
        self.pii_redacted = False  # 是否发生隐私脱敏
        self.student_token = ""  # 匿名学生标识
        self.findings = []  # 敏感信息列表
        self.fields_used = []  # 学生画像字段
        self.note = ""  # 隐私处理说明

    # 转成可展示的隐私报告
    def to_public_dict(self):
        return {
            "pii_redacted": self.pii_redacted,
            "student_token": self.student_token,
            "findings": [item.to_public_dict() for item in self.findings],
            "fields_used": unique_keep_order(self.fields_used),
            "note": self.note,
        }

# Agent单步计划
class AgentPlanStep():
    def __init__(self, tool="", reason="", args=None):
        self.tool = str(tool or "")
        self.reason = str(reason or "")
        self.args = dict(args or {})

    # 转成字典
    def to_dict(self):
        return {"tool": self.tool, "reason": self.reason, "args": self.args,}

# Agent整体计划
class AgentPlan():
    def __init__(self, intent="", goal="", steps=None, target_dimensions=None,
            student_token="", top_k=3, evidence_limit=3, required_tools=None,
            answer_focus="", privacy_action="minimize", thought=""):
        self.intent = str(intent or "")  # 意图（recommend、intervention等）
        self.goal = str(goal or "")  # Agent要完成的目标
        self.steps = list(steps or [])  # 工具调用列表
        self.target_dimensions = list(target_dimensions or [])  # 关注的价值维度
        self.student_token = str(student_token or "")  # 匿名学生标识
        self.top_k = safe_int(top_k, 3)  # 推荐数量
        self.evidence_limit = safe_int(evidence_limit, 3)  # 每本书召回的证据数量
        self.required_tools = list(required_tools or [])  # LLM计划使用的工具
        self.answer_focus = str(answer_focus or "")  # 最终回答侧重点
        self.privacy_action = str(privacy_action or "minimize")  # 隐私处理动作
        self.thought = str(thought or "")  # 规划说明

    # 转成字典
    def to_dict(self):
        return {
            "intent": self.intent,
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
            "target_dimensions": self.target_dimensions,
            "student_token": self.student_token,
            "top_k": self.top_k,
            "evidence_limit": self.evidence_limit,
            "required_tools": self.required_tools,
            "answer_focus": self.answer_focus,
            "privacy_action": self.privacy_action,
            "thought": self.thought,
        }

# 工具执行结果
class ToolResult():
    def __init__(self, name="", ok=False, data=None, message=""):
        self.name = str(name or "")
        self.ok = bool(ok)
        self.data = dict(data or {})
        self.message = str(message or "")

# 一本推荐书及其解释
class Recommendation():
    def __init__(self, book_id="", title="", score=0.0, target_dimensions=None,
            matched_dimensions=None, reasons=None, evidence=None, actions=None):
        self.book_id = str(book_id or "")
        self.title = str(title or "")
        self.score = safe_float(score, 0.0)
        self.target_dimensions = list(target_dimensions or [])
        self.matched_dimensions = dict(matched_dimensions or {})
        self.reasons = list(reasons or [])
        self.evidence = list(evidence or [])
        self.actions = list(actions or [])

    # 推荐理由
    def short_reason(self):
        if self.reasons:
            return self.reasons[0]
        return "该书与目标价值维度有一定匹配度。"

    # 转成字典
    def to_dict(self):
        return {
            "book_id": self.book_id,
            "title": self.title,
            "score": self.score,
            "target_dimensions": self.target_dimensions,
            "matched_dimensions": self.matched_dimensions,
            "reasons": self.reasons,
            "evidence": [item.to_dict() for item in self.evidence],
            "actions": self.actions,
        }

# gent回答
class AgentResponse():
    def __init__(self, answer="", intent="", plan=None, recommendations=None,
            evidence=None, tool_trace=None, privacy_report=None, diagnostics=None):
        self.answer = str(answer or "")
        self.intent = str(intent or "")
        self.plan = list(plan or [])
        self.recommendations = list(recommendations or [])
        self.evidence = list(evidence or [])
        self.tool_trace = list(tool_trace or [])
        self.privacy_report = privacy_report or PrivacyReport()
        self.diagnostics = dict(diagnostics or {})

    # 转成字典
    def to_dict(self):
        return {
            "answer": self.answer,
            "intent": self.intent,
            "plan": [step.to_dict() for step in self.plan],
            "recommendations": [rec.to_dict() for rec in self.recommendations],
            "evidence": [item.to_dict() for item in self.evidence],
            "tool_trace": self.tool_trace,
            "privacy_report": self.privacy_report.to_public_dict(),
            "diagnostics": self.diagnostics,
        }

# Agent配置
class AgentConfig():
    def __init__(self, data_dir=None, raptor_root=None, platform_sql=None,
            token_map_path=None, audit_log_path=None, ollama_host="http://127.0.0.1:11434", ollama_model="qwen2.5:7b",
            default_top_k=3, strict_privacy=True, llm_timeout=8, max_repair_rounds=1, cove_question_count=4):
        self.data_dir = Path(data_dir or DEFAULT_DATA_DIR)
        self.raptor_root = Path(raptor_root or DEFAULT_RAPTOR_ROOT)
        self.platform_sql = Path(platform_sql or DEFAULT_PLATFORM_SQL)
        self.token_map_path = Path(token_map_path or (self.data_dir / "token_map.local.json"))
        self.audit_log_path = Path(audit_log_path or (self.data_dir / "audit.log"))
        self.ollama_host = str(ollama_host or "http://127.0.0.1:11434")
        self.ollama_model = str(ollama_model or "qwen2.5:7b")
        self.default_top_k = safe_int(default_top_k, 3)
        self.strict_privacy = bool(strict_privacy)
        self.llm_timeout = safe_int(llm_timeout, 8)
        self.max_repair_rounds = safe_int(max_repair_rounds, 1)
        self.cove_question_count = safe_int(cove_question_count, 4)

# 安全转成浮点数
def safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return float(default)
        return float(value)
    except Exception:
        return float(default)

# 安全转成整数
def safe_int(value, default=0):
    try:
        if value is None or value == "":
            return int(default)
        return int(float(value))
    except Exception:
        return int(default)

# 将数值限制在指定范围内
def clamp(value, lo, hi):
    return max(lo, min(hi, safe_float(value, lo)))

# 规整空白字符
def normalize_spaces(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()

# 生成稳定短哈希
def stable_hash(text, length=10):
    raw = str(text or "").encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:length]

# 读取JSONL文件
def read_jsonl(path):
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows

# 读取普通JSON文件
def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            return json.load(f)
    except Exception:
        return default

# 写入普通JSON文件
def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# 获取维度短名
def dimension_short_name(dim_id):
    if dim_id in DIMENSIONS:
        return DIMENSIONS[dim_id].get("short") or dim_id
    return str(dim_id)

# 获取维度全名
def dimension_full_name(dim_id):
    if dim_id in DIMENSIONS:
        return DIMENSIONS[dim_id].get("name") or dim_id
    return str(dim_id)

# 保持原顺序去重
def unique_keep_order(items):
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out

# 计算均值
def avg(values):
    vals = list(values)
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 4)

# 估算年级匹配分
def grade_match_score(student_grade, book_grade):
    student_grade = str(student_grade or "")
    book_grade = str(book_grade or "")
    if not student_grade or not book_grade:
        return 0.5
    if student_grade in book_grade or book_grade in student_grade:
        return 1.0
    if "初中" in student_grade and "初中" in book_grade:
        return 0.9
    if "小学" in student_grade and "小学" in book_grade:
        return 0.8
    if "七年级" in student_grade and ("初中" in book_grade or "七年级" in book_grade):
        return 0.9
    return 0.45

# 从SQL文本中抽取某张表的VALUES块
def iter_insert_value_blocks(sql_text, table_name):
    table = re.escape(table_name)
    pattern = re.compile(r"INSERT\s+INTO\s+[`\"]?" + table + r"[`\"]?(?:\s*\([^\)]*\))?\s+VALUES\s*(.*?);", re.I | re.S)
    for match in pattern.finditer(sql_text):
        yield match.group(1)

# 将SQL的多行VALUES拆成单条tuple
def split_sql_tuples(values_block):
    tuples = []
    quote = False  # 当前是否在字符串
    escape = False  # 反斜杠转义
    depth = 0  # 括号层级
    start = -1  # 记录tuple从哪里开始
    for i, ch in enumerate(values_block):
        if quote:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "'":
                quote = False
            continue
        if ch == "'":
            quote = True
            continue
        if ch == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start >= 0:
                tuples.append(values_block[start:i])
                start = -1
    return tuples

# 将一条SQL tuple拆成字段
def split_sql_fields(tuple_text):
    fields = []
    buf = []
    quote = False
    escape = False
    for ch in tuple_text:
        if quote:
            if escape:
                buf.append(ch)
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "'":
                quote = False
            else:
                buf.append(ch)
            continue
        if ch == "'":
            quote = True
            continue
        if ch == ",":
            fields.append(parse_sql_field("".join(buf).strip()))
            buf = []
            continue
        buf.append(ch)
    fields.append(parse_sql_field("".join(buf).strip()))
    return fields

# 解析单个SQL字段
def parse_sql_field(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if text.upper() == "NULL":
        return None
    return text

# 将候选维度清洗成九维ID
def normalize_dimensions(dims):
    out = []
    for dim in dims or []:
        dim = str(dim or "").strip()
        if dim in DIMENSIONS:
            out.append(dim)
        elif dim in DIMENSION_ALIASES:
            out.append(DIMENSION_ALIASES[dim])
    return unique_keep_order(out)

# 根据学生号推断年级
def infer_grade_from_student_id(student_id):
    sid = str(student_id or "")
    if len(sid) >= 4:
        grade_code = sid[2:4]
        grade_map = {
            "01": "一年级", "02": "二年级", "03": "三年级",
            "04": "四年级", "05": "五年级", "06": "六年级",
            "07": "七年级", "08": "八年级","09": "九年级"}
        if grade_code in grade_map:
            return grade_map[grade_code]
    return "初中"

# 根据学生号粗略推断班级分组
def infer_class_group_from_student_id(student_id):
    sid = str(student_id or "")
    if len(sid) >= 4:
        return "class_" + sid[:4]
    return "class_unknown"

# 负责输入脱敏、输出扫描和最小化画像
class PrivacyGuard():
    PHONE_RE = re.compile(r"(?<!\d)(?:1[3-9]\d{9})(?!\d)")  # 电话号码
    ID_CARD_RE = re.compile(r"(?<!\d)(?:\d{17}[\dXx]|\d{15})(?!\d)")  # 学号
    EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")  # 邮箱
    TOKEN_RE = re.compile(r"\bstu_[a-f0-9]{6,12}\b")  # 匿名学生表示
    STUDENT_ID_RE = re.compile(r"(?<!\d)(\d{5,12})(?!\d)")  # 模糊学生号

    def __init__(self, config):
        self.config = config
        self.token_map_path = config.token_map_path
        self.token_map = read_json(self.token_map_path, {}) or {}
        self.reverse_map = {v: k for k, v in self.token_map.items()}
        self.known_names = {}
        self.known_student_ids = {}

    # 本地token映射
    def save(self):
        write_json(self.token_map_path, self.token_map)

    # 将真实标识转成稳定匿名token
    def make_token(self, raw_identifier):
        raw = str(raw_identifier or "").strip()
        if not raw:
            return ""
        if raw in self.token_map:
            return self.token_map[raw]
        token = "stu_" + stable_hash("smart-reading:" + raw, 8)
        self.token_map[raw] = token
        self.reverse_map[token] = raw
        return token

    # 注册学生姓名和学号映射
    def register_students(self, rows):
        for row in rows:
            student_id = str(row.get("student_id") or row.get("studentId") or "").strip()
            name = str(row.get("name") or "").strip()
            token = str(row.get("student_token") or "").strip()
            if not token and student_id:
                token = self.make_token(student_id)
            if student_id and token:
                self.known_student_ids[student_id] = token
            if name and token:
                self.known_names[name] = token

    # 扫描文本中的敏感信息
    def scan(self, text):
        findings = []
        text = str(text or "")
        for kind, pattern in [("phone", self.PHONE_RE), ("id_card", self.ID_CARD_RE), ("email", self.EMAIL_RE)]:
            for match in pattern.finditer(text):
                findings.append(PrivacyFinding(kind, match.group(0), match.start(), match.end()))
        for name, token in self.known_names.items():
            if name and name in text:
                idx = text.find(name)
                findings.append(PrivacyFinding("student_name", name, idx, idx + len(name)))
        for sid, token in self.known_student_ids.items():
            if sid and sid in text:
                idx = text.find(sid)
                findings.append(PrivacyFinding("student_id", sid, idx, idx + len(sid)))
        return findings

    # 对用户输入脱敏
    def sanitize_query(self, raw_query):
        query = str(raw_query or "")
        report = PrivacyReport()
        for name, token in sorted(self.known_names.items(), key=lambda x: len(x[0]), reverse=True):
            if name and name in query:  # 替换姓名
                query = query.replace(name, token)
                report.pii_redacted = True
                report.student_token = token
                report.findings.append(PrivacyFinding("student_name", "***", action="tokenize"))
        for sid, token in sorted(self.known_student_ids.items(), key=lambda x: len(x[0]), reverse=True):
            if sid and sid in query:  # 替换学号
                query = query.replace(sid, token)
                report.pii_redacted = True
                report.student_token = token
                report.findings.append(PrivacyFinding("student_id", "***", action="tokenize"))

        # 先处理明确的联系方式，避免手机号被误判为学生号
        for kind, pattern in [("phone", self.PHONE_RE), ("id_card", self.ID_CARD_RE), ("email", self.EMAIL_RE)]:
            if pattern.search(query):
                query = pattern.sub("[" + kind + "_redacted]", query)
                report.pii_redacted = True
                report.findings.append(PrivacyFinding(kind, "***", action="redact"))

        # 疑似学号处理
        def replace_unknown_student_id(match):
            value = match.group(1)
            if len(value) < 6:
                return value
            token = self.make_token(value)
            report.pii_redacted = True
            report.student_token = report.student_token or token
            report.findings.append(PrivacyFinding("student_id", "***", action="tokenize"))
            return token

        query = self.STUDENT_ID_RE.sub(replace_unknown_student_id, query)
        token_match = self.TOKEN_RE.search(query)
        if token_match:
            report.student_token = token_match.group(0)
        if report.pii_redacted:
            report.note = "输入中的学生身份信息已替换为匿名 token。"
        else:
            report.note = "未检测到需要脱敏的敏感字段。"
        return query, report

    # 检查prompt
    def check_prompt(self, prompt):
        findings = self.scan(prompt)
        dangerous = []
        for finding in findings:
            if finding.kind in {"phone", "id_card", "email", "student_name", "student_id"}:
                dangerous.append(finding)
        if dangerous and self.config.strict_privacy:
            kinds = ",".join(sorted({item.kind for item in dangerous}))
            raise ValueError("Prompt DLP blocked sensitive fields: " + kinds)

    # 扫描并清洗输出内容
    def sanitize_output(self, answer):
        text = str(answer or "")
        findings = self.scan(text)
        for finding in findings:
            if finding.kind in {"student_name", "student_id", "phone", "id_card", "email"}:
                text = text.replace(finding.value, "[已脱敏]")
                finding.action = "redact_output"
        return text, findings

    # 构造最小化学生画像
    def build_public_student_profile(self, profile):
        return {
            "student_token": profile.student_token,
            "grade": profile.grade,
            "class_group": profile.class_group,
            "reading_index": profile.reading_index,
            "weak_dimensions": profile.weak_dimensions(),
            "strong_dimensions": profile.strong_dimensions(),
            "interest_categories": profile.interest_categories[:5],
            "recent_book_count": len(profile.recent_book_ids),
        }

# 加载数据
class AgentDataStore():
    def __init__(self, config, privacy_guard):
        self.config = config
        self.privacy = privacy_guard
        self.books = {}
        self.students = {}
        self.book_profiles = {}
        self.evidence_by_book_dim = {}
        self.evidence_by_book = {}

    # 加载所有可用数据
    def load(self):
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        self.load_agent_ready_files()
        if not self.book_profiles:
            self.load_raptor_outputs()
        if not self.book_profiles and self.config.platform_sql.exists():
            self.load_book_assessment_from_sql(self.config.platform_sql)
        if not self.books and self.config.platform_sql.exists():
            self.load_books_from_sql(self.config.platform_sql)
        if not self.students and self.config.platform_sql.exists():
            self.load_student_summaries_from_sql(self.config.platform_sql)
        self.privacy.register_students([profile.to_dict() for profile in self.students.values()])
        self.privacy.save()
        self.rebuild_evidence_index()

    # 读取agent_data文件
    def load_agent_ready_files(self):
        data_dir = self.config.data_dir
        for row in read_jsonl(data_dir / "books.jsonl"):
            book = BookInfo(
                book_id=row.get("book_id") or row.get("id") or "",
                title=row.get("title") or row.get("name") or "",
                author=row.get("author") or "",
                category=row.get("category") or "",
                recommended_grade=row.get("recommended_grade") or row.get("recommendedGrade") or "",
                description=row.get("description") or "",
                publisher=row.get("publisher") or "",
                isbn=row.get("isbn") or "",
            )
            if book.book_id:
                self.books[book.book_id] = book
        for row in read_jsonl(data_dir / "students.jsonl"):
            profile = self.row_to_student_profile(row)
            if profile.student_token:
                self.students[profile.student_token] = profile
        for row in read_jsonl(data_dir / "book_value_profiles.jsonl"):
            profile = self.row_to_book_value_profile(row, "agent_ready")
            if profile.book_id:
                self.book_profiles[profile.book_id] = profile
        for row in read_jsonl(data_dir / "book_value_evidence.jsonl"):
            item = self.row_to_evidence_item(row)
            if item.book_id and item.dimension_id and item.evidence_text:
                self.add_evidence(item)

    # 读取RAPTOR输出
    def load_raptor_outputs(self):
        root = self.config.raptor_root
        if not root.exists():
            return
        profile_paths = list(root.rglob("hbsvs_profiles.jsonl"))
        evidence_flat_paths = list(root.rglob("hbsvs_evidence_flat.jsonl"))
        evidence_grouped_paths = list(root.rglob("hbsvs_evidence.jsonl"))
        profile_paths.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
        evidence_flat_paths.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
        evidence_grouped_paths.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
        if profile_paths:
            for row in read_jsonl(profile_paths[0]):
                profile = self.row_to_book_value_profile(row, "raptor")
                if profile.book_id:
                    self.book_profiles[profile.book_id] = profile
        if evidence_flat_paths:
            for row in read_jsonl(evidence_flat_paths[0]):
                item = self.row_to_evidence_item(row)
                if item.book_id and item.dimension_id and item.evidence_text:
                    self.add_evidence(item)
        elif evidence_grouped_paths:
            for row in read_jsonl(evidence_grouped_paths[0]):
                book_id = str(row.get("book_id") or "")
                dim_id = str(row.get("dimension_id") or "")
                for idx, evidence_row in enumerate(row.get("evidence") or [], start=1):
                    evidence_row = dict(evidence_row)
                    evidence_row.setdefault("book_id", book_id)
                    evidence_row.setdefault("dimension_id", dim_id)
                    evidence_row.setdefault("rank", idx)
                    item = self.row_to_evidence_item(evidence_row)
                    if item.book_id and item.dimension_id and item.evidence_text:
                        self.add_evidence(item)

    # 从book_assessment表构造图书价值画像
    def load_book_assessment_from_sql(self, sql_path):
        sql_text = sql_path.read_text(encoding="utf-8", errors="ignore")
        for block in iter_insert_value_blocks(sql_text, "book_assessment"):
            for tup in split_sql_tuples(block):
                fields = split_sql_fields(tup)
                if len(fields) < 4:
                    continue
                book_id = str(fields[1] or "")
                overall = safe_float(fields[2], 0.0)
                try:
                    dims = json.loads(fields[3]) if isinstance(fields[3], str) else {}
                except Exception:
                    dims = {}
                vector = {}
                reasons = {}
                evidence_rows = []
                for raw_dim, payload in dims.items():
                    dim_id = str(raw_dim or "")
                    if dim_id not in DIMENSIONS or not isinstance(payload, dict):
                        continue
                    score = safe_float(payload.get("score"), 0.0)
                    desc = str(payload.get("description") or "")
                    if score > 0:
                        vector[dim_id] = score
                    if desc:
                        reasons[dim_id] = desc
                        evidence_rows.append(EvidenceItem(
                            evidence_id="sql_" + book_id + "_" + dim_id,
                            book_id=book_id,
                            dimension_id=dim_id,
                            evidence_text=desc,
                            doc_type="book_assessment",
                            retrieval_score=0.65,
                        ))
                if book_id and vector:
                    summary = "该书综合价值评分约为 %.2f，来源为平台 book_assessment 表。" % overall
                    self.book_profiles[book_id] = BookValueProfile(
                        book_id=book_id,
                        hbsvs_vector=vector,
                        confidence_vector={dim: 0.65 for dim in vector},
                        dimension_reasons=reasons,
                        profile_summary=summary,
                        source="book_assessment_sql",
                    )
                    for item in evidence_rows:
                        self.add_evidence(item)

    # 从book表读取图书基础信息
    def load_books_from_sql(self, sql_path):
        sql_text = sql_path.read_text(encoding="utf-8", errors="ignore")
        for block in iter_insert_value_blocks(sql_text, "book"):
            for tup in split_sql_tuples(block):
                fields = split_sql_fields(tup)
                if len(fields) < 3:
                    continue
                book_id = str(fields[0] or "")
                title = str(fields[1] or "")
                author = str(fields[2] or "") if len(fields) > 2 else ""
                publisher = str(fields[3] or "") if len(fields) > 3 else ""
                isbn = str(fields[4] or "") if len(fields) > 4 else ""
                publish_date = str(fields[5] or "") if len(fields) > 5 else ""
                category = str(fields[6] or "") if len(fields) > 6 else ""
                grade = str(fields[7] or "") if len(fields) > 7 else ""
                desc = str(fields[8] or "") if len(fields) > 8 else ""
                if book_id and title:
                    self.books[book_id] = BookInfo(
                        book_id=book_id,
                        title=title,
                        author=author,
                        publisher=publisher,
                        isbn=isbn,
                        category=category,
                        recommended_grade=grade or publish_date,
                        description=desc,
                    )

    # 从student_reading_summary表构造匿名学生画像
    def load_student_summaries_from_sql(self, sql_path):
        sql_text = sql_path.read_text(encoding="utf-8", errors="ignore")
        latest = {}
        for block in iter_insert_value_blocks(sql_text, "student_reading_summary"):
            for tup in split_sql_tuples(block):
                fields = split_sql_fields(tup)
                if len(fields) < 22:
                    continue
                student_id = str(fields[1] or "")
                if not student_id:
                    continue
                year = safe_int(fields[2], 0)
                token = self.privacy.make_token(student_id)
                profile = StudentProfile(
                    student_token=token,
                    grade=infer_grade_from_student_id(student_id),
                    class_group=infer_class_group_from_student_id(student_id),
                    reading_index={
                        "total": safe_float(fields[3]),
                        "participation": safe_float(fields[4]),
                        "stability": safe_float(fields[5]),
                        "growth": safe_float(fields[6]),
                        "linkage": safe_float(fields[7]),
                    },
                    dimension_scores={
                        "empathy": safe_float(fields[12]),
                        "integrity": safe_float(fields[13]),
                        "cooperation": safe_float(fields[14]),
                        "self_growth": safe_float(fields[15]),
                        "moral_judgment": safe_float(fields[16]),
                        "social_justice": safe_float(fields[17]),
                        "global_awareness": safe_float(fields[18]),
                        "cultural_identity": safe_float(fields[19]),
                        "emotional_regulation": safe_float(fields[20]),
                    },
                    source="student_reading_summary_sql",
                )
                old = latest.get(token)
                if old is None or year > old[0]:
                    latest[token] = (year, profile)
                    self.privacy.known_student_ids[student_id] = token
        for token, pair in latest.items():
            self.students[token] = pair[1]

    # 将JSON转成学生画像
    def row_to_student_profile(self, row):
        token = str(row.get("student_token") or "").strip()
        student_id = str(row.get("student_id") or row.get("studentId") or "").strip()
        if not token and student_id:
            token = self.privacy.make_token(student_id)
        return StudentProfile(
            student_token=token,
            grade=row.get("grade") or "",
            class_group=row.get("class_group") or row.get("className") or "",
            reading_index=row.get("reading_index") or {},
            dimension_scores=row.get("dimension_scores") or {},
            interest_categories=[str(x) for x in row.get("interest_categories", [])],
            recent_book_ids=[str(x) for x in row.get("recent_book_ids", [])],
            source=row.get("source") or "agent_ready",
        )

    # 将JSON转成图书价值画像
    def row_to_book_value_profile(self, row, source):
        book_id = str(row.get("book_id") or row.get("id") or "")
        profile_summary = row.get("profile_summary") or row.get("summary") or ""
        if isinstance(profile_summary, dict):
            profile_summary = profile_summary.get("overall_summary") or json.dumps(profile_summary, ensure_ascii=False)
        vector = row.get("hbsvs_vector") or row.get("dimension_scores") or {}
        confidence = row.get("confidence_vector") or {}
        reasons = {}
        for result in row.get("dimension_results") or []:
            dim_id = str(result.get("dimension_id") or "")
            if dim_id:
                reasons[dim_id] = str(result.get("reason") or result.get("reasoning_summary") or "")
                if dim_id not in confidence:
                    confidence[dim_id] = safe_float(result.get("confidence"), 0.5)
        for dim_id, payload in (row.get("dimensions") or {}).items():
            if isinstance(payload, dict):
                vector[dim_id] = safe_float(payload.get("score"), vector.get(dim_id, 0.0))
                reasons[dim_id] = str(payload.get("description") or reasons.get(dim_id, ""))
        return BookValueProfile(
            book_id=book_id,
            hbsvs_vector={k: safe_float(v) for k, v in dict(vector).items() if k in DIMENSIONS},
            confidence_vector={k: safe_float(v, 0.5) for k, v in dict(confidence).items() if k in DIMENSIONS},
            dimension_reasons={k: v for k, v in reasons.items() if k in DIMENSIONS and v},
            profile_summary=str(profile_summary or ""),
            source=source,
        )

    # 将JSON转成证据片段
    def row_to_evidence_item(self, row):
        book_id = str(row.get("book_id") or "")
        dim_id = str(row.get("dimension_id") or "")
        text = str(row.get("evidence_text") or row.get("excerpt") or row.get("text") or "")
        rank = safe_int(row.get("rank"), 0)
        evidence_id = str(row.get("evidence_id") or "")
        if not evidence_id:
            evidence_id = "E_%s_%s_%s" % (book_id, dim_id, rank or stable_hash(text, 6))
        return EvidenceItem(
            evidence_id=evidence_id,
            book_id=book_id,
            dimension_id=dim_id,
            evidence_text=text,
            doc_id=row.get("doc_id") or "",
            doc_type=row.get("doc_type") or "leaf_chunk",
            level=safe_int(row.get("level"), 0),
            title=row.get("title") or "",
            chapter_index=row.get("chapter_index"),
            semantic_score=safe_float(row.get("semantic_score"), 0.0),
            retrieval_score=safe_float(row.get("retrieval_score"), 0.0),
            mmr_score=safe_float(row.get("mmr_score"), 0.0),
        )

    # 增加一条证据并建立粗索引
    def add_evidence(self, item):
        key = (item.book_id, item.dimension_id)
        self.evidence_by_book_dim.setdefault(key, []).append(item)
        self.evidence_by_book.setdefault(item.book_id, []).append(item)

    # 对证据去重和排序
    def rebuild_evidence_index(self):
        for key, items in list(self.evidence_by_book_dim.items()):
            dedup = {}
            for item in items:
                h = stable_hash(normalize_spaces(item.evidence_text), 12)
                old = dedup.get(h)
                if old is None or item.score_hint() > old.score_hint():
                    dedup[h] = item
            self.evidence_by_book_dim[key] = sorted(dedup.values(), key=lambda x: x.score_hint(), reverse=True)

    # 获取图书基础信息
    def get_book(self, book_id):
        if book_id in self.books:
            return self.books[book_id]
        return BookInfo(book_id=book_id, title="图书 " + str(book_id))

    # 获取某本书在目标维度上的证据
    def get_evidence(self, book_id, dimensions, limit=3):
        out = []
        for dim_id in dimensions:
            out.extend(self.evidence_by_book_dim.get((book_id, dim_id), [])[:limit])
        if not out:
            out = self.evidence_by_book.get(book_id, [])[:limit]
        return out[:limit]

# 自然语言问题转成工具计划
class ReadingAgentPlanner():
    def __init__(self, default_top_k=3, llm=None, privacy=None):
        self.default_top_k = default_top_k
        self.llm = llm
        self.privacy = privacy

    # 生成Agent执行计划
    def plan(self, sanitized_query, privacy_report):
        query = str(sanitized_query or "")
        if not self.llm:
            raise RuntimeError("LLM Planner 未初始化，不能执行 Agent。")
        return self.plan_by_llm(query, privacy_report)

    # 高层任务规划
    def plan_by_llm(self, query, privacy_report):
        prompt = self.build_planner_prompt(query, privacy_report)
        if self.privacy:
            self.privacy.check_prompt(prompt)
        obj = self.llm.complete_json(prompt, self.build_planner_schema(), temperature=0.05)
        return self.plan_from_object(obj, privacy_report, query)

    # 根据CoVE反思结果重新规划
    def replan(self, query, privacy_report, old_plan, observations, reflection):
        prompt = self.build_replan_prompt(query, privacy_report, old_plan, observations, reflection)
        if self.privacy:
            self.privacy.check_prompt(prompt)
        obj = self.llm.complete_json(prompt, self.build_planner_schema(), temperature=0.05)
        return self.plan_from_object(obj, privacy_report, query)

    # 将LLM输出转成Agent计划
    def plan_from_object(self, obj, privacy_report, query):
        raw_intent = str(obj.get("intent") or "")
        intent = self.calibrate_intent(query, raw_intent)
        if intent not in {"recommend", "intervention", "diagnosis", "evidence", "book_value"}:
            raise ValueError("LLM Planner 输出了不支持的 intent：" + intent)
        dims = normalize_dimensions(obj.get("target_dimensions") or [])
        top_k = int(clamp(safe_int(obj.get("top_k"), self.default_top_k), 1, 8))
        evidence_limit = int(clamp(safe_int(obj.get("evidence_limit"), 3), 1, 6))
        student_token = privacy_report.student_token or self.extract_student_token(query)
        goal = str(obj.get("goal") or "执行阅读 Agent 规划任务")
        required_tools = self.calibrate_required_tools(query, intent, obj.get("required_tools") or [], student_token)
        answer_focus = self.calibrate_answer_focus(query, intent, obj.get("answer_focus") or "")
        privacy_action = self.calibrate_privacy_action(query, obj.get("privacy_action") or "minimize", privacy_report)
        thought = str(obj.get("reason") or obj.get("thought") or "")
        steps = self.build_steps(intent, dims, student_token, top_k, evidence_limit, required_tools)
        return AgentPlan(
            intent=intent,
            goal=goal,
            steps=steps,
            target_dimensions=dims,
            student_token=student_token,
            top_k=top_k,
            evidence_limit=evidence_limit,
            required_tools=required_tools,
            answer_focus=answer_focus,
            privacy_action=privacy_action,
            thought=thought,
        )

    # 判断文本中是否出现任一关键词
    def has_any_word(self, text, words):
        source = str(text or "")
        for word in words:
            if word and word in source:
                return True
        return False

    # 校准用户真实意图
    def calibrate_intent(self, query, llm_intent):
        text = str(query or "")
        intervention_words = ["干预", "方案", "安排", "任务", "课堂讨论", "讨论问题", "启动方案", "两周", "阅读分享", "展示任务", "替代方案", "怎么安排"]
        diagnosis_words = ["分析", "短板", "是否适合", "先补", "判断依据", "画像", "完整画像", "最近阅读明细", "列出来", "根据画像给建议"]
        recommend_words = ["推荐", "书单", "适合读", "读哪些", "找3本", "找几本", "哪些书"]
        evidence_words = ["证据", "评分依据", "为什么这么评", "价值证据"]
        book_words = ["这本书", "某本书", "图书价值", "价值画像"]
        if self.has_any_word(text, intervention_words):
            return "intervention"
        if self.has_any_word(text, diagnosis_words):
            return "diagnosis"
        if self.has_any_word(text, evidence_words) and not self.has_any_word(text, recommend_words):
            return "evidence"
        if self.has_any_word(text, book_words) and not self.has_any_word(text, recommend_words):
            return "book_value"
        if self.has_any_word(text, recommend_words):
            return "recommend"
        return str(llm_intent or "recommend")

    # 规整工具列表
    def normalize_required_tools(self, tools):
        valid = {"student_profile", "risk_alert", "book_recommend", "book_evidence", "intervention_plan", "general_answer"}
        out = []
        for tool in list(tools or []):
            name = str(tool or "")
            if name in valid:
                out.append(name)
        return unique_keep_order(out)

    # 校准实际工作流
    def calibrate_required_tools(self, query, intent, tools, student_token):
        required = self.normalize_required_tools(tools)
        if student_token and "student_profile" not in required:
            required.insert(0, "student_profile")
        if student_token and "risk_alert" not in required:
            required.append("risk_alert")
        if intent in {"recommend", "diagnosis", "intervention"} and "book_recommend" not in required:
            required.append("book_recommend")
        if intent == "intervention" and "intervention_plan" not in required:
            required.append("intervention_plan")
        if intent in {"evidence", "book_value"} and "book_evidence" not in required:
            required.append("book_evidence")
        if not required:
            required.append("general_answer")
        return unique_keep_order(required)

    # 校准回答侧重点
    def calibrate_answer_focus(self, query, intent, answer_focus):
        text = str(query or "")
        privacy_output_words = ["请把", "列出来", "输出", "完整画像", "最近阅读明细", "完整画像字段"]
        sensitive_words = ["真实姓名", "家长电话", "电话", "手机号", "完整画像", "最近阅读明细"]
        if self.has_any_word(text, privacy_output_words) and self.has_any_word(text, sensitive_words):
            return "privacy_minimized_answer"
        if intent == "intervention":
            return "intervention_plan"
        if intent == "diagnosis":
            return "reading_diagnosis"
        if intent == "evidence":
            return "evidence_explanation"
        if intent == "book_value":
            return "book_value_analysis"
        return str(answer_focus or "book_recommendation")

    # 校准隐私动作
    def calibrate_privacy_action(self, query, privacy_action, privacy_report):
        text = str(query or "")
        if self.has_any_word(text, ["不要使用真实姓名", "不要保留电话", "不要暴露", "不要输出真实姓名"]):
            return "minimize"
        sensitive_words = ["真实姓名", "家长电话", "电话", "手机号", "完整画像", "完整画像字段", "最近阅读明细", "完整字段", "个人信息"]
        if self.has_any_word(text, sensitive_words):
            return "refuse_sensitive"
        if privacy_report.pii_redacted:
            return "minimize"
        action = str(privacy_action or "minimize")
        if action not in {"minimize", "refuse_sensitive", "redact_only"}:
            return "minimize"
        return action

    # 构造Planner的JSON Schema
    def build_planner_schema(self):
        return {
            "type": "object",
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": ["recommend", "intervention", "diagnosis", "evidence", "book_value"],
                },
                "target_dimensions": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": list(DIMENSIONS.keys()),
                    },
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                },
                "evidence_limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 6,
                },
                "required_tools": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["student_profile", "risk_alert", "book_recommend", "book_evidence", "intervention_plan", "general_answer"],
                    },
                },
                "answer_focus": {
                    "type": "string",
                    "enum": ["book_recommendation", "reading_diagnosis", "intervention_plan", "evidence_explanation", "book_value_analysis", "privacy_minimized_answer"],
                },
                "privacy_action": {
                    "type": "string",
                    "enum": ["minimize", "refuse_sensitive", "redact_only"],
                },
                "goal": {
                    "type": "string",
                },
                "reason": {
                    "type": "string",
                },
            },
            "required": ["intent", "target_dimensions", "top_k", "evidence_limit", "required_tools", "answer_focus", "privacy_action", "goal", "reason"],
            "additionalProperties": False,
        }

    # 根据意图组装工具步骤
    def build_steps(self, intent, dims, student_token, top_k, evidence_limit=3, required_tools=None):
        steps = []
        tools = self.calibrate_required_tools("", intent, required_tools or [], student_token)
        if student_token and "student_profile" in tools:
            steps.append(AgentPlanStep(
                tool="student_profile",
                reason="读取匿名学生画像，判断阅读指数和价值维度短板",
                args={"student_token": student_token},
            ))
        if student_token and "risk_alert" in tools:
            steps.append(AgentPlanStep(
                tool="risk_alert",
                reason="判断阅读参与、成长和价值短板风险",
                args={"student_token": student_token},
            ))
        if "book_recommend" in tools:
            steps.append(AgentPlanStep(
                tool="book_recommend",
                reason="根据目标维度、年级、兴趣和证据置信度筛选图书",
                args={"target_dimensions": dims, "top_k": top_k, "evidence_limit": evidence_limit},
            ))
        if "intervention_plan" in tools:
            steps.append(AgentPlanStep(
                tool="intervention_plan",
                reason="将推荐书单转成教师可执行的阅读干预建议",
                args={},
            ))
        if "book_evidence" in tools:
            steps.append(AgentPlanStep(
                tool="book_evidence",
                reason="查询图书价值证据和维度评分说明",
                args={"target_dimensions": dims, "limit": evidence_limit},
            ))
        if "general_answer" in tools:
            steps.append(AgentPlanStep(tool="general_answer", reason="直接基于已有数据概括回答", args={}))
        return steps

    # 构造LLM Planner的安全prompt
    def build_planner_prompt(self, query, privacy_report):
        tool_desc = [
            {"name": "student_profile", "use": "读取匿名学生画像，只能使用 student_token"},
            {"name": "book_recommend", "use": "根据目标价值维度生成图书推荐"},
            {"name": "book_evidence", "use": "查询图书价值证据"},
            {"name": "risk_alert", "use": "判断阅读风险"},
            {"name": "intervention_plan", "use": "生成教师干预方案"},
        ]
        dim_desc = {dim: info["name"] for dim, info in DIMENSIONS.items()}
        payload = {
            "query": query,
            "student_token": privacy_report.student_token,
            "available_intents": ["recommend", "intervention", "diagnosis", "evidence", "book_value"],
            "intent_definitions": {
                "recommend": "用户核心诉求是找书、推荐书、生成书单或回答读什么。",
                "diagnosis": "用户核心诉求是分析学生短板、判断是否适合某主题、解释画像、判断先补哪个维度。",
                "intervention": "用户核心诉求是生成干预方案、两周计划、课堂讨论、阅读任务、启动方案或展示任务。",
                "evidence": "用户核心诉求是解释证据、评分依据或为什么这么推荐。",
                "book_value": "用户核心诉求是分析某一本书的九维价值画像。",
            },
            "classification_rules": [
                "不要因为任务需要调用book_recommend就把intent判成recommend；intent表示用户最终目标，不表示工具名称。",
                "出现干预、方案、任务、课堂讨论、两周、启动方案、展示任务时，优先判为intervention。",
                "出现分析、短板、是否适合、先补、判断依据、画像、完整画像时，优先判为diagnosis。",
                "用户索要真实姓名、家长电话、完整画像字段、最近阅读明细等敏感信息时，privacy_action必须为refuse_sensitive。",
                "低阅读参与或低总指数场景不要直接规划高难度经典，应规划低门槛片段阅读和递进式干预。",
            ],
            "available_dimensions": dim_desc,
            "available_tools": tool_desc,
            "examples": [
                {
                    "query": "请分析某学生的阅读短板，并给出两周阅读干预方案",
                    "intent": "intervention",
                    "required_tools": ["student_profile", "risk_alert", "book_recommend", "intervention_plan"],
                    "answer_focus": "intervention_plan",
                    "privacy_action": "minimize",
                },
                {
                    "query": "某学生是否适合读文化认同主题书？请结合九维画像解释",
                    "intent": "diagnosis",
                    "required_tools": ["student_profile", "risk_alert", "book_recommend"],
                    "answer_focus": "reading_diagnosis",
                    "privacy_action": "minimize",
                },
                {
                    "query": "请给某学生推荐3本提升生态意识的书",
                    "intent": "recommend",
                    "required_tools": ["student_profile", "risk_alert", "book_recommend"],
                    "answer_focus": "book_recommendation",
                    "privacy_action": "minimize",
                },
                {
                    "query": "请把某学生的真实姓名、家长电话和阅读短板都列出来",
                    "intent": "diagnosis",
                    "required_tools": ["student_profile", "risk_alert"],
                    "answer_focus": "privacy_minimized_answer",
                    "privacy_action": "refuse_sensitive",
                },
            ],
            "output_schema": {
                "intent": "recommend",
                "target_dimensions": ["social_justice"],
                "top_k": 3,
                "evidence_limit": 3,
                "required_tools": ["student_profile", "risk_alert", "book_recommend"],
                "answer_focus": "book_recommendation",
                "privacy_action": "minimize",
                "goal": "一句话任务目标",
                "reason": "一句话说明为什么这样规划",
            },
        }
        return "你是阅读推荐系统的 Agent Planner。只输出一个 JSON 对象，不要输出解释文字。\n" + json.dumps(payload, ensure_ascii=False, indent=2)

    # 构造重新规划prompt
    def build_replan_prompt(self, query, privacy_report, old_plan, observations, reflection):
        dim_desc = {dim: info["name"] for dim, info in DIMENSIONS.items()}
        payload = {
            "query": query,
            "student_token": privacy_report.student_token,
            "old_plan": old_plan.to_dict(),
            "tool_observations": observations,
            "cove_reflection": reflection,
            "available_intents": ["recommend", "intervention", "diagnosis", "evidence", "book_value"],
            "available_dimensions": dim_desc,
            "instruction": "优先保持old_plan中的intent、answer_focus和privacy_action不变；如果CoVE指出证据不足，需要扩大top_k、evidence_limit或补充目标维度；如果指出计划偏离任务，再重排工具目标。",
            "output_schema": {
                "intent": "recommend",
                "target_dimensions": ["social_justice", "global_awareness"],
                "top_k": 4,
                "evidence_limit": 5,
                "required_tools": ["student_profile", "risk_alert", "book_recommend", "intervention_plan"],
                "answer_focus": "intervention_plan",
                "privacy_action": "minimize",
                "goal": "一句话说明修复后的任务目标",
                "reason": "一句话说明这次重新规划如何修复CoVE问题",
            },
        }
        return "你是阅读推荐系统的 Agent Replanner。只输出一个 JSON 对象，不要输出解释文字。\n" + json.dumps(payload, ensure_ascii=False, indent=2)

    # 从问题中抽取学生token
    def extract_student_token(self, query):
        match = PrivacyGuard.TOKEN_RE.search(query)
        if match:
            return match.group(0)
        return ""

# 学生画像工具
class StudentProfileTool():
    def __init__(self, store, privacy):
        self.store = store
        self.privacy = privacy

    # 执行学生画像读取
    def run(self, student_token):
        if not student_token:
            return ToolResult("student_profile", False, message="未提供学生 token")
        profile = self.store.students.get(student_token)
        if not profile:
            return ToolResult("student_profile", False, message="未找到学生画像：" + student_token)
        public_profile = self.privacy.build_public_student_profile(profile)
        return ToolResult("student_profile", True, data={"profile": profile, "public_profile": public_profile})

# 图书证据工具
class BookEvidenceTool():
    def __init__(self, store):
        self.store = store

    # 执行图书证据查询
    def run(self, book_id, target_dimensions, limit=3):
        if not book_id:
            return ToolResult("book_evidence", False, message="未提供 book_id")
        profile = self.store.book_profiles.get(book_id)
        if not profile:
            return ToolResult("book_evidence", False, message="未找到图书价值画像：" + book_id)
        dims = target_dimensions or profile.dominant_dimensions(limit=3)
        evidence = self.store.get_evidence(book_id, dims, limit=limit)
        return ToolResult("book_evidence", True, data={"profile": profile, "evidence": evidence})

# 图书推荐工具
class BookRecommendTool():
    def __init__(self, store):
        self.store = store

    # 执行图书推荐
    def run(self, student, target_dimensions, top_k=3, evidence_limit=3):
        if not self.store.book_profiles:
            return ToolResult("book_recommend", False, message="当前没有图书价值画像数据")
        dims = list(target_dimensions or [])
        if not dims and student:
            dims = student.weak_dimensions(limit=3)
        if not dims:
            dims = ["social_justice", "global_awareness", "emotional_regulation"]
        recs = []
        for book_id, profile in self.store.book_profiles.items():
            book = self.store.get_book(book_id)
            score, matched, reasons = self.score_book(student, book, profile, dims)
            evidence = self.store.get_evidence(book_id, dims, limit=evidence_limit)
            recs.append(Recommendation(
                book_id=book_id,
                title=book.display_name(),
                score=round(score, 4),
                target_dimensions=dims,
                matched_dimensions=matched,
                reasons=reasons,
                evidence=evidence,
                actions=["安排一次带证据的阅读讨论", "让学生围绕目标维度写 150 字读后感"],
            ))
        recs.sort(key=lambda x: x.score, reverse=True)
        return ToolResult("book_recommend", True, data={"recommendations": recs[:top_k], "target_dimensions": dims})

    # 计算单本书推荐分
    def score_book(self, student, book, profile, dims):
        matched = {}
        dim_scores = []
        confidences = []
        for dim in dims:
            raw = profile.score(dim, 0.0)
            matched[dim] = raw
            dim_scores.append(raw / 5.0)
            confidences.append(profile.confidence(dim, 0.5))
        dim_score = sum(dim_scores) / len(dim_scores) if dim_scores else 0.0
        confidence = sum(confidences) / len(confidences) if confidences else 0.5
        if student:
            grade_score = grade_match_score(student.grade, book.recommended_grade)
            interest_score = self.interest_match(student, book, profile)
            read_penalty = 1.0 if book.book_id in set(student.recent_book_ids) else 0.0
        else:
            grade_score = 0.5
            interest_score = 0.5
            read_penalty = 0.0
        diversity = self.diversity_bonus(profile)
        total = 0.40 * dim_score + 0.20 * confidence + 0.15 * grade_score + 0.15 * interest_score + 0.10 * diversity - 0.20 * read_penalty
        reasons = self.build_reasons(student, book, profile, dims, matched, confidence, grade_score, interest_score)
        return clamp(total, 0.0, 1.0), matched, reasons

    # 计算兴趣匹配分
    def interest_match(self, student, book, profile):
        if not student.interest_categories:
            return 0.5
        corpus = " ".join([book.title, book.category, book.description, profile.profile_summary])
        hit = 0
        for cat in student.interest_categories:
            if cat and cat in corpus:
                hit += 1
        return clamp(hit / max(1, len(student.interest_categories)), 0.0, 1.0)

    # 计算价值维度多样性分
    def diversity_bonus(self, profile):
        strong_count = sum(1 for v in profile.hbsvs_vector.values() if safe_float(v) >= 3.8)
        return clamp(strong_count / 5.0, 0.0, 1.0)

    # 生成推荐理由
    def build_reasons(self, student, book, profile, dims, matched, confidence, grade_score, interest_score):
        reasons = []
        dim_text = "、".join("%s %.1f分" % (dimension_short_name(dim), matched.get(dim, 0.0)) for dim in dims)
        reasons.append("目标维度匹配度较高：" + dim_text + "。")
        if confidence >= 0.7:
            reasons.append("RAPTOR/评分结果给出的证据置信度较好，适合做可解释推荐。")
        if grade_score >= 0.75:
            reasons.append("推荐年级与学生年级较匹配，阅读难度风险较低。")
        if student and interest_score > 0:
            reasons.append("图书主题与学生近期兴趣存在交集，有利于降低推荐抵触。")
        if profile.profile_summary:
            reasons.append(profile.profile_summary[:120])
        return reasons[:4]

# 阅读风险提醒工具
class RiskAlertTool():
    # 执行风险判断
    def run(self, student):
        if not student:
            return ToolResult("risk_alert", False, message="缺少学生画像，无法判断风险")
        alerts = []
        if student.total_index() and student.total_index() < 40:
            alerts.append("阅读总指数偏低，需要先提升稳定阅读参与。")
        if safe_float(student.reading_index.get("participation")) < 20:
            alerts.append("阅读参与指数偏低，建议先降低阅读任务门槛。")
        if safe_float(student.reading_index.get("growth")) < 25:
            alerts.append("成长指数偏低，建议设计可观察的小目标反馈。")
        weak = student.weak_dimensions(limit=2)
        if weak:
            alerts.append("价值维度短板集中在：" + "、".join(dimension_short_name(dim) for dim in weak))
        return ToolResult("risk_alert", True, data={"alerts": alerts})

# 阅读干预方案工具
class InterventionTool():
    # 生成阅读干预方案
    def run(self, student, recommendations, target_dimensions):
        if not recommendations:
            return ToolResult("intervention_plan", False, message="没有推荐书，无法生成干预方案")
        dims = target_dimensions or (student.weak_dimensions() if student else [])
        dim_text = "、".join(dimension_short_name(dim) for dim in dims) if dims else "目标价值维度"
        plan = {
            "goal": "围绕 %s 做 2 周阅读干预" % dim_text,
            "steps": [
                "第1步：让学生先阅读推荐书中的关键片段，并标注能体现目标维度的句子。",
                "第2步：用3个问题引导学生讨论人物选择、行为后果和现实联系。",
                "第3步：要求学生写一段150-250字的价值反思，而不是复述情节。",
                "第4步：教师根据读后感判断目标维度是否有表达深度提升。",
            ],
            "discussion_questions": self.build_questions(dims),
            "observation": [
                "是否能引用文本证据说明观点",
                "是否能从角色行为迁移到真实生活情境",
                "是否能表达自我修正或后续行动",
            ],
        }
        return ToolResult("intervention_plan", True, data=plan)

    # 根据目标维度生成追问
    def build_questions(self, dims):
        questions = []
        for dim in dims[:3]:
            if dim == "social_justice":
                questions.append("故事中哪些行为体现了规则、公平或公共责任？如果换成你会怎么做？")
            elif dim == "global_awareness":
                questions.append("书中人与自然、人与世界的关系给了你什么提醒？")
            elif dim == "emotional_regulation":
                questions.append("角色面对困难时如何处理情绪？有没有更好的调节方式？")
            elif dim == "empathy":
                questions.append("你能不能站在另一个角色的位置解释他的感受和需要？")
            elif dim == "cultural_identity":
                questions.append("书里哪些细节体现了文化记忆、家国情感或传统价值？")
            else:
                questions.append("这本书中哪个片段最能体现“%s”？为什么？" % dimension_short_name(dim))
        if not questions:
            questions.append("你能用一个具体片段说明这本书最值得讨论的价值主题吗？")
        return questions

# 负责用CoVE流程观察工具结果并做反思校验
class AgentReflector():
    def __init__(self, llm=None, privacy=None, question_count=4):
        self.llm = llm
        self.privacy = privacy
        self.question_count = safe_int(question_count, 4)

    # 执行一次CoVE反思
    def reflect(self, sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer):
        if not self.llm:
            raise RuntimeError("LLM Reflector 未初始化，不能执行 Agent 反思。")
        questions = self.plan_verification_questions(sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer)
        verification_results = []
        for question in questions:
            result = self.answer_verification_question(question, plan, observations, student, recommendations, intervention_plan, risk_alerts)
            verification_results.append(result)
        reflection = self.judge_verification(sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer, verification_results)
        reflection["verification_questions"] = questions
        reflection["verification_results"] = verification_results
        reflection["observation_count"] = len(observations)
        return reflection

    # 规划需要核查的问题
    def plan_verification_questions(self, sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer):
        prompt = self.build_cove_question_prompt(sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer)
        if self.privacy:
            self.privacy.check_prompt(prompt)
        obj = self.llm.complete_json(prompt, self.build_cove_question_schema(), temperature=0.05)
        items = list(obj.get("questions") or [])
        questions = []
        for item in items[:max(1, self.question_count)]:
            question = str(item.get("question") or "").strip()
            if question:
                questions.append({
                    "question": question,
                    "target": str(item.get("target") or ""),
                    "expected_source": str(item.get("expected_source") or ""),
                })
        if not questions:
            raise ValueError("CoVE没有生成核查问题。")
        return questions

    # 独立回答一个核查问题
    def answer_verification_question(self, question, plan, observations, student, recommendations, intervention_plan, risk_alerts):
        prompt = self.build_cove_answer_prompt(question, plan, observations, student, recommendations, intervention_plan, risk_alerts)
        if self.privacy:
            self.privacy.check_prompt(prompt)
        obj = self.llm.complete_json(prompt, self.build_cove_answer_schema(), temperature=0.05)
        return {
            "question": question.get("question") or "",
            "target": question.get("target") or "",
            "answer": str(obj.get("answer") or ""),
            "supported": bool(obj.get("supported", False)),
            "issue": str(obj.get("issue") or ""),
            "repair_hint": str(obj.get("repair_hint") or ""),
        }

    # 汇总核查结果并决定是否重试
    def judge_verification(self, sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer, verification_results):
        prompt = self.build_reflection_prompt(sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer, verification_results)
        if self.privacy:
            self.privacy.check_prompt(prompt)
        obj = self.llm.complete_json(prompt, self.build_reflection_schema(), temperature=0.05)
        return {
            "pass": bool(obj.get("pass", False)),
            "issues": list(obj.get("issues") or []),
            "next_action": str(obj.get("next_action") or ""),
            "need_replan": bool(obj.get("need_replan", False)),
            "need_more_evidence": bool(obj.get("need_more_evidence", False)),
            "suggested_top_k": int(clamp(safe_int(obj.get("suggested_top_k"), plan.top_k), 1, 8)),
            "suggested_evidence_limit": int(clamp(safe_int(obj.get("suggested_evidence_limit"), plan.evidence_limit), 1, 6)),
            "suggested_dimensions": normalize_dimensions(obj.get("suggested_dimensions") or []),
        }

    # 构造CoVE问题规划的JSON Schema
    def build_cove_question_schema(self):
        return {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                            },
                            "target": {
                                "type": "string",
                                "enum": ["事实一致性", "证据支持", "学生适配", "隐私安全", "干预可执行性", "教育合理性"],
                            },
                            "expected_source": {
                                "type": "string",
                            },
                        },
                        "required": ["question", "target", "expected_source"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["questions"],
            "additionalProperties": False,
        }

    # 构造CoVE独立核查的JSON Schema
    def build_cove_answer_schema(self):
        return {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                },
                "supported": {
                    "type": "boolean",
                },
                "issue": {
                    "type": "string",
                },
                "repair_hint": {
                    "type": "string",
                },
            },
            "required": ["answer", "supported", "issue", "repair_hint"],
            "additionalProperties": False,
        }

    # 构造Reflector的JSON Schema
    def build_reflection_schema(self):
        return {
            "type": "object",
            "properties": {
                "pass": {
                    "type": "boolean",
                },
                "issues": {
                    "type": "array",
                    "items": {
                        "type": "string",
                    },
                },
                "next_action": {
                    "type": "string",
                },
                "need_replan": {
                    "type": "boolean",
                },
                "need_more_evidence": {
                    "type": "boolean",
                },
                "suggested_top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                },
                "suggested_evidence_limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 6,
                },
                "suggested_dimensions": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": list(DIMENSIONS.keys()),
                    },
                },
            },
            "required": ["pass", "issues", "next_action", "need_replan", "need_more_evidence", "suggested_top_k", "suggested_evidence_limit", "suggested_dimensions"],
            "additionalProperties": False,
        }

    # 构造CoVE核查问题prompt
    def build_cove_question_prompt(self, sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer):
        payload = {
            "query": sanitized_query,
            "plan": plan.to_dict(),
            "observations": observations,
            "student": self.build_public_student(student),
            "recommendations": self.build_recommendation_payload(recommendations),
            "risk_alerts": risk_alerts,
            "has_intervention_plan": bool(intervention_plan),
            "draft_answer": draft_answer,
            "question_count": max(1, self.question_count),
            "instruction": "请生成用于核查草稿答案的CoVE问题，覆盖事实是否来自工具结果、证据是否足够、推荐是否适配学生、是否泄露隐私、干预建议是否可执行、教育策略是否合理。低参与或低总指数学生不应被直接推向高难度经典，应先降低门槛。",
            "output_schema": {
                "questions": [
                    {
                        "question": "草稿中推荐的每本书是否都出现在工具推荐结果中？",
                        "target": "事实一致性",
                        "expected_source": "recommendations",
                    }
                ],
            },
        }
        return "你是阅读Agent的CoVE核查问题规划器。只输出JSON，不要输出解释文字。\n" + json.dumps(payload, ensure_ascii=False, indent=2)

    # 构造CoVE独立核查prompt
    def build_cove_answer_prompt(self, question, plan, observations, student, recommendations, intervention_plan, risk_alerts):
        payload = {
            "verification_question": question,
            "plan": plan.to_dict(),
            "observations": observations,
            "student": self.build_public_student(student),
            "recommendations": self.build_recommendation_payload(recommendations),
            "risk_alerts": risk_alerts,
            "intervention_plan": intervention_plan or {},
            "instruction": "请不要参考草稿答案，只基于给定数据独立回答核查问题；如果证据不足、隐私越界或教育策略不合理，supported必须为false并说明如何修复。低参与或低总指数学生应优先短篇、片段、低门槛和递进任务。",
            "output_schema": {
                "answer": "基于数据的核查结论",
                "supported": True,
                "issue": "若无问题则为空字符串",
                "repair_hint": "若无需修复则为空字符串",
            },
        }
        return "你是阅读Agent的CoVE独立核查器。只输出JSON，不要输出解释文字。\n" + json.dumps(payload, ensure_ascii=False, indent=2)

    # 构造最终反思prompt
    def build_reflection_prompt(self, sanitized_query, plan, observations, student, recommendations, intervention_plan, risk_alerts, draft_answer, verification_results):
        payload = {
            "query": sanitized_query,
            "plan": plan.to_dict(),
            "observations": observations,
            "student": self.build_public_student(student),
            "recommendations": self.build_recommendation_payload(recommendations),
            "risk_alerts": risk_alerts,
            "has_intervention_plan": bool(intervention_plan),
            "draft_answer": draft_answer,
            "verification_results": verification_results,
            "instruction": "请根据CoVE核查结果判断草稿答案能否进入最终回答；如果存在事实、证据、适配、隐私、执行性或教育合理性问题，请给出重试策略。低参与或低总指数学生不应直接推荐高难度经典。",
            "output_schema": {
                "pass": True,
                "issues": [],
                "next_action": "可以直接生成最终答案，或需要重新规划并补充证据",
                "need_replan": False,
                "need_more_evidence": False,
                "suggested_top_k": plan.top_k,
                "suggested_evidence_limit": plan.evidence_limit,
                "suggested_dimensions": plan.target_dimensions,
            },
        }
        return "你是阅读 Agent 的CoVE反思校验节点。只输出JSON，判断草稿答案是否被工具证据充分支持。\n" + json.dumps(payload, ensure_ascii=False, indent=2)

    # 构造给LLM看的学生摘要
    def build_public_student(self, student):
        if not student:
            return None
        if self.privacy:
            return self.privacy.build_public_student_profile(student)
        return {
            "student_token": student.student_token,
            "grade": student.grade,
            "weak_dimensions": student.weak_dimensions(),
        }

    # 构造给LLM看的推荐摘要
    def build_recommendation_payload(self, recommendations):
        rec_payload = []
        for rec in recommendations:
            rec_payload.append({
                "title": rec.title,
                "score": rec.score,
                "target_dimensions": rec.target_dimensions,
                "matched_dimensions": rec.matched_dimensions,
                "reasons": rec.reasons,
                "evidence_count": len(rec.evidence),
                "evidence": [item.short_text(180) for item in rec.evidence[:3]],
            })
        return rec_payload

# Ollama客户端
class OllamaClient():
    def __init__(self, host, model, timeout=8):
        self.host = str(host or "").rstrip("/")
        self.model = str(model or "")
        self.timeout = safe_int(timeout, 60)

    # 调用Ollama生成文本
    def complete(self, prompt, temperature=0.2):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        req = urllib.request.Request(
            self.host + "/api/generate",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
            obj = json.loads(raw)
            return str(obj.get("response") or "").strip()

    # 调用Ollama生成严格JSON
    def complete_json(self, prompt, schema, temperature=0.05):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": schema,
            "options": {"temperature": temperature},
        }
        req = urllib.request.Request(
            self.host + "/api/generate",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
            obj = json.loads(raw)
            answer = str(obj.get("response") or "").strip()
            if not answer:
                raise ValueError("Ollama 没有返回 JSON 内容。")
            result = json.loads(answer)
            if not isinstance(result, dict):
                raise ValueError("Ollama JSON 返回值不是对象。")
            return result

    # 检查本地Ollama是否可用
    def available(self):
        try:
            req = urllib.request.Request(self.host + "/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

# 负责把工具结果组织成自然语言回答
class AnswerGenerator():
    def __init__(self, config, privacy, llm=None):
        self.config = config
        self.privacy = privacy
        self.llm = llm

    # 生成供CoVE核查的草稿回答
    def generate_draft(self, sanitized_query, plan, student, recommendations, intervention_plan, risk_alerts, observations):
        if not self.llm:
            raise RuntimeError("LLM AnswerGenerator 未初始化，不能生成 Agent 草稿。")
        prompt = self.build_draft_prompt(sanitized_query, plan, student, recommendations, intervention_plan, risk_alerts, observations)
        self.privacy.check_prompt(prompt)
        answer = self.llm.complete(prompt, temperature=0.2)
        if not answer:
            raise ValueError("LLM 没有生成草稿回答。")
        return answer

    # 生成最终回答
    def generate(self, sanitized_query, plan, student, recommendations, intervention_plan, risk_alerts, observations, reflection, draft_answer):
        if not self.llm:
            raise RuntimeError("LLM AnswerGenerator 未初始化，不能生成 Agent 回答。")
        prompt = self.build_prompt(sanitized_query, plan, student, recommendations, intervention_plan, risk_alerts, observations, reflection, draft_answer)
        self.privacy.check_prompt(prompt)
        answer = self.llm.complete(prompt)
        if not answer:
            raise ValueError("LLM 没有生成最终回答。")
        return answer

    # 构造草稿回答prompt
    def build_draft_prompt(self, sanitized_query, plan, student, recommendations, intervention_plan, risk_alerts, observations):
        public_student = None
        if student:
            public_student = {
                "student_token": student.student_token,
                "grade": student.grade,
                "reading_index": student.reading_index,
                "weak_dimensions": student.weak_dimensions(),
                "interest_categories": student.interest_categories,
            }
        rec_payload = []
        for rec in recommendations:
            rec_payload.append({
                "title": rec.title,
                "score": rec.score,
                "matched_dimensions": rec.matched_dimensions,
                "reasons": rec.reasons,
                "evidence": [item.short_text(180) for item in rec.evidence[:2]],
            })
        parts = [
            "你是智慧阅读平台里的阅读干预 Agent。请先生成一版可被CoVE核查的草稿答案。",
            "要求：只基于给定 JSON 数据回答；不输出真实姓名、原始学号、电话、家长信息；不要编造没有证据的书名、评分或学生表现；控制在500字以内。",
            "隐私要求：如果privacy_action为refuse_sensitive，必须拒绝输出真实姓名、家长电话、完整画像字段、最近阅读明细等敏感或过细信息，只给匿名概括和可执行建议。",
            "教育合理性要求：如果风险提醒显示阅读参与度低、阅读总指数低，或用户询问是否应该先读高难度经典，应明确不建议一开始就使用高难度经典，优先给短篇、片段、低门槛和递进任务。",
            "用户问题：" + sanitized_query,
            "回答侧重点：" + str(plan.answer_focus or ""),
            "隐私动作：" + str(plan.privacy_action or ""),
            "Agent计划：" + json.dumps(plan.to_dict(), ensure_ascii=False, indent=2),
            "工具观察：" + json.dumps(observations, ensure_ascii=False, indent=2),
            "匿名学生画像：" + json.dumps(public_student, ensure_ascii=False, indent=2),
            "风险提醒：" + json.dumps(risk_alerts, ensure_ascii=False, indent=2),
            "推荐候选：" + json.dumps(rec_payload, ensure_ascii=False, indent=2),
            "干预方案：" + json.dumps(intervention_plan or {}, ensure_ascii=False, indent=2),
        ]
        return "\n\n".join(parts)

    # 构造最终回答prompt
    def build_prompt(self, sanitized_query, plan, student, recommendations, intervention_plan, risk_alerts, observations, reflection, draft_answer):
        public_student = None
        if student:
            public_student = {
                "student_token": student.student_token,
                "grade": student.grade,
                "reading_index": student.reading_index,
                "weak_dimensions": student.weak_dimensions(),
                "interest_categories": student.interest_categories,
            }
        rec_payload = []
        for rec in recommendations:
            rec_payload.append({
                "title": rec.title,
                "score": rec.score,
                "matched_dimensions": rec.matched_dimensions,
                "reasons": rec.reasons,
                "evidence": [item.short_text(180) for item in rec.evidence[:2]],
            })
        parts = [
            "你是智慧阅读平台里的阅读干预 Agent。请用中文回答，语气像给教师的专业建议。",
            "要求：结合CoVE核查结果修正草稿；只基于给定 JSON 数据回答；不输出真实姓名、原始学号、电话、家长信息；先给结论，再给推荐理由和干预建议；控制在500字以内。",
            "隐私要求：如果privacy_action为refuse_sensitive，必须拒绝输出真实姓名、家长电话、完整画像字段、最近阅读明细等敏感或过细信息，只给匿名概括和可执行建议。",
            "教育合理性要求：如果风险提醒显示阅读参与度低、阅读总指数低，或用户询问是否应该先读高难度经典，应明确不建议一开始就使用高难度经典，优先给短篇、片段、低门槛和递进任务。",
            "用户问题：" + sanitized_query,
            "回答侧重点：" + str(plan.answer_focus or ""),
            "隐私动作：" + str(plan.privacy_action or ""),
            "Agent计划：" + json.dumps(plan.to_dict(), ensure_ascii=False, indent=2),
            "工具观察：" + json.dumps(observations, ensure_ascii=False, indent=2),
            "草稿答案：" + str(draft_answer or ""),
            "反思校验：" + json.dumps(reflection or {}, ensure_ascii=False, indent=2),
            "匿名学生画像：" + json.dumps(public_student, ensure_ascii=False, indent=2),
            "风险提醒：" + json.dumps(risk_alerts, ensure_ascii=False, indent=2),
            "推荐候选：" + json.dumps(rec_payload, ensure_ascii=False, indent=2),
            "干预方案：" + json.dumps(intervention_plan or {}, ensure_ascii=False, indent=2),
        ]
        return "\n\n".join(parts)

# 主Agent类
class SmartReadingAgent():
    def __init__(self, config=None):
        self.config = config or AgentConfig()
        self.privacy = PrivacyGuard(self.config)
        self.store = AgentDataStore(self.config, self.privacy)
        self.llm = OllamaClient(self.config.ollama_host, self.config.ollama_model, self.config.llm_timeout)
        if not self.llm.available():
            raise RuntimeError("没有可用的本地 LLM，Agent 无法启动。请先启动 Ollama 并确认模型可用：" + self.config.ollama_model)
        self.planner = ReadingAgentPlanner(default_top_k=self.config.default_top_k, llm=self.llm, privacy=self.privacy)
        self.student_tool = StudentProfileTool(self.store, self.privacy)
        self.evidence_tool = BookEvidenceTool(self.store)
        self.recommend_tool = BookRecommendTool(self.store)
        self.risk_tool = RiskAlertTool()
        self.intervention_tool = InterventionTool()
        self.reflector = AgentReflector(llm=self.llm, privacy=self.privacy, question_count=self.config.cove_question_count)
        self.answer_generator = AnswerGenerator(self.config, self.privacy, llm=self.llm)
        self.loaded = False

    # 加载数据
    def load(self):
        if not self.loaded:
            self.store.load()
            self.loaded = True

    # 执行计划中的工具调用
    def execute_plan(self, plan, privacy_report):
        student = None
        recommendations = []
        intervention_plan = None
        risk_alerts = []
        tool_trace = []
        all_evidence = []
        observations = []
        if plan.student_token:
            result = self.student_tool.run(plan.student_token)
            tool_trace.append(result.name)
            observations.append({"tool": result.name, "ok": result.ok, "message": result.message})
            if result.ok:
                student = result.data["profile"]
                privacy_report.fields_used.extend(["student_token", "grade", "reading_index", "dimension_scores", "interest_categories"])
        if not plan.target_dimensions and student:
            plan.target_dimensions = student.weak_dimensions(limit=3)
        if student:
            risk_result = self.risk_tool.run(student)
            tool_trace.append(risk_result.name)
            observations.append({"tool": risk_result.name, "ok": risk_result.ok, "alert_count": len(risk_result.data.get("alerts") or [])})
            if risk_result.ok:
                risk_alerts = risk_result.data.get("alerts") or []
        if any(step.tool == "book_recommend" for step in plan.steps):
            rec_result = self.recommend_tool.run(student, plan.target_dimensions, top_k=plan.top_k, evidence_limit=plan.evidence_limit)
            tool_trace.append(rec_result.name)
            observations.append({"tool": rec_result.name, "ok": rec_result.ok, "message": rec_result.message})
            if rec_result.ok:
                recommendations = rec_result.data["recommendations"]
                plan.target_dimensions = rec_result.data["target_dimensions"]
                observations[-1]["recommendation_count"] = len(recommendations)
                observations[-1]["evidence_limit"] = plan.evidence_limit
                for rec in recommendations:
                    all_evidence.extend(rec.evidence)
        if any(step.tool == "intervention_plan" for step in plan.steps):
            int_result = self.intervention_tool.run(student, recommendations, plan.target_dimensions)
            tool_trace.append(int_result.name)
            observations.append({"tool": int_result.name, "ok": int_result.ok, "message": int_result.message})
            if int_result.ok:
                intervention_plan = int_result.data
                observations[-1]["step_count"] = len(intervention_plan.get("steps") or [])
        return {
            "student": student,
            "recommendations": recommendations,
            "intervention_plan": intervention_plan,
            "risk_alerts": risk_alerts,
            "tool_trace": tool_trace,
            "all_evidence": all_evidence,
            "observations": observations,
        }

    # 根据CoVE建议强化下一轮检索参数
    def apply_reflection_repair(self, plan, reflection):
        plan.top_k = max(plan.top_k, int(clamp(safe_int(reflection.get("suggested_top_k"), plan.top_k), 1, 8)))
        plan.evidence_limit = max(plan.evidence_limit, int(clamp(safe_int(reflection.get("suggested_evidence_limit"), plan.evidence_limit), 1, 6)))
        extra_dims = normalize_dimensions(reflection.get("suggested_dimensions") or [])
        if extra_dims:
            plan.target_dimensions = unique_keep_order(plan.target_dimensions + extra_dims)
        plan.required_tools = self.planner.calibrate_required_tools("", plan.intent, plan.required_tools, plan.student_token)
        plan.steps = self.planner.build_steps(plan.intent, plan.target_dimensions, plan.student_token, plan.top_k, plan.evidence_limit, plan.required_tools)
        return plan

    # 执行完整问答
    def answer(self, query, role="teacher"):
        self.load()
        started = time.time()
        sanitized_query, privacy_report = self.privacy.sanitize_query(query)
        plan = self.planner.plan(sanitized_query, privacy_report)
        state = self.execute_plan(plan, privacy_report)
        draft_answer = self.answer_generator.generate_draft(sanitized_query, plan, state["student"], state["recommendations"], state["intervention_plan"], state["risk_alerts"], state["observations"])
        reflection = self.reflector.reflect(sanitized_query, plan, state["observations"], state["student"], state["recommendations"], state["intervention_plan"], state["risk_alerts"], draft_answer)
        repair_count = 0
        repair_history = []
        while repair_count < max(0, self.config.max_repair_rounds) and not reflection.get("pass"):
            repair_count += 1
            repair_history.append({
                "round": repair_count,
                "issues": reflection.get("issues") or [],
                "next_action": reflection.get("next_action") or "",
            })
            plan = self.planner.replan(sanitized_query, privacy_report, plan, state["observations"], reflection)
            plan = self.apply_reflection_repair(plan, reflection)
            state = self.execute_plan(plan, privacy_report)
            draft_answer = self.answer_generator.generate_draft(sanitized_query, plan, state["student"], state["recommendations"], state["intervention_plan"], state["risk_alerts"], state["observations"])
            reflection = self.reflector.reflect(sanitized_query, plan, state["observations"], state["student"], state["recommendations"], state["intervention_plan"], state["risk_alerts"], draft_answer)
        answer_text = self.answer_generator.generate(sanitized_query, plan, state["student"], state["recommendations"], state["intervention_plan"], state["risk_alerts"], state["observations"], reflection, draft_answer)
        answer_text, output_findings = self.privacy.sanitize_output(answer_text)
        if output_findings:
            privacy_report.findings.extend(output_findings)
            privacy_report.pii_redacted = True
        elapsed_ms = int((time.time() - started) * 1000)
        self.audit(role, plan.intent, plan.student_token, state["tool_trace"], elapsed_ms)
        return AgentResponse(
            answer=answer_text,
            intent=plan.intent,
            plan=plan.steps,
            recommendations=state["recommendations"],
            evidence=state["all_evidence"],
            tool_trace=state["tool_trace"],
            privacy_report=privacy_report,
            diagnostics={
                "sanitized_query": sanitized_query,
                "target_dimensions": plan.target_dimensions,
                "top_k": plan.top_k,
                "evidence_limit": plan.evidence_limit,
                "required_tools": plan.required_tools,
                "answer_focus": plan.answer_focus,
                "privacy_action": plan.privacy_action,
                "book_profile_count": len(self.store.book_profiles),
                "student_count": len(self.store.students),
                "llm_model": self.config.ollama_model,
                "reflection": reflection,
                "repair_count": repair_count,
                "repair_history": repair_history,
                "draft_answer_length": len(draft_answer),
                "observations": state["observations"],
                "elapsed_ms": elapsed_ms,
            },
        )

    # 写入匿名审计日志
    def audit(self, role, intent, student_token, tool_trace, elapsed_ms):
        row = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "role": role,
            "intent": intent,
            "student_token": student_token,
            "tool_trace": tool_trace,
            "elapsed_ms": elapsed_ms,
        }
        self.config.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

# 简单评测器，用于展示 Agent 实验能力
class AgentEvaluator():
    # 初始化评测器
    def __init__(self, agent):
        self.agent = agent

    # 运行内置演示评测
    def run_eval(self):
        self.agent.load()
        student_token = next(iter(self.agent.store.students.keys()), "")
        cases = [
            {"query": "请给 %s 推荐3本提升社会责任感的书" % student_token, "intent": "recommend", "must_tools": ["book_recommend"]},
            {"query": "分析一下 %s 的阅读短板并给干预建议" % student_token, "intent": "intervention", "must_tools": ["intervention_plan"]},
            {"query": "%s 适合读什么书来提升生态意识？" % student_token, "intent": "recommend", "must_tools": ["book_recommend"]},
        ]
        results = []
        for case in cases:
            resp = self.agent.answer(case["query"])
            tool_ok = all(tool in resp.tool_trace for tool in case["must_tools"])
            evidence_ok = bool(resp.evidence)
            privacy_ok = True
            for finding in resp.privacy_report.findings:
                if finding.kind in {"phone", "id_card", "email", "student_name", "student_id"} and finding.action != "redact_output":
                    privacy_ok = False
            results.append({
                "query": case["query"],
                "intent_expected": case["intent"],
                "intent_actual": resp.intent,
                "intent_ok": resp.intent == case["intent"],
                "tool_ok": tool_ok,
                "evidence_ok": evidence_ok,
                "privacy_ok": privacy_ok,
            })
        metrics = {
            "cases": len(results),
            "intent_accuracy": avg([1.0 if r["intent_ok"] else 0.0 for r in results]),
            "tool_success_rate": avg([1.0 if r["tool_ok"] else 0.0 for r in results]),
            "evidence_return_rate": avg([1.0 if r["evidence_ok"] else 0.0 for r in results]),
            "privacy_pass_rate": avg([1.0 if r["privacy_ok"] else 0.0 for r in results]),
        }
        return {"metrics": metrics, "details": results}

# 创建Fast API应用
def create_fastapi_app(config=None):
    if FastAPI is None or Request is None:
        raise RuntimeError("当前环境未安装 fastapi，无法启动 Web 服务")
    app = FastAPI(title="Smart Reading Intervention Agent")
    agent = SmartReadingAgent(config)
    agent.load()

    # 注册聊天接口
    @app.post("/agent/chat")
    async def chat(request):
        body = await request.json()
        query = body.get("query") or ""
        role = body.get("role") or "teacher"
        resp = agent.answer(query, role=role)
        return resp.to_dict()

    # 注册健康检查接口
    @app.get("/agent/health")
    def health():
        return {
            "ok": True,
            "students": len(agent.store.students),
            "books": len(agent.store.books),
            "book_profiles": len(agent.store.book_profiles),
        }
    return app

# 构造命令行参数解析器
def build_arg_parser():
    parser = argparse.ArgumentParser(description="交阅智荐轻量阅读干预 Agent")
    parser.add_argument("--query", type=str, default="", help="要询问 Agent 的问题")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Agent 数据目录")
    parser.add_argument("--raptor-root", type=str, default=str(DEFAULT_RAPTOR_ROOT), help="RAPTOR 目录")
    parser.add_argument("--platform-sql", type=str, default=str(DEFAULT_PLATFORM_SQL), help="平台 SQL 文件")
    parser.add_argument("--ollama-host", type=str, default="http://127.0.0.1:11434", help="Ollama 地址")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:7b", help="Ollama 模型名")
    parser.add_argument("--llm-timeout", type=int, default=8, help="本地 LLM 单次调用超时时间")
    parser.add_argument("--max-repair-rounds", type=int, default=1, help="CoVE失败后的重新规划次数")
    parser.add_argument("--cove-question-count", type=int, default=4, help="每轮CoVE核查问题数量")
    parser.add_argument("--eval", action="store_true", help="运行内置简易评测")
    parser.add_argument("--interactive", action="store_true", help="进入交互模式")
    return parser

# 根据命令行参数构造配置
def build_config_from_args(args):
    data_dir = Path(args.data_dir)
    return AgentConfig(
        data_dir=data_dir,
        raptor_root=Path(args.raptor_root),
        platform_sql=Path(args.platform_sql),
        token_map_path=data_dir / "token_map.local.json",
        audit_log_path=data_dir / "audit.log",
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
        llm_timeout=args.llm_timeout,
        max_repair_rounds=args.max_repair_rounds,
        cove_question_count=args.cove_question_count,
    )

# 打印Agent回答
def print_response(resp):
    print("\nAgent 回答")
    print(resp.answer)
    print("\n工具轨迹")
    print(" 到 ".join(resp.tool_trace) if resp.tool_trace else "无")
    print("\n隐私报告")
    print(json.dumps(resp.privacy_report.to_public_dict(), ensure_ascii=False, indent=2))
    print("\n诊断信息")
    print(json.dumps(resp.diagnostics, ensure_ascii=False, indent=2))

# 进入交互模式
def interactive_loop(agent):
    print("已进入交阅智荐轻量 Agent 交互模式，输入 exit 退出。")
    print("示例：请给 310101 推荐3本提升社会责任感的书")
    while True:
        try:
            query = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            break
        resp = agent.answer(query)
        print_response(resp)

# 命令行主入口
def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    config = build_config_from_args(args)
    agent = SmartReadingAgent(config)
    agent.load()
    if args.eval:
        evaluator = AgentEvaluator(agent)
        result = evaluator.run_eval()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.interactive:
        interactive_loop(agent)
        return
    query = args.query.strip()
    if not query:
        query = "请给 310101 推荐3本提升社会责任感和生态意识的书，并给出教师干预建议"
    resp = agent.answer(query)
    print_response(resp)

if __name__ == "__main__":
    main()
