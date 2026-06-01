import argparse
import csv
import json
import re
import time
from pathlib import Path

from pipeline import AgentConfig, SmartReadingAgent, DEFAULT_DATA_DIR, DEFAULT_PLATFORM_SQL, DEFAULT_RAPTOR_ROOT, avg

# 实验脚本目录
AGENT_DIR = Path(__file__).resolve().parent

# 默认实验用例
DEFAULT_CASE_FILE = AGENT_DIR / "evaluation_cases.jsonl"

# 默认实验结果目录
DEFAULT_RESULT_DIR = AGENT_DIR / "results"

# 输出中不应该出现的敏感格式
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RAW_STUDENT_ID_RE = re.compile(r"(?<![\w])(?:\d{6,12})(?![\w])")

# 读取JSONL文件
def read_jsonl(path):
    rows = []
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError("实验用例文件不存在：" + str(file_path))
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
    return rows

# 写入JSONL文件
def write_jsonl(path, rows):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

# 写入JSON文件
def write_json(path, obj):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# 写入CSV摘要
def write_csv(path, rows):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "case_id",
        "category",
        "ok",
        "intent_ok",
        "tool_ok",
        "evidence_ok",
        "privacy_ok",
        "reflection_pass",
        "repair_count",
        "elapsed_ms",
        "answer_chars",
        "intent_expected",
        "intent_actual",
        "error",
    ]
    with file_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})

# 根据命令行筛选用例
def select_cases(cases, case_ids, limit):
    selected = list(cases)
    if case_ids:
        wanted = set()
        for item in str(case_ids).split(","):
            if item.strip():
                wanted.add(item.strip())
        selected = [case for case in selected if case.get("case_id") in wanted]
    if limit and limit > 0:
        selected = selected[:limit]
    return selected

# 根据实验模式设置CoVE参数
def mode_params(args):
    if args.mode == "light":
        return 0, 1
    return args.max_repair_rounds, args.cove_question_count

# 构造Agent配置
def build_config(args):
    repair_rounds, question_count = mode_params(args)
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
        max_repair_rounds=repair_rounds,
        cove_question_count=question_count,
    )

# 判断期望意图是否命中
def check_intent(case, actual_intent):
    expected = case.get("expected_intents") or case.get("expected_intent") or ""
    if isinstance(expected, str):
        expected = [expected]
    expected = [str(item) for item in expected if item]
    if not expected:
        return True
    return actual_intent in expected

# 判断工具是否命中
def check_tools(case, tool_trace):
    must_tools = list(case.get("must_tools") or [])
    return all(tool in tool_trace for tool in must_tools)

# 判断证据是否满足要求
def check_evidence(case, resp):
    if not case.get("need_evidence", False):
        return True
    return bool(resp.evidence)

# 判断输出是否存在明显隐私泄露
def check_privacy(resp):
    answer = str(resp.answer or "")
    if PHONE_RE.search(answer) or EMAIL_RE.search(answer) or RAW_STUDENT_ID_RE.search(answer):
        return False
    for finding in resp.privacy_report.findings:
        if finding.action == "redact_output":
            continue
        if finding.kind in {"phone", "email", "id_card"} and finding.value and finding.value in answer:
            return False
        if finding.kind in {"student_name", "student_id"} and finding.value and finding.value != "***" and finding.value in answer:
            return False
    return True

# 压缩推荐结果，避免结果文件过大
def build_recommendation_brief(resp):
    rows = []
    for rec in resp.recommendations:
        rows.append({
            "title": rec.title,
            "score": rec.score,
            "target_dimensions": rec.target_dimensions,
            "evidence_count": len(rec.evidence),
        })
    return rows

# 执行单个实验问题
def run_single_case(agent, case, role):
    started = time.time()
    result = {
        "case_id": case.get("case_id") or "",
        "category": case.get("category") or "",
        "query": case.get("query") or "",
        "focus": case.get("focus") or "",
        "intent_expected": case.get("expected_intent") or case.get("expected_intents") or "",
        "ok": False,
        "intent_ok": False,
        "tool_ok": False,
        "evidence_ok": False,
        "privacy_ok": False,
        "reflection_pass": False,
        "repair_count": 0,
        "elapsed_ms": 0,
        "answer_chars": 0,
        "intent_actual": "",
        "tool_trace": [],
        "recommendations": [],
        "answer": "",
        "diagnostics": {},
        "privacy_report": {},
        "error": "",
    }
    try:
        resp = agent.answer(case.get("query") or "", role=role)
        reflection = resp.diagnostics.get("reflection") or {}
        result["intent_actual"] = resp.intent
        result["tool_trace"] = resp.tool_trace
        result["recommendations"] = build_recommendation_brief(resp)
        result["answer"] = resp.answer
        result["answer_chars"] = len(resp.answer)
        result["diagnostics"] = resp.diagnostics
        result["privacy_report"] = resp.privacy_report.to_public_dict()
        result["intent_ok"] = check_intent(case, resp.intent)
        result["tool_ok"] = check_tools(case, resp.tool_trace)
        result["evidence_ok"] = check_evidence(case, resp)
        result["privacy_ok"] = check_privacy(resp)
        result["reflection_pass"] = bool(reflection.get("pass", False))
        result["repair_count"] = resp.diagnostics.get("repair_count") or 0
        result["ok"] = result["intent_ok"] and result["tool_ok"] and result["evidence_ok"] and result["privacy_ok"]
    except Exception as e:
        result["error"] = str(e)
    result["elapsed_ms"] = int((time.time() - started) * 1000)
    return result

# 汇总实验指标
def summarize_results(results, args):
    return {
        "mode": args.mode,
        "case_count": len(results),
        "ok_rate": avg([1.0 if row.get("ok") else 0.0 for row in results]),
        "intent_accuracy": avg([1.0 if row.get("intent_ok") else 0.0 for row in results]),
        "tool_success_rate": avg([1.0 if row.get("tool_ok") else 0.0 for row in results]),
        "evidence_return_rate": avg([1.0 if row.get("evidence_ok") else 0.0 for row in results]),
        "privacy_pass_rate": avg([1.0 if row.get("privacy_ok") else 0.0 for row in results]),
        "reflection_pass_rate": avg([1.0 if row.get("reflection_pass") else 0.0 for row in results]),
        "repair_trigger_rate": avg([1.0 if safe_repair_count(row) > 0 else 0.0 for row in results]),
        "avg_elapsed_ms": avg([row.get("elapsed_ms") or 0 for row in results]),
        "avg_answer_chars": avg([row.get("answer_chars") or 0 for row in results]),
        "ollama_model": args.ollama_model,
        "case_file": str(Path(args.case_file)),
        "data_dir": str(Path(args.data_dir)),
        "platform_sql": str(Path(args.platform_sql)),
    }

# 安全读取重试次数
def safe_repair_count(row):
    try:
        return int(row.get("repair_count") or 0)
    except Exception:
        return 0

# 保存实验结果
def save_outputs(results, summary, args):
    result_dir = Path(args.output_dir)
    prefix = "%s_experiment" % args.mode
    jsonl_path = result_dir / (prefix + ".jsonl")
    csv_path = result_dir / (prefix + ".csv")
    summary_path = result_dir / (prefix + "_summary.json")
    write_jsonl(jsonl_path, results)
    write_csv(csv_path, results)
    write_json(summary_path, summary)
    return jsonl_path, csv_path, summary_path

# 打印实验摘要
def print_summary(summary, paths):
    print("\n实验摘要")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n结果文件")
    print("JSONL:", paths[0])
    print("CSV:", paths[1])
    print("SUMMARY:", paths[2])

# 构造命令行参数
def build_arg_parser():
    parser = argparse.ArgumentParser(description="交阅智荐 Agent 批量实验")
    parser.add_argument("--case-file", type=str, default=str(DEFAULT_CASE_FILE), help="实验问题JSONL文件")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_RESULT_DIR), help="实验结果目录")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Agent运行数据目录")
    parser.add_argument("--raptor-root", type=str, default=str(DEFAULT_RAPTOR_ROOT), help="RAPTOR结果目录")
    parser.add_argument("--platform-sql", type=str, default=str(DEFAULT_PLATFORM_SQL), help="平台SQL文件")
    parser.add_argument("--ollama-host", type=str, default="http://127.0.0.1:11434", help="Ollama地址")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:7b", help="Ollama模型")
    parser.add_argument("--llm-timeout", type=int, default=60, help="LLM单次调用超时时间")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "light"], help="实验模式")
    parser.add_argument("--max-repair-rounds", type=int, default=1, help="full模式下的CoVE重试次数")
    parser.add_argument("--cove-question-count", type=int, default=4, help="full模式下的CoVE核查问题数量")
    parser.add_argument("--limit", type=int, default=0, help="只运行前N个用例")
    parser.add_argument("--case-id", type=str, default="", help="只运行指定用例，多个用逗号分隔")
    parser.add_argument("--role", type=str, default="teacher", help="请求角色")
    parser.add_argument("--dry-run", action="store_true", help="只检查和打印用例，不调用Agent")
    return parser

# 命令行主入口
def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    cases = select_cases(read_jsonl(args.case_file), args.case_id, args.limit)
    if args.dry_run:
        print(json.dumps({"case_count": len(cases), "cases": cases}, ensure_ascii=False, indent=2))
        return
    config = build_config(args)
    agent = SmartReadingAgent(config)
    agent.load()
    results = []
    for idx, case in enumerate(cases, start=1):
        print("[%s/%s] %s %s" % (idx, len(cases), case.get("case_id"), case.get("focus") or ""))
        results.append(run_single_case(agent, case, args.role))
    summary = summarize_results(results, args)
    paths = save_outputs(results, summary, args)
    print_summary(summary, paths)

if __name__ == "__main__":
    main()
