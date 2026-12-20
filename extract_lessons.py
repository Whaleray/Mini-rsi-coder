from __future__ import annotations

import argparse
import glob
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from agent import call_llm, load_client

EXTRACTOR_SYSTEM = (
    "你是一个严谨的算法评测复盘助手。你的任务是从过往开发任务的失败轨迹中，"
    "提炼出简洁、通用、可迁移到其他全新编程题的工程检查规则。"
)

JSON_FENCE_RE = re.compile(r"```(?:json)?[^\S\r\n]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def expand_log_paths(patterns: list[str]) -> list[Path]:
    """兼容 Windows PowerShell 与 Bash 的通配符路径展开。"""
    paths: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        if not matched:
            matched = [pat]
        for m in matched:
            p = Path(m)
            if p.exists() and p.resolve() not in seen:
                seen.add(p.resolve())
                paths.append(p)
    return paths


def parse_lessons_json(text: str) -> list[str]:
    """从模型返回文本中稳健解析 lessons 列表。"""
    match = JSON_FENCE_RE.search(text)
    raw = match.group(1).strip() if match else text.strip()
    if not (raw.startswith("{") or raw.startswith("[")):
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]

    data = json.loads(raw)
    items = data.get("lessons", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("解析结果中的 lessons 不是列表。")
    return [str(x).strip() for x in items if str(x).strip()]


def collect_failure_digests(
    log_paths: list[Path], allow_non_dev: bool
) -> tuple[list[dict], list[str], dict[str, int]]:
    """按 task_id 汇总曾失败的记录，同时统计 Dev 日志的探索 Token 开销。"""
    best_by_task: dict[str, dict] = {}
    used_sources: list[str] = []
    dev_prompt_tokens = 0
    dev_comp_tokens = 0

    for path in log_paths:
        if not allow_non_dev and path.name.lower().startswith("test_tasks"):
            raise SystemExit(
                f"已拦截潜在数据泄漏：{path} 看起来来自测试集。请只使用 Dev 日志提炼规则（或显式加 --allow-non-dev）。"
            )
        used_sources.append(str(path))
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            dev_prompt_tokens += int(rec.get("total_prompt_tokens", 0) or 0)
            dev_comp_tokens += int(rec.get("total_completion_tokens", 0) or 0)
            task_id = rec["task_id"]
            if not allow_non_dev and task_id.lower().startswith("test"):
                raise SystemExit(
                    f"已拦截潜在数据泄漏：日志 {path} 中包含测试集题目 {task_id}。"
                )

            rounds = rec.get("rounds", [])
            first_fail = next((r for r in rounds if not r["passed"]), None)
            if first_fail is None:
                continue  # 第一轮就直接通过的题无需提炼

            later_pass = next((r for r in rounds if r["passed"] and r["round"] > first_fail["round"]), None)
            digest = {
                "task_id": task_id,
                "category": rec.get("category", "unknown"),
                "solved_later": later_pass is not None,
                "error_type": first_fail.get("error_type"),
                "failed_test": first_fail.get("failed_test"),
                "stderr": (first_fail.get("stderr") or "")[-500:],
                "failing_code": (first_fail.get("code") or "")[:1200],
                "fixed_code": (later_pass.get("code") or "")[:1200] if later_pass else "",
            }

            prev = best_by_task.get(task_id)
            if prev is None or (not prev["solved_later"] and digest["solved_later"]):
                best_by_task[task_id] = digest

    dev_eval_usage = {
        "prompt_tokens": dev_prompt_tokens,
        "completion_tokens": dev_comp_tokens,
        "total_tokens": dev_prompt_tokens + dev_comp_tokens,
    }
    return list(best_by_task.values()), used_sources, dev_eval_usage


def build_extractor_prompt(digests: list[dict], max_lessons: int) -> str:
    sections = []
    for d in digests:
        block = [
            f"### 类别: {d['category']} | 错误类型: {d['error_type']} | 后续是否修复: {d['solved_later']}",
            f"失败断言: {d['failed_test']}",
            f"报错片段:\n{d['stderr']}",
            f"出错代码:\n```python\n{d['failing_code']}\n```",
        ]
        if d["fixed_code"]:
            block.append(f"修复后代码:\n```python\n{d['fixed_code']}\n```")
        sections.append("\n".join(block))

    joined = "\n\n---\n\n".join(sections)
    return (
        f"以下是 {len(digests)} 道开发集任务中出现的真实失败记录：\n\n"
        f"{joined}\n\n"
        "请归纳出最多 "
        f"{max_lessons} 条**通用、可复用**的 Python 编程避坑规则。要求：\n"
        "1. 每条 1~2 句话，聚焦具体的编码检查动作（如精确数值计算、转义状态机、区间边界、去重排序、不原地修改输入等）；\n"
        "2. 严禁出现上述记录里的具体函数名、题号或具体测试样例数值；\n"
        "3. 合并重复语义，宁缺毋滥；\n"
        "4. 不要提炼要求编写测试代码、添加 assert 断言或手动运行自测的规则（系统提示已禁止顶层 assert）；\n"
        '5. 只输出合法 JSON，格式为：{"lessons": ["规则1", "规则2"]}'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Dev 日志提炼跨任务通用避坑规则 lessons.json")
    parser.add_argument("--logs", nargs="+", required=True, help="一份或多份 Dev 集 JSONL 日志路径（支持通配符）")
    parser.add_argument("--output", default="lessons.json", help="输出的规则库 JSON 路径")
    parser.add_argument("--max-lessons", type=int, default=12, help="最多保留多少条规则")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度")
    parser.add_argument("--allow-non-dev", action="store_true", help="关闭测试集防泄漏拦截（仅调试用）")
    args = parser.parse_args()

    log_paths = expand_log_paths(args.logs)
    if not log_paths:
        raise SystemExit(f"未找到匹配的日志文件：{args.logs}")

    digests, used_sources, dev_eval_usage = collect_failure_digests(
        log_paths, allow_non_dev=args.allow_non_dev
    )
    if not digests:
        print("在提供的 Dev 日志中没有发现任何失败回合（全部首轮通过）。")
        print("不生成空规则库；建议先检查 Dev 是否太简单，或收紧题目规范后重新试跑。")
        return

    client, model = load_client()
    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM},
        {"role": "user", "content": build_extractor_prompt(digests, args.max_lessons)},
    ]

    print(f"正在分析 {len(digests)} 道 Dev 失败题（来源：{len(used_sources)} 份日志）| model={model}...")
    llm_res = call_llm(client, model, messages, temperature=args.temperature)
    lessons = parse_lessons_json(llm_res["content"])[: args.max_lessons]

    if not lessons:
        raise SystemExit("模型未返回有效规则，请检查原始返回：\n" + llm_res["content"])

    usage = {
        "prompt_tokens": llm_res["prompt_tokens"],
        "completion_tokens": llm_res["completion_tokens"],
        "total_tokens": llm_res["prompt_tokens"] + llm_res["completion_tokens"],
    }
    rule_items = [
        {
            "id": f"G1-R{idx:02d}",
            "text": rule,
            "born_gen": 1,
            "hits": 0,
            "helpful": 0,
            "char_len": len(rule),
        }
        for idx, rule in enumerate(lessons, start=1)
    ]
    payload = {
        "generation": 1,
        "parent_lessons": None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "source_logs": used_sources,
        "failure_task_ids": [d["task_id"] for d in digests],
        "dev_eval_usage": dev_eval_usage,
        "extractor_usage": usage,
        "rule_items": rule_items,
        "lessons": lessons,
    }
    out_path = Path(args.output)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n已提炼 {len(lessons)} 条规则并写入 {out_path} "
        f"| 提炼 tokens={usage['prompt_tokens']}+{usage['completion_tokens']}={usage['total_tokens']}：\n"
    )
    for idx, rule in enumerate(lessons, start=1):
        print(f"  {idx}. {rule}")
    print("\n【重要】请在运行 Test 集前人工通读上面的规则，确认没有硬编码具体答案或题目信息，再冻结使用。")


if __name__ == "__main__":
    main()