from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from agent import call_llm, load_client
from extract_lessons import JSON_FENCE_RE, collect_failure_digests, expand_log_paths

EVOLVER_SYSTEM = (
    "你是一个严谨的编程智能体规则库演化助手。"
    "你的任务是根据上一代规则库在新一批开发任务上的命中/帮助统计，以及本批新出现的失败轨迹，"
    "淘汰无用或冗长的规则、合并语义重复的规则、补充新错因规则，产出更精炼的下一代通用规则库。"
)

# 用于将规则文本与任务/代码/反思做轻量级确定性归因的特征词表
DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "decimal_policy": ("decimal", "quantize", "round_half", "负零", "-0.00", "四舍五入", "精度", "金额", "小数", "预算", "权重"),
    "parser_escape": ("转义", "反斜杠", "引号", "状态机", "悬空", "未闭合", "分隔符", "解析", "valueerror", "escape", "quote"),
    "spec_boundary": ("区间", "合并", "重叠", "开闭", "排序", "去重", "多关键字", "稳定", "同分", "边界", "越界", "原地修改", "复制"),
}

CONFLICT_HINTS = ("自测断言", "assert", "编写测试", "构造测试")
ASCII_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def load_lesson_bundle(path: Path) -> dict:
    """加载上一代规则库 JSON（同时兼容旧版纯 lessons 列表格式）。"""
    if not path.exists():
        raise SystemExit(f"找不到上一代规则库文件：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = {"generation": 1, "lessons": [str(x).strip() for x in data if str(x).strip()]}

    gen = int(data.get("generation", 1) or 1)
    raw_lessons = [str(x).strip() for x in data.get("lessons", []) if str(x).strip()]
    raw_items = data.get("rule_items")

    if isinstance(raw_items, list) and raw_items:
        rule_items = []
        for idx, item in enumerate(raw_items, start=1):
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            rule_items.append(
                {
                    "id": str(item.get("id") or f"G{gen}-R{idx:02d}"),
                    "text": text,
                    "born_gen": int(item.get("born_gen", gen) or gen),
                    "hits": int(item.get("hits", 0) or 0),
                    "helpful": int(item.get("helpful", 0) or 0),
                    "char_len": len(text),
                }
            )
    else:
        rule_items = [
            {
                "id": f"G{gen}-R{idx:02d}",
                "text": text,
                "born_gen": gen,
                "hits": 0,
                "helpful": 0,
                "char_len": len(text),
            }
            for idx, text in enumerate(raw_lessons, start=1)
        ]

    if not rule_items:
        raise SystemExit(f"规则库文件 {path} 中没有有效规则。")

    data["generation"] = gen
    data["rule_items"] = rule_items
    data["lessons"] = [r["text"] for r in rule_items]
    return data


def _extract_rule_signals(rule_text: str) -> tuple[set[str], set[str]]:
    """提取规则所属的领域标签与关键词集合。"""
    low = rule_text.lower()
    domains: set[str] = set()
    keywords: set[str] = set()
    for domain, kws in DOMAIN_KEYWORDS.items():
        for kw in kws:
            if kw in low:
                domains.add(domain)
                keywords.add(kw)
    for tok in ASCII_TOKEN_RE.findall(rule_text):
        keywords.add(tok.lower())
    return domains, keywords


def _load_records_by_task(log_paths: list[Path], allow_non_dev: bool) -> dict[str, dict]:
    records_by_task: dict[str, dict] = {}
    for path in log_paths:
        if not allow_non_dev and path.name.lower().startswith("test_tasks"):
            raise SystemExit(
                f"已拦截潜在数据泄漏：{path} 看起来来自测试集。请只使用 Dev 日志演化规则（或显式加 --allow-non-dev）。"
            )
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = rec["task_id"]
            if not allow_non_dev and tid.lower().startswith("test"):
                raise SystemExit(f"已拦截潜在数据泄漏：日志 {path} 中包含测试集题目 {tid}。")
            records_by_task[tid] = rec
    return records_by_task


def score_rules_against_logs(
    rule_items: list[dict],
    current_logs: list[Path],
    baseline_logs: list[Path] | None,
    allow_non_dev: bool,
    prune_min_hits: int = 1,
    max_rule_chars: int = 85,
) -> list[dict]:
    """统计每条规则在本批任务上的命中次数、帮助次数和建议状态（keep/observe/prune）。"""
    curr_map = _load_records_by_task(current_logs, allow_non_dev=allow_non_dev)
    base_map = (
        _load_records_by_task(baseline_logs, allow_non_dev=allow_non_dev)
        if baseline_logs
        else {}
    )

    stats: list[dict] = []
    for item in rule_items:
        domains, keywords = _extract_rule_signals(item["text"])
        batch_hits = 0
        batch_helpful = 0
        matched_tasks: list[str] = []

        for tid, rec in curr_map.items():
            cat = str(rec.get("category", "unknown")).lower()
            corpus_parts = [cat]
            for rd in rec.get("rounds", []):
                corpus_parts.append(rd.get("code") or "")
                corpus_parts.append(rd.get("reflection") or "")
                corpus_parts.append(rd.get("stderr") or "")
                corpus_parts.append(rd.get("failed_test") or "")
            corpus = "\n".join(corpus_parts).lower()

            kw_matches = sum(1 for kw in keywords if kw in corpus)
            cat_match = cat in domains
            is_hit = (cat_match and kw_matches >= 1) or kw_matches >= 2
            if not is_hit:
                continue

            batch_hits += 1
            matched_tasks.append(tid)

            # 判定是否起到正向帮助
            if tid in base_map:
                base_rec = base_map[tid]
                curr_solved = rec["solved_round"] if rec.get("passed") else 999
                base_solved = base_rec["solved_round"] if base_rec.get("passed") else 999
                if curr_solved < base_solved:
                    batch_helpful += 1
            else:
                if rec.get("passed") and rec.get("solved_round") == 1:
                    batch_helpful += 1

        total_hits = item["hits"] + batch_hits
        total_helpful = item["helpful"] + batch_helpful
        char_len = len(item["text"])
        low_text = item["text"].lower()
        has_conflict = any(h in low_text for h in CONFLICT_HINTS)

        reasons: list[str] = []
        if has_conflict:
            reasons.append("与系统提示冲突(要求写测试/assert)")
        if total_hits < prune_min_hits:
            reasons.append(f"低命中(累计{total_hits}次)")
        elif total_hits >= 2 and total_helpful == 0:
            reasons.append(f"命中{total_hits}次但0正向帮助")
        if char_len > max_rule_chars:
            reasons.append(f"偏啰嗦({char_len}字>{max_rule_chars}字)")

        if has_conflict or total_hits < prune_min_hits or (total_hits >= 2 and total_helpful == 0):
            suggestion = "prune"
        elif char_len > max_rule_chars:
            suggestion = "compress"
        elif total_helpful > 0:
            suggestion = "keep"
        else:
            suggestion = "observe"

        stats.append(
            {
                "id": item["id"],
                "text": item["text"],
                "born_gen": item["born_gen"],
                "char_len": char_len,
                "batch_hits": batch_hits,
                "batch_helpful": batch_helpful,
                "total_hits": total_hits,
                "total_helpful": total_helpful,
                "matched_tasks": matched_tasks,
                "suggestion": suggestion,
                "reason": "；".join(reasons) if reasons else "有效规则",
            }
        )
    return stats


def build_evolver_prompt(
    rule_stats: list[dict],
    digests: list[dict],
    max_lessons: int,
    max_rule_chars: int,
) -> str:
    stats_lines = []
    for st in rule_stats:
        stats_lines.append(
            f"- [{st['id']}] (born=G{st['born_gen']}, {st['char_len']}字 | "
            f"本批命中={st['batch_hits']}/帮助={st['batch_helpful']} | "
            f"累计命中={st['total_hits']}/帮助={st['total_helpful']} | "
            f"建议={st['suggestion']}：{st['reason']})\n  内容：{st['text']}"
        )

    fail_sections = []
    for d in digests:
        block = [
            f"### 新失败类别: {d['category']} | 错误类型: {d['error_type']} | 后续修复: {d['solved_later']}",
            f"失败断言: {d['failed_test']}",
            f"报错片段:\n{d['stderr']}",
            f"出错代码:\n```python\n{d['failing_code']}\n```",
        ]
        if d["fixed_code"]:
            block.append(f"修复后代码:\n```python\n{d['fixed_code']}\n```")
        fail_sections.append("\n".join(block))

    fail_text = (
        "\n\n---\n\n".join(fail_sections)
        if fail_sections
        else "（本批日志中无新增失败轨迹，请重点聚焦淘汰低效规则、精简啰嗦表述与去重合并。）"
    )

    return (
        "## 一、上一代规则库在本批开发任务上的战绩统计\n\n"
        + "\n".join(stats_lines)
        + "\n\n## 二、本批开发任务中出现的新失败轨迹\n\n"
        + fail_text
        + f"\n\n## 三、演化任务要求\n"
        f"请输出新一代精炼规则库（最多 {max_lessons} 条，每条尽量控制在 {max_rule_chars} 字以内）：\n"
        "1. 优先**淘汰**建议为 `prune`（0 命中、无帮助或要求写 assert/自测）的规则；\n"
        "2. 对建议为 `compress` 的啰嗦规则进行精简，对语义高度重叠的规则进行**合并**；\n"
        "3. 从新失败轨迹中提炼**新增**的通用规则（严禁出现具体函数名、题号或具体样例数值，严禁要求写 assert/测试）；\n"
        "4. 只输出合法 JSON，严格使用以下结构：\n"
        "```json\n"
        "{\n"
        '  "lessons": ["新一代规则1", "新一代规则2"],\n'
        '  "pruned": [{"id": "G1-R11", "reason": "淘汰原因"}],\n'
        '  "merged": [{"from": ["G1-R02", "G1-R03"], "into": "合并后的规则"}],\n'
        '  "added": [{"rule": "新增规则", "source": "对应的新错因"}]\n'
        "}\n"
        "```"
    )


def parse_evolution_json(text: str) -> dict:
    match = JSON_FENCE_RE.search(text)
    raw = match.group(1).strip() if match else text.strip()
    if not raw.startswith("{"):
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("lessons"), list):
        raise ValueError("演化结果缺少有效的 lessons 列表。")
    data["lessons"] = [str(x).strip() for x in data["lessons"] if str(x).strip()]
    data["pruned"] = data.get("pruned") if isinstance(data.get("pruned"), list) else []
    data["merged"] = data.get("merged") if isinstance(data.get("merged"), list) else []
    data["added"] = data.get("added") if isinstance(data.get("added"), list) else []
    return data


def _sum_usage(a: dict | None, b: dict | None) -> dict[str, int]:
    a = a or {}
    b = b or {}
    p = int(a.get("prompt_tokens", 0) or 0) + int(b.get("prompt_tokens", 0) or 0)
    c = int(a.get("completion_tokens", 0) or 0) + int(b.get("completion_tokens", 0) or 0)
    t = int(a.get("total_tokens", p + c) or 0) + int(b.get("total_tokens", 0) or 0)
    # 防止 total_tokens 重复叠加，优先以 prompt+completion 为准
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c if (p or c) else t}


def main() -> None:
    parser = argparse.ArgumentParser(description="多代规则库演化脚本：统计命中/帮助、淘汰低效规则并合并新错因")
    parser.add_argument("--prev-lessons", required=True, help="上一代规则库 JSON 路径（如 lessons.json）")
    parser.add_argument("--logs", nargs="+", required=True, help="本代在 Dev 任务上的评测 JSONL 日志（支持通配符）")
    parser.add_argument("--baseline-logs", nargs="*", default=[], help="可选：同批 Dev 任务上的基线日志（如 G2 或上一代 G3）")
    parser.add_argument("--output", required=True, help="输出的新一代规则库 JSON 路径（如 lessons_gen2.json）")
    parser.add_argument("--max-lessons", type=int, default=10, help="新一代最多保留多少条规则")
    parser.add_argument("--prune-min-hits", type=int, default=1, help="累计命中低于该值建议淘汰")
    parser.add_argument("--max-rule-chars", type=int, default=85, help="单条规则超过该字数建议精简")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度")
    parser.add_argument("--dry-run", action="store_true", help="仅统计规则战绩与淘汰建议，不调用 LLM 且不写文件")
    parser.add_argument("--allow-non-dev", action="store_true", help="关闭测试集防泄漏拦截（仅调试用）")
    args = parser.parse_args()

    prev_path = Path(args.prev_lessons)
    prev_bundle = load_lesson_bundle(prev_path)
    prev_gen = prev_bundle["generation"]
    next_gen = prev_gen + 1

    log_paths = expand_log_paths(args.logs)
    if not log_paths:
        raise SystemExit(f"未找到匹配的日志文件：{args.logs}")
    base_paths = expand_log_paths(args.baseline_logs) if args.baseline_logs else []

    rule_stats = score_rules_against_logs(
        rule_items=prev_bundle["rule_items"],
        current_logs=log_paths,
        baseline_logs=base_paths,
        allow_non_dev=args.allow_non_dev,
        prune_min_hits=args.prune_min_hits,
        max_rule_chars=args.max_rule_chars,
    )
    digests, used_sources, dev_eval_usage = collect_failure_digests(
        log_paths, allow_non_dev=args.allow_non_dev
    )

    print(f"=== Gen {prev_gen} 规则战绩统计（来源：{len(used_sources)} 份日志，新失败题：{len(digests)} 道）===")
    for st in rule_stats:
        print(
            f"  [{st['id']}] {st['suggestion']:8s} | hits={st['batch_hits']}(总{st['total_hits']}) "
            f"| helpful={st['batch_helpful']}(总{st['total_helpful']}) "
            f"| len={st['char_len']:2d} | {st['reason']}"
        )

    if args.dry_run:
        print("\n[dry-run] 已完成离线统计，未调用 LLM。")
        return

    client, model = load_client()
    messages = [
        {"role": "system", "content": EVOLVER_SYSTEM},
        {
            "role": "user",
            "content": build_evolver_prompt(
                rule_stats, digests, args.max_lessons, args.max_rule_chars
            ),
        },
    ]

    print(f"\n正在生成 Gen {next_gen} 规则库 | model={model}...")
    llm_res = call_llm(client, model, messages, temperature=args.temperature)
    evo = parse_evolution_json(llm_res["content"])
    new_lessons = evo["lessons"][: args.max_lessons]
    if not new_lessons:
        raise SystemExit("模型未返回有效的新一代规则，请检查原始输出：\n" + llm_res["content"])

    # 尽量承接保留规则的历史统计，新规则从 next_gen 开始计数
    prev_by_text = {st["text"]: st for st in rule_stats}
    new_rule_items = []
    for idx, text in enumerate(new_lessons, start=1):
        old = prev_by_text.get(text)
        new_rule_items.append(
            {
                "id": f"G{next_gen}-R{idx:02d}",
                "text": text,
                "born_gen": old["born_gen"] if old else next_gen,
                "hits": old["total_hits"] if old else 0,
                "helpful": old["total_helpful"] if old else 0,
                "char_len": len(text),
            }
        )

    step_usage = {
        "prompt_tokens": llm_res["prompt_tokens"],
        "completion_tokens": llm_res["completion_tokens"],
        "total_tokens": llm_res["prompt_tokens"] + llm_res["completion_tokens"],
    }
    prev_cum_ext = prev_bundle.get("cumulative_extractor_usage") or prev_bundle.get("extractor_usage")
    cum_ext = _sum_usage(prev_cum_ext, step_usage)
    prev_cum_dev = prev_bundle.get("cumulative_dev_eval_usage") or prev_bundle.get("dev_eval_usage")
    cum_dev = _sum_usage(prev_cum_dev, dev_eval_usage)

    payload = {
        "generation": next_gen,
        "parent_lessons": str(prev_path),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "source_logs": used_sources,
        "failure_task_ids": [d["task_id"] for d in digests],
        "dev_eval_usage": dev_eval_usage,
        "cumulative_dev_eval_usage": cum_dev,
        "extractor_usage": step_usage,
        "cumulative_extractor_usage": cum_ext,
        "evolution_changelog": {
            "pruned": evo["pruned"],
            "merged": evo["merged"],
            "added": evo["added"],
        },
        "prev_rule_stats": rule_stats,
        "rule_items": new_rule_items,
        "lessons": new_lessons,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n已生成 Gen {next_gen} 规则库（{len(prev_bundle['lessons'])} -> {len(new_lessons)} 条）并写入 {out_path}"
        f"\n本代演化 tokens={step_usage['total_tokens']} | 累计提炼/演化 tokens={cum_ext['total_tokens']}"
    )
    print(f"  - 淘汰: {len(evo['pruned'])} 条 | 合并: {len(evo['merged'])} 组 | 新增: {len(evo['added'])} 条")


if __name__ == "__main__":
    main()
