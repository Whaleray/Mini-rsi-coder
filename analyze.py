from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from sandbox import sanitize_stderr

MODES = ("g0", "g1", "g2", "g3")
MODE_LABELS = {
    "g0": "G0 (Single-Shot)",
    "g1": "G1 (Naive Retry)",
    "g2": "G2 (Self-Refine)",
    "g3": "G3 (Frozen Lessons)",
}


def find_latest_log(results_dir: Path, prefix: str, mode: str, tag: str) -> Path | None:
    pattern = f"{prefix}_{mode}_{tag}_*.jsonl" if tag else f"{prefix}_{mode}_*.jsonl"
    matches = sorted(results_dir.glob(pattern))
    return matches[-1] if matches else None


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_lesson_cost_info(
    lessons_path: Path | None, override_extract_tokens: int | None = None
) -> dict | None:
    """读取 lessons.json 中的规则数、提炼/演化 Token 成本、Dev 探索成本与变更记录。"""
    if lessons_path is None or not lessons_path.exists():
        if override_extract_tokens is not None and override_extract_tokens >= 0:
            return {
                "path": "(manual --extract-tokens)",
                "generation": 1,
                "rules_count": None,
                "extract_tokens": override_extract_tokens,
                "dev_eval_tokens": None,
                "changelog": None,
            }
        return None

    data = json.loads(lessons_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {
            "path": str(lessons_path),
            "generation": 1,
            "rules_count": len(data),
            "extract_tokens": override_extract_tokens,
            "dev_eval_tokens": None,
            "changelog": None,
        }

    ext_usage = data.get("cumulative_extractor_usage") or data.get("extractor_usage")
    dev_usage = data.get("cumulative_dev_eval_usage") or data.get("dev_eval_usage")

    extract_tokens = override_extract_tokens
    if extract_tokens is None and isinstance(ext_usage, dict):
        t = ext_usage.get("total_tokens")
        if t is None:
            t = int(ext_usage.get("prompt_tokens", 0) or 0) + int(
                ext_usage.get("completion_tokens", 0) or 0
            )
        extract_tokens = int(t)

    dev_eval_tokens = None
    if isinstance(dev_usage, dict):
        t = dev_usage.get("total_tokens")
        if t is None:
            t = int(dev_usage.get("prompt_tokens", 0) or 0) + int(
                dev_usage.get("completion_tokens", 0) or 0
            )
        if int(t) > 0:
            dev_eval_tokens = int(t)

    lessons = data.get("lessons", [])
    return {
        "path": str(lessons_path),
        "generation": int(data.get("generation", 1) or 1),
        "rules_count": len(lessons) if isinstance(lessons, list) else None,
        "extract_tokens": extract_tokens,
        "dev_eval_tokens": dev_eval_tokens,
        "changelog": data.get("evolution_changelog"),
    }


def summarize_mode(records: list[dict], max_rounds: int) -> dict:
    n = len(records)
    prompt_tokens = sum(r["total_prompt_tokens"] for r in records)
    comp_tokens = sum(r["total_completion_tokens"] for r in records)
    total_tokens = prompt_tokens + comp_tokens
    avg_rounds = sum(r["rounds_used"] for r in records) / n

    cum_pass = []
    for k in range(1, max_rounds + 1):
        cnt = sum(
            1
            for r in records
            if r["passed"] and r["solved_round"] is not None and r["solved_round"] <= k
        )
        cum_pass.append(cnt / n)

    r1_pass = sum(1 for r in records if r["rounds"] and r["rounds"][0]["passed"])
    final_pass = sum(1 for r in records if r["passed"])

    r1_fail_cats = Counter(
        r.get("category", "unknown")
        for r in records
        if r["rounds"] and not r["rounds"][0]["passed"]
    )
    all_fail_errs = Counter(
        rd["error_type"] or "Unknown"
        for r in records
        for rd in r["rounds"]
        if not rd["passed"]
    )
    return {
        "n": n,
        "r1_pass": r1_pass,
        "final_pass": final_pass,
        "cum_pass": cum_pass,
        "avg_rounds": avg_rounds,
        "prompt_tokens": prompt_tokens,
        "comp_tokens": comp_tokens,
        "total_tokens": total_tokens,
        "r1_fail_cats": r1_fail_cats,
        "all_fail_errs": all_fail_errs,
        "by_task": {r["task_id"]: r for r in records},
    }


def fmt_task_cell(rec: dict | None) -> str:
    if rec is None:
        return "—"
    tok = rec["total_prompt_tokens"] + rec["total_completion_tokens"]
    if rec["passed"]:
        return f"PASS@{rec['solved_round']} ({tok})"
    last = rec["rounds"][-1]
    return f"FAIL {last['passed_count']}/{last['total_count']} ({tok})"


def build_report(
    runs: dict[str, tuple[Path, dict]],
    max_rounds: int,
    lesson_cost: dict | None = None,
) -> str:
    lines: list[str] = ["# mini-rsi-coder 实验汇总报告\n"]

    # 1. 来源文件
    lines.append("## 1. 统计日志文件")
    for mode, (path, _) in runs.items():
        lines.append(f"- **{mode.upper()}**: `{path}`")
    lines.append("")

    # 2. 总览指标表
    lines.append("## 2. 总体指标对比")
    lines.append(
        f"| Mode | N | Pass@1 | Pass@{max_rounds} / Final | Avg Rounds | Prompt Tokens | Completion Tokens | Total Tokens |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mode, (_, st) in runs.items():
        n = st["n"]
        p1 = f"{st['r1_pass']}/{n} ({st['r1_pass'] / n:.1%})"
        pk = (
            "— (1 round)"
            if mode == "g0"
            else f"{st['final_pass']}/{n} ({st['final_pass'] / n:.1%})"
        )
        lines.append(
            f"| {MODE_LABELS[mode]} | {n} | {p1} | {pk} | {st['avg_rounds']:.2f} "
            f"| {st['prompt_tokens']} | {st['comp_tokens']} | {st['total_tokens']} |"
        )
    lines.append("")

    # 2.1 提炼成本与摊销分析（Amortized Cost）
    if "g3" in runs:
        g3_st = runs["g3"][1]
        n = g3_st["n"]
        g3_test_tok = g3_st["total_tokens"]
        g3_per_task = g3_test_tok / n
        lines.append("### 2.1 提炼成本与摊销分析（Amortized Cost）")
        if lesson_cost and lesson_cost.get("extract_tokens") is not None:
            ext_tok = lesson_cost["extract_tokens"]
            dev_tok = lesson_cost.get("dev_eval_tokens")
            total_with_ext = g3_test_tok + ext_tok
            amort_ext = total_with_ext / n

            lines.append(
                "| 口径 | 一次性前期成本 | 测试期总 Token | 合并总 Token | 单题摊销成本 (Amortized Cost) |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            lines.append(
                f"| G3 仅测试期 | `0` | `{g3_test_tok}` | `{g3_test_tok}` | `{g3_per_task:.1f}` |"
            )
            lines.append(
                f"| G3 + 规则提炼/演化 (`extractor_usage`) | `{ext_tok}` | `{g3_test_tok}` | `{total_with_ext}` | `{amort_ext:.1f}` |"
            )
            if dev_tok is not None:
                full_upfront = ext_tok + dev_tok
                full_total = g3_test_tok + full_upfront
                lines.append(
                    f"| G3 + Dev 探索 + 规则提炼（全周期） | `{full_upfront}` | `{g3_test_tok}` | `{full_total}` | `{full_total / n:.1f}` |"
                )

            if "g2" in runs:
                g2_st = runs["g2"][1]
                g2_per_task = g2_st["total_tokens"] / g2_st["n"]
                saving_per_task = g2_per_task - g3_per_task
                if saving_per_task > 0:
                    be_ext = math.ceil(ext_tok / saving_per_task)
                    note = (
                        f"- **回本分析（vs G2）**：G2 单题平均 `{g2_per_task:.1f}` tokens，"
                        f"G3 测试期单题平均 `{g3_per_task:.1f}` tokens，每题净省 `{saving_per_task:.1f}` tokens。"
                        f"仅计提炼成本 `{ext_tok}` tokens 时，测试集达到 **{be_ext} 题** 即可回本"
                    )
                    if dev_tok is not None:
                        be_full = math.ceil((ext_tok + dev_tok) / saving_per_task)
                        note += f"；若计入前期 Dev 探索全周期成本 `{ext_tok + dev_tok}` tokens，则需 **{be_full} 题** 回本"
                    note += "（题少时不划算，题量越大 G3 摊销优势越明显）。"
                    lines.append(note)
                else:
                    lines.append(
                        f"- **回本分析（vs G2）**：当前 G3 测试期单题成本（`{g3_per_task:.1f}`）"
                        f"高于 G2（`{g2_per_task:.1f}`），尚未产生单题净节省，建议精简规则库或引入按需检索。"
                    )
        else:
            lines.append(
                "- 当前规则库未记录 `extractor_usage`（旧版 `lessons.json`）；"
                "使用新版 `extract_lessons.py` / `evolve_lessons.py` 生成规则库或传入 `--extract-tokens` 即可自动计算摊销成本与回本题目数。"
            )
        lines.append("")

    # 3. 逐题明细
    task_ids = sorted({tid for _, (_, st) in runs.items() for tid in st["by_task"]})
    lines.append("## 3. 逐题结果与 Token 消耗")
    header = "| Task | Category | " + " | ".join(m.upper() for m in runs) + " |"
    sep = "| :--- | :--- | " + " | ".join(":---:" for _ in runs) + " |"
    lines.extend([header, sep])
    for tid in task_ids:
        cat = next(
            st["by_task"][tid].get("category", "unknown")
            for _, st in runs.values()
            if tid in st["by_task"]
        )
        cells = [fmt_task_cell(st["by_task"].get(tid)) for _, st in runs.values()]
        lines.append(f"| `{tid}` | `{cat}` | " + " | ".join(cells) + " |")
    lines.append("")

    # 4. 失败归因
    lines.append("## 4. 失败轮次错误类型汇总")
    for mode, (_, st) in runs.items():
        err_str = ", ".join(f"{k}: {v}" for k, v in st["all_fail_errs"].most_common()) or "无失败轮次"
        cat_str = ", ".join(f"{k}: {v}" for k, v in st["r1_fail_cats"].most_common()) or "无首轮失败"
        lines.append(f"- **{mode.upper()}** — 全部失败轮次: `{err_str}` | 首轮失败类别: `{cat_str}`")
    lines.append("")

    # 5. 自动提取关键案例
    lines.append("## 5. 关键案例自动摘录（用于 README 复盘）")

    # 5a. G1 未通过题目
    if "g1" in runs:
        g1_fails = [r for r in runs["g1"][1]["by_task"].values() if not r["passed"]]
        if g1_fails:
            lines.append("### 5.1 G1（Naive Retry）4 轮内仍未通过的题目")
            for rec in g1_fails:
                last = rec["rounds"][-1]
                lines.append(
                    f"- **`{rec['task_id']}`** (`{rec['category']}`): "
                    f"最终 {last['passed_count']}/{last['total_count']}，错误 `{last['error_type']}`\n"
                    f"  - 失败断言: `{repr(last['failed_test'])}`\n"
                    f"  - 报错末段: ```text\n{sanitize_stderr((last['stderr'] or '').strip())[-300:]}\n```"
                )
            lines.append("")

    # 5b. G3 明显早于 G2 通过的正迁移案例
    if "g2" in runs and "g3" in runs:
        g2_map = runs["g2"][1]["by_task"]
        g3_map = runs["g3"][1]["by_task"]
        wins = [
            tid
            for tid in task_ids
            if tid in g2_map
            and tid in g3_map
            and g3_map[tid]["passed"]
            and (
                not g2_map[tid]["passed"]
                or g3_map[tid]["solved_round"] < g2_map[tid]["solved_round"]
            )
        ]
        if wins:
            lines.append("### 5.2 正迁移案例（G3 轮数少于 G2）")
            for tid in wins:
                r2, r3 = g2_map[tid], g3_map[tid]
                r2_r1 = r2["rounds"][0]
                lines.append(
                    f"- **`{tid}`** (`{r3['category']}`): G2 `PASS@{r2['solved_round']}` → G3 `PASS@{r3['solved_round']}`\n"
                    f"  - G2 首轮失败断言: `{repr(r2_r1['failed_test'])}`"
                )
                if len(r2["rounds"]) > 1 and r2["rounds"][1].get("reflection"):
                    snippet = r2["rounds"][1]["reflection"].replace("\n", " ")[:220]
                    lines.append(f"  - G2 第 2 轮反思摘录: {snippet}...")
            lines.append("")

        # 5c. G3 首轮仍失败的残留案例
        g3_r1_fails = [
            tid
            for tid in task_ids
            if tid in g3_map and not g3_map[tid]["rounds"][0]["passed"]
        ]
        if g3_r1_fails:
            lines.append("### 5.3 残留失败案例（G3 首轮仍未通过）")
            for tid in g3_r1_fails:
                r3 = g3_map[tid]
                rd1 = r3["rounds"][0]
                lines.append(
                    f"- **`{tid}`** (`{r3['category']}`): G3 `PASS@{r3['solved_round']}`（首轮 {rd1['passed_count']}/{rd1['total_count']}，`{rd1['error_type']}`）\n"
                    f"  - 首轮失败断言: `{repr(rd1['failed_test'])}`\n"
                    f"  - 首轮报错末段: ```text\n{sanitize_stderr((rd1['stderr'] or '').strip())[-300:]}\n```"
                )
                if len(r3["rounds"]) > 1 and r3["rounds"][1].get("reflection"):
                    snippet = r3["rounds"][1]["reflection"].replace("\n", " ")[:260]
                    lines.append(f"  - G3 第 2 轮反思摘录: {snippet}...")
            lines.append("")

        # 5d. 上下文开销案例（G2/G3 均首轮通过）
        overhead = [
            tid
            for tid in task_ids
            if tid in g2_map
            and tid in g3_map
            and g2_map[tid]["rounds"][0]["passed"]
            and g3_map[tid]["rounds"][0]["passed"]
        ]
        if overhead:
            lines.append("### 5.4 上下文开销案例（G2 与 G3 均首轮通过）")
            for tid in overhead:
                t2 = g2_map[tid]["total_prompt_tokens"] + g2_map[tid]["total_completion_tokens"]
                t3 = g3_map[tid]["total_prompt_tokens"] + g3_map[tid]["total_completion_tokens"]
                lines.append(f"- **`{tid}`**: G2 `{t2}` tokens vs G3 `{t3}` tokens ({t3 / t2:.2f}x)")
            lines.append("")

    return "\n".join(lines)


def make_charts(
    runs: dict[str, tuple[Path, dict]],
    figures_dir: Path,
    max_rounds: int,
) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("未检测到 matplotlib，已跳过画图（可执行 `pip install matplotlib` 后重跑）。")
        return False

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 10})

    palette = {"g0": "#7f8c8d", "g1": "#e67e22", "g2": "#2980b9", "g3": "#27ae60"}

    # 图 1：按轮次展开的累计通过率曲线
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=150)
    xs = list(range(1, max_rounds + 1))
    for mode, (_, st) in runs.items():
        if mode == "g0":
            base = st["cum_pass"][0] * 100
            ax.axhline(
                base,
                color=palette[mode],
                linestyle="--",
                linewidth=1.5,
                label=f"{MODE_LABELS[mode]} ({base:.1f}%)",
            )
            ax.scatter([1], [base], color=palette[mode], s=45, zorder=5)
        else:
            ys = [v * 100 for v in st["cum_pass"]]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.2,
                color=palette[mode],
                label=MODE_LABELS[mode],
            )
    ax.set_xticks(xs)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Round (Feedback Budget)")
    ax.set_ylabel("Cumulative Pass Rate (%)")
    ax.set_title("Test-Set Cumulative Pass Rate by Round")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "pass_curve.png")
    plt.close(fig)

    # 图 2：总 Token 拆解（Prompt vs Completion）与平均轮数
    mode_keys = list(runs.keys())
    short_labels = [m.upper() for m in mode_keys]
    prompts = [runs[m][1]["prompt_tokens"] for m in mode_keys]
    comps = [runs[m][1]["comp_tokens"] for m in mode_keys]
    avg_r = [runs[m][1]["avg_rounds"] for m in mode_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=150)
    ax1.bar(short_labels, prompts, color="#5dade2", label="Prompt tokens")
    ax1.bar(short_labels, comps, bottom=prompts, color="#2e86c1", label="Completion tokens")
    totals = [p + c for p, c in zip(prompts, comps)]
    max_total = max(totals)
    for idx, total in enumerate(totals):
        ax1.text(idx, total + max_total * 0.025, f"{total}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, max_total * 1.18)
    ax1.set_ylabel("Total Test-Time Tokens")
    ax1.set_title("Token Breakdown (Prompt vs. Completion)")
    ax1.legend(loc="upper left", frameon=True)

    bar_colors = [palette[m] for m in mode_keys]
    ax2.bar(short_labels, avg_r, color=bar_colors)
    for idx, v in enumerate(avg_r):
        ax2.text(idx, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, max(avg_r) + 0.5)
    ax2.set_ylabel("Average Rounds Used")
    ax2.set_title("Average Iterations per Task")

    fig.tight_layout()
    fig.savefig(figures_dir / "efficiency_tokens.png")
    plt.close(fig)

    # 图 3：首轮失败类别分布
    cats = sorted({c for _, (_, st) in runs.items() for c in st["r1_fail_cats"]})
    if cats:
        fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
        width = 0.8 / len(mode_keys)
        x_base = list(range(len(cats)))
        for i, mode in enumerate(mode_keys):
            offsets = [x - 0.4 + width * (i + 0.5) for x in x_base]
            vals = [runs[mode][1]["r1_fail_cats"].get(c, 0) for c in cats]
            ax.bar(offsets, vals, width=width, color=palette[mode], label=mode.upper())
        ax.set_xticks(x_base)
        ax.set_xticklabels(cats)
        ax.set_ylabel("Round-1 Failure Count")
        ax.set_title("Round-1 Failures by Rule Category")
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        fig.savefig(figures_dir / "r1_failure_by_category.png")
        plt.close(fig)

    return True


def parse_labeled_paths(items: list[str]) -> list[tuple[str, Path]]:
    """解析 `label=path` 格式的参数列表；若无 `=` 则自动用文件 stem 或 genN 命名。"""
    parsed: list[tuple[str, Path]] = []
    for idx, raw in enumerate(items, start=1):
        if "=" in raw:
            label, p = raw.split("=", 1)
            parsed.append((label.strip(), Path(p.strip())))
        else:
            parsed.append((f"Gen{idx}", Path(raw.strip())))
    return parsed


def build_evolution_report(
    gen_entries: list[dict],
    max_rounds: int,
) -> str:
    lines = ["# mini-rsi-coder 多代规则演化对比报告\n"]
    lines.append("## 1. 各代规则库指标变化")
    lines.append(
        f"| Generation | Rules | Pass@1 | Pass@{max_rounds} / Final | Avg Rounds "
        "| Test Tokens | Cumulative Extract Tokens | Amortized / Task |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for entry in gen_entries:
        st = entry["stats"]
        lc = entry["lesson_cost"]
        n = st["n"]
        rules_str = str(lc["rules_count"]) if lc and lc.get("rules_count") is not None else "—"
        ext_tok = lc.get("extract_tokens") if lc else None
        ext_str = str(ext_tok) if ext_tok is not None else "—"
        amort = (st["total_tokens"] + (ext_tok or 0)) / n
        p1 = f"{st['r1_pass']}/{n} ({st['r1_pass'] / n:.1%})"
        pk = f"{st['final_pass']}/{n} ({st['final_pass'] / n:.1%})"
        lines.append(
            f"| {entry['label']} | {rules_str} | {p1} | {pk} | {st['avg_rounds']:.2f} "
            f"| {st['total_tokens']} | {ext_str} | {amort:.1f} |"
        )
    lines.append("")

    # 2. 各代演化变更摘录
    has_changelog = any(
        entry["lesson_cost"] and entry["lesson_cost"].get("changelog")
        for entry in gen_entries
    )
    if has_changelog:
        lines.append("## 2. 规则库演化变更摘录（淘汰 / 合并 / 新增）")
        for entry in gen_entries:
            lc = entry["lesson_cost"]
            cl = lc.get("changelog") if lc else None
            if not cl:
                continue
            pruned = cl.get("pruned", [])
            merged = cl.get("merged", [])
            added = cl.get("added", [])
            lines.append(
                f"### {entry['label']}（淘汰 {len(pruned)} / 合并 {len(merged)} / 新增 {len(added)}）"
            )
            for p in pruned:
                lines.append(f"- **淘汰** `{p.get('id', '?')}`：{p.get('reason', '')}")
            for m in merged:
                lines.append(f"- **合并** `{m.get('from', [])}` → {m.get('into', '')}")
            for a in added:
                lines.append(f"- **新增**：{a.get('rule', '')}（来源：{a.get('source', '')}）")
            lines.append("")

    return "\n".join(lines)


def make_evolution_chart(gen_entries: list[dict], figures_dir: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("未检测到 matplotlib，已跳过演化曲线绘制。")
        return False

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 10})

    labels = [e["label"] for e in gen_entries]
    xs = list(range(len(labels)))
    p1 = [e["stats"]["r1_pass"] / e["stats"]["n"] * 100 for e in gen_entries]
    pk = [e["stats"]["final_pass"] / e["stats"]["n"] * 100 for e in gen_entries]
    avg_r = [e["stats"]["avg_rounds"] for e in gen_entries]
    test_tok = [e["stats"]["total_tokens"] for e in gen_entries]
    rules_cnt = [
        (e["lesson_cost"]["rules_count"] if e["lesson_cost"] and e["lesson_cost"].get("rules_count") is not None else 0)
        for e in gen_entries
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=150)

    # 左图：Pass@1 & Final Pass 演化曲线 + 规则条数柱状图
    ax1_bar = None
    if any(rules_cnt):
        ax1_bar = ax1.twinx()
        ax1_bar.bar(xs, rules_cnt, width=0.38, color="#bdc3c7", alpha=0.45, label="Rule Count")
        ax1_bar.set_ylabel("Rule Count", color="#7f8c8d")
        ax1_bar.set_ylim(0, max(rules_cnt) * 1.4 + 1)
        ax1_bar.grid(False)
    ax1.plot(xs, p1, marker="o", linewidth=2.2, color="#27ae60", label="Pass@1 (%)")
    ax1.plot(xs, pk, marker="s", linewidth=2.0, linestyle="--", color="#2980b9", label="Final Pass (%)")
    for x, v in zip(xs, p1):
        ax1.text(x, v + 3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#1e8449")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_title("Multi-Generation Pass Rate & Rule Count")
    h_l1, l_l1 = ax1.get_legend_handles_labels()
    if ax1_bar is not None:
        h_r1, l_r1 = ax1_bar.get_legend_handles_labels()
        ax1.legend(h_l1 + h_r1, l_l1 + l_r1, loc="lower right", frameon=True)
    else:
        ax1.legend(loc="lower right", frameon=True)

    # 右图：Test Tokens（柱）与 Avg Rounds（折线）
    ax2.bar(xs, test_tok, width=0.45, color="#5dade2", label="Test Tokens")
    max_tok = max(test_tok) if test_tok else 1
    for x, t in zip(xs, test_tok):
        ax2.text(x, t + max_tok * 0.025, f"{t}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max_tok * 1.22)
    ax2.set_ylabel("Total Test-Time Tokens", color="#2471a3")
    ax2.set_title("Efficiency Across Generations")

    ax2_r = ax2.twinx()
    ax2_r.plot(xs, avg_r, marker="D", linewidth=2.2, color="#e67e22", label="Avg Rounds")
    ax2_r.set_ylabel("Average Rounds Used", color="#ca6f1e")
    ax2_r.set_ylim(0, max(avg_r) + 0.8)
    ax2_r.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(figures_dir / "evolution_curve.png")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 mini-rsi-coder 实验日志并生成图表与报告")
    parser.add_argument("--results-dir", default="results", help="日志目录")
    parser.add_argument("--prefix", default="test_tasks", help="日志前缀（如 test_tasks）")
    parser.add_argument("--tag", default="run1", help="实验标签（留空则匹配每种 mode 最新一份）")
    parser.add_argument("--max-rounds", type=int, default=4, help="最大轮数")
    parser.add_argument("--figures-dir", default="figures", help="图表输出目录")
    parser.add_argument("--report", default="results/summary_report.md", help="Markdown 汇总报告路径")
    parser.add_argument("--lessons", default="", help="可选：G3 使用的 lessons.json 路径（用于计算提炼摊销成本）")
    parser.add_argument("--extract-tokens", type=int, default=None, help="可选：手动指定提炼规则耗费的总 Token 数")
    parser.add_argument("--evolution", action="store_true", help="启用多代规则演化对比模式（生成 evolution_curve.png）")
    parser.add_argument("--gen-logs", nargs="+", default=[], help="多代演化日志列表，如 Gen1=a.jsonl Gen2=b.jsonl Gen3=c.jsonl")
    parser.add_argument("--gen-lessons", nargs="*", default=[], help="可选：与 --gen-logs 对应的规则库列表，如 Gen1=l1.json Gen2=l2.json")
    args = parser.parse_args()

    if args.evolution:
        if not args.gen_logs:
            raise SystemExit("--evolution 模式需要通过 --gen-logs 指定多代评测日志（如 Gen1=a.jsonl Gen2=b.jsonl）。")
        log_pairs = parse_labeled_paths(args.gen_logs)
        lesson_map = dict(parse_labeled_paths(args.gen_lessons)) if args.gen_lessons else {}
        gen_entries = []
        for label, log_path in log_pairs:
            if not log_path.exists():
                raise SystemExit(f"找不到演化日志文件：{log_path}")
            recs = load_jsonl(log_path)
            if not recs:
                continue
            lp = lesson_map.get(label)
            if lp is None and recs[0].get("lessons_path"):
                lp = Path(recs[0]["lessons_path"])
            gen_entries.append(
                {
                    "label": label,
                    "log_path": log_path,
                    "stats": summarize_mode(recs, args.max_rounds),
                    "lesson_cost": load_lesson_cost_info(lp),
                }
            )
        if not gen_entries:
            raise SystemExit("未读取到任何有效的演化日志记录。")

        report_text = build_evolution_report(gen_entries, args.max_rounds)
        report_path = Path(args.report) if args.report != "results/summary_report.md" else Path("results/evolution_report.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text, encoding="utf-8")
        plotted = make_evolution_chart(gen_entries, Path(args.figures_dir))
        print(report_text)
        print(f"演化报告已写入：{report_path}")
        if plotted:
            print(f"演化图表已写入：{args.figures_dir}/evolution_curve.png")
        return

    results_dir = Path(args.results_dir)
    runs: dict[str, tuple[Path, dict]] = {}
    g3_lessons_hint: Path | None = None
    for mode in MODES:
        path = find_latest_log(results_dir, args.prefix, mode, args.tag)
        if path is None:
            continue
        records = load_jsonl(path)
        if records:
            runs[mode] = (path, summarize_mode(records, args.max_rounds))
            if mode == "g3" and records[0].get("lessons_path"):
                g3_lessons_hint = Path(records[0]["lessons_path"])

    if not runs:
        raise SystemExit(f"在 {results_dir} 中未找到匹配 {args.prefix}_*_{args.tag} 的 JSONL 日志。")

    lessons_path = Path(args.lessons) if args.lessons else (g3_lessons_hint or (Path("lessons.json") if Path("lessons.json").exists() else None))
    lesson_cost = load_lesson_cost_info(lessons_path, override_extract_tokens=args.extract_tokens)

    report_text = build_report(runs, args.max_rounds, lesson_cost=lesson_cost)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    plotted = make_charts(runs, Path(args.figures_dir), args.max_rounds)

    print(report_text)
    print(f"报告已写入：{report_path}")
    if plotted:
        print(f"图表已写入：{args.figures_dir}/pass_curve.png, efficiency_tokens.png, r1_failure_by_category.png")


if __name__ == "__main__":
    main()