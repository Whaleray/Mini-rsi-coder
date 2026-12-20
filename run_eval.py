from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from agent import load_client, solve_task


def load_lessons(path_str: str) -> list[str]:
    path = Path(path_str)
    if not path.exists():
        raise SystemExit(f"找不到规则库文件：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("lessons", []) if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise SystemExit(f"规则库文件 {path} 为空或格式不正确（需要非空列表或含 lessons 字段的对象）。")
    return [str(x).strip() for x in items if str(x).strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-rsi-coder 实验评测脚本")
    parser.add_argument("--tasks", default="data/dev_tasks.json", help="题库 JSON 路径")
    parser.add_argument("--mode", choices=["g0", "g1", "g2", "g3"], default="g0", help="实验组别")
    parser.add_argument("--lessons", default="", help="G3 专用：冻结的 lessons.json 路径")
    parser.add_argument("--max-rounds", type=int, default=4, help="G1/G2/G3 最大尝试轮数")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度")
    parser.add_argument("--timeout", type=float, default=3.0, help="单题沙盒超时秒数")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0 表示全部）")
    parser.add_argument("--tag", default="", help="可选实验标签（如 run1 / run2）")
    parser.add_argument("--output", default="", help="输出 JSONL 路径（默认自动命名）")
    parser.add_argument("--resume", action="store_true", help="配合 --output 使用：跳过已完成的 task_id 并追加写入")
    args = parser.parse_args()

    tasks_path = Path(args.tasks)
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit(f"题库为空：{tasks_path}")

    lessons: list[str] | None = None
    lessons_path: str | None = None
    if args.mode == "g3":
        if not args.lessons:
            raise SystemExit("g3 模式需要通过 --lessons 指定冻结的规则库文件（例如 --lessons lessons.json）。")
        lessons = load_lessons(args.lessons)
        lessons_path = args.lessons

    client, model = load_client()

    if args.resume and not args.output:
        raise SystemExit("--resume 需要配合 --output 指定已有日志路径。")

    if args.output:
        output_path = Path(args.output)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag_part = f"_{args.tag}" if args.tag else ""
        output_path = Path("results") / f"{tasks_path.stem}_{args.mode}{tag_part}_{ts}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    done_ids: set[str] = set()
    if args.resume and output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records.append(rec)
                done_ids.add(rec["task_id"])

    extra = f" | lessons={len(lessons)}" if lessons else ""
    resume_note = f" | resumed={len(done_ids)}" if done_ids else ""
    print(f"开始评测 | model={model} | mode={args.mode}{extra}{resume_note} | tasks={len(tasks)} | output={output_path}\n")

    file_mode = "a" if (args.resume and output_path.exists()) else "w"
    with output_path.open(file_mode, encoding="utf-8") as f:
        for idx, task in enumerate(tasks, start=1):
            if task["id"] in done_ids:
                print(f"[{idx}/{len(tasks)}] {task['id']} | SKIP (already completed)")
                continue
            t0 = time.perf_counter()
            record = solve_task(
                task=task,
                client=client,
                model=model,
                mode=args.mode,
                max_rounds=args.max_rounds,
                temperature=args.temperature,
                timeout=args.timeout,
                lessons=lessons,
                lessons_path=lessons_path,
            )
            elapsed = time.perf_counter() - t0
            records.append(record)

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

            last_round = record["rounds"][-1]
            status = f"PASS@{record['solved_round']}" if record["passed"] else f"FAIL({record['final_error_type']})"
            print(
                f"[{idx}/{len(tasks)}] {task['id']} | {status} "
                f"| score={last_round['passed_count']}/{last_round['total_count']} "
                f"| tokens={record['total_prompt_tokens']}+{record['total_completion_tokens']} "
                f"| {elapsed:.1f}s"
            )

    n = len(records)
    pass1_cnt = sum(1 for r in records if r["rounds"][0]["passed"])
    passk_cnt = sum(1 for r in records if r["passed"])
    avg_rounds = sum(r["rounds_used"] for r in records) / n
    total_tokens = sum(r["total_prompt_tokens"] + r["total_completion_tokens"] for r in records)
    max_r = 1 if args.mode == "g0" else args.max_rounds
    print(
        f"\n完成 | Pass@1={pass1_cnt}/{n} ({pass1_cnt / n:.1%}) "
        f"| Pass@{max_r}={passk_cnt}/{n} ({passk_cnt / n:.1%}) "
        f"| 平均轮数={avg_rounds:.2f} | 总 tokens={total_tokens}"
    )


if __name__ == "__main__":
    main()