from __future__ import annotations

import os
import re
import time
from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

from sandbox import run_with_tests

SYSTEM_PROMPT = (
    "你是一个 Python 算法工程师。请只实现题目要求的函数，必要时仅导入 Python 标准库。"
    "不要在代码顶层编写 print 调试输出、示例调用或 assert 测试。"
    "请将完整代码放在一个 ```python ... ``` 代码块中。"
)

CODE_BLOCK_RE = re.compile(
    r"```([a-zA-Z0-9_+-]*)[^\S\r\n]*\r?\n(.*?)```",
    re.DOTALL,
)


def load_client() -> tuple[OpenAI, str]:
    """从 .env 读取 DeepSeek（或任意 OpenAI 兼容接口）配置并创建客户端。"""
    load_dotenv()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
    model = os.getenv("LLM_MODEL", "deepseek-chat").strip()

    if not api_key or api_key == "replace_with_your_api_key":
        raise RuntimeError("请先在项目根目录创建 .env 并填入真实的 LLM_API_KEY。")

    client = OpenAI(api_key=api_key, base_url=base_url)
    return client, model


def build_system_prompt(lessons: list[str] | None = None) -> str:
    """组装系统提示；仅 G3 模式会附加冻结的跨任务经验规则。"""
    if not lessons:
        return SYSTEM_PROMPT
    rules_text = "\n".join(f"{idx}. {rule}" for idx, rule in enumerate(lessons, start=1))
    return (
        f"{SYSTEM_PROMPT}\n\n"
        "以下是从过往开发任务的失败记录中总结的通用检查清单。"
        "编写和修改代码时请逐条核对是否适用：\n"
        f"{rules_text}"
    )


def extract_code(text: str) -> str:
    """从模型回答中提取 Python 代码；优先选标记为 python 且含 def 的最后一个代码块。"""
    matches = [
        (lang.lower(), body.strip())
        for lang, body in CODE_BLOCK_RE.findall(text)
        if body.strip()
    ]
    if not matches:
        return text.strip()

    py_def = [b for lang, b in matches if lang in ("python", "py") and "def " in b]
    any_def = [b for _, b in matches if "def " in b]
    py_only = [b for lang, b in matches if lang in ("python", "py")]
    candidates = py_def or any_def or py_only or [b for _, b in matches]
    return candidates[-1]


def extract_reflection(text: str, limit: int = 1000) -> str:
    """截取代码块之前的反思/分析文本，便于后续做案例复盘。"""
    match = CODE_BLOCK_RE.search(text)
    if not match:
        return ""
    return text[: match.start()].strip()[:limit]


def call_llm(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    timeout: float = 60.0,
    max_retries: int = 3,
) -> dict:
    """调用一次对话接口（带超时与指数退避重试），返回文本内容和 token 用量。"""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                timeout=timeout,
            )
            content = resp.choices[0].message.content or ""
            usage = resp.usage
            return {
                "content": content,
                "prompt_tokens": (getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": (getattr(usage, "completion_tokens", 0) or 0),
            }
        except (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(2.0 ** attempt)
    assert last_exc is not None
    raise last_exc


def build_initial_user_prompt(task: dict) -> str:
    return (
        f"{task['prompt']}\n\n"
        f"请确保函数名严格为 `{task['entry_point']}`，并输出完整可运行的 Python 代码块。"
    )


def build_retry_feedback(eval_res: dict, mode: str) -> str:
    """按实验组生成下一轮反馈；G2 和 G3 保持完全一致以隔离规则库变量。"""
    parts = [
        f"你的代码未通过测试：{eval_res['passed_count']}/{eval_res['total_count']} 条通过。",
        f"错误类型：{eval_res['error_type']}",
    ]
    if eval_res.get("failed_test"):
        parts.append(f"第一条失败测试：{eval_res['failed_test']}")
    if eval_res.get("stderr"):
        parts.append(f"报错信息：\n{eval_res['stderr']}")

    if mode == "g1":
        parts.append("请修正代码，并只输出完整的 Python 代码块（```python ... ```）。")
    else:
        parts.append(
            "请在同一条回复中严格按以下 3 步作答：\n"
            "1. 错因分析：用 1~2 句话指出导致当前失败的具体原因；\n"
            "2. 修改计划：列出需要修正的逻辑或边界条件；\n"
            "3. 修正代码：输出完整的 Python 代码块（```python ... ```）。"
        )
    return "\n".join(parts)


def solve_task(
    task: dict,
    client: OpenAI,
    model: str,
    mode: str = "g0",
    max_rounds: int = 4,
    temperature: float = 0.0,
    timeout: float = 3.0,
    lessons: list[str] | None = None,
    lessons_path: str | None = None,
) -> dict:
    """按指定策略（g0/g1/g2/g3）解一道题，返回完整逐轮轨迹。"""
    if mode not in ("g0", "g1", "g2", "g3"):
        raise ValueError(f"不支持的 mode={mode}，可选值：g0 / g1 / g2 / g3")
    if mode == "g3" and not lessons:
        raise ValueError("g3 模式必须传入非空的 lessons 规则列表。")

    active_lessons = lessons if mode == "g3" else None
    effective_max_rounds = 1 if mode == "g0" else max_rounds
    messages = [
        {"role": "system", "content": build_system_prompt(active_lessons)},
        {"role": "user", "content": build_initial_user_prompt(task)},
    ]

    rounds = []
    passed_any = False
    solved_round = None
    last_error_type = None
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for r in range(1, effective_max_rounds + 1):
        llm_res = call_llm(client, model, messages, temperature=temperature)
        code = extract_code(llm_res["content"])
        reflection = extract_reflection(llm_res["content"]) if (mode in ("g2", "g3") and r > 1) else ""
        eval_res = run_with_tests(code, task["tests"], timeout=timeout)

        total_prompt_tokens += llm_res["prompt_tokens"]
        total_completion_tokens += llm_res["completion_tokens"]

        rounds.append(
            {
                "round": r,
                "code": code,
                "reflection": reflection,
                "passed": eval_res["passed"],
                "passed_count": eval_res["passed_count"],
                "total_count": eval_res["total_count"],
                "error_type": eval_res["error_type"],
                "failed_test": eval_res["failed_test"],
                "stderr": eval_res["stderr"],
                "prompt_tokens": llm_res["prompt_tokens"],
                "completion_tokens": llm_res["completion_tokens"],
            }
        )

        if eval_res["passed"]:
            passed_any = True
            solved_round = r
            last_error_type = None
            break

        last_error_type = eval_res["error_type"]
        if r < effective_max_rounds:
            messages.append({"role": "assistant", "content": llm_res["content"]})
            messages.append({"role": "user", "content": build_retry_feedback(eval_res, mode)})

    return {
        "task_id": task["id"],
        "category": task.get("category", "unknown"),
        "mode": mode,
        "model": model,
        "temperature": temperature,
        "max_rounds": effective_max_rounds,
        "lessons_path": lessons_path if mode == "g3" else None,
        "lessons_count": len(active_lessons) if active_lessons else 0,
        "passed": passed_any,
        "solved_round": solved_round,
        "rounds_used": len(rounds),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "final_error_type": last_error_type,
        "rounds": rounds,
    }