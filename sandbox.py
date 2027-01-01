import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
WIN_TEMP_RE = re.compile(
    r"[A-Za-z]:\\Users\\[^\\/\r\n'\"]+\\AppData\\Local\\Temp\\[^\\/\r\n'\"]+",
    re.IGNORECASE,
)
POSIX_USER_RE = re.compile(r"(?:/Users|/home)/[^/\r\n'\"]+")


def sanitize_stderr(text: str, tmpdir: str | None = None) -> str:
    """将临时目录与本机用户路径替换为占位符，避免报告或日志泄漏隐私。"""
    if not text:
        return text
    cleaned = text
    if tmpdir:
        candidates = {
            tmpdir,
            Path(tmpdir).as_posix(),
            str(Path(tmpdir).resolve()),
            Path(tmpdir).resolve().as_posix(),
        }
        for cand in sorted(candidates, key=len, reverse=True):
            cleaned = re.sub(re.escape(cand), "<TMP>", cleaned, flags=re.IGNORECASE)
    cleaned = WIN_TEMP_RE.sub("<TMP>", cleaned)
    cleaned = re.sub(r"<HOME>[\\/]+AppData[\\/]+Local[\\/]+Temp[\\/]+[^\\/\r\n'\"]+", "<TMP>", cleaned, flags=re.IGNORECASE)
    home = Path.home()
    for cand in sorted({str(home), home.as_posix()}, key=len, reverse=True):
        cleaned = re.sub(re.escape(cand), "<HOME>", cleaned, flags=re.IGNORECASE)
    cleaned = POSIX_USER_RE.sub("<HOME>", cleaned)
    return cleaned

# 在子进程中执行的判卷脚本（与模型代码隔离）
RUNNER_SCRIPT = r'''
import importlib.util
import json
import sys
import traceback
from pathlib import Path

solution_path = Path(sys.argv[1])
tests_path = Path(sys.argv[2])
result_path = Path(sys.argv[3])

tests = json.loads(tests_path.read_text(encoding="utf-8"))
result = {
    "passed": False,
    "passed_count": 0,
    "total_count": len(tests),
    "error_type": None,
    "failed_test": None,
    "stderr": "",
}

# 1. 先加载模型生成的 solution.py（抓语法错、顶层异常、import 错等）
try:
    spec = importlib.util.spec_from_file_location("solution", solution_path)
    if spec is None or spec.loader is None:
        raise ImportError("无法创建 solution.py 模块加载器")
    module = importlib.util.module_from_spec(spec)
    sys.modules["solution"] = module
    spec.loader.exec_module(module)
except (Exception, SystemExit) as exc:
    result["error_type"] = type(exc).__name__
    result["failed_test"] = "<import solution>"
    result["stderr"] = traceback.format_exc()[-1000:]
    result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    sys.exit(0)

# 2. 逐条运行断言测试，记录通过条数和第一条报错
for test_stmt in tests:
    try:
        # 每条测试拿到独立的命名空间副本，避免变量名互相污染
        ns = dict(vars(module))
        exec(test_stmt, ns)
        result["passed_count"] += 1
    except (Exception, SystemExit) as exc:
        if result["error_type"] is None:
            result["error_type"] = type(exc).__name__
            result["failed_test"] = test_stmt
            result["stderr"] = traceback.format_exc()[-1000:]

result["passed"] = result["total_count"] > 0 and result["passed_count"] == result["total_count"]
result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
'''


def run_with_tests(code: str, tests: list[str], timeout: float = 3.0) -> dict:
    """在独立临时目录和子进程中运行候选代码，并返回结构化判卷结果。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        solution_path = tmp / "solution.py"
        tests_path = tmp / "tests.json"
        runner_path = tmp / "runner.py"
        result_path = tmp / "result.json"

        solution_path.write_text(code, encoding="utf-8")
        tests_path.write_text(json.dumps(tests, ensure_ascii=False), encoding="utf-8")
        runner_path.write_text(RUNNER_SCRIPT, encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(runner_path),
                    str(solution_path),
                    str(tests_path),
                    str(result_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "passed_count": 0,
                "total_count": len(tests),
                "error_type": "TimeoutError",
                "failed_test": None,
                "stderr": f"Execution exceeded timeout of {timeout}s",
            }

        if not result_path.exists():
            raw_err = proc.stderr if proc.stderr else f"Process exited with code {proc.returncode}"
            return {
                "passed": False,
                "passed_count": 0,
                "total_count": len(tests),
                "error_type": "CrashError",
                "failed_test": None,
                "stderr": sanitize_stderr(raw_err, tmpdir)[-1000:],
            }
        data = json.loads(result_path.read_text(encoding="utf-8"))
        data["stderr"] = sanitize_stderr(data.get("stderr") or "", tmpdir)
        return data

if __name__ == "__main__":
    # 读取第 1 关准备的 dev_001，用 4 个假提交测试沙盒的各项能力
    tasks_path = Path(__file__).parent / "data" / "dev_tasks.json"
    task = json.loads(tasks_path.read_text(encoding="utf-8"))[0]
    tests = task["tests"]

    cases = [
        (
            "正确实现",
            """
from decimal import Decimal, ROUND_HALF_UP

def round_currency_items(amounts: list[str], tax_rate: str) -> list[str]:
    rate = Decimal(tax_rate)
    result = []
    for amount in amounts:
        value = (Decimal(amount) * (Decimal("1") + rate)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        if value == 0:
            value = Decimal("0.00")
        result.append(f"{value:.2f}")
    return result
""",
            True,
            None,
            5,
        ),
        (
            "逻辑漏判（未归一化负零）",
            """
from decimal import Decimal, ROUND_HALF_UP

def round_currency_items(amounts: list[str], tax_rate: str) -> list[str]:
    rate = Decimal(tax_rate)
    result = []
    for amount in amounts:
        value = (Decimal(amount) * (Decimal("1") + rate)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        result.append(f"{value:.2f}")
    return result
""",
            False,
            "AssertionError",
            4,
        ),
        (
            "语法错误（漏写冒号）",
            """
def round_currency_items(amounts: list[str], tax_rate: str) -> list[str]
    return []
""",
            False,
            "SyntaxError",
            0,
        ),
        (
            "死循环（验证超时截断）",
            """
def round_currency_items(amounts: list[str], tax_rate: str) -> list[str]:
    while True:
        pass
""",
            False,
            "TimeoutError",
            0,
        ),
    ]

    print(f"测试题目: {task['id']} ({task['entry_point']})\n")
    for name, sample_code, exp_pass, exp_err, exp_cnt in cases:
        res = run_with_tests(sample_code, tests, timeout=1.5)
        print(
            f"[{name}] passed={res['passed']} "
            f"| score={res['passed_count']}/{res['total_count']} "
            f"| error={res['error_type']} "
            f"| failed_test={res['failed_test']}"
        )
        assert res["passed"] == exp_pass, f"{name}: passed 不符合预期"
        assert res["error_type"] == exp_err, f"{name}: error_type 不符合预期"
        assert res["passed_count"] == exp_cnt, f"{name}: passed_count 不符合预期"

    print("\n第 2 关自检全部通过！")