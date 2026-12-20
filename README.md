# Mini-rsi-coder

![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![OpenAI SDK](https://img.shields.io/badge/OpenAI%20SDK-Compatible%20API-412991?style=flat-square)
![Model](https://img.shields.io/badge/Model-deepseek--chat-4D6BFE?style=flat-square)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Charts-11557c?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)

面向**编程智能体反馈策略**的小型对照实验仓库：在同一套开发集 / 测试集与隔离沙盒判卷上，比较 **G0 单次生成、G1 朴素重试、G2 自我反思、G3 冻结经验规则** 四种策略的通过率、迭代轮数与 Token 消耗。

---

## 实验效果预览

在测试集 6 道题、默认最多 4 轮反馈、采样温度 `0.0` 的设定下，四组策略的总体指标如下（来源：[`results/summary_report.md`](results/summary_report.md)，对应 Test 集 `run1` 日志）：

| 策略 | N | Pass@1 | Pass@4 / Final | 平均轮数 | Prompt Tokens | Completion Tokens | Total Tokens |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| G0（Single-Shot） | 6 | `2/6 (33.3%)` | —（仅 1 轮） | `1.00` | 968 | 1366 | `2334` |
| G1（Naive Retry） | 6 | `2/6 (33.3%)` | `5/6 (83.3%)` | `2.17` | 7060 | 3263 | `10323` |
| G2（Self-Refine） | 6 | `2/6 (33.3%)` | **`6/6 (100.0%)`** | `2.00` | 5850 | 3579 | `9429` |
| G3（Frozen Lessons） | 6 | **`5/6 (83.3%)`** | **`6/6 (100.0%)`** | **`1.17`** | 4356 | 2628 | **`6984`** |

G0 / G1 / G2 的首轮通过率同为 `33.3%`；G3 将 Pass@1 提升到 `83.3%`，并以更少的平均轮数达到与 G2 相同的最终通过率。G3 的总 Token 为 `6984`，低于 G2 的 `9429` 与 G1 的 `10323`。

<p align="center">
  <img src="figures/pass_curve.png" alt="Test-Set Cumulative Pass Rate by Round" width="96%" />
  <br />
  <sub>测试集按轮次展开的累计通过率：G0 停在 33.3%；G1 最终 83.3%；G2 在第 3 轮达到 100%；G3 首轮即为 83.3%，第 2 轮达到 100%</sub>
</p>

<p align="center">
  <img src="figures/efficiency_tokens.png" alt="Token Breakdown and Average Iterations" width="96%" />
  <br />
  <sub>左：测试期 Prompt / Completion Token 拆解；右：每题平均迭代轮数（G0 `1.00`，G1 `2.17`，G2 `2.00`，G3 `1.17`）</sub>
</p>

| 首轮失败类别分布 | 失败轮次错误类型 |
| :---: | :---: |
| ![Round-1 Failures by Rule Category](figures/r1_failure_by_category.png) | G0 / G1 / G2 首轮失败均为 `parser_escape: 2`、`decimal_policy: 1`、`spec_boundary: 1`；G3 仅剩 `parser_escape: 1`。四组全部失败轮次的错误类型均为 `AssertionError`（G0 `4`、G1 `8`、G2 `6`、G3 `1`） |
| 三类规则在 G0–G2 上均出现首轮失败；G3 在 `decimal_policy` 与 `spec_boundary` 上首轮失败数为 0 | 失败均来自断言未通过，而不是语法错误或超时 |

### 逐题结果与 Token 消耗

| Task | Category | G0 | G1 | G2 | G3 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `test_001` | `decimal_policy` | FAIL 5/6 (303) | PASS@2 (922) | PASS@2 (1069) | PASS@1 (851) |
| `test_002` | `decimal_policy` | PASS@1 (355) | PASS@1 (355) | PASS@1 (377) | PASS@1 (1085) |
| `test_003` | `parser_escape` | FAIL 3/6 (483) | FAIL 3/6 (4777) | PASS@2 (1699) | PASS@2 (2516) |
| `test_004` | `parser_escape` | FAIL 4/6 (498) | PASS@3 (2979) | PASS@3 (3398) | PASS@1 (977) |
| `test_005` | `spec_boundary` | PASS@1 (412) | PASS@1 (412) | PASS@1 (412) | PASS@1 (819) |
| `test_006` | `spec_boundary` | FAIL 2/5 (283) | PASS@2 (878) | PASS@3 (2474) | PASS@1 (736) |

- **正迁移**：`test_001` 由 G2 `PASS@2` 变为 G3 `PASS@1`；`test_004` 由 G2 `PASS@3` 变为 G3 `PASS@1`；`test_006` 由 G2 `PASS@3` 变为 G3 `PASS@1`。
- **残留失败**：`test_003` 在 G1 的 4 轮内仍未通过（最终 `3/6`）；G3 首轮 `4/6`，第 2 轮通过。
- **上下文开销**：`test_002` 与 `test_005` 在 G2 / G3 均首轮通过，但 G3 分别消耗 `1085` / `819` tokens，约为 G2 的 `2.88x` / `1.99x`。

---

## 实验流程

```mermaid
flowchart LR
    A["data/dev_tasks.json<br/>开发集题目"] --> B["run_eval.py --mode g1<br/>开发集失败轨迹"]
    B --> C["extract_lessons.py<br/>提炼 Gen 1 通用规则"]
    C --> D["lessons.json<br/>冻结规则库"]
    D -->|"多代演化（可选）"| I["evolve_lessons.py<br/>统计命中/淘汰/合并新错因"]
    I -->|"Gen 2 → Gen 3"| D
    E["data/test_tasks.json<br/>测试集题目"] --> F["run_eval.py<br/>G0 / G1 / G2 / G3"]
    D --> F
    F --> G["sandbox.py<br/>子进程断言判卷"]
    F --> H["analyze.py<br/>摊销成本 + 演化曲线报告"]
```

G2 与 G3 使用同一套三步反思反馈（错因分析 → 修改计划 → 修正代码），以便把规则库作为唯一对照变量。G3 仅在系统提示中附加冻结的 `lessons.json`。

---

## 模块导航

### 1. 解题与隔离判卷

| 脚本 | 作用 | 核心内容 |
| --- | --- | --- |
| [`agent.py`](agent.py) | 按策略解题 | 从 `.env` 读取 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`；`g0` 只跑 1 轮，`g1` 朴素重试，`g2`/`g3` 要求三步反思；默认 `temperature=0.0`、`max_tokens=2048` |
| [`sandbox.py`](sandbox.py) | 隔离判卷 | 在临时目录与 `python -I` 子进程中加载候选代码并逐条执行断言；默认超时 `3.0` 秒；将临时路径与本机用户路径替换为占位符。直接运行可对 `dev_001` 做正确实现 / 逻辑漏判 / 语法错误 / 死循环自检 |

### 2. 评测与规则提炼

| 脚本 | 作用 | 核心内容 |
| --- | --- | --- |
| [`run_eval.py`](run_eval.py) | 批量评测入口 | `--tasks`、`--mode g0/g1/g2/g3`、`--lessons`（G3 必填）、`--max-rounds`（默认 4）、`--temperature`、`--timeout`、`--limit`、`--tag`、`--output`、`--resume`（断点续跑）；日志默认写入 `results/` |
| [`extract_lessons.py`](extract_lessons.py) | 从 Dev 失败提炼 Gen 1 规则 | `--logs` 支持通配符；默认拦截测试集防泄漏；自动记录 `extractor_usage` 与 `dev_eval_usage` 用于摊销成本核算；输出含 `rule_items` 与 `lessons` 的 JSON |
| [`evolve_lessons.py`](evolve_lessons.py) | 规则淘汰与多代演化 | 统计上一代规则在新批 Dev 任务上的命中与帮助次数，淘汰 0 命中/冲突/啰嗦规则、合并重复并纳入新错因，生成 Gen 2 / Gen 3 规则库；支持 `--dry-run` 离线查看战绩 |

### 3. 分析与可视化

| 脚本 | 作用 | 核心内容 |
| --- | --- | --- |
| [`analyze.py`](analyze.py) | 汇总报告、摊销成本与多代曲线 | 默认汇总 G0–G3 并自动核算 `Amortized Cost`（提炼成本摊销与回本题目数）；加上 `--evolution` 可对比 Gen 1 → Gen 2 → Gen 3 并绘制 `figures/evolution_curve.png` |

### 4. 数据与冻结产物

| 文件 | 内容 |
| --- | --- |
| [`data/dev_tasks.json`](data/dev_tasks.json) | 6 道开发集：`decimal_policy` / `parser_escape` / `spec_boundary` 各 2 题 |
| [`data/test_tasks.json`](data/test_tasks.json) | 6 道测试集，类别划分与开发集相同，题目与入口函数不同 |
| [`lessons.json`](lessons.json) | 由 `deepseek-chat` 从 Dev 失败题 `dev_001`、`dev_003`、`dev_004`、`dev_005`、`dev_006` 提炼的 **11** 条通用检查规则 |
| [`results/summary_report.md`](results/summary_report.md) | Test 集 `run1` 的总体指标、逐题结果、失败归因与案例摘录 |
| [`requirements.txt`](requirements.txt) | `openai`、`python-dotenv`、`matplotlib` |

开发集题目：

| ID | 类别 | 入口函数 | 断言数 |
| --- | --- | --- | :---: |
| `dev_001` | `decimal_policy` | `round_currency_items` | 5 |
| `dev_002` | `decimal_policy` | `split_bill_cents` | 5 |
| `dev_003` | `parser_escape` | `split_escaped_csv` | 7 |
| `dev_004` | `parser_escape` | `extract_quoted_fields` | 5 |
| `dev_005` | `spec_boundary` | `subtract_intervals` | 5 |
| `dev_006` | `spec_boundary` | `rank_records` | 5 |

测试集题目：

| ID | 类别 | 入口函数 | 断言数 |
| --- | --- | --- | :---: |
| `test_001` | `decimal_policy` | `apply_discounts_and_round` | 6 |
| `test_002` | `decimal_policy` | `allocate_budget_units` | 6 |
| `test_003` | `parser_escape` | `parse_kv_pairs` | 6 |
| `test_004` | `parser_escape` | `tokenize_shell_like` | 6 |
| `test_005` | `spec_boundary` | `total_covered_length` | 5 |
| `test_006` | `spec_boundary` | `dedup_and_sort_events` | 5 |

---

## 快速开始

### 安装依赖

```powershell
python -m pip install -r requirements.txt
```

在仓库根目录创建 `.env`，填入真实的 `LLM_API_KEY`。未设置时，`LLM_BASE_URL` 默认为 `https://api.deepseek.com`，`LLM_MODEL` 默认为 `deepseek-chat`。`.env` 已被 `.gitignore` 忽略。

### 运行示例

```powershell
# 1. 沙盒自检（不调用模型）
python sandbox.py

# 2. 开发集 G1 评测，生成用于提炼规则的失败轨迹
python run_eval.py --tasks data/dev_tasks.json --mode g1 --tag v2

# 3. 从 Dev 日志提炼规则并写入 lessons.json（跑 Test 前请人工通读，确认没有硬编码题号或答案）
python extract_lessons.py --logs "results/dev_tasks_g1_*.jsonl" --output lessons.json

# 4. 测试集四组对照；G3 必须指定冻结规则库
python run_eval.py --tasks data/test_tasks.json --mode g0 --tag run1
python run_eval.py --tasks data/test_tasks.json --mode g1 --tag run1
python run_eval.py --tasks data/test_tasks.json --mode g2 --tag run1
python run_eval.py --tasks data/test_tasks.json --mode g3 --lessons lessons.json --tag run1

# 5. 汇总 Test 日志，生成报告、摊销成本分析与图表
python analyze.py --prefix test_tasks --tag run1 --lessons lessons.json

# 6. （可选）多代规则淘汰与演化：Gen 1 -> Gen 2 -> Gen 3
python evolve_lessons.py --prev-lessons lessons.json --logs "results/dev_batch2_g3_*.jsonl" --baseline-logs "results/dev_batch2_g2_*.jsonl" --output lessons_gen2.json --dry-run
python evolve_lessons.py --prev-lessons lessons.json --logs "results/dev_batch2_g3_*.jsonl" --baseline-logs "results/dev_batch2_g2_*.jsonl" --output lessons_gen2.json
python analyze.py --evolution --gen-logs Gen1=results/test_tasks_g3_gen1.jsonl Gen2=results/test_tasks_g3_gen2.jsonl Gen3=results/test_tasks_g3_gen3.jsonl --gen-lessons Gen1=lessons.json Gen2=lessons_gen2.json Gen3=lessons_gen3.json
```

仓库已包含冻结的 [`lessons.json`](lessons.json) 与本次 `run1` 的汇总报告、图表；复现评测仍需可用的 API 密钥。

---

## 仓库结构

```text
Mini-rsi-coder/
├── agent.py                      # 四种策略的解题循环、提示组装与代码提取
├── sandbox.py                    # 子进程隔离判卷与路径脱敏
├── run_eval.py                   # 按 mode 批量评测并写出 JSONL 日志
├── extract_lessons.py            # 从 Dev 失败日志提炼 Gen 1 规则与成本元数据
├── evolve_lessons.py             # 统计规则命中/帮助，淘汰冗长无效规则并演化下一代
├── analyze.py                    # 汇总指标、摊销成本（Amortized Cost）与多代演化图
├── data/
│   ├── dev_tasks.json            # 6 道开发集题目
│   └── test_tasks.json           # 6 道测试集题目
├── lessons.json                  # 冻结的 11 条跨任务检查规则
├── results/
│   └── summary_report.md         # Test 集 run1 汇总报告
├── figures/
│   ├── pass_curve.png            # 按轮次累计通过率
│   ├── efficiency_tokens.png     # Token 拆解与平均轮数
│   └── r1_failure_by_category.png
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 说明

- **样本规模**：开发集与测试集各 6 题，三类规则各 2 题；上表指标对应一次 Test `run1`，用于观察策略差异，而不是大规模基准结论。
- **规则来源**：`lessons.json` 只根据开发集失败记录生成。`extract_lessons.py` 默认拒绝测试集日志，避免把测试题信息写进规则库。
- **日志与密钥**：`results/*.jsonl` 与 `.env` 不纳入版本库；仓库内保留的是汇总报告、图表和冻结规则。请勿把 API 密钥写入 README 或提交到 Git。
- **判卷边界**：候选代码通过 `python -I` 在独立子进程和临时目录中执行，默认单题超时 `3.0` 秒；这属于**进程级隔离**而非操作系统级安全沙盒，适用于受控实验，不建议直接运行不可信来源的任意代码。本次 Test `run1` 的失败轮次全部记为 `AssertionError`。
