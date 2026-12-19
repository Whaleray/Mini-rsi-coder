# mini-rsi-coder 实验汇总报告

## 1. 统计日志文件
- **G0**: `results\test_tasks_g0_run1_20261219_150514.jsonl`
- **G1**: `results\test_tasks_g1_run1_20261219_150523.jsonl`
- **G2**: `results\test_tasks_g2_run1_20261219_150538.jsonl`
- **G3**: `results\test_tasks_g3_run1_20261219_150556.jsonl`

## 2. 总体指标对比
| Mode | N | Pass@1 | Pass@4 / Final | Avg Rounds | Prompt Tokens | Completion Tokens | Total Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| G0 (Single-Shot) | 6 | 2/6 (33.3%) | — (1 round) | 1.00 | 968 | 1366 | 2334 |
| G1 (Naive Retry) | 6 | 2/6 (33.3%) | 5/6 (83.3%) | 2.17 | 7060 | 3263 | 10323 |
| G2 (Self-Refine) | 6 | 2/6 (33.3%) | 6/6 (100.0%) | 2.00 | 5850 | 3579 | 9429 |
| G3 (Frozen Lessons) | 6 | 5/6 (83.3%) | 6/6 (100.0%) | 1.17 | 4356 | 2628 | 6984 |

## 3. 逐题结果与 Token 消耗
| Task | Category | G0 | G1 | G2 | G3 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `test_001` | `decimal_policy` | FAIL 5/6 (303) | PASS@2 (922) | PASS@2 (1069) | PASS@1 (851) |
| `test_002` | `decimal_policy` | PASS@1 (355) | PASS@1 (355) | PASS@1 (377) | PASS@1 (1085) |
| `test_003` | `parser_escape` | FAIL 3/6 (483) | FAIL 3/6 (4777) | PASS@2 (1699) | PASS@2 (2516) |
| `test_004` | `parser_escape` | FAIL 4/6 (498) | PASS@3 (2979) | PASS@3 (3398) | PASS@1 (977) |
| `test_005` | `spec_boundary` | PASS@1 (412) | PASS@1 (412) | PASS@1 (412) | PASS@1 (819) |
| `test_006` | `spec_boundary` | FAIL 2/5 (283) | PASS@2 (878) | PASS@3 (2474) | PASS@1 (736) |

## 4. 失败轮次错误类型汇总
- **G0** — 全部失败轮次: `AssertionError: 4` | 首轮失败类别: `parser_escape: 2, decimal_policy: 1, spec_boundary: 1`
- **G1** — 全部失败轮次: `AssertionError: 8` | 首轮失败类别: `parser_escape: 2, decimal_policy: 1, spec_boundary: 1`
- **G2** — 全部失败轮次: `AssertionError: 6` | 首轮失败类别: `parser_escape: 2, decimal_policy: 1, spec_boundary: 1`
- **G3** — 全部失败轮次: `AssertionError: 1` | 首轮失败类别: `parser_escape: 1`

## 5. 关键案例自动摘录（用于 README 复盘）
### 5.1 G1（Naive Retry）4 轮内仍未通过的题目
- **`test_003`** (`parser_escape`): 最终 3/6，错误 `AssertionError`
  - 失败断言: `"assert parse_kv_pairs(r'k\\=1=v\\\\;c= ') == {'k=1': 'v\\\\', 'c': ' '}"`
  - 报错末段: ```text
Traceback (most recent call last):
  File "<HOME>\AppData\Local\Temp\tmphv937h0h\runner.py", line 42, in <module>
    exec(test_stmt, ns)
    ~~~~^^^^^^^^^^^^^^^
  File "<string>", line 1, in <module>
AssertionError
```

### 5.2 正迁移案例（G3 轮数少于 G2）
- **`test_001`** (`decimal_policy`): G2 `PASS@2` → G3 `PASS@1`
  - G2 首轮失败断言: `"assert apply_discounts_and_round(['-0.001'], ['0'], '1') == '0.00'"`
  - G2 第 2 轮反思摘录: 1. 错因分析：`Decimal('-0.001').quantize(Decimal('0.01'), ROUND_HALF_UP)` 得到 `-0.00`，而期望结果是 `'0.00'`，负零未被归一化。 2. 修改计划：在 quantize 之后判断结果是否为零（`result == 0`），若是则返回 `'0.00'`，避免输出 `-0.00`。 3. 修正代码：...
- **`test_004`** (`parser_escape`): G2 `PASS@3` → G3 `PASS@1`
  - G2 首轮失败断言: `'try:\n    tokenize_shell_like(\'a "bc\')\n    assert False\nexcept ValueError:\n    pass'`
  - G2 第 2 轮反思摘录: 1. 错因分析：未闭合的单引号或双引号被静默接受，而测试要求遇到未闭合引号时抛出 `ValueError`。 2. 修改计划：在单引号和双引号解析循环结束后，若未找到闭合引号（即 `i >= n`），则抛出 `ValueError`；其余逻辑保持不变。 3. 修正代码：...
- **`test_006`** (`spec_boundary`): G2 `PASS@3` → G3 `PASS@1`
  - G2 首轮失败断言: `"assert dedup_and_sort_events([{'id': 'e2', 'priority': 2, 'ts': 10}, {'id': 'e1', 'priority': 2, 'ts': 10}, {'id': 'e3', 'priority': 2, 'ts': 5}, {'id': 'e4', 'priority': 5, 'ts': 99}]) == ['e4', 'e3', 'e1', 'e2']"`
  - G2 第 2 轮反思摘录: 1. 错因分析：题目要求返回的 id 列表应按 priority 降序、ts 升序排序，而当前代码只按 id 字典序排序，未按 priority/ts 排序。 2. 修改计划：去重时保留 priority 最大、ts 最小的记录；最后按 (priority 降序, ts 升序) 对保留的记录排序，返回其 id 列表。 3. 修正代码：...

### 5.3 残留失败案例（G3 首轮仍未通过）
- **`test_003`** (`parser_escape`): G3 `PASS@2`（首轮 4/6，`AssertionError`）
  - 首轮失败断言: `"assert parse_kv_pairs(r'k\\=1=v\\\\;c= ') == {'k=1': 'v\\\\', 'c': ' '}"`
  - 首轮报错末段: ```text
Traceback (most recent call last):
  File "<HOME>\AppData\Local\Temp\tmp1zod6la0\runner.py", line 42, in <module>
    exec(test_stmt, ns)
    ~~~~^^^^^^^^^^^^^^^
  File "<string>", line 1, in <module>
AssertionError
```
  - G3 第 2 轮反思摘录: 1. 错因分析：当前实现先按 `;` 切分再找 `=`，但转义后的 `\=` 在切分阶段已被还原成普通 `=`，导致 `k\=1=v\\` 被错误地按第一个 `=` 拆成 key `k` 和 value `1=v\`，而不是 key `k=1`、value `v\`。需要在扫描时区分"未转义的 `=`"作为键值分隔符，转义后的 `=` 属于键或值内容。  2. 修改计划：    - 改为单次扫描，逐字符处理转义，同时记录当前项中第一个未转义 `=` 的位置（作为键值分隔符）。    - 转义字符 `\` 后跟 `;...

### 5.4 上下文开销案例（G2 与 G3 均首轮通过）
- **`test_002`**: G2 `377` tokens vs G3 `1085` tokens (2.88x)
- **`test_005`**: G2 `412` tokens vs G3 `819` tokens (1.99x)
