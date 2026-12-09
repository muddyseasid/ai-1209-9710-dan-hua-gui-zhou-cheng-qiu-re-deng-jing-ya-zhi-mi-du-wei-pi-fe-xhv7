# 数据契约与接口规范（SPEC）

## 1. 烧结遥测输入字段

每条氮化硅轴承球 HIP 烧结样本记录包含以下字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_id` | `str` | 球批样本唯一标识（用于规范排序键） |
| `furnace_run_id` | `str` | 热等静压炉次编号 |
| `basket_id` | `str` | 炉膛料篮分片标识（如 `BASKET-TOP-A`） |
| `soak_ts_ms` | `int` | 保温保压采样时间戳（毫秒） |
| `pressure_mpa` | `float` | 氮气等静压压力（MPa） |
| `temp_c` | `float` | 热电偶测温（°C） |
| `green_density_pct` | `float` | 烧前素坯相对密度（%） |
| `n2_dwell_min` | `float` | 高压保温保压时长（分钟） |
| `target_density_pct` | `float` | 烧后实测致密度（%） |
| `is_padding` | `bool` | 微批补齐填充槽位标记 |
| `sentinel_tag` | `str` | 传感器质量标签（`OK` / `MISSING` / `NON_FINITE` / `PAD`） |

## 2. 时间窗与掩码规则

- 允许进入当前微批切片的时间范围为 `[window_start_ms - grace_late_ms, window_end_ms]`。
- 超出 `window_end_ms` 的样本计入未来穿越拦截计数；早于下界的样本计入过期迟到拒绝计数。
- 填充槽位、缺失哨兵值及非有限浮点数在标准化与归约阶段保持零权重与零梯度贡献。

## 3. 策略版本与 HTTP API 契约

- `POST /api/v1/hip/batches` 需携带 `policy_version`、`expected_revision`、`idempotency_key`、`window` 及 `records`。
- 相同 `idempotency_key` 与相同批次摘要重复提交返回 `200`（`DEDUPLICATED`）且不推进修订号；修订号冲突或策略版本过期返回 `409`。
- `POST /api/v1/hip/policies/rollback` 支持将活跃策略回滚至指定历史版本或撤回指定批次摘要，并同步冻结依赖旧版本的检查点。

## 4. 边篮拼批（patch merge）与预警台账

### 4.1 拼批准入与隔离

- 有效样本数低于 `min_edge_sample_count` 的料篮标记为边篮（edge basket），由系统裁定是否向健康邻篮借样稳定致密度估计。
- 借样上限为 `floor(自身有效样本数 × max_borrow_ratio)`；上限为零或无可用健康供体时，边篮保留自身稀疏估计并记 `EDGE_PATCH_UNSUPPORTED` 预警。
- 漂移门判定为离群隔离（`QUARANTINED_OUTLIER`）的料篮，或原始工艺通道在全部样本上冻结的探头卡住料篮（`STUCK_PROBE_ISOLATED`），一律不得作为供体，也不得借样，且不参与供体池的 MAD 稳健统计，避免异常篮带偏健康篮。
- 探头卡住检测基于原始遥测读数（非缩放值），任一特征通道在 `stuck_probe_min_samples` 个及以上样本上恒定时即判定卡住。

### 4.2 不重复入账与整炉一致性

- 借来的样本仅用于稳定边篮诊断均值，绝不追加进训练集；全局树形归约的叶子集合、`canonical_digest` 与整炉模型更新在开启/关闭拼批时严格一致（借样不产生重复梯度叶子）。
- 拼批规划按 `(-有效样本数, basket_id)` 与 `(sample_id, soak_ts_ms)` 确定性排序，乱序输入与不同微批切分下借样集合、`merged_mean_density` 完全一致。
- 拼批范围由系统（`BasketPatchPlanner` + `PatchMergeConfig`）裁定，调用方不可指定供体。

### 4.3 预警台账

- 隔离（`BASKET_QUARANTINED`）、探头卡住（`PROBE_STUCK`）、边篮借样（`EDGE_PATCH_BORROW`）及无法借样（`EDGE_PATCH_UNSUPPORTED`）写入 `basket_warning_ledger`。
- 提交成功批次的预警随检查点在同一事务内落账；被漂移门拒绝的批次通过独立幂等接口落账，保证隔离结果不丢。
- 台账以 `(batch_digest, basket_id, warning_type)` 唯一约束去重；相同 `idempotency_key` 的并发重试返回 `DEDUPLICATED`，预警不重复入账。
- `GET /api/v1/hip/warnings?limit=N` 查询预警台账，`GET /api/v1/hip/audit` 的快照中同步包含 `basket_warnings`。
