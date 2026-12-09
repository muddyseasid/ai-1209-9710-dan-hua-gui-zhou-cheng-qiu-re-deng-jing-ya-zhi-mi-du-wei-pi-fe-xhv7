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
