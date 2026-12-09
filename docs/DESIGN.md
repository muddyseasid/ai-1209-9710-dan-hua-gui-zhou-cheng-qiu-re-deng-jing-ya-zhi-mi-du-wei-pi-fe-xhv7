# 系统架构设计（DESIGN）

## 1. 模块分层与单向依赖

系统采用严格无环有向图（DAG）组织 8 个业务子包与顶层编排器：

1. `hip_checkpoint_wal`：基于 SQLite WAL 模式的烧结策略版本台账、检查点快照、幂等提交锁与回滚冻结管理，并维护料篮隔离/拼批预警台账 `basket_warning_ledger`。
2. `sinter_batch_feed`：炉膛遥测记录接入、时间窗边界截断、微批切分与填充槽位标记。
3. `powder_mask_scale`：跨批特征缩放、死热电偶零方差保护与填充/哨兵零贡献掩码。
4. `vessel_tree_agg`：基于规范键归并排序的二叉树确定性归约，确保不同微批切分、输入顺序与料篮分片下数值严格一致。
5. `densify_step_ctrl`：致密度回归模型梯度步进累积、L2 范数裁剪、版本化学习率衰减与冻结态保护。
6. `porosity_drift_gate`：料篮分片残余孔隙率漂移仲裁，区分异常料篮隔离与合法长尾样本降权保留，并对探头卡住料篮执行专用零权重隔离。
7. `ball_parity_bench`：五态等价对拍验证器、线性内存时延基准与故障场景回放。
8. `basket_patch_merge`：边篮拼批校验与确定性借样规划，隔离异常/卡住料篮，借样仅稳定诊断均值而不进入梯度归约。

## 2. 跨模块状态与版本传播

`hip_checkpoint_wal` 维护当前活跃烧结策略版本与单调修订号。`powder_mask_scale`、`vessel_tree_agg` 与 `densify_step_ctrl` 在同一版本快照下完成缩放、树形归约与步进更新；`porosity_drift_gate` 校验版本一致性后才允许提交检查点。执行策略回滚或迟到批次撤回时，账本将关联旧版本检查点标记为 `FROZEN`，防止陈旧累积态被继续复用。

## 3. 拼批数据流与隔离边界

`basket_patch_merge.BasketPatchPlanner` 在漂移门前后分两步接入编排器：

1. `detect_stuck_probe_baskets` 基于已通过时间窗的原始遥测记录识别探头卡住料篮，结果以 `stuck_probe_baskets` 传入 `porosity_drift_gate`，卡住料篮在 MAD 统计前剔除并赋予 `STUCK_PROBE_ISOLATED` 零权重处置。
2. `plan_merge` 结合漂移门 `GateVerdict` 与掩码后的有效样本，确定性裁定每个边篮的供体与借样上限，输出 `BasketMergePlan`。

借来的样本不复制、不入 `GradientContribution`，因此 `vessel_tree_agg` 的叶子数与 `canonical_digest` 不受拼批影响；编排器另以双计入守卫断言借样样例在归约叶子中只出现一次。隔离、卡住与借样决策由 `hip_checkpoint_wal` 写入预警台账：成功批次随检查点同事务写入，拒绝批次经幂等接口写入，两条路径都受唯一约束与幂等键保护，并发重试不会重复入账。
