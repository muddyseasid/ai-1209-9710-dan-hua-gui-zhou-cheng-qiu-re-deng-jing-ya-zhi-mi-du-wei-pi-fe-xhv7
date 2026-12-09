# 系统架构设计（DESIGN）

## 1. 模块分层与单向依赖

系统采用严格无环有向图（DAG）组织 7 个业务子包与顶层编排器：

1. `hip_checkpoint_wal`：基于 SQLite WAL 模式的烧结策略版本台账、检查点快照、幂等提交锁与回滚冻结管理。
2. `sinter_batch_feed`：炉膛遥测记录接入、时间窗边界截断、微批切分与填充槽位标记。
3. `powder_mask_scale`：跨批特征缩放、死热电偶零方差保护与填充/哨兵零贡献掩码。
4. `vessel_tree_agg`：基于规范键归并排序的二叉树确定性归约，确保不同微批切分、输入顺序与料篮分片下数值严格一致。
5. `densify_step_ctrl`：致密度回归模型梯度步进累积、L2 范数裁剪、版本化学习率衰减与冻结态保护。
6. `porosity_drift_gate`：料篮分片残余孔隙率漂移仲裁，区分异常料篮隔离与合法长尾样本降权保留。
7. `ball_parity_bench`：五态等价对拍验证器、线性内存时延基准与故障场景回放。

## 2. 跨模块状态与版本传播

`hip_checkpoint_wal` 维护当前活跃烧结策略版本与单调修订号。`powder_mask_scale`、`vessel_tree_agg` 与 `densify_step_ctrl` 在同一版本快照下完成缩放、树形归约与步进更新；`porosity_drift_gate` 校验版本一致性后才允许提交检查点。执行策略回滚或迟到批次撤回时，账本将关联旧版本检查点标记为 `FROZEN`，防止陈旧累积态被继续复用。
