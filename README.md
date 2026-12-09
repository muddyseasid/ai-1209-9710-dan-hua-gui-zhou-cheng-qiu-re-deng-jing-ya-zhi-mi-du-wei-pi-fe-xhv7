> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# hip_ball_density — 氮化硅轴承球热等静压致密度微批分片聚合系统

面向氮化硅（$Si_3N_4$）陶瓷轴承球热等静压（HIP）烧结产线的致密度建模与微批分片聚合服务，纯 Python 3.11 标准库实现（零第三方依赖），提供确定性乱序/分片等价归约、传感器异常保护、孔隙率漂移仲裁及 SQLite WAL 版本化检查点台账。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示（输出五态一致性及漂移诊断 JSON）
PYTHONPATH=src python3 -m hip_ball_density.cli demo

# 运行线性吞吐与内存基准
PYTHONPATH=src python3 -m hip_ball_density.cli bench --items 1500 --batch-size 50

# 运行故障回放校验
PYTHONPATH=src python3 -m hip_ball_density.cli fault-replay

# 启动 HTTP 服务（默认 0.0.0.0:8000）
PYTHONPATH=src python3 -m hip_ball_density.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl http://127.0.0.1:18399/healthz
```

## 主要接口

- `GET /healthz`：服务健康检查与当前烧结策略版本状态
- `GET /routes`：可用 HTTP 路由列表
- `GET /api/v1/hip/state`：当前模型权重、偏置、活跃策略版本与修订号
- `POST /api/v1/hip/batches`：提交 HIP 烧结批次遥测记录并执行校验、聚合与检查点落盘
- `POST /api/v1/hip/policies/rollback`：策略版本回滚或迟到批次撤回，自动冻结旧版状态
- `GET /api/v1/hip/audit`：查询 WAL 审计流水、检查点状态及料篮隔离记录
- `GET /api/v1/hip/warnings`：查询料篮隔离、探头卡住与边篮拼批借样预警台账

## 边篮拼批与隔离

`basket_patch_merge` 子包为样本稀少的边角料篮提供确定性拼批校验：健康邻篮样本可在系统裁定的借样上限内稳定边篮致密度估计，但借来的样本绝不进入梯度归约，整炉 `canonical_digest` 与模型更新保持严格一致。异常离群料篮与探头卡住料篮被强制隔离，既不能借样也不能作为供体，避免带偏健康篮；全部隔离与借样决策写入预警台账，且并发重试受幂等键与唯一约束保护、不重复入账。
