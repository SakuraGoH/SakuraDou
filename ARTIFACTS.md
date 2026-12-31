# 训练快照附带文件

本仓库的训练代码来自云端 `/root/autodl-tmp/SakuraDou` 的只读拉取，快照时间为
**2026-12-31 11:53（Asia/Shanghai）**。拉取没有停止、修改或重启云端训练。

## 随仓库提交的文件

| 内容 | 路径 | 版本 / 校验 |
|---|---|---|
| 最新最佳推理权重 | `artifacts/weights/best/current/` | round **62**；`bundle.json` SHA256 `7bb9269bfa28c001dbc08884e5011bcb880d9a71eb527196d1f2e23c79fc1a60` |
| 最新训练检查点 | `artifacts/ckpt/latest/checkpoint.pt`、`checkpoint.json` | round **62**；`checkpoint.pt` SHA256 `9247d2bcc33d3a628f58d3652d15175d218d96d3abcf4abe6db5b40d39597aac`；`checkpoint.json` SHA256 `d9f1b5534128f5ab1885442e0b042d9fa88fd06b6028b156de1ff0df82999bb4` |
| 动作表 | `build/action_table.bin` | 26,143 个动作；SHA256 `22b8bf7ad850ad9b5f2713dd1181bf6230d1958275d0f6056a87c0aade5a8213` |
| 训练代码 | `sakuradou/`、`cpp/`、`config/`、`scripts/`、`tests/`、`benchmarks/` | 与云端快照一致；已排除 `__pycache__` 等缓存 |

最佳权重与训练检查点均为 round 62。拉取时云端循环状态是 round 63 selfplay
（`last_completed_round` 为 62），因此这次提交代表那个时刻的最新可用产物。

## Git LFS

仓库根目录的 `.gitattributes` 让所有 `*.pt` 文件通过 Git LFS 保存。这包括
四个推理权重 `actor_0.pt`、`actor_1.pt`、`actor_2.pt`、`bid_actor.pt`，以及
训练检查点 `checkpoint.pt`。

克隆后获取 LFS 文件：

```bash
git lfs install
git clone https://github.com/SakuraGoH/SakuraDou.git
cd SakuraDou
git lfs pull
```

## 使用方式

- 训练从 `artifacts/ckpt/latest` 恢复，自对弈使用
  `artifacts/weights/best/current` 中的推理权重。
- `build/action_table.bin` 是权重和训练/推理所需动作表，随仓库一并提供。
- 云端 `.gitignore` 为控制仓库体积仍忽略 `artifacts/` 和 `build/`；本次提交的
  这些文件是显式跟踪的。以后更新权重或检查点时，对新文件使用 `git add -f`。
- 训练/推理数据、日志、replay 和其他运行时目录没有包含在这个快照中。
