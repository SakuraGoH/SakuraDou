# SakuraDou benchmark（实测记录）

测试日期：2026-12-30（Asia/Shanghai）

测试目标是用**同一台云端机器上实测的吞吐、CPU 利用率和 GPU 利用率**选择搜索深度、并发 worker 数和 GPU batch，而不是凭经验填空。基准只测硬件效率，不用于评价模型棋力，也没有启动正式训练。

## 环境与口径

- GPU：NVIDIA GeForce RTX 4080 SUPER，32,760 MiB 显存（容器可见约 31.5 GiB）
- CPU 配额：cgroup `1600000/100000 = 16` 核
- PyTorch 2.12.1+cu130，CUDA 13.0，Python 3.12.3
- 首轮（出牌版）基准时模型：49,762,656 参数；动作数 26,143。加入叫牌网络后四网络权重包为 52,939,367 参数，复测见文末；再加独立胜率头后的四网络权重包为 52,940,395 参数（每个 Actor 增加一个极小线性头，不改变吞吐拐点）。
- 基准使用按固定 seed 生成的**未训练** Transformer，因此不需要等待正式训练，也不会污染生产 `artifacts/`。
- 每个 C++ worker 顺序打牌，所以 **worker 数 = 同时进行的牌局数**。每个 case 都重新启动引擎进程，因此自对弈/门控的墙钟时间包含进程和 LibTorch 模型加载开销。
- 自对弈：每 worker 4 局（`games_per_worker=4`），分别运行 depth 0/1/2 × workers 4/8/12/16。
- 门控：每 worker 2 个配对块 = 6 局（`gate_blocks_per_worker=2`），每个块同一副牌分别让候选当地主、地主下家、地主上家；基准里候选用当前最佳同一份权重，只测成本。depth 0/1/2 × workers 4/8/12/16。
- 训练：每个 batch 测固定 65,536 个样本（`timed_steps = max(8, ceil(65536/batch))`），3 步 warmup 不计时；CUDA bfloat16、AdamW、真实 SGD step，数据来自自对弈基准样本。GPU 利用率用 100 ms 间隔的 `nvidia-smi` 采样，显存同时记录 `nvidia-smi` 和 PyTorch allocator 峰值。
- CPU 利用率来自 cgroup `usage_usec` 差分除以墙钟时间；是包含启动/尾巴的平均值，因而低于稳态瞬时占用。

## 一、搜索深度与并发（自对弈）

主矩阵中 16 workers 的对比（完整矩阵见 [`benchmark-results.md`](benchmark-results.md)）：

| 搜索 depth | 局数 | 墙钟秒 | 局/秒 | 决策样本/秒 | CPU 核 | CPU 利用率 |
|---:|---:|---:|---:|---:|---:|---:|
| 0（纯 Q） | 64 | 3.66 | 17.496 | 938.5 | 13.50 | 84.4% |
| 1 | 64 | 10.27 | 6.233 | 359.5 | 14.55 | 91.0% |
| 2 | 64 | 21.77 | 2.939 | 184.7 | 13.91 | 87.0% |

- depth 0 没有前瞻，虽然比 depth 1 快约 **2.61×**，但不符合“搜索算法”的目标。
- depth 1 相比 depth 2 保持约 **1.95×** 的样本吞吐、约 **2.12×** 的局吞吐；depth 2 的搜索成本几乎让产出减半，因此默认选 **depth=1**。
- 门控同样显示 depth 2 比 depth 1 慢约 **2.26×**（depth 1/2 在 16 workers 下分别为 5.797 / 2.561 局/秒）。

更长的 finalist 并发复测（depth 1，每 worker 8 局；`benchmark-finalists.*`）：

| 自对弈 workers | 局数 | 局/秒 | 决策样本/秒 | CPU 核 | CPU 利用率 |
|---:|---:|---:|---:|---:|---:|
| 14 | 112 | 6.660 | 387.1 | 12.38 | 77.4% |
| 15 | 120 | 6.816 | 396.8 | 13.17 | 82.3% |
| 16 | 128 | 7.429 | 434.1 | 13.66 | 85.4% |

门控 finalists（depth 1，每 worker 4 个块 = 12 局）：

| 门控 workers | 局数 | 局/秒 | CPU 核 | CPU 利用率 |
|---:|---:|---:|---:|---:|
| 14 | 168 | 6.640 | 12.08 | 75.5% |
| 15 | 180 | 6.305 | 13.60 | 85.0% |
| 16 | 192 | 7.472 | 13.98 | 87.4% |

**结论：**在 16 核配额下，`workers=16`（每 worker 单线程、CPU 搜索/推理）在更长的 finalist 复测里自对弈和门控的绝对吞吐都最高，并且把 cgroup 平均 CPU 利用率推到约 85–87%，因此：

- `selfplay.cfg`: `workers=16`，`games_per_shard=125`（必须 ≤ `floor(3000/16)=187`）。
- `gate.cfg`: `workers=16`。
- `selfplay.cfg` / `gate.cfg`: 搜索 `depth=1, top_k=3, search_weight=0.75`（自对弈 `epsilon=0.05`，门控固定 0）。

## 二、GPU batch（训练）

完整结果见 [`benchmark-results.md`](benchmark-results.md) 的 GPU training 表：

| GPU batch | 计时步数 | 样本/秒 | ms/step | GPU 平均利用率 | `nvidia-smi` 显存峰值 | Torch 峰值分配 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 256 | 3,452.2 | 74.16 | 20.5% | 1,600 MiB | 1,086 MiB |
| 512 | 128 | 6,763.1 | 75.70 | 25.3% | 1,834 MiB | 1,275 MiB |
| 1024 | 64 | 13,526.7 | 75.70 | 34.9% | 2,242 MiB | 1,679 MiB |
| 2048 | 32 | 27,855.9 | 73.52 | 60.8% | 3,566 MiB | 2,429 MiB |
| 4096 | 16 | 43,487.9 | 94.19 | 86.4% | 5,260 MiB | 3,949 MiB |
| 8192 | 8 | 45,156.0 | 181.42 | 91.5% | 9,246 MiB | 6,965 MiB |

- 1024 → 2048 时单步时间几乎不变，但 GPU 利用率从 34.9% 升到 60.8%，样本吞吐正好翻倍；1024 及以下明显喂不饱 GPU。
- 2048 → 4096 时吞吐再提升约 **1.56×**，GPU 平均利用率升到 **86.4%**。
- 4096 → 8192 的吞吐只再提升约 **3.8%**（43,488 → 45,156 样本/秒），但单步延迟接近翻倍、显存峰值从约 5.3 GiB 增加到约 9.2 GiB，并且每轮优化步数减半。

**结论：**`batch_size=4096` 是吞吐/显存/优化步数的拐点，选它而不是 8192。batch 比原配置 1024 增大 4 倍后，为保持相同的 warmup 优化器步数，将 `warmup_steps` 从 100 调为 **25**；`epochs=1`、学习率和损失权重保持原值。

## 三、最终写入配置的值

| 配置 | 项 | 基准前 | 基准后 |
|---|---|---:|---:|
| `config/selfplay.cfg` | `workers` | 8 | **16** |
|  | `games_per_shard` | 250 | **125** |
|  | `search.depth` | 1 | **1** |
| `config/train.cfg` | `batch_size` | 1024 | **4096** |
|  | `warmup_steps` | 100 | **25** |
| `config/gate.cfg` | `workers` | 6 | **16** |
|  | `search.depth` | 1 | **1** |

## 四、复现命令与原始数据

```bash
cd /root/autodl-tmp/SakuraDou
/root/miniconda3/bin/python -m sakuradou.benchmark \
  --work-dir /tmp/sakuradou-benchmark \
  --output benchmarks/benchmark-results.json \
  --games-per-worker 4 --gate-blocks-per-worker 2 \
  --depths 0,1,2 --gate-depths 0,1,2 \
  --workers 4,8,12,16 \
  --batches 256,512,1024,2048,4096,8192 \
  --train-samples 65536 --warmup-steps 3 --min-timed-steps 8
```

保存的原始结果：

- 完整矩阵：[`benchmark-results.json`](benchmark-results.json) / [`benchmark-results.md`](benchmark-results.md)
- worker 9–15 细化：[`benchmark-refine.json`](benchmark-refine.json) / [`benchmark-refine.md`](benchmark-refine.md)
- 14/15/16 finalist 更长复测：[`benchmark-finalists.json`](benchmark-finalists.json) / [`benchmark-finalists.md`](benchmark-finalists.md)

这些数据只说明当前机器上的成本/利用率；它们不证明 depth 2 的棋力提升不值得，也不替代正式训练后的棋力评估。默认设置选择了当前机器上吞吐、显存和搜索能力最均衡的配置，`depth=2` 仍可通过 cfg 一行修改启用。

## 五、加入叫地主/抢地主后的复测

完整叫牌/抢地主机制加入后（实测时模型包 52,939,367 参数，包含 3 个出牌 Actor 和 1 个共享叫牌 Actor；当时尚未加独立胜率头），又跑了 depth=1、每 worker 8 局自对弈 / 4 个门控块（12 局）的 14/15/16 worker 复测，结果保存在 [`benchmark-bidding-finalists.json`](benchmark-bidding-finalists.json) / [`benchmark-bidding-finalists.md`](benchmark-bidding-finalists.md)：

| 项目 | workers=14 | workers=15 | workers=16 |
|---|---:|---:|---:|
| 自对弈局/秒 | 6.879 | 7.930 | 7.602 |
| 自对弈 CPU 利用率 | 77.6% | 83.3% | 86.3% |
| 门控局/秒 | 6.595 | 6.998 | 6.838 |
| 门控 CPU 利用率 | 75.2% | 81.3% | 87.0% |

单次测量存在调度噪声：这次自对弈/门控都是 15 workers 略高；把加入叫牌前的 finalist 复测（自对弈 16 workers 7.429、门控 16 workers 7.472，均高于 15 workers 的 6.816/6.305）合并看，16 workers 的两次平均吞吐最高，并且正好使用 16 核配额，因此配置仍保留 `workers=16`（自对弈、门控）。加入叫牌后 GPU 出牌训练的计算图与优化器未变（出牌优化器只更新 3 个出牌 Actor；叫牌 Actor 单独训练），`batch_size=4096` 的显存/吞吐拐点结论不变。
