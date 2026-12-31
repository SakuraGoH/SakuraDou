# SakuraDou

从零开始自对弈的经典三人斗地主 AI：**Python 训练 + C++ 搜索**，采用 DouZero 路线的位置独立动作价值学习（DMC/蒙特卡洛回报回归），网络主体为 **Transformer**。完整覆盖发牌、叫地主/抢地主（或 1/2/3 分叫分）、底牌归属、地主先出和全部经典牌型。

完整循环为：

```text
全新启动：随机初始化训练检查点 artifacts/ckpt/latest（同时导出初始 best 推理权重）
        │
        ▼
Selfplay(C++ 自对弈搜索 + LibTorch 推理) ──► 原始数据分片 data/current
        │
        ▼
滑动窗口合并 + 确定性洗牌 data/shuffled ──► Train(Python Transformer，从 artifacts/ckpt/latest 初始化)
        │
        ▼
先更新训练检查点 ckpt/history/round-XXXX + ckpt/latest（每轮持续保存，不受门控影响）
        │
        ▼
从新检查点导出推理权重 ──► 测试权重 weights/test
        │
        ▼
Gate(C++ 座位配对评估，叫牌 + 出牌) ──► 通过：weights/best；拒绝：weights/rejected/round-XXXX
        │
        │   （门控只路由导出的推理权重，不移动、不回滚、不淘汰检查点）
        │
        ▼
淘汰窗口外旧数据 ──► 下一轮
```

## 启动命令（云端前台）

```bash
cd /root/autodl-tmp/SakuraDou
bash scripts/run_cycle.sh
```

前台运行、不后台化、不自动 `nohup`。首次启动会：

1. 增量编译 C++ 引擎并运行 C++ 规则测试与叫抢/叫分拍卖测试；
2. 生成并校验 26,143 个动作的动作表；
3. 若是全新启动（检查点与最佳权重都不存在），则创建确定性的随机 Transformer（3 个出牌 Actor + 1 个叫牌 Actor），写入 `artifacts/ckpt/latest`，并从中导出初始最佳推理权重；
4. 进入无限循环：Selfplay → 数据写入 → 洗牌 → Train（从 `ckpt/latest` 初始化）→ 更新 `ckpt/history` 与 `ckpt/latest` → 从检查点导出测试权重 → Gate → 晋升/拒绝推理权重 → 滑窗淘汰。

每一行输出都带时间戳（`YYYY-MM-DD HH:MM:SS | ...`）。运行中按 `Ctrl-C` 会保留状态以便续跑。非正常退出时外层脚本会自动重启并续跑；同一 artifact 目录有文件锁，避免两个循环同时写入。

前台进度输出已经压缩：

- **Selfplay**：C++ 每局的 `GAME/SUMMARY` 原始行只用于 Python 内部统计，不转发到前台；每完成 100 局输出一行 `已完成局数 100/3000`（总 3000 局即每 100 局一行，共 30 行），阶段结束再输出完成汇总。
- **Gate**：每完成一局输出 `已完成局数 n/600 | 本轮胜者权重: 测试权重/最佳权重`；全部完成后输出两权重比分和胜率：`所有对局完成 | 比分 测试权重 x : y 最佳权重 | 测试权重胜率 ... | 最佳权重胜率 ... | 阈值 ... | 结果 PASS/REJECT`。
- 16 个 worker 的完整启动命令行降为 DEBUG 级别，不再出现在 INFO 前台日志中；真正的 worker 错误仍会带时间戳输出。

前台脚本可以接收透传给 `sakuradou.cycle` 的参数，例如仅做一次有限测试：

```bash
bash scripts/run_cycle.sh --config-dir config --max-rounds 1
```

若运行目录里已经有旧版 v3 权重包（检查点嵌在权重目录中），启动时会自动把其中的训练检查点迁移到 `artifacts/ckpt/history/round-XXXX` 并把权重目录转换为仅推理的 v4 包；迁移不会删除已有训练数据。

## 三个每轮总配置文件

| 文件 | 作用 | 关键内容 |
|---|---|---|
| [`config/selfplay.cfg`](config/selfplay.cfg) | 每轮自对弈总配置 | 自对弈局数、并行 worker、分片大小、随机种子、搜索 `depth/top_k/search_weight/epsilon`、叫牌 `[bidding] mode/epsilon`、输入/输出路径 |
| [`config/train.cfg`](config/train.cfg) | 每轮训练与滑窗总配置 | 数据窗口、洗牌种子、Transformer 结构、出牌训练参数、`[bid_train]` 叫牌训练参数、独立检查点目录 `paths.ckpt`、测试权重输出、状态与循环日志路径 |
| [`config/gate.cfg`](config/gate.cfg) | 每轮门控总配置 | 门控局数、worker、胜率阈值、候选/最佳/已拒权重路径、出牌搜索参数、叫牌 `[bidding] mode/epsilon` |

约束与行为：

- 配置是严格的 INI 风格 `.cfg`。未知 section、未知 key、缺失 key 都会直接报错，避免拼写错误悄悄关掉滑窗或门控。
- 配置中的相对路径一律相对于**工程根目录**解析，不是相对于 cfg 文件所在目录。
- 三个配置里的 `best_weights` 必须一致；Train/Gate 的 `test_weights` 必须一致；Selfplay/Train 的 `data_current` 必须一致；动作表路径三者一致。
- 训练检查点目录由 `train.cfg [paths] ckpt` 指定，默认 **`artifacts/ckpt`**（不是 `checkpoints` 或 `skpt`）。该目录独立于 `weights/`，只由 Train 阶段更新。
- 自对弈种子为 `seed + round * seed_stride`，门控同理；要求 `seed_stride >= games`，避免相邻轮次发出重叠的牌局。Train 每轮洗牌种子为 `shuffle_seed + round`。
- 自对弈分片大小必须满足 `games_per_shard <= floor(games_per_round / workers)`，保证每个 worker 至少能写满一个分片；调大 `workers` 时要同步减小分片（当前 3000/16 ⇒ 187，配置取 125）。
- 门控 `games` 必须能被 3 整除；`workers <= games / 3`。门控出牌搜索的 `epsilon` 固定为 0；叫牌使用 `[bidding] epsilon` 的低探索率（固定随机种子）避免早期“三家都不叫”导致评测反复重发。`selfplay.cfg` 与 `gate.cfg` 的 `bidding.mode` 必须一致。
- 每轮开始时会把三个 cfg 原子快照到 `artifacts/logs/cycle/configs/round-XXXX/`。中途重启会沿用该轮快照；对主配置的修改只从下一轮开始生效。
- `train.cfg` 中的 `paths.state`、`paths.cycle_logs` 是运行器控制路径。一个 runner 存活期间不能改它们；需要迁移控制目录时，先停 runner，再整体迁移 artifacts。

## 规则与动作空间

- 54 张牌（13 个点数各 4 张 + 小王 + 大王），三人各 17 张，3 张底牌归地主。
- 合法牌型：单张、对子、三张、三带一、三带二、顺子（至少 5 张，不含 2/王）、连对（至少 3 对，不含 2/王）、飞机（连环三张，至少 2 组，不含 2/王）、飞机带单、飞机带对、四带二单、四带两对、炸弹、王炸。
- 比较规则：同牌型同长度比主牌点数；炸弹压非炸弹；王炸最大；四带二不是炸弹。
- 动作表按**点数计数向量**规范化，不区分花色。例如用哪一张花色不同的 `3` 去跟单张在状态和策略上没有区别，因此动作空间是 `PASS` 加 26,142 个非 PASS 规范动作，共 26,143 个动作。动作表由 C++ 构建，并由 C++ 和 Python 共同读取校验。
- 带牌细节遵循 DouZero 的动作定义：飞机带单允许把一对当作两个单牌带；四带二单允许带一对；四带两对允许 `4+2+2` 和 `4+4`（把另一个炸弹当作两对拆出）。这些都在动作表生成和分类器的自检里锁定，动作总数断言为 26,143。
- **叫地主/抢地主（`call_rob`，欢乐斗地主经典玩法）**：随机座位先叫，按顺序选择“叫地主/不叫”。有人叫地主后，另外两位未“不叫”的玩家按顺序各有且仅有一次“抢地主/不抢”机会；叫地主者不再反抢，有过“不叫”的玩家无抢地主资格。每抢一次倍数 ×2；最后一位叫/抢者成为地主。前两家不叫、第三家叫地主时立即成为地主、不再抢。三家都不叫则重新发牌（不产生训练样本）。
- **叫分（`bid_score`，JJ 经典模式）**：随机座位先叫，每人依次选择“不叫”或叫比当前最高分更高的 1/2/3 分；叫 3 分立即成为地主并结束叫牌；一轮结束后最高分者成为地主，分数计入倍数；三家都不叫则重新发牌。不同平台对“全不叫”和明牌/加倍的细则可能不同，可通过平台适配层复用同一套模型。
- 计分倍数（叫抢/叫分、炸弹/王炸、春天/反春）会记录到样本的 `multiplier`，但 RL 回归目标仍是队伍胜负 `+1/-1`，避免高倍牌局主导梯度。
- C++ 规则测试用 1,200 局随机合法出牌检查合法动作、跟牌比较和终局；独立 C++ 拍卖测试覆盖两种叫牌模式的全部合法流程、重发、轮转、记录与特征一致性，以及随机拍卖终止性。

### 位置约定

叫牌前使用固定座位 `seat 0/1/2`（逆时针顺序），每 seat 17 张，3 张底牌在拍卖期间公开前不进入任何手牌。确定地主后按 `(seat - landlord_seat + 3) % 3` 重标为出牌角色，回合顺序 `0 → 1 → 2 → 0`：

- `0 = landlord`（地主，20 张）
- `1 = landlord_down`（地主下家，17 张，地主之后行动）
- `2 = landlord_up`（地主上家，17 张，地主之前行动）

队伍 0 是地主，队伍 1 是两个农民。三个出牌位置各有独立的 Actor-Critic；叫牌阶段是一个跨座位共享、以“自己/下家/上家”相对信息编码的叫牌 Actor。门控里的 `candidate_seat` 是候选参加的绝对座位，叫牌和后续出牌网络按座位/角色一致路由。

## 模型与训练

模型包内有 4 个 Transformer：3 个位置独立的出牌 `ActorCritic` + 1 个座位移不变的 `BidActorCritic`。出牌 Actor 每个包含：

- 15 个点数 token + 1 个全局上下文 token，4 层 pre-LN Transformer Encoder；默认 `d_model=256, nhead=8, dim_feedforward=1024, dropout=0.1, GELU`；
- 每个点数 token 19 维：**当前行动者自己的手牌**计数 one-hot 5 + 上一手牌计数 one-hot 5 + 已公开打出的牌计数 one-hot 5 + 公共底牌计数 one-hot 4；
- 全局 token 28 维：当前角色 3 + 上一手出牌者 4 + 上一手牌型 15 + 链长/主牌/炸弹计数/三家剩余牌数 6；
- 输出：26,143 维动作价值 `Q` + 1 维辅助状态价值 `V` + 1 维**胜率头 logit**；推理时 `win_prob = sigmoid(logit)`，表示当前行动者所在队伍最终获胜的概率。

叫牌 Actor 与出牌 Actor 使用同一 Transformer 配置，但输入/输出专用：

- 15 个点数 token × 5 维：**当前叫牌座位自己的 17 张手牌**计数 one-hot；
- 32 维全局上下文：叫牌模式 2 + 阶段（叫/抢/叫分）3 + 当前最高分 4 + 临时地主相对位置 4 + 叫地主者相对位置 4 + 不叫/已操作座位位 6 + 已操作数/抢地主次数/最高分缩放 3 + 6 位保留；
- 输出 6 个叫牌动作价值 `Q`：`PASS, CALL, ROB, BID1, BID2, BID3`，训练时由合法叫牌动作掩码选择；另有 1 维辅助 `V` 和 1 维胜率 logit（该座位最终所在队伍获胜概率）。
- 叫牌网络只看自己的手牌和公开叫牌历史，不读取其他座位的逐点数手牌。默认整个四网络权重包共 52,940,395 参数（3 个出牌 Actor + 叫牌 Actor + 4 个胜率头；精确值以 `bundle.json` / 日志为准）。

对手的**逐点数手牌构成不会进入网络输入**；只使用公共的剩余张数、已出牌、底牌和上一手。原始 `.sds` 记录保存完整三手牌用于环境重建/统计，训练编码时只选取当前行动者的手牌作为输入特征。

训练（[`sakuradou/train.py`](sakuradou/train.py)）分两段，均从**独立的连续训练检查点** `artifacts/ckpt/latest` 初始化（不再从 `best/current` 初始化）：

1. 从 `data/shuffled/round-XXXX/train.sds` 读取 96 字节/条的记忆映射记录；
2. 对每条记录取 `Q(s, a)`，回归到该局该位置的最终回报（赢 `+1` / 输 `-1`），即 DouZero 的 DMC 蒙特卡洛目标；
3. 辅助 `V(s)` 也回归到同一回报，默认 `value_loss_coef=0.1`；胜率头以 `target = 1{result > 0}` 做二元交叉熵，权重 `prob_loss_coef=1.0`，因此胜率头是经过概率校准训练的独立输出，不是对未校准 `V` 的临时解读；
4. Smooth L1（Huber，`beta=1.0`）、AdamW、线性 warmup + 余弦退火、梯度裁剪、CUDA bfloat16 AMP；
5. 出牌训练结束后，在 `train.bds` 上训练共享叫牌 Actor：`[bid_train]` 控制叫牌 epochs/batch/学习率/warmup，默认 4 epochs × batch 512；目标仍是该座位最终所在队伍的胜负 `+1/-1`；
6. 训练完成后先把新的训练状态写入 `artifacts/ckpt/history/round-XXXX` 并切换 `artifacts/ckpt/latest`（这一步与门控无关，每轮必做）；
7. 再从刚更新的检查点导出仅推理权重：`inference/actor_{0,1,2}.pt`、`inference/bid_actor.pt` 与 `bundle.json`，写入 `weights/test/current`，等待门控。导出的权重目录**不包含** `checkpoint.pt`。

### 数据格式

- `*.sds`：连续 96 字节小端记录，每条是一次决策点。字段布局见 [`cpp/include/features.hpp`](cpp/include/features.hpp)：
  `hands[3][15]`（45）+ `last[15]`（15）+ `bottom[15]`（15）+ 当前/上一手玩家/牌型/链长/主牌/炸弹计数（6）+ 保留字节（1）+ 动作 id（2）+ 位置（1）+ 结果 int8（1）+ 倍数（1）+ 保留（1）+ game_id uint64（8）= 96 字节。
- 每个 `.sds` 有同名 `.json` sidecar，记录样本数、局数、搜索配置；每轮有 `manifest.json`，聚合所有分片并校验文件字节数。`sakuradou.storage.validate_round_dir` 在训练前重新校验。
- 一个样本只对应“当前行动者选动作前的状态 + 该动作 + 整局结果”。PASS 也是动作表的 0 号动作并会生成样本。
- `*.bds`：叫牌决策记录，每条固定 64 字节，布局见 [`cpp/include/auction.hpp`](cpp/include/auction.hpp)——自身手牌 15 + 模式/阶段/最高分/相对位置与掩码 9 + 动作/座位/结果/倍数 4 + 保留/`game_id`。每轮 manifest 同时列出 `shards`、`bid_shards`、`samples`、`bid_samples`；叫牌 sidecar 格式为 `bds-v1`。
- 数据洗牌同时输出 `train.sds` 和 `train.bds`；`max_samples` 只限制出牌样本，叫牌样本默认全部保留。窗口设置见后续小节。

### 牌谱存档与逐决策胜率/搜索深度标签

每轮自对弈的所有成功牌局实时流式写入**一个谱集文件**，位置与训练滑窗数据分离、**不会**随旧训练数据被淘汰：

```text
artifacts/replays/round-XXXX/replays.jsonl   # 本轮全部牌局，每行一局，边打边追加
artifacts/replays/round-XXXX/manifest.json   # 本轮全部完成后才写入：轮次/局数/行数/流式标记
```

实现上，自对弈开始前 Python 就在最终归档目录创建/清空唯一的 `replays.jsonl`；每个 C++ worker 以 `O_APPEND` 打开同一文件，每局结束后在 `flock` 保护下用单次完整行追加，因此多个 worker 实时写入不会互相交错，也不需要等整轮结束再做合并。`manifest.json` 在该轮全部对局与行数校验完成后才原子写入（`format=sakuradou-replays-v2`、`file`、`games`、`lines`、`workers`、`streamed=true`）。你可以边训练边用 `tail -f` 检查；正在进行的牌局不会出现，已完成的一局会立即出现。

```bash
tail -f /root/autodl-tmp/SakuraDou/artifacts/replays/round-0001/replays.jsonl
```

谱集中的每行 JSON 是一局完整牌谱，包含：`format=sakuradou-replay-v1`、轮次/worker/`game_id`/seed、叫牌模式、首家叫牌座位、地主座位、重新发牌次数、三家起手牌与底牌（点数牌名数组，`SJ`/`BJ` 表示大小王）、叫牌与出牌结果摘要，以及按时间顺序排列的 `decision_steps`。

每个 `decision_steps[i]` 都带有：

- `phase`: `bid` 或 `play`；`actor_seat` / `actor_role`；`action`（叫牌为 `PASS/CALL/ROB/BID1/BID2/BID3`，出牌为牌名数组；PASS 是 `[]`）；`action_id`；
- `win_prob_actor` 与 `win_prob_other`：**行动者最终所在队伍**与对手的模型胜率，二者相加为 1。叫牌步的行动者队伍在叫牌结束后才确定；出牌步则是当前角色队伍；
- 出牌步额外带有 `landlord_win_prob` 与 `farmers_win_prob`，二者相加为 1；叫牌步因地主尚未产生，这两个字段为 `null`；
- `search_depth`：本次决策**实际使用**的额外搜索层数；叫牌、ε 随机探索、直接出完获胜的即时动作记为 0，正常根搜索为 `[search] depth`；`search_applied` 标明是否实际进入树搜索；
- `actor_won`：该步行动者最终队伍是否真的获胜（与模型胜率分开，便于校准和离线分析）。

胜率来自 C++ 调用权重包的胜率头；即时获胜动作直接记 1.0，ε 随机决策仍先计算根状态胜率。根状态胜率不影响搜索选点，搜索仍使用动作价值 `Q`；胜率头只用于牌谱标注与后续分析。每轮自对弈先把 raw 训练数据写入 `artifacts/data/current/.staging-round-XXXX`，校验通过后才原子改名为 `artifacts/data/current/round-XXXX`；牌谱则从开局起直接流式追加到最终的 `artifacts/replays/round-XXXX/replays.jsonl`，全部完成后再写该目录的 `manifest.json`。

## C++ 搜索与门控

[`cpp/src/search.cpp`](cpp/src/search.cpp) 实现神经前瞻搜索；C++ 通过 LibTorch 直接加载三个 TorchScript actor，不需要在搜索树里回调 Python：

0. 发牌后先跑叫牌阶段：每个叫牌决策取当前座位 `BidActorCritic` 的合法动作 Q，自对弈按 `[bidding] epsilon` 做 ε-greedy 探索；门控使用固定种子的低探索率。叫牌全不叫按规则重新发牌，最多 1000 次保护；
1. 确定地主后才进入出牌搜索。对当前根状态，用当前角色网络得到所有合法动作的 Q 和合法动作掩码；
2. 若 `depth > 0`，保留 Q 最高的 `top_k` 个候选，依次推进真实牌局状态；
3. 后续节点以队伍视角做 max/min 回溯（队友/自己最大化，对手最小化），叶子用“行动者合法动作的最大 Q”转成根队伍视角；
4. 能直接出完手牌的合法动作立即判胜；
5. 根动作得分 = `search_weight * 前瞻值 + (1-search_weight) * root_Q`，取最大；`epsilon > 0` 时以该概率在全部合法动作（含合法的 PASS）中均匀探索；
6. `depth=0` 退化为纯 Q（仍保留合法动作和搜索候选逻辑）。

默认 `depth=1, top_k=3, search_weight=0.75, epsilon=0.05`。`depth=2` 会显著变强但每次决策约从 4 次网络调用增至约 13 次，训练/自对弈时间也相应上升。叫牌阶段不做树搜索，只做一次叫牌模型前向和 ε-greedy（或门控贪心）。

**信息集说明**：该搜索是在仿真器已实现的具体手牌上做“已实现状态”的前瞻（对手的合法动作由实际手牌生成），不是带信念状态的 PIMC/信息集搜索；但模型输入本身只含公共信息和行动者自己的手牌。这是自对弈数据生成和固定种子门控的折中，README 明确标注，避免把它误认为完全信息下的求解器。

门控（[`sakuradou/gate.py`](sakuradou/gate.py) + C++）：每个随机种子发同一副牌，候选分别坐在绝对 `seat 0/1/2` 各打一局；每局从叫牌开始，候选的叫牌 Actor 在自己的叫牌座位出手；拍卖结束后的出牌阶段，候选按其座位相对地主得到的出牌角色使用对应 Actor，其余两家使用最佳权重。候选胜率按候选最终所在队伍计算，`>= win_threshold` 才晋升，否则打回 `weights/rejected/round-XXXX/`。因此门控同时评估叫牌与出牌质量；相同策略在三 seat 上不可能全胜，配对阈值仍有意义。

## 产物目录与滑动窗口

```text
SakuraDou/
├── config/
│   ├── selfplay.cfg
│   ├── train.cfg
│   └── gate.cfg
├── scripts/
│   ├── run_cycle.sh           # 前台无限循环（含构建/重启/时间戳包装）
│   ├── build_cpp.sh           # CMake + C++ 测试 + 动作表
│   └── timestamp_filter.py    # 保证每一行输出带时间戳
├── sakuradou/                 # Python 训练/编排/存储/模型
├── cpp/                       # C++ 规则、搜索、推理 worker、单元测试
├── tests/                     # Python unittest 测试
├── benchmarks/                # 可复现基准脚本记录、原始 JSON/Markdown 与实测结论
├── build/                     # 生成的引擎和 action_table.bin（不入库）
└── artifacts/                 # 所有运行产物（不入库）
    ├── ckpt/                  # 连续训练检查点（唯一可继续训练的状态；不受门控影响）
    │   ├── latest/            # 始终指向最新训练状态
    │   │   ├── checkpoint.pt  # PyTorch Transformer 检查点（actor_0/1/2 + bid_actor）
    │   │   └── checkpoint.json
    │   └── history/
    │       └── round-XXXX/    # 每轮训练后永久保留：checkpoint.pt + checkpoint.json
    ├── weights/               # 仅推理权重，由检查点导出，不含 checkpoint.pt
    │   ├── best/current/      # 门控通过的最佳推理权重：inference/actor_{0,1,2}.pt + bid_actor.pt + bundle.json
    │   ├── test/current/      # 测试推理权重：训练完成、即将参加门控；门控后清空
    │   └── rejected/round-XXXX/  # 被门控拒绝的推理权重（保留）
    ├── data/
    │   ├── current/round-XXXX/   # 原始自对弈 *.sds (出牌) + *-bid.sds (叫牌) + sidecar + manifest
    │   └── shuffled/round-XXXX/  # 该轮洗牌后的 train.sds + train.bds + manifest
    ├── replays/
    │   └── round-XXXX/           # 永久牌谱存档：唯一谱集 replays.jsonl + manifest.json
    ├── logs/
    │   ├── selfplay/round-XXXX.log
    │   ├── train/round-XXXX.log
    │   ├── gate/round-XXXX.log
    │   ├── gate/round-XXXX.json  # 结构化门控结果/恢复标记
    │   ├── cycle/round-XXXX.log
    │   ├── cycle/bootstrap.log
    │   └── cycle/configs/round-XXXX/{selfplay,train,gate}.cfg
    └── state/
        ├── cycle.json         # 轮次/阶段/已完成轮次
        └── cycle.lock         # 进程互斥文件锁
```

滑动窗口：

- 训练检查点：文件内容格式 **`sakuradou-transformer-v4`**，清单格式 **`sakuradou-checkpoint-v1`**（`checkpoint.json`）。推理权重包：格式 **`sakuradou-bundle-v4`**，`bundle.json` 记录 `inference_files` 和 `source_checkpoint`（来源检查点轮次/类型/时间），目录中不含 `checkpoint.pt`；若发现 v4 权重目录里混入 `checkpoint.pt` 会被判为无效。原始轮次/洗牌 manifest 仍为 **v2**（包含叫牌 Actor 与 `.bds` 数据）。
- 旧版 **v3** 权重包（`checkpoint.pt` 与 `inference/` 混在权重目录中，`bundle.json` 为 `sakuradou-bundle-v3`）在 `run_cycle` 启动时自动迁移：训练检查点按轮次写入 `ckpt/history/round-XXXX`（旧 `checkpoint.pt` 的 `sakuradou-transformer-v3` 格式会被转存为 v4），权重目录原地转换为 inference-only v4；`ckpt/latest` 取所有可用检查点中轮次最高的一份。迁移对已转换的 v4 包是幂等的（再次启动不会重复处理）。
- **检查点持续训练且不被门控淘汰**：Train 每轮结束都会更新 `ckpt/history/round-XXXX` 与 `ckpt/latest`；随后 Gate 只对 `weights/test/current` 的导出推理权重做通过/拒绝。即使候选权重被拒绝并移动到 `weights/rejected/round-XXXX`，下一轮训练仍然从 `artifacts/ckpt/latest`（已包含该轮的新训练状态）继续，不会回退到 `best`。`best/current` 只决定自对弈使用的推理权重，不代表训练状态。
- `train.cfg [data_window] rounds = 8`：Train 第 N 轮使用原始轮次 `[max(1,N-7) .. N]`，新生成的轮次加入，未达到窗口前的轮次天然少于 8。
- 每轮按 `shuffle_seed + N` 对窗口内的出牌与叫牌样本做确定性洗牌；出牌样本先按 `max_samples` 截断（0 表示不截断），叫牌样本全部进入 `train.bds`。旧 `data/shuffled` 目录按 `shuffled_rounds` 保留最新若干轮，默认 2。
- 只有该轮 **Gate 完成且权重已路由** 后，才删除 `data/current` 中窗口外的旧轮次和旧 shuffled 快照。Gate 失败不会先丢数据。
- 运行中把 `rounds` 调大超过已被淘汰的历史数据会报错（窗口不完整），这是为了防止悄悄退化成更小的训练集。需要扩充窗口请提前调大，或重新开始积累数据。

## 自动循环、续跑与崩溃恢复

- **Gate 绝对优先**：循环每次进入阶段处理前都会检查 `artifacts/weights/test/current`。只要有效测试权重存在，就校验权重包并强制把 `state.stage` 设为 `gate`，绝不会先跑新的 Selfplay 或 Train；Gate 产生结果并完成权重晋升/拒绝路由之后，才允许继续推进轮次。损坏的测试权重包会直接报错关闭循环，而不是被绕过。即使持久化状态仍写着 `selfplay` 或 `train`，这条规则也生效。
- 因为测试权重代表“某个已经训练完、正在等待门控的候选”，从 `selfplay/train` 状态强制进入 Gate 后，该轮会直接进入 `finalize` 并推进到下一轮；当前轮原本的 Selfplay/Train 不会补跑。测试权重包的 round 与活动轮次不一致时会在日志中给出 warning，但仍先完成 Gate 和路由。
- 状态机在 `artifacts/state/cycle.json`：`round`、`stage`（`selfplay/train/gate/finalize`）、`last_completed_round`。每次阶段开始/结束原子更新。
- 自对弈先写入 `.staging-round-XXXX`，全部成功后才原子改名为 `round-XXXX`；牌谱在当轮 `replays/round-XXXX/replays.jsonl` 中实时追加，完成后才写 manifest；训练检查点先写到 `ckpt/.staging-round-XXXX`，再归档到 `ckpt/history/round-XXXX` 并原子切换 `ckpt/latest`；测试权重先写到隐藏 staging 再原子移到 `weights/test/current`；最佳权重晋升通过 `best/.old` 交换并在启动时恢复唯一的中间态。
- 检查点存储启动时会运行 `recover_checkpoint_store`：若 `latest` 在切换中途丢失则从 `.old` 恢复；清理残留 `.latest.tmp`；若 `latest` 有效但低于 `history` 中最新有效轮次，则用最新 history 重建 `latest`。门控不会移动或删除 `ckpt/` 下的任何内容。
- 兼容旧轮次快照：若待恢复轮次的 `artifacts/logs/cycle/configs/round-XXXX/train.cfg` 由拆分检查点之前的代码生成、缺少 `[paths] ckpt`，恢复时会自动补入当前配置的检查点路径并记录 warning，其余配置项保持不变；不会删除或重建该轮快照。
- 重启后按产物对账：已有完整 raw 数据则跳过自对弈；已有完整测试权重则跳过训练；测试权重已被路由且门控结果 JSON 已落盘则跳过门控直接收尾。
- C++ worker 失败、训练非有限损失、权重文件损坏、缺失分片等都会让当前 stage 保持未完成，外层 [`scripts/run_cycle.sh`](scripts/run_cycle.sh) 以时间戳记录后延时 5 秒重启并续跑（`SAKURA_RESTART_DELAY` 可调）。
- `cycle.lock` 存在时第二个 runner 会拒绝启动，避免并发写坏权重或数据。

## 运行与验证命令

首次构建/校验：

```bash
cd /root/autodl-tmp/SakuraDou
bash scripts/build_cpp.sh
```

Python 测试（需要先构建 C++ 引擎）：

```bash
cd /root/autodl-tmp/SakuraDou
/root/miniconda3/bin/python -m unittest discover -s tests -v
```

C++ 测试可直接执行：

```bash
./build/cpp/sakuradou_rules_test
./build/cpp/sakuradou_auction_test
```

交付前已在云端实际验证：

- C++ 规则测试与叫牌拍卖测试通过；动作表 26,143 个动作，包含 PASS；两种叫牌模式（`call_rob`、`bid_score`）均覆盖合法流程、全不叫重发、轮转、记录和特征一致性；
- Python 41 个 unittest 全部通过（实现后最终计数）：配置严格校验（含分片/worker 与叫牌模式约束）、C++/Python 出牌及叫牌特征逐位一致、对手手牌互换不改变输入、四网络模型 + 三个输出（Q/V/胜率 logit）的 TorchScript 导出、滑窗/洗牌/上限/淘汰、两轮接受后的权重路由、测试权重存在时强制优先 Gate、损坏测试权重 fail-closed、强制门控拒绝与归档、`call_rob` 与 `bid_score` 两种模式端到端、**独立检查点保存/加载/轮次提交与中断恢复、从检查点导出仅推理权重（无 `checkpoint.pt`）、旧 v3 权重包自动迁移、被门控拒绝的训练轮次仍从最新检查点继续下一轮训练、旧 round 配置快照自动补齐 `ckpt`**、**牌谱逐决策胜率/搜索深度/实际胜负、每轮单谱集流式写入与永久存档校验**、自对弈/门控进度摘要格式与原始逐局日志抑制、续跑、逐行日志时间戳；
- 小模型 CPU 两轮端到端循环和前台 shell 测试通过；
- 默认架构（`d_model=256, 4 层`）的**出牌 + 叫牌四网络权重（含胜率头）**在 RTX 4080 SUPER 上用 CUDA + bfloat16 做过兼容性冒烟（含叫牌、叫牌训练、牌谱写入与门控，不是正式训练）；
- 完成了 16 核/RTX 4080 SUPER 上的搜索深度 × 并发 × GPU batch 基准，结果与配置变更说明见 [`benchmarks/README.md`](benchmarks/README.md)。

## Benchmark 结论与当前配置

完整记录、测试口径和复现命令见 [`benchmarks/README.md`](benchmarks/README.md)，原始矩阵在 [`benchmarks/benchmark-results.md`](benchmarks/benchmark-results.md)。核心结果：

| 项目 | 实测结果 | 当前选择 |
|---|---|---:|
| C++ 搜索深度 | depth 0/1/2@16 workers：938.5 / 359.5 / 184.7 决策样本/秒；depth 1 约为 depth 2 的 1.95×，depth 0 无前瞻 | **depth=1**（selfplay 与 gate） |
| C++ 并发 | 加长 finalist 复测@16 workers：自对弈 7.429 局/秒（14 worker 为 6.660）；门控 7.472 局/秒（14 worker 为 6.640）；CPU 平均利用率约 85–87% | **workers=16**（selfplay 与 gate） |
| GPU batch | 4096：43,488 样本/秒、GPU 平均利用率 86.4%、显存峰值约 5.3 GiB；8192 只再快 3.8% 但显存约 9.2 GiB、优化步数减半 | **batch_size=4096** |
| Warmup 配套 | batch 由 1024 增至 4096（4×），保持 warmup 的优化器步数不变 | **warmup_steps=25** |

加入叫牌网络后的复测（当时四网络权重包 52,939,367 参数；之后加入胜率头后为 52,940,395 参数）中，自对弈/门控在 15 与 16 workers 间互有高低（本次 15 workers 略高，前一次 16 workers 明显更高）；两次平均仍是 **16 workers** 最高，且正好匹配 16 核配额，所以保留自对弈/门控 `workers=16`。出牌优化器只更新 3 个出牌 Actor，叫牌 Actor 单独训练；胜率头只增加一次极小线性投影，不改变 `batch_size=4096` 的吞吐/显存拐点结论。复测数据见 [`benchmarks/benchmark-bidding-finalists.md`](benchmarks/benchmark-bidding-finalists.md)。

## 环境要求

- Linux x86_64，Python 3.10+；本机验证为 Python 3.12、torch 2.12.1+cu130、numpy 2.x。
- 能编译 C++17 的 g++/CMake，和与 PyTorch 匹配的 CUDA toolkit（即使 C++ 推理只跑 CPU，CUDA 版 PyTorch 的 CMake 配置也需要找到 `nvcc`）。`scripts/build_cpp.sh` 会自动寻找 `/usr/local/cuda/bin/nvcc` 或 PATH 中的 `nvcc`，也可通过 `CUDACXX`、`PYTHON_BIN`、`BUILD_JOBS` 覆盖。
- C++ 搜索默认每个 worker 单线程、CPU 推理；自对弈/门控的 `workers` 之和要控制在容器 CPU 配额内。基准机为 16 核配额，当前 `selfplay.cfg` 和 `gate.cfg` 均为 16 个 worker；若机器核数不同，请按 [`benchmarks/README.md`](benchmarks/README.md) 的方法重扫并同步调整 `games_per_shard`。
- Python 依赖见 [`requirements.txt`](requirements.txt)。TorchScript 导出是 C++ 部署格式；若升级 PyTorch 大版本，请重新构建引擎并让脚本重新导出权重。

## 调参建议

- **提升棋力**：先把 `selfplay.cfg/gate.cfg [search] depth` 调到 2、保留 `top_k=3`，再考虑增大每轮局数或模型宽度；CPU 搜索会明显变慢。
- **控制数据/显存**：调 `train.cfg [data_window] rounds/max_samples`，或 `batch_size`、`num_workers`、`amp`；`max_steps > 0` 可限制每轮优化步数。
- **叫牌训练/探索**：`train.cfg [bid_train]` 单独控制叫牌 epochs、batch 和学习率；`selfplay.cfg [bidding] epsilon` 控制叫牌探索，`gate.cfg [bidding] epsilon` 控制门控叫牌探索（固定 seed，出牌搜索仍为贪心）。
- **更严格的门控**：提高 `gate.cfg win_threshold`（例如 0.60/0.65）或增加 `games`（必须为 3 的倍数）。更高阈值会降低接受率，但旧最佳权重只有在候选真正超过阈值时才会被替换。
- **CPU 核数变化**：降低 `workers`，保持 `threads_per_worker=1`，避免 C++ LibTorch、PyTorch 训练和 DataLoader 互相争抢。

## 已知边界

- 已支持欢乐斗地主式 `call_rob` 与 JJ 经典式 `bid_score` 两种核心叫牌流程；不同平台/场次的“全不叫处理”、明牌、加倍/超级加倍、癞子、赛事分制等细则并不统一，使用前应通过平台适配层核对。叫牌全不叫按 `call_rob`/`bid_score` 的通用规则重新发牌；不建模明牌/加倍等只影响计分或信息展示的选择。
- 该项目提供的是可训练、可自对弈的规则引擎与权重包，不包含欢乐斗地主、JJ 斗地主等第三方客户端的私有机接口、图像识别或自动点击程序，也不绕过平台风控/用户协议。所谓“接入平台”应通过平台公开或获授权的合法接口/人工陪练适配层调用本项目的推理结果；不同平台的具体玩法细则需要适配层映射。
- 奖励为队伍胜负 ±1，计分倍数（叫抢/叫分、炸弹/王炸、春天/反春）只记录，不用作训练目标。
- 搜索是已实现手牌上的神经前瞻，不是带信念的 PIMC；门控结果为小样本统计，默认 600 局是胜率估计而非绝对强度证明。
- 没有用外部 API 或云训练托管；所有循环状态、日志和权重都在本地 artifact 目录内，便于审计和续跑。
