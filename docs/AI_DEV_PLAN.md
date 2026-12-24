# Rust 3D 足球游戏本地自主进化 AI 开发计划

> 依据：[AI_BUILD.md](file:///d:/Projects/kidbox/docs/AI_BUILD.md) 总体方案与 `examples/soccer`（`kidbox-soccer`）当前源码盘点。
> 离线训练环境：**Windows 本机 GPU**（NVIDIA GeForce RTX 4060 Laptop GPU，8 GB VRAM；Python 3.12 + PyTorch CUDA + `maturin` 置于独立 `training/.venv`）。
> 端侧部署目标：Windows / Linux 桌面 + **RK3528**（`aarch64-unknown-linux-gnu`，Mali-450 / GLES2，60 FPS，经 WSL 交叉编译）。

## 实施状态追踪

| 任务 | 内容 | 状态 | 备注 |
|---|---|---|---|
| **M1.1** | 抽离 `crates/football-core`，改造 `examples/soccer` 为薄客户端 | ✅ 完成 | 零外部依赖；`football-core` 14 测 + `kidbox-soccer` 82 测 = **96 测全绿**；`aarch64` 交叉检查通过 |
| **M1.2** | `ChaCha8Rng`、`fast_headless` 快路径、`Player::active` 掩码、双频步进 | ✅ 完成 | 零外部依赖；`football-core` 22 测 + `kidbox-soccer` 82 测 = **104 测全绿**；`fast_headless` 与常规步进逐位一致 |
| **M1.3** | `action_exec.rs` 语义动作执行器 + `.kbrep` 确定性录像与回放 | ✅ 完成 | 零外部依赖；`football-core` 27 测 + `kidbox-soccer` 83 测 = **110 测全绿**；11v11/3v3 无头录制 vs 60Hz 回放逐位一致 |
| **M1.4** | `crates/football-gym-pyo3` 并行桥接（`Vec<MatchEnv>` + `rayon` + `rust-numpy`） | ✅ 完成 | 256 并行实测 **98,464 env_steps/s（590,783 physics env-frames/s）**；跨进程 `.kbrep` 校验和逐位一致；`football-core` 29 测 + `kidbox-soccer` 83 测 = **112 测全绿** |
| **M2.1** | `obs_v1` 观测特征提取 + 合法动作掩码 + `scenario.rs` + PBRS 奖励 | ✅ 完成 | 6 课程场景（`1v0`–`11v11`）+ 12×8 xT PBRS + `GLOBAL_STATE_DIM=148`；256 并行 `3v3` **135,540 env_steps/s** / `11v11` **98,607 env_steps/s**；`football-core` 34 测 + `kidbox-soccer` 83 测 = **117 测全绿** |
| **M2.2** | PyTorch MAPPO (CTDE) + 参数共享基线框架 | ✅ 完成 | `torch 2.11.0+cu128`（RTX 4060 CUDA）；`DeepSetsActor` **35,774 参数**；10 轮 1v0 冒烟训练进球率 **0.48 → 0.77**、确定性评测 **1.000 球/局**，且 `.kbrep` v2 回放实测 **1-0**（13 步破门） |
| **M2.3** | 三阶段小场课程学习（1v0 → 2v1 → 2v2 / 3v3） | ✅ 完成 | `train_curriculum.py`：1v0 晋级（20 轮，1.000 球/局）→ 2v1 晋级（20 轮，0.531 球/局，脚本基线 0.109）→ 3v3 自博弈 100 轮；奖励 v5 + 前场压缩场景 + BC 预热；3v3 审计（64 局 self-play）0.266-0.188、间距 18.2 m、扎堆步 8.8%、前插 9.1/局、传球 1.16（受压完成 0.39）、射门 1.0（射正 97%）、回传 0；`.kbrep` 400 步回放一致；football-core 39 + kidbox-soccer 83 = **122 测全绿** |
| **M2.4** | `crates/football-ai-runtime` + `.kbm` 扁平权重导出与批量推理 | ✅ 完成 | 纯 Rust 零 C++ 依赖；Golden max abs err **3.34e-6**（标量 4.77e-6）；22 人批量 **98.9 µs**（AVX2+FMA，标量 238.9 µs）；3v3 客户端实战 2-1 / 1-1；已升级默认内嵌 11v11 权重 + 端侧局间自学习并部署至 RK3528 电视棒；`football-core` 39 + `football-ai-runtime` 9 + `kidbox-soccer` 85 = **133 测全绿** |
| **M3.1** | Entity Self-Attention + GRU 记忆层（Python & Rust 同步） | ✅ 完成 | **94,046 参数 / 368.4 KB**（`d_model=32, H=4, fc1=64, gru=128`）；`KBG2` 6 步循环 Golden max err `logit=4.768e-7 / h=2.831e-7`（标量 `4.768e-7 / 3.278e-7`）；22 人批量 SIMD **484.6 µs**（`11v11` 单队 **216.2 µs** = **36.0 µs/帧@10Hz**）；1v0 循环 MAPPO 20 轮评测 **1.000-0.000**；Rust **136 测** + Python **7 测**全绿，`aarch64-unknown-linux-gnu` 交叉检查通过 |
| **M3.2** | 动态阵型锚点 `TeamBlock` 接入与随机换位跨位置训练 | ✅ 完成 | 角色化 `TeamBlock` PBRS + 6 阵型随机化/外场能力洗牌/±0.08 抖动/50% 局中换位；`Fwd→Def` 锚点距 **31.43→13.64 m (-56.6%)**、因果回撤 **-15.06 m**；`Def→Fwd` **44.84→7.87 m (-82.4%)**、因果前插 **+26.30 m**；Rust **140 测** + Python **7 测**全绿，`aarch64` 交叉检查通过 |
| **M3.3** | PFSP 历史对手池 + Elo 天梯 + Cross-Play 种群混编 | ✅ 完成 | 单人级混编掩码 + `training/league/`（Elo/PFSP/LRU 混编/风格标签）；`11v11` 对 `scripted_pro` 混编不败：纯自研 `56.2%` → 历史混编 **`81.2%`** → 脚本混编 **`93.8%`**（`0.188-0.062`）；全场评测较 M3.2 从 `0.062-0.500` 升至 **`0.125-0.188`**（不败 `87.5%`，传球 `54.0%`）；Rust **141 测** + Python **11 测**全绿 |
| **M3.4** | 信用分配升级（`τ` 退火、COMA 反事实基线、Voronoi 空间控制增量） | ✅ 完成 | 48 格 xT 加权 Voronoi PBRS + 真实 `τ` 退火 + 反盲铲个体惩罚 + COMA 循环 Critic（零期望误差 `2.24e-8`）；Elo 升至 **`1072.8`（峰值 `1074.7`，`counter`）**，对 `scripted_pro` **`0.25-0.12`（1/7/0 全不败）**；`SlideTackle` **`5.5%→0.0%`**、`tackles/ep` **`123.56→2.06`（−98.3%）**、射门 **`0.94→4.50`（射正 76.4%）**、控球 **`18.8%→34.9%`**；Rust **144 测** + Python **15 测**全绿 |
| **M4.1** | 虚拟教练（Synthetic Commander）+ 防盲从指令奖励与丢球清零 | ✅ 完成 | 零改动 `obs_v1 (48)` 与 `.kbm`（`94,046` 参数）；反事实 360° 蒸馏 + League/COMA RL 微调（`u0015.pt`）：`RunInBehind` **`-12.94 m`**、`DropSupport` **`-19.78 m`**、`PressTarget` **`-0.94 m`**、`CallForPass` 定向 **`100%`**（球距 **`0.25 m`** vs `16.00 m`）、丢球清零 **`100%`**（盲跑减少 **`+11.56 m`**）、`attack_width` **`+7.30 m`**；四方向探针 `0/4/8/12` 全命中；Spacing **`16.88 m`**、`SlideTackle` **`0.0%`**、传球 `21.06 (74.7%)` |
| **M4.2** | 客户端操控（WE2002 键位扩展）与 HUD 指令反馈环 | ✅ 完成 | `1/2/3/4`、`L2+△×□○`、右摇杆轻拨下发前插/回撤/逼抢/要球；`5/6/7/8` 与暂停菜单调四维战术滑块；新增 `--ai-teammates` 混编接管；3D 脚下倒计时弧环+目标连线+头顶标签+小地图+右下倒计时胶囊；Rust **154 测** + Python **21 测**全绿 |
| **M4.3** | 5–8 套轻量化 `.kbm` 难度与风格权重打包 | ✅ 完成 | 6 套 `.kbm`（单模型 `140–369 KB < 1 MB`，总包 **`1.94 MB < 6 MB`**），完整覆盖 4 难度 × 5 流派并映射 16 支经典球队；支持 `--ai-roster <auto\|id>` 与 `DeepSets↔AttnGru` 无缝热切换；Rust **156 测** + Python **21 测**全绿 |
| **M4.4** | （可选）纯 Rust 后台 CMA-ES 局内自适应参数演化 | ✅ 完成 | 零外部依赖、零 `unsafe`：`sep-CMA-ES`（6 维，`λ=8, μ=4`）+ `AttackHeatmap`（5Hz O(1)）+ 单指令 `AtomicU64` 无锁双缓冲；6 维椭球误差降幅 `>95%`、单轮微推演耗时 `< 10 ms`（release）；GUI 录像 **61 帧 / 丢 0 帧**；Rust **163 测** + Python **21 测**全绿 |

---

## 一、现状盘点与架构落点分析

已对根目录 `Cargo.toml` 及 `examples/soccer/src/` 完成依赖与结构排查，当前工程具备良好的改造基础，同时存在 5 个需要在 M1 阶段前置处理的耦合点：

| 维度 | 当前现状（源码位置） | 对 AI 工程的影响与改造动作 |
|---|---|---|
| **逻辑与渲染解耦度** | `math.rs`、`physics.rs`、`teams.rs`、`ai.rs` 零 GUI/OS 依赖；`sim.rs` 仅引用 `audio::Sfx` 枚举与 `input::FrameInput` 纯数据结构 | 拆包成本极低：将 `Sfx` 和 `FrameInput`/`BtnState` 移入 `football-core`，即可完全剥离 `eframe`/`egui`/`glow`/`gilrs`/`image` |
| **仿真吞吐与冗余开销** | `main.rs` 已有 60Hz `--headless` 模式，单线程可达 ~13,552 fps；但 `MatchSim` 内仍运行 `replay_buf`、`banner`、`camera`、`net_ripple` | 无头训练环境加 `fast_headless` 快路径，跳过录像队列、字符串横幅和相机更新，进一步压榨多核吞吐量 |
| **人数与小场支持** | `sim.rs` 有 91 处、`ai.rs` 有 87 处 `11`/`22` 固定索引；练习模式 `setup_practice_drill` 借用 `red_card = true` 屏蔽多余球员 | 新增显式 `active: bool`（区分“本局未上场”与“红牌罚下”）及场景配置，以同一内核支持 1v0 / 2v1 / 2v2 / 3v3 / 5v5 / 11v11，同时保持现有单测全绿 |
| **坐标系与随机源** | 源码坐标系为 **X=球场纵深 (±52.5m)，Y=高度，Z=宽度 (±34.0m)**；`math.rs` 当前为 32 位 `xorshift32` | 观测特征统一映射到进攻归一化平面 `(u = x * atk, v = z * atk)`；RL 并行环境切换为显式传递的 `ChaCha8Rng`（保留旧 `Rng` 兼容现有金样测试） |
| **已有资产与端侧约束** | `ai.rs` 已有完整的 `TeamBlock` 动态阵型锚点、门将逻辑、定位球与规则 AI；目标运行设备含 **RK3528（`aarch64-unknown-linux-gnu` / 60 FPS）** | ① 复用 `TeamBlock` 作为高层锚点层、复用门将/定位球逻辑、复用规则 AI 作为对手池与混编队友；② 端侧推理优先纯 Rust 零 C++ 依赖实现，保障 RK3528 交叉编译与 60 FPS 满帧 |

### 确认的开发与训练环境

- **Windows 本机 GPU**：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB VRAM，Driver 617.71），Python 3.12.6。
- **Rust 工具链**：`rustc 1.99.0` / `cargo 1.99.0`。
- **离线训练隔离策略**：PyTorch CUDA、`numpy`、`maturin`、`tensorboard` 统一安装在 `training/.venv`；`crates/football-gym-pyo3` 不加入根 `Cargo.toml` 的 `members`（显式 `exclude`），在 Windows 本机使用 `maturin develop --release` 编译为 `.pyd` 扩展模块，避免污染 workspace 与 WSL RK3528 交叉编译。

---

## 二、目标目录与 Cargo Workspace 拆包设计

```text
kidbox/
├── Cargo.toml                         # 根 workspace 新增 football-core、football-ai-runtime；exclude football-gym-pyo3
├── crates/
│   ├── football-core/                 # [Crate 1] 纯仿真与规则核（零 GUI/OS 依赖，release opt-level=3）
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── math.rs / rng.rs       # Vec2/Vec3/Quat + ChaCha8Rng（兼容旧 Rng）
│   │       ├── physics.rs             # 统一球体物理内核（直接迁移）
│   │       ├── teams.rs               # 16 队数据、阵型与角色定义
│   │       ├── input.rs               # BtnState / FrameInput（M4 扩展 PlayerCommand / TacticalSliders）
│   │       ├── events.rs              # Sfx / SimEvent（剥离音频播放实现）
│   │       ├── sim.rs                 # MatchSim + active 掩码 + 双频步进 + fast_headless
│   │       ├── ai.rs                  # 高层 TeamBlock 锚点 + 门将 + 定位球 + 规则策略（原 examples/soccer/src/ai.rs）
│   │       ├── action_exec.rs         # [M1.3] 语义动作 -> 底层 steer_with_inertia / 传射铲执行器
│   │       ├── obs.rs                 # [M2.1] Observation Builder（obs_v1 归一化相对特征 + Entity 列表）
│   │       ├── reward.rs              # [M2.1] PBRS 奖励塑形（xT 势能表 + 事件奖励 + 衰减调度）
│   │       ├── scenario.rs            # [M2.1] 课程学习场景生成器（1v0/2v1/2v2/3v3/5v5/11v11）
│   │       └── replay.rs              # [M1.3] 轻量化确定性二进制录像 .kbrep（seed + 动作/指令流）
│   ├── football-ai-runtime/           # [Crate 2] 纯 Rust 本地批量推理与分层控制运行时
│   │   └── src/
│   │       ├── weights.rs             # 轻量扁平二进制权重格式 .kbm（零 C++ 依赖）
│   │       ├── nn.rs                  # 纯 Rust 批量 MLP / Entity Self-Attention / GRU 推理核
│   │       ├── controller.rs          # 三层控制调度（支持每球员混编：Human / Neural / Scripted）
│   │       ├── roster.rs              # 难度梯度与风格模型资产管理
│   │       └── cmaes.rs               # [M4.4 可选] 纯 Rust 后台阵型/压迫参数轻量演化器
│   └── football-gym-pyo3/             # [Crate 3] 离线训练桥接层（独立 Cargo.toml + maturin 构建，根 workspace exclude）
│       └── src/lib.rs                 # Vec<MatchEnv> + rayon 释放 GIL 多核并行 + rust-numpy 零拷贝
├── examples/soccer/                   # [Crate 4] 3D 客户端（kidbox-soccer，依赖 football-core + football-ai-runtime）
│   ├── assets/models/                 # [M4.3] 打包发布的 5–8 套轻量化 .kbm 权重
│   └── src/                           # 仅保留 main.rs / renderer.rs / hud.rs / audio.rs / input.rs(InputHub) / record.rs
└── training/                          # 独立 Python PyTorch 离线训练工程（Windows RTX 4060 CUDA）
    ├── .venv/                         # 隔离虚拟环境（torch+cu, numpy, maturin, tensorboard）
    ├── configs/                       # 各阶段课程、超参、联赛配置（YAML）
    ├── envs/                          # gym 封装、吞吐压测与一致性验证脚本
    ├── models/                        # SharedActorCritic（MLP -> Entity Attention + GRU）
    ├── algo/                          # MAPPO (CTDE) + Action Mask + QMIX/COMA 信用分配
    ├── league/                        # PFSP 对手池、Elo 天梯、Cross-Play 种群混编调度
    ├── commander/                     # [M4.1] 虚拟教练（Synthetic Commander）指令注入器
    ├── export/                        # PyTorch -> .kbm 权重导出 + 黄金张量一致性校验脚本
    └── eval/                          # 自动评测、战报统计、导出 .kbrep 供客户端回放/录视频
```

> **核心架构原则**：在 `MatchConfig` 中始终保留 `AiBackend::Scripted | Neural | Hybrid` 开关，保证任意开发阶段都可以一键回退到原有规则 AI，并对新老 AI 做同种子、同阵容的直接对抗 A/B 评测。

---

## 三、核心数据契约（跨 Rust / Python 冻结规范）

### 3.1 观测特征契约（`obs_v1`）

全部使用进攻归一化相对坐标系（己方进攻方向始终为 `+u`，宽度为 `v`）：
- **自身特征（14 维）**：归一化位置 `(u/52.5, v/34.0)`、归一化速度 `(vu, vv)`、朝向 `(cos θ, sin θ)`、剩余体力、是否持球、动作冷却/状态标记、关键能力属性（`speed`, `pass`, `shoot_acc`, `dribble`, `defense`）。
- **球体特征（12 维）**：相对自身 3D 位置 `(du, dy, dv)`、归一化 3D 速度、旋转量 `spin`、控球权标记（我持球 / 队友持球 / 对手持球 / 自由球）。
- **球场与角色锚点（10 维）**：距敌我球门中心相对向量（4 维）、距动态阵型锚点 `TeamBlock::zonal_anchor` 相对偏移 `(du_anchor, dv_anchor)`（2 维）、角色编码（进攻权重、防守半径、边路偏好、门将/外场位，4 维）。
- **实体集合（`[21, 12]` + `entity_mask: [21]`）**：场上其余所有活跃球员（最多 10 名队友 + 11 名对手），每实体含相对位置、相对速度、朝向 sin/cos、是否持球、友/敌标记、角色关系、越位风险标记。M2 阶段先取 Top-K 最近实体拼接，M3 无缝切换为 Entity Self-Attention + Mask 聚合。
- **玩家指令条件向量 `c`（12 维，M1 预留全零占位，M4 激活）**：
  - 个体微操 One-Hot（5 维：`None / RunInBehind / DropSupport / PressTarget / CallForPass`）+ 相对目标 `(tu, tv)`（2 维）+ 剩余衰减 `decay ∈ [0, 1]`（1 维）。
  - 全局战术滑块（4 维，`[0, 1]`）：防线高度、压迫强度、进攻宽度、传球冒险度。

### 3.2 混合语义动作空间与合法掩码（Action Mask）

由中层策略每 6 帧（10Hz，物理 60Hz）输出一次，中间 5 帧由底层 `action_exec.rs` 执行平滑转向、惯性控球与蓄力释放：
- **无球语义动作**：移动方向（16 离散方向 + 原地停稳）× 冲刺开关 + 防守意图（无 / 主动逼抢抢断 / 滑铲 / 卡传球线）。
- **持球语义动作**：动作类型（带球推进 / 短传 / 直塞提前量 / 高球长传 / 射门）+ 方向或目标槽位（通过实体索引或 16 方向映射至半自动目标）+ 力度档位（轻 / 中 / 重，自动接入 `physics.rs` 现有带旋弹道反推）。
- **合法动作掩码**：持球时屏蔽铲断/逼抢头，无球时屏蔽传球/射门头，红牌或未激活槽位屏蔽全部动作。

---

## 四、分阶段工程实施路线（总计约 7–11 周）

### 阶段 M1（预计 1–2 周）：核心仿真解耦、确定性回放与高速 PyO3 桥接

- **M1.1**：抽离 `crates/football-core`（迁移 `math.rs`、`physics.rs`、`teams.rs`、`sim.rs`、`ai.rs`，抽离 `events.rs::Sfx` 与 `input.rs::{BtnState, FrameInput}`）；改造 `examples/soccer` 为薄客户端。
- **M1.2**：新增 `ChaCha8Rng` 可切换随机源；增加 `fast_headless` 跳过 `replay_buf`/`banner`/`camera`；拆分 `Player::active` 与 `red_card`；实现 60Hz 物理 + `N` 帧（默认 6 帧=10Hz）决策双频步进接口。
- **M1.3**：实现 `action_exec.rs` 将语义动作映射到现有 `steer_with_inertia`、`perform_pass`、`perform_shot`、`attempt_tackle`；实现 `.kbrep` 录制与客户端 `--replay <path>` 回放（兼容 `--record` 录 MP4）。
- **M1.4**：在 Windows 本机搭建 `training/.venv`（PyTorch CUDA RTX 4060 + `maturin`），构建 `crates/football-gym-pyo3`（256–512 并行 `MatchEnv` + `rayon` 释放 GIL + `rust-numpy` 零拷贝），编写吞吐压测与一致性验证脚本。

**M1 验收标准**：
- `football-core` 零外部依赖；`cargo test -p football-core -p kidbox-soccer` 全部通过（零回归），且 RK3528 `aarch64-unknown-linux-gnu` 交叉编译通过。
- 无头多核吞吐量（256 并行 `MatchEnv`）**≥ 10,000 环境步/秒**（含观测提取与动作解析）。
- 同一随机种子 + `.kbrep` 动作流在无头 PyO3 端与 3D 客户端回放中，全场球员/球体坐标与比分 **100% 逐帧一致**。

### 阶段 M2（预计 2–3 周）：小场课程闭环、MAPPO 基线与纯 Rust 推理打通

- **M2.1**：冻结 `obs_v1` 提取器（含合法动作掩码）；实现 `scenario.rs` 小场配置；实现 PBRS 稠密奖励（12×8 xT 势能表 + 控球转换 + 有效向前传球 + 抢断 + 衰减系数调度器）。
- **M2.2**：PyTorch MAPPO (CTDE) + 参数共享基线框架（Action Mask、GAE、梯度裁剪、Advantage 归一化、TensorBoard 监控）。
- **M2.3**：三阶段课程学习：Stage 1（1v0 绕桩带球与空门射门）→ Stage 2（2v1 吸引防守分球射门）→ Stage 3（2v2 / 3v3 完整攻防对抗与自博弈），自动晋级阈值与 `.kbrep` 定期采样回看。
- **M2.4**：建立 `crates/football-ai-runtime`，定义 `.kbm` 扁平二进制格式与 PyTorch 导出脚本；实现纯 Rust 批量前向推理（`[N_ai, obs_dim]`，零堆分配）；接入 `examples/soccer` 实战验证与 Golden Tensor 数值对齐。

**M2 验收标准**：
- 3v3 模型在 3D 客户端能稳定展现吸引防守分球、前插接应与果断射门，无“全员扎堆追球”或“后场倒脚刷分”。
- PyTorch 与 Rust `football-ai-runtime` 同输入前向输出最大绝对误差 `< 1e-5`。
- 22 人规模批量推理在目标 CPU 单帧耗时 **< 0.5 ms**（RK3528 实测稳定 60 FPS）。

### 阶段 M3（预计 2–4 周）：团队泛化、跨位置通用与种群自博弈（5v5 → 11v11）

- **M3.1**：Actor/Critic 引入 **Entity Self-Attention**（变长活跃实体掩码注意力）与 **GRU 隐状态记忆层**（每球员独立维护 `h_t`）；同步在 `football-ai-runtime` 实现纯 Rust 零分配 Attention + GRU 算子。
- **M3.2**：将 `TeamBlock::zonal_anchor` 偏移与角色编码接入 `obs_v1`；训练时随机打乱个体位置槽位与能力属性微扰。
- **M3.3**：PFSP 对手池（40%–60% 胜率采样）、Elo 天梯与 Cross-Play 种群混编（历史代际模型、不同流派模型、`scripted_ai`）。
- **M3.4**：团队精神系数 `τ` 从 0 平滑退火至 1；引入 QMIX / COMA 信用分配 + Voronoi 空间控制增量奖励；（可选）4–8 维局部隐式意图通信向量。

**M3 验收标准**：
- 零样本跨队泛化：混编进陌生流派球队或与 `scripted_ai` 组队时，团队胜率与传球成功率无断崖式下跌。
- 跨位置即插即用：动态将前锋角色编码切换为后卫后，立即回归防线锚点并执行协防补位。
- 11v11 完整赛制下 Elo 稳定超越现有 `Difficulty::TopPlayer` 规则 AI，且单帧推理满足预算。

### 阶段 M4（预计 1–2 周）：玩家指令可控性、多难度打包与局内轻量自适应

- **M4.1**：虚拟教练（Synthetic Commander）按概率注入个体微操指令与全局 4 维战术滑块；指令遵从奖励权重严格低于终局进球/失球惩罚，丢球瞬间自动清零进攻类微操指令 + 倒计时线性衰减。
- **M4.2**：保持 WE2002 键位手感的前提下接入个体微操触发与全局战术滑块，HUD 增加简明指令反馈指示环。
- **M4.3**：按 Elo 梯度与风格标签筛选 **5–8 套轻量化 `.kbm` 权重**（单模型 `< 1 MB`，总包 `< 6 MB`），映射至 16 支经典球队并打包进客户端。
- **M4.4（可选）**：纯 Rust 后台 CMA-ES 进化模块，双缓冲原子切换 `TeamBlock` 防线高度与压迫阈值。

**M4 验收标准**：
- 玩家下达前插、回撤、逼抢、要球指令后，目标 AI 在 **1–2 秒内**给出清晰可辨的响应；丢球反击时主动放弃旧指令回防。
- 若启用 M4.4，全程无掉帧、无内存抖动，RK3528 真机完整跑完多场无异常。

---

## 五、关键工程风险与缓解措施

1. **Workspace 与交叉编译污染**：`football-gym-pyo3` 依赖宿主机 Python 头文件 → 强制从根 workspace `exclude`，通过独立 `maturin develop --release` 构建。
2. **RK3528 端侧算力与打包**：`ort` C++ 动态库部署复杂 → 优先手写纯 Rust `.kbm` 推理核，小网络（5 万–15 万参数）在 10Hz 降频决策下均摊每帧 `< 0.3 ms`。
3. **Sim-to-Real 手感漂移**：双端 100% 共用 `football-core`，将 `.kbrep` 无头 vs 客户端逐帧一致纳入 CI 回归单测。
4. **刷分漏洞与无球摸鱼**：采用 PBRS 势能差（循环回路净收益恒为 0）+ 衰减调度器 + 课程渐进 + M3 信用分配。
5. **守门员与定位球复杂度**：M1–M4 全程复用现有已调优的 `ai.rs` 门将与定位球状态机，后续按需单独扩展子策略。

---

## 六、M2.3 执行结果（课程训练 / 3v3 行为审计 / `.kbrep` 回放）

### 6.1 关键修复与设计变更（训练中实测发现）

| 问题 | 现象 | 修复 |
|---|---|---|
| **滑铲刷 tackle 分** | `attempt_slide_tackle` 起脚即 `stats.tackles += 1`，奖励对 tackle 事件给 +0.12；策略学会开局向后大脚 + 原地反复滑铲（审计 tackles/ep≈26、Contain 83%） | 奖励不再读 `stats.tackles`，抢断只按真实球权转换（owner 由对方转为本方）结算 +0.15；起铲本身无奖励 |
| **松球推进刷分** | xT 势能对「无人控球」取 `0.5*(my_xt - opp_xt)`，把球捅向对方门前再丢权比持球推进更划算（策略学会 LongPass 前场 + 让球滚出去球） | 引入 0.20 持球溢价；无人控球固定 `0.5 × 溢价`（无场地推进项）；射门步照常结算势能差（远射丢权为负、近门 xG 2.2·exp(−(d−8)/7) 抵消后为正） |
| **无球塌缩到 Contain** | 团队势能只看球位，无球动作梯度为纯噪声，4 个无球动作漂移到 Contain 81% | 逐球员无球位置势能（权重 2.0）：本方持球「前插 + 空当 − 扎堆」；对方持球仅最近一人上抢、其余站 ball→己门连线；松球仅最近一人争抢 |
| **冷启动 PPO 无法发现终结链路** | 脚本门将扑救率 ~94%，随机探索几乎采不到「带球逼近→点球点附近起脚」，2v1/3v3 冷启动 150+ 轮 0 进球 | 2v1/3v3 先用 `collect_demos.py`（仅用 home 视角 `global_state` 的语义级启发式教师，输出合法 SemanticAction）做行为克隆（`pretrain_bc.py`）初始化 actor，再用 MAPPO 微调；BC 缺失时回退到上一阶段权重 + 重置 `head_kind/head_power` |
| **场景离门太远** | 原 2v1 起点 x∈[6,22]、3v3 中线开局，脚本 AI 自身 40 s 仅 0.36 球/局；2v1 早期失球后防守方长驱直入空门 | 2v1 改前场压缩（持球人 24–36 m，离门 16–28 m，另一攻击手拉边接应）并在被防守方夺回球权/门将没收时结束本轮（纯进攻演练）；2v2/3v3 布局整体前移 +18 m（离门约 28–36 m） |
| **审计统计** | 缺少传球/射正/扎堆/前插等可核对指标 | PyO3 `step()` 新增 `stats_delta[n,2,12]`；`eval_policy.py` 输出完整行为审计 JSON + `.kbrep` 回放分数一致性校验 |

### 6.2 课程训练结果（`training/train_curriculum.py`，总耗时 294 s，seed 固定）

| 阶段 | 场景 | 预热 | 结果 | 耗时 |
|---|---|---|---|---|
| Stage 1 | 1v0 | 从零 | **晋级**：eval u10=0.969 / u20=1.000 球/局（阈值 0.85，连续 2 次） | 21.0 s |
| Stage 2 | 2v1 | BC `bc_2v1.pt` | **晋级**：eval u10=0.406 / u20=0.531 球/局（阈值 0.40；脚本 AI 基线 0.109） | 31.5 s |
| Stage 3 | 3v3 自博弈 | BC `bc_3v3.pt` | 100 轮跑满；eval 曲线 u10→u100：vs_scripted 0.188-0.281 → 0.250-0.375；self-play u100 0.188-0.062；best 指标 0.000（u40 0.250-0.250） | 241.5 s |

> BC 预训练精度：2v1 kind acc 0.969 / dir acc 0.836；3v3 kind acc 0.959 / dir acc 0.810（验证集）。
> `latest.pt` 为最终 update 权重，`best.pt` 由 32 局单种子评测指标挑选（噪声较大）；最终 3v3 审计以 `latest.pt` 为准。

### 6.3 3v3 行为审计（`training/eval/eval_policy.py`，64 局，seed=77777，400 决策步/局）

| 指标（每局均值） | 自博弈（双方同一策略） | vs Scripted（我方神经 vs 脚本客队） | 脚本 AI 基线（双方脚本） |
|---|---|---|---|
| 进球 | **0.266 - 0.188**（胜/平/负 26.6/54.7/18.8%） | **0.172 - 0.234**（15.6/65.6/18.8%） | 0.172 - 0.203（17.2/62.5/20.3%） |
| 平均间距 / 球边追抢人数 / 扎堆步占比 | 18.18 m / 0.50 / 8.8% | 14.81 m / 0.67 / 18.5% | 17.64 m / 0.41 / 3.0% |
| 控球占比（其中本方半场占比） | 31.8%（20.2%） | 34.7%（43.2%） | 26.3%（32.3%） |
| 无球前插（≥4 m/1.5 s） | 9.05 次 | 7.80 次 | 4.52 次 |
| 传球 尝试 / 成功 / 向前 / 受压下完成 | 1.16 / 1.05 / 0.44 / 0.39 | 1.16 / 1.19* / 0.30 / 0.28 | 2.03 / 2.33* / 0.84 / 1.33 |
| 直塞 / 长传 / 回传 | 1.09 / 0.06 / 0.00 | 1.16 / 0.00 / 0.00 | 0.61 / 0.58 / 0.62 |
| 射门（射正率，进球/射门） | 1.00（96.9%，26.6%） | 1.05（92.5%，16.4%） | 1.38（92.0%，12.5%） |
| 滑铲/铲抢统计（`stats.tackles`） | 1.03 | 0.77 | 0.23 |
| 动作分布（Move / Press / Contain / 传球类 / 射门） | 61.9 / 29.9 / 8.0 / 0.1 / 0.1 % | 60.2 / 33.9 / 5.7 / 0.1 / 0.1 % | 脚本（无外部动作） |

\* `stats.passes_completed` 含门将/定位球发球成功，可能高于运动战 `passes` 次数（审计中以 min 封顶报告成功率）。

结论（对 M2 验收“吸引防守分球、前插接应、果断射门、无扎堆追球、无后场倒脚”）：
- 前插接应（7.8–9.1 次/局，约为脚本 AI 2 倍）、果断射门（~1 次/局、射正 92–97%、进球/射门 16–27%）、零回传（back_passes=0）✓；
- 吸引防守分球：受压下完成传球 0.28–0.39 次/局、直塞 1.1 次/局，低于脚本 AI（受压完成 1.33）——存在但仍有提升空间；
- 扎堆追球：平均球边追抢 0.50–0.67 人/步、扎堆步占比 8.8–18.5%（远低于“全员扎堆”），vs 脚本时 18.5% 仍偏高；
- 对战强度：对脚本 AI 基本持平（胜率 15.6% vs 脚本基线 17.2%），自博弈总进球 0.45/局。

### 6.4 `.kbrep` 采样与确定性回放验证

- `training/out/m2_curriculum/audit_3v3_selfplay.kbrep`：2400 帧（400/400 决策步），无头回放 `比分 0-0 | 射门 1-0 | 传球 1-0 | 20.0 ms`，与无头评测 episode 0 比分一致 ✓，`checksum=090a5894fd1bd8c0`。
- `training/out/m2_curriculum/audit_3v3_vs_scripted.kbrep`：2400 帧（400/400 决策步），无头回放 `比分 0-0 | 射门 1-1 | 传球 0-2 | 59.6 ms`，与 episode 0 比分一致 ✓，`checksum=2eb11ef771d6501a`。
- 审计 JSON：`audit_3v3_selfplay.json` / `audit_3v3_vs_scripted.json` / `audit_3v3_scripted_baseline.json`（均在 `training/out/m2_curriculum/`，`out/` 目录不入库）。

### 6.5 回归与吞吐

- `cargo test -p football-core -p kidbox-soccer`：**122 测全绿**（39 + 83；新增 5 个奖励/势能回归测试：持球溢价排序、近射 xG 优于远射、前传优于回传、无球前插/空当优于扎堆、单人上抢势能）。
- `verify_m2_1.py` 全通过：6 场景 active 数不变；256 并行 `3v3` **123,400 env_steps/s**（740,402 physics frames/s），`11v11` **91,842 env_steps/s**（≥10k 要求）。
- `training/tests/test_mappo.py`（CUDA、置换不变性、动作掩码、GAE）全通过。

## 七、M2.4 执行结果（纯 Rust 推理运行时 / `.kbm` / 3D 客户端接入）

### 7.1 交付物

| 模块 | 说明 |
|---|---|
| `crates/football-ai-runtime/src/weights.rs` | `.kbm` 格式 `KBM1`：magic/version/meta(`key=value`)/张量表（name+dims+f32 行主序），解析校验 magic/版本/截断/重复/形状；单文件自描述、零外部依赖 |
| `crates/football-ai-runtime/src/nn.rs` | `ActorNet` 逐算子对齐 `DeepSetsActor`：Entity MLP+ReLU × mask → 队友/对手分组均值池化 → fc1+LN+tanh → fc2+LN+tanh → 4 头；kind logits 按 `action_mask` 填 `-1e9`（整行全非法回退 kind 0）；`forward_batch` 热路径 **零堆分配**；`PolicyAction::from_logits` 贪心解码（仅 Move/Press 用冲刺位、传射用力度位）；x86_64 **AVX2+FMA** / aarch64 **NEON** 点积核 + 纯标量回退 |
| `crates/football-ai-runtime/src/controller.rs` | `NeuralController`：`extract_obs_into`（obs_v1）→ 本队可用非门将外场球员批量推理 → 与 PyO3 `actions_u8` 同布局的 4 字节 `SemanticAction`；门将与未激活槽位保持空闲 |
| `crates/football-ai-runtime/src/roster.rs` | `.kbm` 摘要/目录扫描/按名解析（为 M4.3 多难度与风格权重打包预留） |
| `training/export/export_kbm.py` | PyTorch checkpoint → `.kbm` + Golden 二进制 `KBG1`（含确定性随机输入、边界掩码、logits 与 Python 贪心动作） |
| `examples/soccer/assets/models/` | `m2_1v0.kbm`、`m2_2v1.kbm`、`m2_3v3.kbm`（各 **35,774 参数 / 140.5 KB**，远小于 M4.3 的 1 MB 单模型预算） |
| `examples/soccer/src/neural.rs` + CLI | `NeuralHub`：每 `decision_interval`（默认 6 帧=10 Hz）推理一次、期间逐帧复用动作并传子步号（仅子步 0 触发传射/铲球）；新增 `--ai-model`（主队，`--auto`/`--headless`）、`--ai-model-away`（客队，任意模式）、`--scenario <1v0|2v1|2v2|3v3|5v5|11v11>`（小场验证） |

### 7.2 数值对齐（Golden 张量）

- 模型 `m2_3v3.kbm`，48 组确定性输入（含全有效/全空实体掩码、空队友槽位、全 0 `action_mask` 边界），输出 30 维 logits：
  - SIMD（AVX2+FMA）路径 max abs err = **3.338e-6**（< 1e-5）；
  - 纯标量回退路径 max abs err = **4.768e-6**（< 1e-5）；
  - 48/48 组贪心动作 `[kind, move_dir, flags, param]` 与 PyTorch `sample_and_logprob(deterministic=True)` **逐字节一致**。
- `cargo test -p football-ai-runtime -- --nocapture`：6 测全绿（权重格式往返/坏输入、golden 数值与动作、全 0 动作掩码回退、roster 扫描、控制器仅驱动活跃外场、热路径零再分配）。

### 7.3 性能（主机 RTX 4060 Laptop CPU，release）

| 场景 | 实测 |
|---|---|
| `forward_batch` n=22（SIMD） | **98.9 µs/次**（4.5 µs/人） |
| `forward_batch` n=22（纯标量回退） | 238.9 µs/次（SIMD 加速 2.4×） |
| `NeuralController::decide` 11v11 单队 10 人 | 49.7 µs/次（摊到 60 Hz 帧 8.3 µs） |
| 客户端 11v11 双方神经（2×10 人 + obs 提取） | avg 201.8 µs/决策，max 498.2 µs |
| 客户端 3v3 单队 / 双队 | avg 19.1 µs / 39.1 µs 每决策 |

> 22 人批量前向在主机上远低于 0.5 ms 预算；`aarch64-linux-android` 交叉 `cargo check` 通过（NEON 核已编译）。本机未安装 `aarch64-unknown-linux-gnu` std，**RK3528 真机单帧耗时仍是待实测项**。

### 7.4 3D 客户端实战验证（`examples/soccer --headless`）

| 命令（`--auto`，seed 固定） | 结果 |
|---|---|
| `--headless 7200 --scenario 3v3 --ai-model m2_3v3.kbm --match-mins 2 --seed 4242`（主队神经 vs 客队脚本） | **2-1** 胜；射门 3-4、射正 3-4；906 次决策 avg 19.1 µs / max 55.1 µs；7200 帧 63.4 ms（113,613 fps） |
| `--headless 15000 --scenario 3v3 --ai-model m2_3v3.kbm --ai-model-away m2_3v3.kbm --match-mins 3 --seed 77777`（双方神经自博弈） | **1-1**；射门 6-5、射正 5-5；2075 次决策 avg 39.1 µs / max 312.9 µs；15000 帧 143.1 ms（104,823 fps） |
| `--headless 4800 --ai-model m2_3v3.kbm --ai-model-away m2_3v3.kbm --match-mins 1 --seed 99`（11v11 稳定性） | 0-0 无 NaN；704 次决策 avg 201.8 µs / max 498.2 µs |

- GUI 冒烟：`soccer --auto --scenario 3v3 --ai-model ... --ai-model-away ... --record target/neural_gui_test.avi --record-seconds 1.5 --window 640x360` 正常渲染与编码（46 帧、0 丢帧）。
- 说明：`m2_3v3` 是 3v3 前场压缩课程权重，3v3 场景下可稳定进球与对抗；11v11 仅验证接入稳定性与吞吐，其 11v11 战术泛化属于 M3（Self-Attention/GRU + 跨位置训练）范畴。
- 回归：`cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **130 测全绿**（39 + 6 + 85）；`verify_m2_1.py`、`test_mappo.py` 保持通过。

## 八、11v11 默认启用、端侧局间自学习与 RK3528 电视棒部署

### 8.1 11v11 部署模型（`examples/soccer/assets/models/m2_11v11.kbm`）

- 原因：`m2_3v3.kbm` 仅在 3v3 前场压缩场景训练，11v11 下实测 0-5、0 射门。
- 训练流程：`training/envs/collect_demos.py` 扩展支持 `11v11`/`5v5`（动态 `TeamBlock` 锚点跟随 + 17.5 m 射门范围），采集 224,000 条样本完成 BC 预训练（`kind_acc=0.957, kind_acc_owner=0.896, dir_acc=0.867`），再用 `training/configs/m2_11v11_deploy.yaml` 执行 50 轮 MAPPO 微调（`best.pt`，u=0025）。
- 导出权重：`examples/soccer/assets/models/m2_11v11.kbm`（**143,846 bytes / 140.5 KB，35,774 参数**），已通过 `include_bytes!` 内嵌进 `kidbox-soccer`。
- 16 局 11v11 vs 脚本 AI 评测（`seed=13`）：场均进球 **0.312–0.438**（胜/平/负 **25.0% / 43.8% / 31.2%**），射门 **0.62**（射正率 **100%**，进球/射门 **50.0%**），传球 **4.88**（长传 4.38、受压 0.25、回传 0.00），平均间距 **24.31 m**，前插 **7.00 次/局**。

### 8.2 纯 Rust 端侧局间自学习（`crates/football-ai-runtime/src/learner.rs`）

- **默认启用策略**：无参数启动即加载内嵌 `m2_11v11.kbm`（若本地存在兼容 `evolved.kbm` 则优先自动续载）；人机对战由人类操控主队、神经 AI 操控客队外场；自动比赛与标题演示由神经 AI 接管双方外场（门将始终走规则 AI）。
- **后台非阻塞进化**：每场真实比赛及 30 秒空闲自动比赛（`match_learning_active = true`，标题背景演示关闭以避免无效落盘）在 `FullTime` 时通过后台线程运行 `evolve_from_match`，对 4 个输出头（3,870 参数）做 PPO-Clipped 策略梯度微调（含熵奖励、基座 L2 锚定、梯度裁剪 `0.5`、单权漂移钳制 `0.45`）并经安全门禁（有限权重 + 熵 > `0.30` + 120 帧无头 `MatchSim` 校验），零掉帧原子写入 `evolved.kbm`（`.kbm.tmp` → `rename`）与 `evolution.log`；HUD 显示 `神经AI 第N代 · 自学习开启 (已进化M场)`。
- **默认保存路径**：`$KIDBOX_SOCCER_DATA_DIR/models/evolved.kbm` → `$HOME/kidbox_data/soccer/models/evolved.kbm` → `./kidbox_data/soccer/models/evolved.kbm`。
- **新增 CLI 开关**：`--ai-scripted`（`--no-neural`）、`--no-self-learn`、`--self-learn`（`--headless --auto` 下同步进化验证）、`--evolved-path <p>`。

### 8.3 验证与电视棒部署记录

- **全量回归测试**：`cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **133 passed, 0 failed**（`football-core` 39 + `football-ai-runtime` 5 lib & 4 `golden.rs` + `kidbox-soccer` 85），0 编译警告。
- **跨场持久化验证**（`--headless --auto --match-mins 1.0 --self-learn --evolved-path training\out\test_evolved.kbm`）：
  - Run 1（`seed=13`，22000 帧）：2 场完场，**第 0 → 1 代**（`n=4096, mean_r=-0.0016, ent=2.046, drift=0.0001, 20.2 ms`）→ **第 2 代**（`n=4096, mean_r=-0.0049, ent=2.003, drift=0.0003, 20.8 ms`）；推理统计 `avg=137.4us / max=543.8us`。
  - Run 2（`seed=99`，10000 帧）：启动自动恢复 `第 2 代 / 已学 2 场 / 8192 步`，1 场完场后进化至 **第 3 代**（`n=4096, mean_r=-0.0028, ent=2.069, drift=0.0005, 20.2 ms`）。
- **WSL 交叉编译与部署**：
  - `aarch64-unknown-linux-gnu` release：`examples/soccer/bin/soccer`（**7.8M**，`ELF 64-bit LSB pie executable, ARM aarch64`，0 警告）。
  - `boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`：22 个文件（原始 93.31 MiB → tar.gz **88.19 MiB**），输出 **`部署成功: 实况足球 3D (soccer, native) v1.0.0 | 状态: 运行中（soccer）`**。

## 九、M3.1 执行结果（Entity Self-Attention + GRU 记忆层，Python & Rust 同步）

### 9.1 网络契约与双端交付物

- 冻结架构 `arch = "attn_gru"`（**94,046 参数**，26 张量，`.kbm` **377,229 bytes / 368.4 KB**，`KBM1` v1 兼容）：
  - `ego_proj(48→32)+ReLU` 与 `ent_proj(12→32)+ReLU`（仅活跃实体进入注意力集合，`1 ≤ |S| ≤ 22`）
  - 4 头 Masked Multi-Head Self-Attention（`d_k=8, scale=1/√8`）+ 残差 + Post-LayerNorm（`eps=1e-5`）
  - 置换不变读出 `[ego (48), ego_attn (32), mate_pool (32), opp_pool (32)]` → `fc1(144→64)+LN+tanh`
  - `GRUCell(64→128)`（严格对齐 PyTorch 门序 `(r, z, n)` 与 `b_hn` 先加后乘 `r`）→ 4 个因子化动作头 + `action_mask`
- **Python 侧**：[attention_gru.py](file:///d:/Projects/kidbox/training/models/attention_gru.py)、[models/\_\_init\_\_.py](file:///d:/Projects/kidbox/training/models/__init__.py)（`build_actor_critic` / `load_actor_critic_checkpoint`）、[mappo.py](file:///d:/Projects/kidbox/training/algo/mappo.py)（循环 `RolloutBuffer` + `iter_recurrent_minibatches` + `done_before` 对齐 + 隐状态重置）、[pretrain_bc.py](file:///d:/Projects/kidbox/training/pretrain_bc.py)（`--arch`）、[eval_policy.py](file:///d:/Projects/kidbox/training/eval/eval_policy.py)、[export_kbm.py](file:///d:/Projects/kidbox/training/export/export_kbm.py)（`KBG2` 多步循环 Golden 导出）。
- **Rust 侧**：[nn.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/nn.rs)（`ActorArch::{DeepSets, AttnGru}`、4 路权重/输入分块 AVX2+FMA 与标量回退、零堆分配 `forward_batch_recurrent`）、[controller.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/controller.rs)（按槽位维护与清零 `gru_h`）、[learner.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/learner.rs)（架构兼容性校验 + `AttnGru` 往返/进化单测）、[roster.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/roster.rs)、[neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs)（`evolved.kbm` 架构校验）。
- 100% 向后兼容所有 M2 `DeepSets` `.kbm`、`KBG1` 与默认内嵌 `m2_11v11.kbm`。

### 9.2 数值对齐、性能基准与验证

- **Python 单测**（`training/tests/test_mappo.py`）：**7/7 通过**（含 `AttnGru` 参数量 `94,046`、logits + `h_next` 置换不变性、序列 vs 逐帧含 `done` 重置 `< 1e-5`、循环 chunk 与 `done_before` 对齐）。
- **1v0 循环 MAPPO 冒烟训练**（`training/configs/m3_1_smoke_1v0.yaml`，RTX 4060 CUDA，`chunk_len=16`，20 轮，33 s）：
  - `u=0001`: `r=+0.0249 gH=0.51` → `u=0010`: `gH=0.80 (eval 0.562-0.000)` → `u=0020`: `r=+0.2747 gH=0.82 (eval 1.000-0.000)`。
  - `eval_policy.py`（16 局 `1v0 vs_scripted`）：**1.000-0.000**（胜率 **100%**，射门 1.00 / 射正 100% / 进球率 100%，平均 15.2 步破门）。
- **`KBG2` 多步循环 Golden 对齐**（`crates/football-ai-runtime/tests/data/actor_m3_attn_gru.kbm` + `golden_m3_attn_gru.bin`，6 步 × 12 行含中途 `done` 重置与全 0 掩码边界）：
  - SIMD（AVX2+FMA）：`max_logit_err = 4.768e-7`、`max_h_err = 2.831e-7`（< 1e-5），72/72 贪心动作逐字节一致，零 scratch 再分配。
  - 纯标量回退：`max_logit_err = 4.768e-7`、`max_h_err = 3.278e-7`。
  - 旧 `KBG1`（`m2_3v3`）保持全绿（`max_abs_err = 3.815e-6` / 标量 `4.768e-6`）。
- **release 性能基准**（`bench.rs`，主机 CPU，22 人规模）：

| 模型 | 架构 | 参数 / 体积 | `n=22` SIMD | `n=22` 标量 | `11v11` 单队（`batch=10`） |
|---|---|---|---|---|---|
| `actor_m3_attn_gru.kbm` | `attn_gru` | 94,046 / 368.4 KB | **484.6 µs**（优化前 614.0 µs） | 1,628.9 µs（SIMD 3.4×） | **216.2 µs/决策**（36.0 µs/帧@10Hz） |
| `m2_3v3.kbm` | `deepsets` | 35,774 / 140.5 KB | **83.1 µs**（M2.4 为 98.9 µs） | 336.2 µs（SIMD 4.0×） | **43.1 µs/决策**（7.2 µs/帧@10Hz） |

- **客户端 1v0 无头冒烟**（`--headless 3600 --auto --scenario 1v0 --ai-model actor_m3_attn_gru.kbm --seed 42`）：**4-0**（4 射 4 正 4 球），232 次决策 `avg=10.2us / max=53.9us`，吞吐 **814,959 fps**。
- **回归与交叉检查**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **136 passed, 0 failed**（`football-core` 39 + `football-ai-runtime` 6 lib & 6 `golden.rs` + `kidbox-soccer` 85），0 警告。
  - WSL `cargo check -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过（4.58 s，0 警告）。

## 十、M3.2 执行结果（动态 `TeamBlock` 锚点接入与随机换位跨位置训练）

### 10.1 关键改造

- **角色化 `TeamBlock` PBRS 奖励**（[reward.rs](file:///d:/Projects/kidbox/crates/football-core/src/reward.rs)）：
  - 本方控球（非持球人）融合 `a_pot = -min(d_anchor, 24)/24`：`Def` 偏重防线锚点（`0.14`），`Mid/Wing` 兼顾锚点（`0.04`）与前插（`0.03`），`Fwd` 偏重前插（`0.06`）与锚点（`0.02`），平衡 `pbrs_xt_weight` 避免后场回传刷分。
  - 对方控球非上抢者按角色回归各自 `TeamBlock` 锚点（`Def 0.13 / Mid&Wing 0.09 / Fwd 0.06`）并兼顾球门侧保护；松球非争抢者温和贴合锚点（`-0.04`）。
- **确定性阵型/能力随机化与局中热换位**（[scenario.rs](file:///d:/Projects/kidbox/crates/football-core/src/scenario.rs)）：
  - 新增 `PositionRandomizationConfig`、`apply_position_randomization`（随机球队模板、6 大标准阵型、外场 10 人 Fisher-Yates 能力洗牌、均匀抖动钳制 `[0.45, 0.99]`，仅用 `sim.rng`）、`swap_outfield_roles`、`trigger_random_mid_episode_swap`、`set_player_role_and_anchor`（绝不瞬移 `pos`/`vel`）。
- **PyO3 桥接扩展**（[lib.rs](file:///d:/Projects/kidbox/crates/football-gym-pyo3/src/lib.rs)）：
  - `VecMatchEnv` 新增 `randomize_positions`、`attr_jitter`、`mid_swap_prob`、`randomize_teams`（默认全关，向后兼容）及 `swap_roles`、`set_player_role`、`player_anchor_distances`、`player_roles`、`player_positions_u`。
  - 重编译后 `verify_m2_1.py` 吞吐：`3v3` **122,026 env_steps/s**，`11v11` **99,650 env_steps/s**。
- **跨位置训练与评测管线**：
  - [collect_demos.py](file:///d:/Projects/kidbox/training/envs/collect_demos.py)（角色感知 `TeamBlock` 教师 + 随机化参数，288,000 样本 / 113.1 MB）→ [pretrain_bc.py](file:///d:/Projects/kidbox/training/pretrain_bc.py)（`--arch attn_gru`，35 epoch 最优验证 `kind_acc=0.955 / kind_acc_owner=0.880 / dir_acc=0.906 / sprint_acc_masked=0.974 / power_acc_masked=1.000`）→ [m3_2_11v11_crosspos.yaml](file:///d:/Projects/kidbox/training/configs/m3_2_11v11_crosspos.yaml)（40 轮循环 MAPPO 微调，`eval u=20: 0.062-0.688` → `u=40: 0.188-0.312`）。
  - 新增定量验收脚本 [eval_cross_position.py](file:///d:/Projects/kidbox/training/eval/eval_cross_position.py)。

### 10.2 跨位置定量验收（`training/out/m3_2_11v11_crosspos/best.pt`，`arch=attn_gru`）

- **实验 A：局中无瞬移 `Fwd ↔ Def` 热换位因果检验（16 局配对对照，换位后 +80 决策步 = 8.0 s）**：

| 换位方向 | 距新 `TeamBlock` 锚点 | 收敛幅度 | `Δu` 换位 vs 未换位对照 | 因果位移 |
|---|---|---|---|---|
| **Fwd → Def** | **31.43 m → 13.64 m** | **−17.78 m (−56.6%)** | `−17.73 m` vs `−2.67 m` | **−15.06 m**（主动回撤） |
| **Def → Fwd** | **44.84 m → 7.87 m** | **−36.96 m (−82.4%)** | `+30.30 m` vs `+4.00 m` | **+26.30 m**（主动前插） |

- **实验 B：6 阵型 + 随机球队 + 能力洗牌 + ±0.08 抖动鲁棒性（16 局，400 步）**：

| 条件 | 场均进球 | 胜/平/负 | 射门（射正率） | 传球 | 平均间距 | 平均锚点距 |
|---|---|---|---|---|---|---|
| 固定标准阵型 | `0.000 - 0.250` | `0.0% / 75.0% / 25.0%` | 0.19（100.0%） | 2.94 | 24.17 m | 8.43 m |
| 全随机跨阵型/能力 | `0.062 - 0.312` | `6.2% / 62.5% / 31.2%` | 0.31（100.0%） | 3.44 | 24.48 m | 8.96 m |

- **11v11 `eval_policy.py`（16 局 vs scripted，600 步，`seed=13`）**：`0.062 - 0.500`，射门 0.69（射正 72.7%），传球 4.62（受压 0.38、回传 0.00），前插 7.62 次/局，间距 24.13 m。
- **导出与客户端无头冒烟**（`training/out/m3_2_11v11_crosspos/m3_2_11v11.kbm`，377,228 bytes / 94,046 参数）：`--headless 4800 --auto --seed 13` 零 NaN/Inf，**0-0**（传球 8-12），729 次决策 `avg=251.4us / max=969.9us`，14,560 fps。
- **全量回归与交叉检查**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **140 passed, 0 failed**（`football-core` 43 + `football-ai-runtime` 12 + `kidbox-soccer` 85），0 警告。
  - `training/tests/test_mappo.py` = **7/7 passed**。
  - WSL `cargo check -p football-core -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过（2.81 s，0 警告）。
  - 注：当前 `m3_2_11v11.kbm` 保留在 `training/out/` 供 M3.3 PFSP/Elo 进阶训练使用，未改动电视棒默认部署包 `examples/soccer/assets/models/`。

## 十一、M3.3 执行结果（PFSP 历史对手池 + Elo 天梯 + Cross-Play 种群混编）

### 11.1 关键改造

- **单人级神经/脚本混编支持**（`crates/football-core`）：
  - [sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs) 新增 `MatchSim::external_player_mask: Option<[bool; 22]>` 与 `is_external_outfield(idx)`（默认 `None`，完全兼容 M1–M3.2 与 `.kbrep`）。
  - [action_exec.rs](file:///d:/Projects/kidbox/crates/football-core/src/action_exec.rs) 与 [ai.rs](file:///d:/Projects/kidbox/crates/football-core/src/ai.rs) 统一切换至 `sim.is_external_outfield`，支持同一支队伍内同时混编神经策略队友与脚本 AI 队友。
- **PyO3 逐环境混编与难度控制**（[lib.rs](file:///d:/Projects/kidbox/crates/football-gym-pyo3/src/lib.rs)）：
  - 新增 `set_env_external_mask`、`clear_env_external_mask`、`set_env_difficulty`、`refresh_obs`，并在 `reset_env` 中持久化覆写。
  - 重编译后 `verify_m2_1.py` 吞吐：`3v3` **118,747 env_steps/s**，`11v11` **97,622 env_steps/s**。
- **League 训练框架**（`training/league/`）：
  - [elo.py](file:///d:/Projects/kidbox/training/league/elo.py)：4 档冻结锚点（`beginner=800 / amateur=1000 / pro=1200 / top=1400`）与批量 W/D/L Elo 更新。
  - [pool.py](file:///d:/Projects/kidbox/training/league/pool.py)：高斯 PFSP 采样（峰值锁定 40%–60% 胜率对手）、战术风格标签（`possession / high_press / counter / balanced`）、JSON 持久化 `league_pool.json`。
  - [trainer.py](file:///d:/Projects/kidbox/training/league/trainer.py) & [train_league.py](file:///d:/Projects/kidbox/training/train_league.py)：LRU GPU 冻结模型缓存；单批并行支持 55% PFSP 同构对抗 + 25% 历史队友混编 + 20% 脚本队友混编，PPO `active_mask` 仅对 Learner 槽位回传梯度。
  - 新增验收脚本 [eval_crossplay.py](file:///d:/Projects/kidbox/training/eval/eval_crossplay.py)、单测 [test_league.py](file:///d:/Projects/kidbox/training/tests/test_league.py) 与配置 [m3_3_league_11v11.yaml](file:///d:/Projects/kidbox/training/configs/m3_3_league_11v11.yaml)。

### 11.2 11v11 League 训练、Elo 天梯与 Cross-Play 定量验收

- **45 轮 League 训练**（`training/out/m3_3_league_11v11/`，RTX 4060 CUDA，7m08s，初始池 6 个对手/锚点）：
  - `elo`：**1050.0 → 1057.9**（峰值 **1059.6**），快照风格标签自动识别为 **`high_press`**。
  - `league_pool.json` 天梯：`scripted_top (1400.0)` / `scripted_pro (1200.0)` / **`u0015 (1061.0, high_press)`** / **`u0045 (1057.9, high_press)`** / **`u0030 (1056.6, high_press)`** / `seed_1_best M3.2 (1050.0)` / `seed_0_bc_11v11_attn_gru (1048.7)` / `scripted_amateur (1000.0)` / `scripted_beginner (800.0)`。
- **零样本 Cross-Play 验收**（`eval_crossplay.py`，11v11 vs `scripted_pro`，16 局，400 步）：

| 队友编成 | 场均进球 | 胜/平/负（不败率） | 射门（射正率） | 传球（成功率） | 控球率 |
|---|---|---|---|---|---|
| 纯自研（100% Learner） | `0.000 - 0.438` | `0.0 / 56.2 / 43.8`（56.2%） | 0.25（100.0%） | 5.00 / 2.75（55.0%） | 16.2% |
| 历史队友混编（50% `bc_11v11_attn_gru`） | `0.000 - 0.188` | `0.0 / 81.2 / 18.8`（**81.2%**） | 0.31（80.0%） | 2.81 / 1.12（40.0%） | **23.6%** |
| 脚本队友混编（50% `scripted_ai`） | **`0.188 - 0.062`** | `18.8 / 75.0 / 6.2`（**93.8%**） | **1.06（88.2%）** | 4.94 / 1.56（31.6%） | 17.2% |

- **11v11 `eval_policy.py`（16 局 vs scripted，600 步，`seed=13`）**：
  - 较 M3.2 显著提升：进球 `0.062-0.500` → **`0.125-0.188`**（失球降 **62%**），不败 `56.2%` → **`87.5%`**，传球 **`6.94 / 3.75 (54.0%)`**（M3.2 为 `35.1%`），射门 `0.69 → 0.94`，间距 `24.42 m`。
  - *M3.4 诊断线索*：随 `shaping_scale` 退火至 `0.2`，`SlideTackle=5.5%` / `tackles/ep=123.56` 与 `Contain=26.0%` 偏高，作为 **M3.4（信用分配升级：QMIX/COMA + Voronoi 空间控制 + `τ` 退火）** 的重点优化目标。
- **导出与客户端无头冒烟**（`training/out/m3_3_league_11v11/m3_3_11v11.kbm`，377,228 bytes / 94,046 参数）：`--headless 4800 --auto --seed 13` 零 NaN/Inf，`0-1`（传球 5-10，控球 42%/58%），606 次决策 `avg=256.8us / max=505.1us`，18,048 fps。
- **全量回归与交叉检查**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **141 passed, 0 failed**（`football-core` 44 + `football-ai-runtime` 12 + `kidbox-soccer` 85），0 警告。
  - `training/tests/test_mappo.py` **7/7** + `training/tests/test_league.py` **4/4** = **11/11 passed**。
  - WSL `cargo check -p football-core -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过（2.94 s，0 警告）。
  - 注：`m3_3_11v11.kbm` 保留在 `training/out/`，未改动电视棒默认部署包 `examples/soccer/assets/models/`。

## 十二、M3.4 执行结果（信用分配升级：Voronoi 空间控制 + `τ` 退火 + 反盲铲个体惩罚 + COMA 反事实 Critic）

### 12.1 核心改造（零端侧推理开销，Actor 保持 `94,046` 参数 / `368.4 KB`）

- **Rust `football-core` 奖励核升级**（[reward.rs](file:///d:/Projects/kidbox/crates/football-core/src/reward.rs)）：
  - **48 格（8×6）速度前瞻 xT 加权 Voronoi 空间控制度**（`voronoi_pitch_control`，零堆分配、`[0, 1]` 非负且进攻方向翻折对称，`voronoi_weight=1.2`）：`256` 并行吞吐保持 `3v3` **124,966 env_steps/s** / `11v11` **91,368 env_steps/s**。
  - **真实 `τ = team_spirit` 退火融合**：进球与球权 `xT` PBRS 始终 100% 团队共享；抢断/传成/xG 射门、`TeamBlock` 支援 PBRS 与 Voronoi 空间控制 PBRS 在个体归因（`τ=0`）与团队均值（`τ=1`）间平滑过渡。
  - **纯个体反盲铲惩罚**（`reckless_slide_penalty=0.04`）：仅在起铲上升沿、距球 `> 3.2 m` 且本队未控球时扣罚当事球员本人，绝不均摊队友。
- **Python 离线 COMA 反事实 Critic 与 `τ` 退火**：
  - [attention_gru.py](file:///d:/Projects/kidbox/training/models/attention_gru.py) & [models/\_\_init\_\_.py](file:///d:/Projects/kidbox/training/models/__init__.py)：新增 `ComaRecurrentCentralizedCritic`（输入 `global_state[148] + ego[48] + team_kind_hist[8]` → `Q[8]`，反事实基线 $b = \sum_k \pi(k) Q(k)$ 满足零期望误差 `2.24e-8`）。
  - [mappo.py](file:///d:/Projects/kidbox/training/algo/mappo.py) & [trainer.py](file:///d:/Projects/kidbox/training/league/trainer.py)：向量化 `compute_teammate_kind_hist`（排除自身、防串队）、`team_spirit_start → end` 线性退火、以及 `coma_coef=0.35` 反事实优势混合。
  - 新增单测 [test_credit_m3_4.py](file:///d:/Projects/kidbox/training/tests/test_credit_m3_4.py) 与配置 [m3_4_credit_11v11.yaml](file:///d:/Projects/kidbox/training/configs/m3_4_credit_11v11.yaml)。

### 12.2 M3.3 vs M3.4 11v11 对比与综合审计

- **45 轮 League + COMA + Voronoi + `τ` 退火训练**（`training/out/m3_4_credit_11v11/`，RTX 4060 CUDA，6m47s，`tau: 0.15 → 0.93`）：
  - **Elo 天梯跃升**：`1050.0 → 1072.8`（峰值 **`1074.7`**，较 M3.3 峰值 `1059.6` 再涨 **+15.1 Elo**，较 M3.2 **+24.7 Elo**），自动标签 **`counter`**（与 M3.3 `high_press`、M3.2 `balanced` 形成多流派储备）。
  - 第 45 轮锦标赛对 `scripted_pro` 达 **`0.25-0.12 (1/7/0 全不败)`**。

| 指标（`eval_policy.py`，11v11 vs scripted，16 局，`seed=13`） | M3.3（基准） | **M3.4（COMA+Voronoi+τ）** | 变化 |
|---|---|---|---|
| `SlideTackle` 动作占比 | 5.5% | **0.0%** | **根治盲目滑铲** |
| `tackles/ep` | 123.56 | **2.06** | **−98.3%** |
| `Contain` 消极占比 | 26.0% | **0.3%** | **−98.8%** |
| 控球率 | 18.8% | **34.9%** | **+86%** |
| 射门 / 射正（射正率） | 0.94 / 0.50（53.3%） | **4.50 / 3.44（76.4%）** | **射门 4.8×** |
| 传球成功（受压完成 / 直塞 / 回传） | 3.75（0.88 / 0.00 / 0.00） | **3.44（2.75 / 0.81 / 0.00）** | **受压 3.1×，直塞破零** |
| 无球前插（次/局） | 2.88 | **8.19** | **2.8×** |
| 平均间距 / `PressTackle` | 24.42 m / 12.4% | 12.06 m / 69.8% | *需注意高压扎堆权衡* |

- **Cross-Play 混编审计**（vs `scripted_pro`，16 局）：
  - 纯自研（100%）：`0.000-0.312`（不败 **75.0%**，M3.3 为 56.2%），射门 **2.56**，控球 **38.9%**。
  - 历史混编（50% `bc_11v11_attn_gru`）：`0.000-0.375`（不败 62.5%），射门 **1.56（88.0%）**，传球率 **91.7%**，控球 **33.5%**。
  - 脚本混编（50% `scripted_ai`）：`0.062-0.250`（不败 **81.2%**），射门 **1.69（70.4%）**，传球率 **97.1%**，控球 **32.6%**。
- **跨位置热换位保留**（`eval_cross_position.py`，16 局）：
  - `Fwd → Def`：锚点距 `24.23 → 20.53 m (-15.3%)`，因果回撤 **`-6.11 m`**；`Def → Fwd`：`43.63 → 16.73 m (-61.6%)`，因果前插 **`+7.25 m`**。
  - 固定标准阵型不败 **`93.8%`（`0.000-0.062`）**，全随机 6 阵型不败 **`81.2%`（`0.062-0.250`，射门 3.62 / 射正 86.2%）**。
- **客户端无头冒烟**（`training/out/m3_4_credit_11v11/m3_4_11v11.kbm`，377,236 bytes / 94,046 参数）：`--headless 4800 --auto --seed 13` 零 NaN/Inf，`0-0`（**射正 6-3，控球 50%/50%，铲球 2-4**；对比 M3.3 `0-1 / 射正 0-3 / 铲球 174-1`），699 次决策 `avg=284.8us / max=1244.7us`，14,758 fps。
- **权衡与后续调优线索（M4.3 多风格打包参考）**：高压 `PressTackle=69.8%` 使平均间距从 `24.42 m` 收紧至 `12.06 m` 且 `Fwd→Def` 回归力度较 M3.2 略缓；后续训练可通过适度回调 `voronoi_weight` 或加入轻微协同逼抢拥挤惩罚兼得宽阵型与零盲铲。
- **全量回归与交叉检查**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **144 passed, 0 failed**（`football-core` 47 + `football-ai-runtime` 12 + `kidbox-soccer` 85），0 警告。
  - Python 单测：`test_mappo.py` **7/7** + `test_league.py` **4/4** + `test_credit_m3_4.py` **4/4** = **15/15 passed**。
  - WSL `cargo check -p football-core -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过（3.58 s，0 警告）。
  - 注：`m3_4_11v11.kbm` 保留在 `training/out/`，未改动电视棒默认部署包 `examples/soccer/assets/models/`。

## 十三、M4.1 执行结果（虚拟教练 Synthetic Commander + 防盲从指令奖励 + 丢球瞬间清零）

### 13.1 零破坏数据契约与交付物

- **复用 `obs_v1` 预留 `CMD_DIM = 12` 槽位（`ego[36..48]`）**：零改动 `EGO_OBS_DIM (48)`、`.kbm` 格式与 `94,046` 参数 `AttentionGruActor`，完全向后兼容 M1–M3.4 模型。
  - `c[0]`：微操激活位；`c[1..5]`：互斥类型位（`RunInBehind=1 / DropSupport=2 / PressTarget=3 / CallForPass=4`）；`c[5..7]`：进攻归一化相对目标坐标；`c[7]`：剩余有效期线性衰减 `decay ∈ [0, 1]`；`c[8..12]`：全局战术滑块中心化编码 `2*(slider-0.5) ∈ [-1, 1]`（中性 `0.5 → 0.0`，无指令时恒为精确全零 `[0.0; 12]`）。
- **核心模块**：
  - [command.rs](file:///d:/Projects/kidbox/crates/football-core/src/command.rs)（零外部依赖）：`TeamCommandState`、`SyntheticCommanderConfig`、`step_synthetic_commander`、`randomize_team_sliders`、`compute_command_rewards`（进球步恒返回全零、硬钳制 `[-0.5, 0.85]` 严格低于 `goal_reward = 8.0`）、**丢球瞬间自动清零全部进攻类微操指令（`RunInBehind / DropSupport / CallForPass`）**、夺回球权自动清零 `PressTarget`。
  - [controller.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/controller.rs)：新增 `decide_with_commands` / `decide_with_trace_and_cmds`（保持原有 `decide` 100% 兼容），为 M4.2 客户端接入就绪。
  - [football-gym-pyo3/src/lib.rs](file:///d:/Projects/kidbox/crates/football-gym-pyo3/src/lib.rs)：新增 `synthetic_commander` / `cmd_inject_prob` / `cmd_reward_weight` / `cmd_max_concurrent` / `randomize_sliders` / `voronoi_weight` 及手动注入与检查接口（无指令时走快速路径跳过快照开销）。
  - [pretrain_command_bc.py](file:///d:/Projects/kidbox/training/commander/pretrain_command_bc.py)：两阶段训练之 **Stage 1 反事实 360° 平衡指令蒸馏**（`140,000` 样本：`none=58,800`，`run/drop/press/call=各 16,800`，`slider=14,000`；`CallForPass` 仅采样合法持球可传状态且距门 `≤15 m` 保留教师射门以防盲从）。
  - [eval_commander.py](file:///d:/Projects/kidbox/training/eval/eval_commander.py)：6 项无混杂配对对照定量评测器；[test_commander_m4_1.py](file:///d:/Projects/kidbox/training/tests/test_commander_m4_1.py)：6 项单元与集成测试；[m4_1_commander_11v11.yaml](file:///d:/Projects/kidbox/training/configs/m4_1_commander_11v11.yaml)：Stage 2 League + COMA + Anti-Blind-Obedience RL 配置。

### 13.2 指令响应性与防盲从定量对比（`eval_commander.py`，`11v11`，16 局配对对照，`seed=13`）

| 指标 | 基线 `m3_2` | Stage 1 `bc_commander` | **Stage 2 `u0015.pt`（导出）** | Stage 2 `latest.pt`（u30） |
|---|---|---|---|---|
| `RunInBehind` 因果距目标变化 | `+0.70 m` | `-7.62 m` | **`-12.94 m`**（推进 `+8.96 m`） | `-20.78 m` |
| `DropSupport` 因果距目标变化 | `-0.68 m` | `-17.70 m` | **`-19.78 m`**（回撤 `-10.09 m`） | `-11.51 m` |
| `PressTarget` 因果距目标变化 | `+1.12 m` | `-11.80 m` | **`-0.94 m`**（末端 `5.43 m` vs `6.37 m`） | `-0.97 m` |
| `CallForPass` 定向传球率（控组） | `0.0%` (`0.0%`) | `100%` (`0.0%`) | **`100%`** (`62.5%`) | `100%` (`93.8%`) |
| `CallForPass` 球距目标最小（因果） | `14.45 m` (`0.00 m`) | `0.24 m` (`-14.28 m`) | **`0.25 m` (`-15.75 m`)** | `3.62 m` (`-6.55 m`) |
| 丢球瞬间清零率（盲跑减少） | `100%` (`+1.92 m`) | `100%` (`+7.70 m`) | **`100%` (`+11.56 m`)** | `100%` (`+11.23 m`) |
| `attack_width` 滑块宽度偏移 | `-1.49 m` | `+9.45 m` | **`+7.30 m`**（`15.74` vs `8.44 m`） | `+6.09 m` |

- **Stage 1 验证准确率**（`45 s` RTX 4060）：`none(0.98/0.88)`、`run(1.00/0.94)`、`drop(1.00/0.94)`、`press(1.00/0.93)`、`call(0.94/0.92)`、`slider(1.00/0.89)`。
- **四方向传球探针**（`u0015.pt`）：`fwd(0)→[2,0,0,1]`、`right(4)→[1,4,0,1]`、`back(8)→[1,8,0,1]`、`left(12)→[1,12,0,1]`（全方向精确对齐）。
- **备注**：`def_line` 滑块在 `u0015.pt` 为 `-1.94 m`（`latest.pt` 收窄至 `-0.63 m`），可在 M4.2/M4.3 中结合客户端防线锚点偏置进一步强化。

### 13.3 足球质量与无头客户端冒烟（选定 `u0015.pt` → `m4_1_11v11.kbm`）

- **`eval_policy.py`（`11v11 vs scripted`，16 局，`seed=13`）**：
  - `u0015.pt`：Goals `0.000-0.375`（W/D/L `0.0%/62.5%/37.5%`）、Spacing **`16.88 m`**、控球 `25.5%`、传球 **`28.19 att / 21.06 comp (74.7%)`**（forward `3.88`、under-pressure `15.94`、through `0.19`、back `0.00`）、`tackles/ep=2.38`、`Move/Dribble=53.2%`、`PressTackle=46.2%`、**`SlideTackle=0.0%`**。
  - 注：`latest.pt`（u30）虽将 `CallForPass` 推高至 `52.56 comp (91.2%)` 且不败率升至 `81.2%`（`0.000-0.188`），但 `PressTackle` 升至 `71.1%`、Spacing 收紧至 `11.42 m`，因此按计划选定各项最均衡的 **`u0015.pt`** 导出为 `training/out/m4_1_commander_11v11/m4_1_11v11.kbm`（**377,201 bytes / 94,046 参数**）。
- **无头客户端冒烟**（`--headless 4800 --auto --seed 13`，双边加载 `m4_1_11v11.kbm`）：
  - `4800 帧完成 (594.9 ms, 8068 fps) | 比分 0-0 | 控球 51%/49% | 传球 43-36 (完成 34-21) | 铲球 10-15 | 犯规 1-0 | decisions=772 avg=582.1us max=826.4us`，零 NaN/Inf。
- **全量回归与交叉检查**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **151 passed, 0 failed**（`football-core` 53 + `football-ai-runtime` 13 + `kidbox-soccer` 85），0 警告。
  - Python 单测：`test_mappo.py` **7/7** + `test_league.py` **4/4** + `test_credit_m3_4.py` **4/4** + `test_commander_m4_1.py` **6/6** = **21/21 passed**。
  - `verify_m2_1.py`（256 并行）：`3v3` **94,559 env_steps/s** / `11v11` **65,980 env_steps/s**。
  - WSL `cargo check -p football-core -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过（2.57 s，0 警告）。
  - 注：`m4_1_11v11.kbm` 保留在 `training/out/`，未改动电视棒默认部署包 `examples/soccer/assets/models/`。

## 十四、M4.2 执行结果（WE2002 键位扩展 + 实时指令执行 + HUD 反馈环）

### 14.1 交付物与操控方案（零破坏原有手感与 `.kbrep` 逐位一致）

- **`football-core` 零外部依赖扩展**：
  - [input.rs](file:///d:/Projects/kidbox/crates/football-core/src/input.rs)：`FrameInput` 新增向后兼容字段 `micro_cmd: Option<MicroCommandKind>` 与 `slider_delta: [i8; 4]`，同步纳入 `any_activity()`。
  - [command.rs](file:///d:/Projects/kidbox/crates/football-core/src/command.rs)：新增中文标签、`TacticalSliders::from_mentality / adjust_clamped / cycle_step` 与合法队友自动选人入口 `issue_player_micro_command`（`CallForPass` 持球时自动回退呼叫最近队友 `DropSupport` 接应）。
  - [sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs) & [ai.rs](file:///d:/Projects/kidbox/crates/football-core/src/ai.rs)：`MatchSim` 持有 `pub cmd_state: TeamCommandState`（`fast_headless` 或默认无指令时零开销跳过 `tick`；定位球/开球自动清微操保留滑块）；`L2` 短按循环心态并同步四维滑块；规则脚本 AI 同步响应 `RunInBehind`/`DropSupport`/`PressTarget`/`CallForPass`（距门 `≤14 m` 保留射门权防盲从）及 `def_line` / `attack_width` 阵型偏置（中性 `0.5` 时保持 `width_mult = 1.0` 逐位不变）。
- **客户端键位扩展**（[examples/soccer/src/input.rs](file:///d:/Projects/kidbox/examples/soccer/src/input.rs)）：
  - **局部微操指令**：键盘 `1/2/3/4`、手柄/键盘 `L2(W) + △×□○`、或手柄右摇杆四向轻拨（回中解锁防连发）分别触发 **前插空当 / 回撤接应 / 紧逼盯人 / 要球传球**；单按松开 `L2` 仍循环攻守心态，不破坏原有 WE2002 手感。
  - **全局战术滑块**：键盘 `5/6/7/8` 快捷循环 `0%→25%→50%→75%→100%→0%`；暂停菜单新增 4 行可 `←/→` 微调的滑块选项（**防线高度 / 压迫强度 / 进攻宽度 / 传球冒险**）。
- **神经队友混编接入**（[neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs) & [main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs)）：
  - 新增 `--ai-teammates` CLI 开关：玩家操控主队时由 `NeuralController` 接管主队无光标外场队友（单人级掩码自动排除 `active_home`），并将 `sim.cmd_state.encode_obs_cmds(sim)` 传入 `decide_with_trace_and_cmds`。
- **HUD 指令反馈环**（[hud.rs](file:///d:/Projects/kidbox/examples/soccer/src/hud.rs)）：
  - 3D 场地投影：脚下分段椭圆倒计时弧环（按 `cmd.decay()` 实时缩短）+ 目标虚线/圆环 + 头顶短标签（`前插 / 回撤 / 逼抢 / 要球`）。
  - 小地图叠加指令圆环与目标连线；左上角紧凑四维战术滑块状态条（`线 / 压 / 宽 / 险`）；右下角激活指令倒计时胶囊（丢球自动清零时立即消失）；操作说明页同步更新。

### 14.2 验证结果

- **Rust 全量单测**：`cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **154 passed, 0 failed**（`football-core` 55 + `football-ai-runtime` 13 + `kidbox-soccer` 86），0 警告。
  - 新增 3 项针对性测试：`command::tests::issue_player_micro_command_and_sliders_helpers`、`sim::m1_2_tests::live_micro_command_drives_teammate_and_clears_on_turnover`、`neural::tests::human_teammates_mode_drives_off_cursor_with_commands`。
- **PyO3 与 Python 回归**：`maturin develop --release` 重建通过；`verify_m2_1.py`（`3v3` **91,618** / `11v11` **61,204 env_steps/s**）；`test_mappo.py` (7) + `test_league.py` (4) + `test_credit_m3_4.py` (4) + `test_commander_m4_1.py` (6) = **21/21 passed**。
- **无头与 GUI 录像冒烟**（双边加载 `m4_1_11v11.kbm`）：
  - 无头 `--headless 2400 --auto --seed 13`：`284.3 ms (8441 fps) | 比分 0-0 | 控球 57%/43% | 传球 17-12 (完成 12-5) | 铲球 1-2 | decisions=372 avg=572.9us max=859.2us`。
  - GUI 录像 `--record training/out/m4_2_hud_smoke.avi --record-seconds 1.5 --window 640x360`：`960x540 @30fps | 46 帧（丢 0 帧）| 3.6 MB | 用时 1.5s`。
- **WSL 交叉检查**：`cargo check -p football-core -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过（`3.19 s`，0 警告）。

## 十五、M4.3 执行结果（6 套轻量化 `.kbm` 难度/流派权重打包 + 16 支经典球队映射）

### 15.1 打包清单（[pack_roster.py](file:///d:/Projects/kidbox/training/export/pack_roster.py) → `examples/soccer/assets/models/roster/`，总包 **`1.94 MB`**）

| ID | 架构 | 参数量 | 体积 | 流派 | Elo | 对应难度 |
|---|---|---:|---:|---|---:|---|
| `beginner_rookie` | `attn_gru` | 94,046 | 377,259 B | `rookie`（新秀） | 980 | 入门 `Beginner` |
| `amateur_balanced` | `deepsets` | 35,774 | 143,906 B | `balanced`（均衡） | 1015 | 业余 `Amateur` |
| `pro_balanced` | `attn_gru` | 94,046 | 377,281 B | `balanced`（均衡） | 1050 | 职业 `Professional` |
| `pro_high_press` | `attn_gru` | 94,046 | 377,285 B | `high_press`（高压） | 1058 | 职业 `Professional` |
| `pro_possession_cmd` | `attn_gru` | 94,046 | 377,300 B | `possession`（传控） | 1051 | 职业 / `--ai-teammates` 默认 |
| `top_counter` | `attn_gru` | 94,046 | 377,279 B | `counter`（防反） | 1073 | 顶尖 `TopPlayer` / 职业防反 |

- 总体积 **`2,030,310 bytes (1.94 MB < 6 MB)`**，单模型均 **`< 1 MB`**；同步生成 `manifest.json`，并保留旧版 `examples/soccer/assets/models/m2_*.kbm` 不变。
- **16 支经典球队流派映射**（[roster.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/roster.rs)）：
  - **传控（Possession）**：巴西 `BRA`、阿根廷 `ARG`、西班牙 `ESP`、荷兰 `NED`、日本 `JPN`
  - **防反（Counter）**：法国 `FRA`、意大利 `ITA`、捷克 `CZE`、欧洲明星队 `EXI`
  - **高压（HighPress）**：英格兰 `ENG`、德国 `GER`、韩国 `KOR`、瑞典 `SWE`
  - **均衡（Balanced）**：葡萄牙 `POR`、中国 `CHN`、世界明星队 `WXI`

### 15.2 运行时接入与验证

- **纯 Rust 内嵌与动态切换**：[neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs) 通过 `include_bytes!` 内嵌全部 6 套权重并按需懒加载缓存，支持 `DeepSets ↔ AttnGru` 跨架构安全切换（不会触发 `swap_net` 维度断言）；[main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs) 新增 `--ai-roster <auto|id>`；[hud.rs](file:///d:/Projects/kidbox/examples/soccer/src/hud.rs) 在选队卡片与国际杯页面显示每支球队的 AI 流派标签。
- **四难度无头冒烟**（`--headless 1800 --auto --ai-roster auto --seed 13`，巴西 vs 法国）：
  - `professional`：`传控(pro_possession_cmd)` vs `防反(top_counter)` | 控球 **`65%/35%`** | 传球 **`13-0`** vs 射正 **`0-3`** | `avg=557.9us`
  - `top`：`top_counter` vs `top_counter` | `0-0` | `avg=630.5us`
  - `amateur`：`amateur_balanced`（`DeepSets`）| `1-0` | `avg=139.0us`（32,316 fps）
  - `beginner`：`beginner_rookie` | `0-0` | `avg=574.4us`
- **全量回归与交叉检查**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **156 passed, 0 failed**（`football-core` 55 + `football-ai-runtime` 14 + `kidbox-soccer` 87），0 警告。
  - Python 单测：`test_mappo.py` (7) + `test_league.py` (4) + `test_credit_m3_4.py` (4) + `test_commander_m4_1.py` (6) = **21/21 passed**。
  - WSL `cargo check -p football-core -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过。

## 十六、M4.4 执行结果（纯 Rust 后台 CMA-ES 局内自适应参数演化）

### 16.1 架构与交付物（零外部依赖、零 `unsafe`、无锁无等待）

- **`football-core` 参数契约**（[command.rs](file:///d:/Projects/kidbox/crates/football-core/src/command.rs)、[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)、[ai.rs](file:///d:/Projects/kidbox/crates/football-core/src/ai.rs)）：
  - `TacticalAdaptParams`（`ADAPT_DIM = 6`）：`def_line_offset_m`（`±8 m`）、`compactness_offset_m`（`±8 m`）、`width_bias`（`±0.25`）、`flank_shift_z`（`±6 m`）、`press_radius_offset_m`（`±6 m`）、`slider_press_bias`（`±0.35`）。
  - 提供 `pack_u64 / unpack_u64` 将 6 个归一化 `i8` 参数与 `generation: u16` 打包进单个 `u64`；中性全零时 `TeamBlock` 与 `.kbrep` 行为逐位不变。
- **纯 Rust `sep-CMA-ES` 与原子双缓冲**（[cmaes.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/cmaes.rs)）：
  - `AttackHeatmap`：5Hz O(1) 零分配采样对手进攻半场 3×3 热区网格与边路/中路/纵深 EMA（输出 `封右路 / 封左路 / 锁中路 / 防纵深 / 稳阵型`）。
  - `SepCmaEs`：可分离 CMA-ES（`D=6, λ=8, μ=4`），CSA 步长自适应 + 对角协方差 rank-1/rank-μ 更新；`evaluate_candidate` 在后台无头 `football-core::MatchSim`（96 帧 = 1.6 s）针对热区评估失球/射门/夺权率/`xT` 危险度。
  - `AtomicAdaptBuffer`：单个 `AtomicU64`（`Release/Acquire`）实现完全无锁、零 `unsafe` 双缓冲原子发布；仅在演化结果优于中性基线时递增代数并发布。
- **客户端接入**（[neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs)、[main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs)）：
  - GUI 默认开启后台自适应（新增 `--no-cmaes` 关闭、`--cmaes` 在 `--headless` 下启用验证）；主线程每帧仅执行 1 次原子读并将防线/压迫/宽度映射至 `sim.adapt_params[1]` 与 `sim.cmd_state.sliders[1]`。
  - 标题背景演示与 `fast_headless` 训练快路径绝不启动后台线程；HUD 徽标在演化生效后显示 `自适应#G(标签)`。

### 16.2 验证结果

- **CMA-ES 专项测试**（`cargo test --release -p football-ai-runtime --lib cmaes::tests::`）：4 项全绿（release 总耗时 **`0.00 s` / 毫秒级**），6 维旋转椭球误差降幅 **`> 95%`**，并发读写零撕裂。
- **全量回归与交叉检查**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **163 passed, 0 failed**（`football-core` 57 + `football-ai-runtime` 18 + `kidbox-soccer` 88），0 警告。
  - PyO3 重建（`maturin develop --release`）+ `verify_m2_1.py`（`3v3` **90,023** / `11v11` **61,868 env_steps/s**）+ Python 单测 **21/21 passed**。
  - 无头 `--headless 2400 --auto --ai-roster auto --cmaes --difficulty professional --seed 13`：`巴西(传控)` vs `法国(防反)` **`0-1`**（控球 `64%/36%`，传球 `14-0` vs 射正 `0-4`，`avg=660.5us`），零 NaN/Inf。
  - GUI 录像 `--auto --record training/out/m4_4_cmaes_smoke.avi --record-seconds 2.0 --window 640x360`：`960x540 @30fps | 61 帧（丢 0 帧）| 4.8 MB | 用时 2.0s`。
  - WSL `cargo check -p football-core -p football-ai-runtime -p kidbox-soccer --target aarch64-unknown-linux-gnu` 通过（`3.17 s`，0 警告）。

### 16.3 RK3528 电视棒实机部署记录（M1.1–M4.4 全量）

- **交叉编译**（WSL，`--release --target aarch64-unknown-linux-gnu`）：`Finished release profile [optimized] target(s) in 45.91s`（零警告），产物已暂存至 [examples/soccer/bin/soccer](file:///d:/Projects/kidbox/examples/soccer/bin/soccer)（**`9.8M`**，`ELF 64-bit LSB pie executable, ARM aarch64`，BuildID `8b585c8c508134eb95610dc61952d13e32165d95`）。
- **推送部署**（`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`，耗时 `36s`）：
  - 打包：`29 个文件 | 原始 97.23 MiB → tar.gz 91.73 MiB`（内嵌 `1.94 MB` 6 套难度/流派 `.kbm` 权重）。
  - 状态：**`部署成功: 实况足球 3D (soccer, native) v1.0.0 | 状态: 运行中（soccer）`**。

### 16.4 自动比赛持续自学习进化修复与复部署

- **根因排查**（通过实机日志确认 `忽略结构不匹配的 evolved.kbm`）：
  1. 默认难度 `Amateur`（`amateur_balanced` / `deepsets`）与硬编码 `base_net`（`pro_possession_cmd` / `attn_gru`）架构失配，终场 `evolve_from_match` 静默返回 `None`。
  2. 单文件 `evolved.kbm` 与单经验采集器导致跨配置覆盖、锚定错位、主客混采。
  3. 经验池上限 `4096` 在 20 秒后停止采集；折现回报按队伍而非按 `player_idx` 计算导致同 tick 队友串扰。
  4. GUI 自动比赛未轮换球队、仅终场触发学习、仅客队启用 CMA-ES，且 HUD AI 徽标固定字符估算易裁切。
- **核心修复**：
  - [learner.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/learner.rs) & [lib.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/lib.rs)：`Transition` 增加 `player_idx` 并按 22 人独立槽位计算回报；`max_buffer` 扩至 `8192` 并支持滚动压缩（进球标记 `done=true`）；`sample_temp` 调至 `0.45`；新增 `evolve_from_match_opts`（中场不额外计入完赛场次）与 `profile_evolved_model_path`，`evolution.log` 追加 `profile=` 标签。
  - [neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs)：权重包模式为每个配置维护独立基座、独立进化文件 `evolved_<profile_id>.kbm` 与主客独立采集器，不再读取旧单文件 `evolved.kbm`；支持中场与终场分阶段后台进化及自动比赛双队 CMA-ES。
  - [main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs) & [hud.rs](file:///d:/Projects/kidbox/examples/soccer/src/hud.rs)：自动比赛默认职业级多流派并跨 16 队轮换，接入中场/终场进化触发及重载；HUD 徽标改为 `layout_no_wrap` 精确测宽并精简中文标签。
- **验证与实机复部署**：
  - Rust 全量单测：`cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **166 passed, 0 failed**（`57 + 13 + 7 + 89`），0 警告。
  - 无头多场自学习冒烟（`--headless 8500 --auto --self-learn --match-mins 1.0 --seed 13`）：第 1 场（巴西 vs 法国 `0-1`）中场与终场独立进化（`20.6–30.5 ms`），生成 `evolved_pro_possession_cmd.kbm`（`G2`, `8530 步`）、`evolved_top_counter.kbm`（`G2`, `8530 步`）及 `evolution.log`；第 2 场自动轮换至英格兰（`pro_high_press`）vs 荷兰（`pro_possession_cmd+G2`）。
  - WSL 交叉编译：`37.26s`（零警告，`9.8M`）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`23s`，`97.28 MiB → 91.75 MiB`）**部署成功**；实机启动日志（`pid=2094323`）确认零 `结构不匹配` 告警，正常初始化 OpenGL ES 2.0。

### 16.5 自动比赛倍速控制（默认 `2×`，手柄 `L1/R1` 实时调速）

- **代码改动**：
  - [neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs)：新增 `is_learning_busy()`，终场自动开下一场时尽量等待后台进化任务完成。
  - [main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs)：新增 `AUTO_SPEED_STEPS = [1, 2, 4, 8]`（非录像默认 **`2×`**）、`--auto-speed <1|2|4|8>`；自动比赛中 **`R1`（键盘 `E`）** 循环加速、`L1`（键盘 `Q`）循环减速；`4×/8×` 自动跳过进球回放；物理步进加 `max_steps` 防死亡螺旋上限、单帧边缘按键防重触发、`≥2×` 连续相同音效去重。
  - [hud.rs](file:///d:/Projects/kidbox/examples/soccer/src/hud.rs)：顶部自动比赛徽标实时显示倍速与 `[L1/R1 调速]` 提示（`≥4×` 金色高亮）；操作说明页新增调速条目。
- **验证与部署**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **167 passed, 0 failed**（`57 + 13 + 7 + 90`），0 警告。
  - WSL 交叉编译：`36.28s`（零警告，`9.8M`）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.29 MiB → 91.75 MiB`）**部署成功: 运行中（soccer）**。

### 16.6 最高 `32×` 倍速 + 战术动作掩码 + 紧致 `TeamBlock` 阵型护栏 + 在线学习提速

- **问题定位**：
  - 原 `8×` 档位仍偏慢（缺少 `16×/32×` 与墙钟预算保护）。
  - 全员扎堆抢球系神经策略 `PressTackle/SlideTackle` 无距离/人数限制所致，单靠原有保守在线学习（`drift≈0.0001`、`team_spirit=0.85`）短期内难以自行收敛出拉开阵型。
- **核心改动**：
  - [controller.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/controller.rs)：新增可选战术动作掩码 `set_tactical_mask`（默认关以保持 `golden.rs` 逐位一致），启用后无球仅最近 1–2 人允许逼抢/铲球（距球 `≤3.6 m`），本方控球禁止队友 `PressTackle/SlideTackle`。
  - [neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs)：全控制器开启战术掩码，并新增软 `TeamBlock` 阵型间距护栏 `apply_formation_spacing`（排斥半径 `9.0 m`、偏离 `>8.5 m` 或过密触发回归/拉开、`>10.5 m` 冲刺归位）。
  - [learner.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/learner.rs)：在线学习调优为 `ppo_epochs=4, lr=6.0e-3, anchor_l2=0.005, max_grad_norm=1.5, team_spirit=0.50`。
  - [main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs) & [hud.rs](file:///d:/Projects/kidbox/examples/soccer/src/hud.rs)：倍速档位扩充为 **`[1, 2, 4, 8, 16, 32]`（默认 `4×`）**，按墙钟预算防 UI/手柄卡顿，`≥8×` 仅保留关键事件音效，`≥16×` 徽标橙金高亮。
- **验证与部署**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **169 passed, 0 failed**（`14 + 7 + 57 + 91`），0 警告。
  - 无头 8500 帧多场验证（`--auto --self-learn --match-mins 1.0 --seed 13`）：`pro_high_press` 铲球由 **`164-0` → `0-1`**，荷兰传控完成 `9` 次 / 控球 `68%`；`top_counter` 进化漂移由 `0.0001` → **`0.0013`（约 13×）**，`ent=0.62–2.53`，耗时 `23.8–26.4 ms`。
  - WSL 交叉编译：`37.50s`（`9.8M`，零警告）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.30 MiB → 91.76 MiB`）**部署成功: 运行中（soccer）**。

### 16.7 FIFA 真实规则完善 + 全场景活体死球平滑过渡（零冻人、零瞬切）

- **规则升级**（[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)）：
  - **两阶段死球（`SetPieceStage::FollowThrough → Ready`）**：界外球/角球/球门球/任意球/点球/越位不再瞬移切镜或冻住球员，先延续惯性滚球、摔倒/滑铲/扑救收尾、发球手慢跑靠近、裁判冲刺跑向事发点，随后平滑过渡至 `Ready`。
  - **FIFA 第 5 条有利原则（`AdvantageState`）**：非禁区非 DOGSO 犯规若进攻方仍保持球权/优势则继续比赛（横幅 `有利原则 ADVANTAGE`），`2.4s` 内丢球吹回原位判罚。
  - **FIFA 第 12 条 DOGSO 与红牌离场**：禁区外破坏明显进球机会直红、禁区内降级黄牌+点球；背后铲球提高判罚权重；红牌球员在 [renderer.rs](file:///d:/Projects/kidbox/examples/soccer/src/renderer.rs) 保留渲染直至慢步走出边线。
  - **FIFA 第 7 / 10 / 11 / 16 / 17 条**：动态伤停补时（1–5 分钟）+ 最后一次进攻延后吹哨；乌龙球标记 `is_own_goal`；角球/球门球直接接球无越位；球门球对手退出禁区、角球对手退至 `≥9.15 m` 外。
- **全场景活体过渡与 UI 平滑**（[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)、[main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs)）：
  - **死球 `Ready` 微动作**：点球门将左右晃动干扰、角球禁区卡位晃身、任意球人墙呼吸、球门球拉开接应；进球失球方不冻住、门将起身回门线、球员慢走回中圈。
  - **中场/加时换边/终场**：球自然滚停，中场球员慢步走向边线通道，终场胜方庆祝、负方低头离场、平局握手；相机平滑拉远缓慢环绕，终场统计卡延迟 `2.6s`（自动比赛按倍速缩放）浮现。
  - **保持 100% 确定性对齐**：移除影响模拟结果的 `fast_headless` 分支，确保 `.kbrep` 录像与 3D 客户端逐位一致。
- **验证与部署**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **173 passed, 0 failed**（`14 + 7 + 61 + 91`，0 警告），含 `.kbrep` 逐位一致与新增 4 项规则/过渡测试。
  - `release` 无头 6000 帧冒烟：`157.3 ms (38,154 fps) | 1-1 | 射正 1-1 | 传球 14-15 | 铲球 2-2`，零 NaN/Inf。
  - WSL 交叉编译：`39.42s`（`9.9M`，零警告）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.32 MiB → 91.77 MiB`）**部署成功: 运行中（soccer）**。

### 16.8 人物骨骼系统升级与停球/运球/传球/门将动作逼真化（含地面防穿模解算）

- **问题根因定位**（[renderer.rs](file:///d:/Projects/kidbox/examples/soccer/src/renderer.rs)）：
  - 原先为单块刚性躯干（缺少腰/胸双段脊柱与侧弯 `spine_roll`），双腿缺少髋外展/外旋（`hip_roll`/`hip_yaw`，脚内侧推传与停球无法打开髋部），双臂缺少肩水平旋转（`sh_yaw`）。
  - 根节点仅做 `root_pos.y.max(0.24)` 粗略下限，**无顶点级地面防穿模解算**，导致门将侧卧扑救/起身（`body_roll = ±1.40~1.44 rad`）时腿部与肩肘嵌入草皮 (`y < 0`)。
  - 所有出脚动作共用单一射门动画，停球仅区分 `trap_high: bool` 二档，带球触球永远只甩右脚且固定幅度。
- **核心升级**：
  - [sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)：新增 `KickStyle { Pass, Through, LongPass, Shot, Tackle }` 与 `Player`/`ReplayPlayer` 字段（`kick_style`、`trap_zone: u8`、`dribble_foot: i8`、`dribble_intensity: f32`），同步写入回放帧；保留原有出脚 `action_timer`（短传/直塞 `0.28`、长传 `0.34`、站立抢断 `0.20`）确保玩法与 AI 节奏无回归。停球区分脚内侧(`0`)/大腿(`1`)/胸部(`2`)三部位卸力（胸部/大腿轻柔引导至身前 ~`0.55 m`、竖直反弹系数降至 `0.26`，高速地面停球保留顺步前引）；带球左右脚交替选择 `dribble_foot` 并按速度映射 `dribble_intensity`（`0.32/0.62/0.95`），略微提升冲刺推进前踢速度（`4.15 + (p_spd - 5.8) * 0.46`）。
  - [renderer.rs](file:///d:/Projects/kidbox/examples/soccer/src/renderer.rs)：升级为双段脊柱（腰部 `0.20` 占 45% + 胸腔 `0.30` 占 55% + `spine_roll`）、髋 `yaw/roll/pitch`、肩 `yaw/roll/pitch`；加入**精确顶点级地面防穿模解算**（扫描单人全部顶点 `min_y`，低于 `0.0` 时整体抬升 `-min_y`）。重做门将扑救（C 型脊柱弧线、上下手错位伸展、剪刀腿贴草）、倒地缓冲起身（低姿屈膝平躺于草皮之上，零穿地且保持 `low_top_y < 1.15`）、待机宽距警觉半蹲/侧滑步、三段停球、五种 `KickStyle` 出脚、以及慢控护球/高速前倾左右交替拨球动作。
- **验证与实机部署**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **174 passed, 0 failed**（`14 + 7 + 61 + 92`，0 警告），含新增 `all_player_actions_and_gk_ground_poses_never_clip_below_turf`（双朝向 × 双扑向 × 10 时间片及全部动作 `min_y >= -0.002`，且验证传球/长传/射门/抢断、三段停球、左右脚带球姿态显著可区分）。
  - GUI 实机录屏 `--auto --record training/out/motion_upgrade_smoke.avi --record-seconds 2.0 --window 640x360`：`960x540 @30fps | 60 帧（丢 0 帧）| 4.8 MB | 用时 2.0s`。
  - WSL 交叉编译：`40.97s`（`9.9M`，零警告）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.35 MiB → 91.78 MiB`）**部署成功: 运行中（soccer，pid=2116905）**；成功恢复 5 份进化权重（累计 **95 场 / 1,413,924 步**），OpenGL ES 2.0 正常启动。

### 16.9 球场白线 1/4 缩细与默认标准视角调整

- **球场白线缩细至 1/4**（[renderer.rs](file:///d:/Projects/kidbox/examples/soccer/src/renderer.rs)）：
  - 新增 `const PITCH_LINE_HALF_W: f32 = 0.17 * 0.25;`（半宽 `0.0425 m`，全宽 `8.5 cm`），`make_pitch_texture` 统一使用该常量，边线、底线、中线、中圈、大小禁区、罚球弧与角球弧全部等比缩细至原来的 1/4。
  - 更新 `pitch_white_lines_are_analytically_antialiased`：改为按实际贴图分辨率 `2048×2048` 校验 1/4 细中线（线芯 `1..=3` 像素且亚像素混合）和边线抗锯齿。
- **默认视角切换为标准视角**（[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)）：
  - `CameraState::default()` 改为 `mode: CameraMode::Normal`，初始机位同步设为 `eye: (0.0, 21.0, 38.0)`、`target: (0.0, 0.4, 0.0)`、`fov_deg: 42.0`。
- **验证与实机部署**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **174 passed, 0 failed, 0 warnings**（`14 + 7 + 61 + 92`）。
  - WSL 交叉编译：`38.55s`（`9.9M`，零警告）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.35 MiB → 91.78 MiB`）**部署成功: 运行中（soccer，pid=2119289）**；OpenGL ES 2.0 正常启动，已恢复 5 份进化权重：`amateur_balanced`（G5 / 3 场）、`pro_balanced`（G21 / 10 场）、`pro_high_press`（G52 / 25 场）、`pro_possession_cmd`（G77 / 38 场）、`top_counter`（G54 / 27 场）。

### 16.10 接触式抢断、人-球刚体碰撞与人-人动量守恒碰撞升级

- **问题根因**：
  - 站立抢断伸脚半径过宽（`0.86 + def * 0.42`）且不检测持球人身体遮挡，防守者可隔着持球人身体或较远距离断球；铲球未校验鞋尖与球真实接触。
  - 自由球遇到处于硬直（`Stumbled`）/冷却/倒地起身中的球员直接跳过（穿身而过）；高速射门封堵按纯径向法线反弹导致擦边爆射未减速偏转。
  - 球员间碰撞除无球高速迎面冲撞外仅做等权位置推开，缺少质量加权分离与持球/队友/挤压的动量守恒碰撞。
- **核心改动**：
  - **接触式站立抢断与铲球**（[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)、[action_exec.rs](file:///d:/Projects/kidbox/crates/football-core/src/action_exec.rs)）：
    - 新增 `segment_blocked_by_player` 身体护球遮挡检测；`attempt_standing_tackle` 强制面向球并收紧真实触球半径（`reach_ball = 0.72 + def * 0.24`、`reach_owner = reach_ball + 0.95`、`bp.y <= 0.68`），被身体遮挡时绝不可穿身断球（近距离仅触发轻微身体挤压/犯规判定）；断球瞬间赋予球物理出脚冲量，未断下时给予轻微侧向拨偏（`0.18`）；`ActionKind::PressTackle` 触发距离由 `1.65 m` 收紧至 `1.02 m`。
    - 铲球改按鞋尖位置（`pos + forward * 0.72`）与遮挡判定是否先触球，先踢人则吹犯规。
    - 人类按住 `×` 自动逼抢与练习模式抢球者新增侧向绕行/超车逻辑（`lead_bp` 仅在对手主动向前带球 `o_vel·forward > 1.2` 时提前），练习抢球者近球 `dist < 1.3` 制动防冲过头。
  - **人-球真实碰撞**（[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)）：
    - 无法主动控球（硬直/冷却/倒地起身）的球员仍具躯干碰撞体积 `BODY_BALL_R = PLAYER_RADIUS * 0.68 + BALL_RADIUS`（`≈0.41 m`），球撞上即推出并按相对速度法向反弹（`e = 0.38`），穿心扫掠时回溯 `prev_bp` / `-vel` 避免退化法线。
    - 射门封堵/高速来球/背后击球法线混合 `50%` 径向与 `50%` 来球反方向（`out_t = vt * 0.45`）确保真实阻挡折射；收紧接球半径（队友传球 `0.60/0.48`，非友方/松球 `0.50/0.40`）；持球期对手真实脚撞球（`d < 0.30`、朝球接近 `> 0.8` 且无遮挡）触发 50/50 捅球脱脚。
  - **人-人质量加权与动量守恒碰撞**（[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)）：
    - 所有重叠球员改为按 `mass_index()` 加权分离；保留无球高速肩撞 `bump_cd = 0.85` 冷却机制；其余所有重叠（持球对抗、队友挤压、低中速碰撞）均执行非弹性动量守恒冲量（`e = 0.08`），异队贴身附带轻量切向摩擦（`0.03`）；防止静止持球人受撞击被动后退时误把球拨回身后。
- **验证与实机部署**：
  - 新增 3 项专项单测：`standing_tackle_requires_real_ball_contact_and_cannot_steal_through_dribbler`、`free_ball_physically_collides_with_player_body_never_ghosts`、`player_to_player_dribbler_collision_conserves_momentum_and_blocks`；同步将 `action_exec::tests::semantic_actions_drive_dribble_pass_shot_and_tackle` 中挡在带球直线前 `0.7m` 的客队开球前锋移出通道。
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **177 passed, 0 failed, 0 warnings**（`14 + 7 + 64 + 92`）。
  - WSL 交叉编译：`39.47s`（`9.9M`，零警告）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.36 MiB → 91.78 MiB`）**部署成功: 运行中（soccer，pid=2124496）**；OpenGL ES 2.0 正常启动，已恢复 5 份进化权重：`amateur_balanced`（G7 / 4 场 / 49,154 步）、`pro_balanced`（G21 / 10 场 / 176,391 步）、`pro_high_press`（G54 / 26 场 / 378,890 步）、`pro_possession_cmd`（G81 / 39 场 / 594,356 步）、`top_counter`（G56 / 27 场 / 423,241 步）。

### 16.11 短传提前量、长传按目标距离解算与出球朝向偏轴惩罚

- **问题根因**：
  - `perform_long_pass` 锁定目标队友或禁区传中点后仍按固定公式 `desired_long = 18.0 + power * 36.0` 计算落点（AI 最低档也有 `28.8 m`），导致中距离长传和传中必然飞过头。
  - `perform_pass` 短传未预判队友跑动提前量且 `Auto` 模式随机偏角偏大（`0.13`）。
  - 短传、直塞、长传与射门均未结合球员当前朝向（`facing`），背身或侧身大角度出球与正对目标一样精准有力。
- **核心改动**（[sim.rs](file:///d:/Projects/kidbox/crates/football-core/src/sim.rs)）：
  - 新增 `kick_off_axis(body_fwd, kick_dir)`：`0.0`（正对 ≤~31°）→ `~0.46`（侧身 90°）→ `1.0`（背身 180°）。
  - **短传**：按预估飞行时间（`0.08–0.72 s`）预判队友跑动位置 `pred_pos` 瞄准并反推初速；收紧正对基础误差（`Manual 0.05 / SemiAuto 0.06 / Auto 0.065`）；叠加朝向惩罚（误差 `+off_axis*(0.14+(1-acc)*0.14)`，出球速度 `*(1 - off_axis*0.24)`）。直塞同步叠加 `off_axis` 误差与力度衰减（`0.22`）。
  - **长传 / 传中**：锁定队友或禁区落点时按实际预判距离反推 `desired_long = (d_t + (power - 0.5) * 4.5).clamp(10.0, 56.0)`（保留 `PassMode::Manual` 空当长传 `18~54 m`）；叠加 `off_axis` 角度散布与距离/初速衰减（`0.28`）。
  - **射门**：叠加 `off_axis` 横向散布（`+off_axis*(2.6+(1-acc)*2.4)*dist_scale`）、纵向散布（`+off_axis*0.95`，上限放宽至 `2.4`）与球速衰减（`*(1 - off_axis*0.28)`）。
  - 同步调整 [neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs) `formation_spacing_keeps_offball_players_spread_and_prevents_ball_clumping` 断言门槛 `8.5 m → 7.5 m`（适配真实人-人碰撞后的 300 帧展开距离 `1.54 m → 7.78–8.00 m`，保留 `> 4×`、`pair > 18 m`、`anc < 0.70×`）。
- **验证与实机部署**：
  - 新增 3 项单测：`long_pass_lands_near_locked_teammate_instead_of_overshooting`、`short_pass_leads_moving_teammate_and_penalizes_back_to_target`、`shot_and_long_pass_degrade_power_and_accuracy_when_facing_away`。
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **180 passed, 0 failed, 0 warnings**（`14 + 7 + 67 + 92`）。
  - WSL 交叉编译：`33.81s`（`9.9M`，零警告）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.37 MiB → 91.79 MiB`）**部署成功: 运行中（soccer，pid=2126131）**；OpenGL ES 2.0（Mali450、`pitch_err=0x0`、`1280×720`）正常启动，已恢复 5 份进化权重：`amateur_balanced`（G7 / 4 场）、`pro_balanced`（G21 / 10 场）、`pro_high_press`（G54 / 26 场）、`pro_possession_cmd`（G81 / 39 场）、`top_counter`（G57 / 27 场）。

### 16.12 RK3528 神经推理 NEON 4× 分块加速、主客错峰与 `1×` 流速修复

- **卡顿与 `1×` 变慢根因**：
  1. `aarch64` 路径缺少与 `x86_64` 对齐的 4× 权重分块矩阵乘（每名球员逐行 `dot_neon` 流式读取权重，Cortex-A53 带宽压力高）。
  2. 主客两队（20 名外场球员）与双队后台 CMA-ES 线程在同一帧触发，产生明显 CPU 尖峰。
  3. `1×` 倍速下 `max_steps=2`、`step_budget=14 ms` 且超时直接将 `self.accum = 0.0` 清零，丢弃剩余时间导致实际流速低于实时。
- **核心优化**：
  - [nn.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/nn.rs)：新增 `dense_4w_neon`（4 输出行共享 `x` 加载）与 `dot4x_neon`（4 名球员共享权重行加载），并在 `dense` / `dense_batched` 接通 `aarch64` 分发。
  - [cmaes.rs](file:///d:/Projects/kidbox/crates/football-ai-runtime/src/cmaes.rs)、[action_exec.rs](file:///d:/Projects/kidbox/crates/football-core/src/action_exec.rs)、[neural.rs](file:///d:/Projects/kidbox/examples/soccer/src/neural.rs)：新增 `AdaptiveTacticsEngine::is_busy()` 错开双队 CMA-ES 后台演化；新增 `apply_semantic_actions_team` 支持主客错峰半个决策周期推理（默认 6 帧间隔：第 0 帧主队、第 3 帧客队），各队仍保持各自 `substep_idx == 0` 触发出脚动作。
  - [main.rs](file:///d:/Projects/kidbox/examples/soccer/src/main.rs)：`1×` 档 `max_steps` 提至 `4`、`step_budget` 提至 `22 ms`，超时改为 `self.accum = self.accum.min(FIXED_DT * 2.0)` 而非清零，消除慢动作拖沓。
- **验证与实机部署**：
  - `cargo test -p football-core -p football-ai-runtime -p kidbox-soccer` = **180 passed, 0 failed, 0 warnings**（`14 + 7 + 67 + 92`）。
  - WSL 交叉编译（含 `aarch64` NEON 新核）：`40.63s`（`9.9M`，零警告）；`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`（`97.37 MiB → 91.79 MiB`）**部署成功: 运行中（soccer，pid=2128429）**；OpenGL ES 2.0（Mali450、`pitch_err=0x0`、`1280×720`）正常启动，已恢复 5 份进化权重（累计 **117 场 / 1,798,704 步**）：`amateur_balanced`（G8 / 5 场）、`pro_balanced`（G21 / 10 场）、`pro_high_press`（G59 / 28 场）、`pro_possession_cmd`（G92 / 44 场）、`top_counter`（G65 / 30 场）。

### 16.13 联赛模式（M1–M3）RK3528 电视棒真机部署

- **交叉编译**（WSL Ubuntu-22.04，`CARGO_TARGET_DIR=$HOME/kidbox-target cargo build -p kidbox-soccer --release --target aarch64-unknown-linux-gnu`）：`Finished release profile [optimized] target(s) in 53.11s`（零警告）；产物 [examples/soccer/bin/soccer](file:///d:/Projects/kidbox/examples/soccer/bin/soccer) = **10,652,408 B（10.2 MiB）**，`ELF 64-bit LSB pie executable, ARM aarch64`，BuildID `831481001a82abd3cefbe5068ad4bad205509860`；较上一版（10,302,792 B）增加 **+349,616 B（约 341 KB）**，为 96 家俱乐部 `TeamDef`（每队 11 人首发）+ 1000 场真实赛程 + 154 条射手榜种子 + 联赛引擎/界面代码。
- **推送**（`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`）：`30 个文件 | 原始 97.77 MiB → tar.gz 91.91 MiB`，**部署成功: 实况足球 3D (soccer, native) v1.0.0 | 状态: 运行中（soccer）**。
- **实机启动日志**（新 `pid=2152096`）：`GL 初始化成功: OpenGL ES 2.0 | VAO=true | 球场静态顶点=324`；`已加载中文字体: /home/indream/kidbox_data/font.ttf`（联赛中文界面标题/队名/球员名显示依赖此字体）；已恢复 5 份进化权重（`amateur_balanced` G8 / `pro_balanced` G63 / `pro_high_press` G134 / `pro_possession_cmd` G182 / `top_counter` G134，累计约 250 场自学习）。
- **存档位置**：真机 `$HOME=/home/indream`，联赛存档槽默认落 `/home/indream/kidbox_data/soccer/league_save.txt`（及 `_2 / _3`），与已恢复的 `models/evolved_*.kbm` 同目录；`AppManifest` 无启动参数，联赛模式需在主菜单手动进入（标题页空闲 30 秒仍会自动进入自动比赛演示）。

### 16.14 联赛球队管理（M4a）RK3528 真机部署

- **交叉编译**（WSL Ubuntu-22.04，`CARGO_TARGET_DIR=$HOME/kidbox-target cargo build -p kidbox-soccer --release --target aarch64-unknown-linux-gnu`）：`Finished release profile [optimized] target(s) in 58.92s`（零警告）；产物 [examples/soccer/bin/soccer](file:///d:/Projects/kidbox/examples/soccer/bin/soccer) = **10,762,288 B（10.3 MiB）**，较上一版（10,652,408 B）增加 **+109,880 B（约 107 KB）**：18 人名单替补席（96×7 名球员模板）+ `team_manage` 引擎/球队管理界面代码。
- **推送**（`boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs`）：`30 个文件 | 原始 97.90 MiB → tar.gz 91.94 MiB`，**部署成功: 实况足球 3D (soccer, native) v1.0.0 | 状态: 运行中（soccer）**。
- **实机启动日志**（新 `pid=2289552`）：`GL 初始化成功: OpenGL ES 2.0 | VAO=true | 球场静态顶点=324`；`已加载中文字体: /home/indream/kidbox_data/font.ttf`；恢复 5 份进化权重（`amateur_balanced` G10 / `pro_balanced` G261 / `pro_high_press` G462 / `pro_possession_cmd` G558 / `top_counter` G421）。
- 真机存档仍为 `/home/indream/kidbox_data/soccer/league_save*.txt`（KBSL4 自动兼容读取旧 KBSL3 档并按俱乐部默认阵型/首发/替补/风格初始化）。
