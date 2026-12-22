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
| **M2.4** | `crates/football-ai-runtime` + `.kbm` 扁平权重导出与批量推理 | ✅ 完成 | 纯 Rust 零 C++ 依赖；Golden max abs err **3.34e-6**（标量 4.77e-6）；22 人批量 **98.9 µs**（AVX2+FMA，标量 238.9 µs）；3v3 客户端实战 2-1 / 1-1；`football-core` 39 + `football-ai-runtime` 6 + `kidbox-soccer` 85 = **130 测全绿** |
| **M3.1** | Entity Self-Attention + GRU 记忆层（Python & Rust 同步） | ⬜ 待开始 | 在线推断陌生队友风格 |
| **M3.2** | 动态阵型锚点 `TeamBlock` 接入与随机换位跨位置训练 | ⬜ 待开始 | 前锋/中场/后卫通用大脑 |
| **M3.3** | PFSP 历史对手池 + Elo 天梯 + Cross-Play 种群混编 | ⬜ 待开始 | 掺入旧代际与 `scripted_ai` |
| **M3.4** | 信用分配升级（`τ` 退火、QMIX/COMA、Voronoi 空间控制增量） | ⬜ 待开始 | 可选 4–8 维隐式通信向量 |
| **M4.1** | 虚拟教练（Synthetic Commander）+ 防盲从指令奖励与丢球清零 | ⬜ 待开始 | 响应前插/回撤/逼抢/要球 |
| **M4.2** | 客户端操控（WE2002 键位扩展）与 HUD 指令反馈环 | ⬜ 待开始 | 保持原有操控手感 |
| **M4.3** | 5–8 套轻量化 `.kbm` 难度与风格权重打包 | ⬜ 待开始 | 映射到 16 支经典球队 |
| **M4.4** | （可选）纯 Rust 后台 CMA-ES 局内自适应参数演化 | ⬜ 待开始 | 双缓冲原子切换，零掉帧 |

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
