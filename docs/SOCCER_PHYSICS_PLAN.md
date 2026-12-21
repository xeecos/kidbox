# soccer 物理与动作引擎升级规划

> 依据：①《足球游戏物理引擎资料分析》（球体四段模型 / 空气动力学 / 球员动作三代技术 / 实现清单）；② `examples/soccer` 当前源码（`sim.rs` 5,820 行、`renderer.rs` 2,127 行、`ai.rs` 1,789 行、`main.rs` 51 个单测）。
> 约束前提：保持 WE2002 街机手感基线、RK3528（Mali-450 / GLES2）60 FPS、固定 1/60 s 步长、确定性随机（仅用 `self.rng`）、单机本地运行；所有新物理都必须是**可调参、可回退、可测**的。

> **实施状态（2026-12-21）**：阶段 0–3 已全部落地（阶段 4 的调参开关/金样/性能/文档已随各阶段完成）；另外新增了「自动比赛 CPU vs CPU」与「本地录像」用于整机验证与回看。
>
> | 项 | 落地情况 |
> |---|---|
> | 阶段 0 `physics.rs` + `BallTuning` | ✅ `examples/soccer/src/physics.rs`（659 行）；`BallTuning::legacy()` 与旧公式逐位一致（单测 `legacy_tuning_matches_old_step_bit_for_bit`） |
> | 阶段 1.1 统一内核 | ✅ `step_ball_free`（飞行 + 阻力危机 + Magnus + 旋减 + 无旋扰动 + 子步 + 弹跳滚动）；`step_ball_physics` / `predict_ball_intercept` / 高球·地滚·长传反推共 5 处公式全部改为调用 `physics::*`，旧 helper 已删除（`sim.rs` 5,820 → 5,698 行） |
> | 阶段 1.2 阻力危机 | ✅ 实参 `v_lo=20, v_hi=27, k_high_speed=0.0140, k_low_speed=0.0180`（比初稿 0.0122 保守：过低的超临界阻力会让 28m 远射到达过快，强门将也扑不到，破坏 `long_shots_are_saved_by_keeper_according_to_ability`） |
> | 阶段 1.3 旋转闭环 | ✅ `perform_shot` 改走 `solve_shot_velocity`（3 轮迭代，含 Magnus 与阻力危机）；`perform_pass` / `perform_long_pass` 反推接入新内核；`predict_ball_intercept` 带旋转预测；`spin_decay` 0.72 → 0.65 |
> | 阶段 1.4 无旋扰动 | ✅ `knuckle_accel=0.55`、阈值 `|ω|<4 rad/s` 且速度 >22 m/s 且离地 >0.35m；种子用 `Ball::knuckle_seed` 独立 LCG（不消耗 `MatchSim::rng`，既有随机流零影响） |
> | 射门目标高度重标 | ⚠️ 旧版无旋闭式解被阻力压低约 1m，换成精确求解后若沿用原 `target_y` 公式会整批越过横梁。已按"旧版门线处实际到达高度"重标：普通射门 `0.12 + power·1.50 + overcharge·0.55`，挑射 `2.10 + power·0.95`，头球不变；`×k_high` 回调共同恢复门将测试平衡 |
> | 阶段 2 落地/滚动/门柱 | ✅ 弹跳：库仑摩擦冲量（`bounce_friction_mu=0.42`，接触点滑移 `u=(v_x+ω_z·R, v_z-ω_x·R)`，`J_stick=u/3.5`，上限 `μ·J_n`，同时更新平动与自转，侧旋 `ω_y` 按 `e^{-6dt}` 衰减）；滚动：草皮减速后锁定 `ω=(v_z/R, 0, -v_x/R)`；踢球：挑射回旋 `spin.z=4+3p`、过蓄力上旋 `spin.z=-5·overcharge`、高球长传回旋 `2.5+1.5p`（`lofted_pass_velocity_for` 增加 `spin` 形参并把旋转算进二分弹道）；门柱/横梁：`swept_ball_vs_capsule`（16 段采样+10 轮二分细化进入点）替换逐帧点检，44 m/s 不穿透，切向衰减 8% |
| 阶段 3 球员动作与对抗 | ✅ **3.1 步态**：`anim_phase += (spd·dt)/stride_len(spd)`，`stride_len = spd/(2.2+0.72·spd)`（用渲染器腿部 FK 支撑相标定零滑移；旧式 2.2+1.18v）；单测实测满速 7.6 m/s 支撑相鞋底滑移均值 0.0278 m/帧（旧 0.0557），前进漂移从 −0.0557 收到 −0.0013。**3.2 加速原型**：`Player::burst_index = ((accel·0.6+dribble·0.4) − speed·0.55 − 0.35)/0.105` 截断 ±1；`steer_with_inertia` 三段力-速曲线按原型缩放（b≥0 早 1+0.22b / 中 1+0.10b / 晚 1−0.22b；b<0 早 1+0.10b / 中 1+0.15b / 晚 1−0.45b），`move_speed_cap` 极速不变；爆发型 10m 更快、长距型 5.2→7.2 m/s 高速段更快。**3.3 对抗动量**：`Player::mass_index = 0.85+(0.45def+0.35hea+0.20spd−0.55)·0.55` 截断 0.85–1.18；`step_players` 分离循环在**双方无球、非门将、Normal、迎面 closing>2.4 m/s** 时施加 e=0.10 一维冲量（动量守恒），轻者 Δv>1.0 且更轻则 `Stumbled` 0.40s，`bump_cd=0.85s`；不改球权（持球/上抢仍走既有抢断判定，保自动逼抢测试）。**3.4 门将**：`ai::predict_ball_cross_x` 改用 `physics::step_ball_free`（含阻力危机/自旋/子步/弹跳，关闭无旋扰动）；新增 `gk_read_error(gk,diff,dist)=(1−gk)·0.55+(1−diff)·0.18)×dist/28`，`shot_like` 时以 `frame_count/球位/球速` 生成确定性相位偏移 `pred_z/pred_y`（不吃主 RNG） |
| 阶段 4 验证/文档 | ✅ 参数集中 `BallTuning`（legacy 金样逐位回退）、`--headless --auto` 多场回归、`docs/PROJECT_STRUCTURE.md`/README 同步；soccer 19,112 行 / 72 测（main 59 + ai 2 + physics 10 + record 1）；无头 40,000 帧同时跑完 2 场（共 5 球、场均 8 射门，约 13,552 fps） |
> | 自动比赛 CPU vs CPU | ✅ `MatchConfig::auto_play`（强制 `ai_home`、半场/加时自动推进、点球大战双方 AI 主罚）；标题菜单第 4 项 / `--auto` / `--headless N --auto`（连跑多场并打印完场统计与汇总）；2 个整场/点球测试 |
> | 测试 | 51 → **59**（阶段 1 后）→ **67**（阶段 2 后）→ **72**（阶段 3 后）→ **74**（录像修复与 CLI 单测后：`main.rs` 60 + `ai.rs` 2 + `physics.rs` 10 + `record.rs` 2），全绿；无头 40,000 帧自动验证 2 场完场（共 5 球、场均 8 射门，≈13,552 fps） |
| 本地录像（附带） | ✅ `examples/soccer/src/record.rs`：F9 或 `--record` 整窗截图（含 HUD）→ 后台 JPEG → MJPEG AVI（`thumbnail` 缩放）；按采集时间戳补重复帧到固定 fps 时间线（慢机成片时长仍与真实时间一致），`stop()` 释放共享发送端修复在途截图 join 死锁；`--record-seconds` 短片、`--quit-after-match` 整场、`--match-mins` 缩短半场、`--seed/--difficulty/--window` 复现与调优；测试总数 60 → **74**（新增录像回归/CLI 解析单测） |

---

## 0. 一页结论

`soccer` 的球物理并非"缺失"，而是**同一条公式被抄了 4 份、且只实现了第一代模型**：

- 已有的正确骨架：二次阻力、Magnus 项（`spin × vel`）、旋转指数衰减、法向恢复系数弹跳、草皮滚动阻力、惯性转向（三段加速曲线 + 俯仰/侧倾）、门将预判、程序化多关节动画。
- 真正的缺口，按「收益 ÷ 改造成本」排序：

| # | 缺口 | 影响 | 优先级 |
|---|---|---|---|
| 1 | 求解器假设无旋/无 Magnus，但搓射会加旋；`predict_ball_intercept` 也忽略旋转 | 弧线球"瞄 A 踢 B"，AI/门将接应判断偏差 | **P0** |
| 2 | 无阻力危机（`C_d(v)` 突变） | 远射/长传末端没有"急坠"，只有单调减速 | **P0** |
| 3 | 落地/滚动与自转解耦（`spin` 不参与地面交互） | 上旋/回旋射门落地后不会前窜/回弹，缺"第二段真实感" | **P1** |
| 4 | 无旋球无噪声项 | 打不出"电梯球"的飘忽摆动 | P1 |
| 5 | 球员脚步相位未与位移速度严格匹配，加速原型未与属性显式挂钩 | 高速/起步瞬间仍有轻微滑步；不同球员跑动手感差异不够"有性格" | P1 |
| 6 | 高速球无子步/扫掠（门柱、横梁是帧末圆距离检测） | 极高速射门有穿透门柱的理论风险 | P1 |
| 7 | 动作全部为程序化 FK + 状态计时器 | 决定**不引入** Motion Matching / 动捕（无数据、无内存预算），只借其"速度匹配、脚步锁定、加速原型"三条理念 | 保持 |

**总路线：3 个必做阶段（约 6–9 人天）+ 1 个可选项。** 每阶段独立可交付、独立可回退、默认以 `BallTuning` 开关控制。

---

## 1. 调研结论 → soccer 落点对照表

| 调研技术点 | 真实/业界做法 | soccer 现状（代码位置） | 规划动作 |
|---|---|---|---|
| 二次阻力 | `F_D ∝ v²`，方向反向 | ✅ `sim.rs:4852` `drag = max(-0.016·speed·dt, -0.45)`，按 `vel.scale(drag)` 施加（数值上就是二次阻力） | 保留形式，升级为 `C_d(v)` 分段函数（阶段 1.2） |
| 阻力危机 `C_d(v)` | 亚临界 `C_d≈0.45`，超临界 `0.12–0.2`，穿越临界区时骤变 | ❌ 系数恒定 `0.016` | 新增（阶段 1.2），临界速度按街机速度段标定在 20–27 m/s |
| Magnus 力 | `F_M ∝ (ω × v)`，弧线球来源 | ⚠️ `sim.rs:4854` `spin.cross(vel) * 0.032·dt` 有，但**只作用于实际飞行**，求解/预测不认 | 统一进"球飞行内核"，求解器与 AI 预测同源（阶段 1.1/1.3） |
| 旋转衰减 | `dω/dt = −kω` 指数衰减，弧线"先直后弯" | ✅ `sim.rs:4857` `(-dt*0.72).exp()` | 常量抽到 `BallTuning`；可按"搓射后段更弯"微调（建议 0.55–0.72） |
| 无旋球噪声（落叶/电梯） | `C_L≈0` 时加垂直速度方向的随机扰动 | ❌ 射门只给 `spin_y` 随机 ±2.2，无漂移项 | 新增确定性噪声（阶段 1.4） |
| 弹跳法向恢复 | `e≈0.58`（本项目街机值） | ✅ `sim.rs:4866` `vy = -vy*0.58` | 保留 |
| 弹跳切向摩擦 + 自转耦合 | 接触点滑移速度 `u = v_t + ω×r`，摩擦冲量 → 滑动/粘着/滚动 | ❌ `sim.rs:4867-4868` 固定 `vx,vz *= 0.90`，与 `spin` 无关 | 升级为冲量模型（阶段 2.1） |
| 滚动 `v=ωr` + 滚动阻力 | `v=ωr`，`a = −μ_r g` | ⚠️ `sim.rs:4871-4886` 有 `exp(-0.72dt)` + `0.45 m/s²` 减速，但 `ball.rot` 只是视觉滚动，`spin` 不参与 | 接入真实 `spin`（阶段 2.2） |
| 击球点偏移 → 旋转 | 侧偏→侧旋、下偏→回旋、上偏→上旋 | ⚠️ `perform_shot`（`sim.rs:3394`）：`finesse` 才加 `spin_y = ±(11+6.5p)`；无上/下旋 | 扩展 `spin.x/z` 映射（阶段 2.3） |
| 门柱/横梁/球网 | 冲量 + 高恢复系数；高速要防穿透 | ⚠️ `sim.rs:4892-4938` 圆距离 + `1.72` 系数（`e≈0.72`）；无子步 | 加扫掠/子步与切向摩擦（阶段 2.4） |
| 传球/射门初速反推 | 带阻力+旋转的弹道求解 | ⚠️ 4 份重复：`air_pass_vh_for`（`sim.rs:5659`）、`ground_pass_v0_for`（`sim.rs:5693`）、`perform_pass` 内联、`predict_ball_intercept`（`sim.rs:3559`）；均无 Magnus | 抽统一内核（阶段 1.1），求解带旋闭环（1.3） |
| 球权预测不吸附 | 预测轨迹与命中框，球始终独立 | ✅ `predict_ball_intercept` + `resolve_ball_interactions` + 停球缓冲（近期提交已打磨） | 保持；仅让它用上新内核 |
| 门将反应延迟 / 预测 | 反应延迟 + 轨迹预测 + 有限扑救范围 | ✅ `ai_react_timer`、`ai_cached_target`、`GkDiving/GkDiveRecover` 状态机 + 各属性阈值 | 预测内核升级后自动受益；加误差旋钮（阶段 3.4） |
| 球员运动学移动 + 惯性 | 胶囊体移动、动画驱动、防滑步 | ✅ `steer_with_inertia`（`sim.rs:394`）三段加速曲线；`lean_pitch/lean_roll`；碰撞半径 0.44 | 脚步相位速度匹配 + 加速原型（阶段 3.1/3.2） |
| 身体对抗 | 判定 + 动量 + 概率 | ⚠️ 抢断/铲球为概率判定（近期已强化自动逼抢）；无贴身动量推挤 | 轻量动量交换（阶段 3.3） |
| 动作生成 | 状态机+混合空间 → Motion Matching → 数据驱动 ML | 状态机 + 程序化 FK（16 段骨骼，`renderer.rs:816 append_player_mesh`，`anim_phase` 时间驱动） | **不引入 MM/ML**；只做脚步匹配与原型分型 |
| 固定步长 / 确定性 | accumulator 固定 dt + 固定随机种子 | ✅ 1/60 s；`self.rng`；51 测 + `--headless` | 保持；新增测试沿用该体系 |
| 验证场景 | 自由落体/弹跳衰减、上/侧旋、滚动过渡等 | ⚠️ 仅有 `ball_gravity_bounce_and_magnus_spin` 等综合断言 | 新增 10–14 个物理专项测（见 §5） |

---

## 2. 目标结构：把 4 份球物理收敛成 1 份

新增 **`examples/soccer/src/physics.rs`**（`main.rs` 加 `mod physics;`），只放纯函数与参数，不持有比赛状态，便于单测：

```text
physics.rs
├── BallTuning                  // 所有系数集中一处，默认值 = 当前手感的等效值
├── DragCrisis { v_lo, v_hi, k_low_speed, k_high_speed }
├── drag_k(speed, &BallTuning)  -> f32        // 含阻力危机的 C_d 分段
├── step_ball_free(&mut Ball, dt, &BallTuning, &mut Rng) -> BallStepEvents
│      // 飞行段（重力+阻力+Magnus+旋减+噪声）；返回 { bounced, post_hit, ... } 供音效
├── bounce_ground(&mut Ball, &BallTuning)      // 法向恢复 + 切向摩擦冲量（含 spin 耦合）
├── roll_ground(&mut Ball, dt, &BallTuning)    // v=ωr 约束 + 滚动阻力
├── solve_launch_velocity(from, to, spin, loft, power, &BallTuning) -> Vec3
│      // 2~3 次迭代修正，保证"瞄准点 = 落点"（含 Magnus 与阻力危机）
├── predict_landing(pos, vel, spin, target_y, &BallTuning) -> (landing, t)
└── simulate_flight(...)        // 给 air_pass/ground_pass 反推、predict_ball_intercept 复用
```

`sim.rs` 侧只改 4 个调用点，不再保留内联公式：

| 调用点 | 现状 | 改为 |
|---|---|---|
| `step_ball_physics` 飞行+弹跳+滚动段（`sim.rs:4850-4890`） | 内联公式 | `physics::step_ball_free` + `bounce_ground` + `roll_ground` |
| `air_pass_vh_for`（`sim.rs:5659`）/ `ground_pass_v0_for`（`sim.rs:5693`） | 各自二分回放 | 调用 `simulate_flight`（同一内核，传 `BallTuning`） |
| `perform_pass` / `perform_long_pass` / `perform_shot`（`sim.rs:3185/3336/3394`） | 弹道闭式近似 + 事后加旋 | `solve_launch_velocity`（带 `spin` 闭环） |
| `predict_ball_intercept`（`sim.rs:3559`） | 64 步无旋回放 | `predict_landing`（含旋/阻力危机，步数上限保持 64） |

**关键原则**：求解器、AI 预测、真实飞行三者必须**逐位一致**（同一内核、同一 `BallTuning`、同一 dt）。这是阶段 1 的主价值。

### 2.1 默认参数表（`BallTuning::default()` = 当前手感）

| 字段 | 当前等效值 | 阶段 1–2 建议 | 说明 |
|---|---|---|---|
| `gravity` | 13.0 | **13.0 不动** | 街机基线，不改成 9.81（球半径 0.22 同理） |
| `drag_k` | 0.016 | 见下 `DragCrisis` | 保留单位 `1/m` |
| `drag_cap_per_step` | 0.45 | 0.45 | 防单帧阻力过冲 |
| `magnus_k` | 0.032 | 0.032 起步，0.030–0.036 区间试 | `Δv = k·(ω×v)·dt` |
| `spin_decay` | 0.72 /s | 0.60 起试 | 越低弧线越"后段还弯" |
| `bounce_e` | 0.58 | 0.58 | 法向恢复 |
| `ground_mu` | —（固定 ×0.90） | 0.32–0.45 | 新增：切向摩擦系数（Coulomb 上限） |
| `roll_decel` | 0.45 m/s² | 0.45 | 滚动阻力 |
| `roll_damp_exp` | 0.72 /s | 0.3 或 0 | 与新冲量模型叠加后需重标，避免"双份减速" |
| `knuckle_accel` | — | 0.5–0.9 m/s² | 新增：低旋噪声加速度幅值 |
| `knuckle_spin_thresh` | — | 4.0 rad/s | `|ω|` 小于它且滞空 > 0.35 s 才触发 |
| `DragCrisis.v_lo / v_hi` | — | 20.0 / 27.0 m/s | 穿越临界区（游戏速度量纲，非真实 Re） |
| `DragCrisis.k_high_speed` | 0.016 | **0.0115** | 超临界：高速段阻力更低 → 射门更"冲" |
| `DragCrisis.k_low_speed` | 0.016 | **0.0185** | 亚临界：减速穿越后阻力骤增 → 末端急坠/远射"掉"下来 |
| `min_substep_len` | — | 0.18 m | 单步位移 > 0.18 m 时子步（约 11 m/s 以上开始拆 2 步，30 m/s 拆 3 步） |

> 所有"建议值"均为起点，必须用 `--headless` 与单测校准；`BallTuning` 保留 `legacy()` 构造函数返回与现版**逐位一致**的参数，便于 A/B 与回退（`MatchConfig` 加 `physics_v2: bool` 或调试命令行开关）。

---

## 3. 阶段拆解（每阶段 = 可独立合并的 PR）

### 阶段 0｜基线固化（约 0.5 天，无手感变化）

- 新建 `physics.rs`，把 `sim.rs` 中飞行/弹跳/滚动公式**原样搬运**（含 `0.016 / 0.45 / 0.032 / 0.72 / 0.58 / 0.90 / 0.45` 全部作为 `BallTuning` 字段）。
- 4 个调用点改走 `physics::*`，行为逐位不变；跑 51 测 + 无头 600 帧输出校验（记录 `--headless` 的比分/射门数/球落点指纹）。
- 产物：`BallTuning::legacy()`；一个 `trajectory_fingerprint` 金样测试（给定 `v0, ω0`，序列化每 6 帧的 `pos`，浮动容差 1e-4）。

**验收**：51 测全绿且无任何数值差异；这是后续所有改动的"安全绳"。

---

### 阶段 1｜球路一致性与空气动力学（P0，约 3 天）——**本次调研的核心落点**

#### 1.1 统一内核（见 §2）
- 所有弹道求解/预测/真实飞行共用 `step_ball_free` + `BallTuning`。
- `perform_pass` 里的内联 `vy = (gy - y + 0.5·G·t²)/t` 等闭式公式全部替换为 `solve_launch_velocity`（它内部用 `simulate_flight` 做 2–3 次修正，而不是无阻力闭式）。

#### 1.2 阻力危机（`drag_k(speed)`）
```text
k(v) = mix(k_high_speed, k_low_speed, smoothstep(v_lo, v_hi, v))   // v 越大越接近 k_high_speed(阻力小)
```
- 设计意图：射门/长传出手速度 22–45 m/s 落在超临界低阻区（球"冲"出去），减速穿过 20–27 → 进入亚临界高阻区 → **同一脚球在飞行末段出现肉眼可见的加速下坠**（电梯感），这正是现代足球游戏远射与长传"有质量"的来源。
- 注意方向：本项目 `drag = -k·|v|`，`k` 大 = 阻力大；别把高低速两侧写反。
- `drag_cap_per_step` 在子步下按子步 dt 重算，不再用整帧 0.45 一刀切。

#### 1.3 旋转参与求解与预测（闭环）
- `perform_shot` 的 `spin_y` 先定（finesse：`-sign(aim_z)·(11+6.5p)`），再把 `spin` 交给 `solve_launch_velocity`：目标点 `(gx, target_y, target_z)`，迭代修正水平方向与 `vy`，使含 Magnus 的落点命中 `target_z`。
- 同理 `perform_pass(lofted)`、`perform_long_pass`（传中 `spin_y = sign(z)·6.2` 有旋传中）、角球/任意球（`sim.rs:2013`、`sim.rs:2034`）——所有 `kick_ball(..., spin != 0)` 的调用点统一走求解器。
- `predict_ball_intercept` 改调 `predict_landing`：接应跑位（`ai.rs` 传/直塞提前量）和门将扑救点将第一次"看见弧线"。
- 旋减 `spin_decay` 由 0.72 → 0.60 试起（数值不变则保持 0.72，由跑测决定）。

#### 1.4 无旋球噪声（电梯球 / knuckleball）
- 触发：`ball.owner == None`、滞空、`|spin| < 4 rad/s`、`speed > 22 m/s`、已飞行 > 0.25 s。
- 实现：`ball` 上不需要新字段，用 `ball.knuckle_seed: u32`（或用 `frame_count` 与固定 salt 派生）+ 每 0.18–0.30 s 重新采样一次侧向目标加速度（水平垂直于速度，±0.5–0.9 m/s²，垂直 ±0.15 m/s² 可忽略），在 `step_ball_free` 内叠加。
- 必须走 `self.rng` 或确定性 hash → 保证测试与慢动作回放可复现。
- 触发只对"普通力量射门 `spin_y` 随机 ±2.2"生效；搓射（高旋）不触发。

#### 1.5 验收指标
- 单元测试（建议放 `physics.rs` 的 `#[cfg(test)]`）：
  - `legacy_tuning_matches_old_trajectory`（阶段 0 金样，不回归）
  - `drag_crisis_produces_late_dip`：同一 `v0` 下，开启 crisis 的 1.2 s 末段 `vy` 比关闭时更负、落点更近 ≥ 1.0 m
  - `finesse_shot_lands_within_goal_on_aim_z`：瞄准门框内 `target_z` 的搓射，落点横向误差 < 0.4 m（改前会偏出 1 m+）
  - `predict_intercept_matches_actual_flight_with_spin`：弧线球预测落点 vs 真飞行落点误差 < 0.25 m、t 误差 < 0.08 s
  - `low_spin_fast_shot_wobbles_laterally`：两次不同种子落点横向差 > 0.3 m，高旋球则为 0
- 手感回归：远射/长传/传中在 4 种视角下目测不过顶、不出界侧漏；门将扑救率（现有 `long_shots_are_saved_by_keeper_according_to_ability` 等）保持通过；`--headless 600` 稳定不崩。

---

### 阶段 2｜落地、滚动与门柱（P1，约 2–3 天）

#### 2.1 弹跳：法向恢复 + 切向摩擦冲量（带自转耦合）
- 接触点速度（水平）`u = v_xz + ω × r_contact`（`r_contact = (0, −R, 0)`，只取水平分量；本项目坐标：x 为球场长轴、z 为宽、y 向上）。
- 法向：`vn' = −e·vn`（`e=0.58` 保留）。
- 切向：若 `|u|` 小（粘着）→ 反向冲量把 `u` 归零（同时按惯量比改变 `v_xz` 与 `spin`）；否则（滑动）→ 冲量 `J_t = −μ·|J_n|·û`（`μ = ground_mu`），分别作用到平动和转动（球惯量 `I = 2/5 mR²`，可直接约掉质量）。
- 效果：**回旋球（spin 使接触点向前滑）落地后减速/回弹；上旋球落地后前窜**；`vx,vz *= 0.90` 的硬编码删除。
- `spin.y`（绕竖直轴的侧旋）落地时应快速衰减（草皮摩擦），可在落地冲量里按 `exp(-dt*6)` 级别清掉，避免地滚球还带着侧旋影响后续（虽然飞行段才有 Magnus）。

#### 2.2 滚动：由 spin 驱动视觉与物理
- 落地后低速进入滚动：约束 `v_xz = ω × r`（即 `ω_roll` 由 `v` 决定，方向为 `(v_z, 0, −v_x)/R`），施加 `roll_decel = 0.45 m/s²`（保留）与小幅 `roll_damp_exp`（建议 0 或 0.3，避免和 0.45 叠加成"双份刹车"——目前 600 帧无头测试依赖当前减速，需要重标）。
- `ball.rot` 的视觉积分改为读 `ball.spin` 的滚动分量（或保留现有 `Quat` 视觉积分即可，但 `spin` 必须与 `v` 一致，供下一次弹跳/接球判定使用）。

#### 2.3 踢球接触扩展（上/下旋）
- `perform_shot`：`chip`（挑射）给回旋 `spin.z`（例如 `+8..12 rad/s` 方向按 `forward × up` 定），普通大力射门低概率给轻微上旋（由 `charge_val` 超过 0.84 的过蓄力触发 `+6` 左右），让"过蓄力"不仅踢飞高度也带来下坠——比现在纯误差更"物理"。
- `perform_long_pass`：高球给回旋，落地后不前窜、更"吊"。
- 供 `spin.x/z` 符号统一由 `physics::spin_axis_for(dir, kind)` 提供，避免各处手写正负。

#### 2.4 门柱/横梁：子步 + 扫掠（防穿透）+ 切向摩擦
- 方案 A（推荐，复用已有资产）：`sim.rs:5754` 已有 `swept_ball_hits_capsule`（球员拦截用）——把门柱/横梁视作胶囊，做 `prev_pos → pos` 的线段扫掠碰撞；命中后反射（`e=0.72` 保持）+ 切向速度小幅衰减（`×0.92`）。
- 方案 B：`step_ball_free` 内按 `ceil(|v|·dt / 0.18)` 子步（同时解决高速地面弹跳单步过冲）。
- 两者可只做 B（通用、简单、顺便提升弹跳精度），A 可选；**验收需证明 45 m/s 正对门柱中心 1 cm 宽度内不穿透**。

#### 2.5 验收
- `backspin_bounce_retreats_and_topspin_bounce_advances`（回旋落地后水平速度下降/反向；上旋落地后速度保留率更高）
- `roll_speed_matches_spin_omega_times_r`（进入滚动后 `|v| ≈ |ω_roll|·R`，容差 5%）
- `fast_shot_never_tunnels_post_or_crossbar`（40–45 m/s 撞门柱/横梁 100 次随机扰动均被反射，零穿透）
- 现有 `ball_gravity_bounce_and_magnus_spin`、`ground_pass_first_touch_settles_at_feet_without_bounce`、`lofted_long_pass_arc_height_and_landing_range` 重标后通过。

---

### 阶段 3｜球员动作与身体对抗（P1，约 3–4 天）

> 原则：**不上 Motion Matching / 动捕**（无动捕数据、无内存/算力预算、且 2D 俯视下收益低），只取其三条可落地的思想。

#### 3.1 脚步相位速度匹配（治滑步）
- 现状：`anim_phase` 由时间推进（并在 `append_player_mesh` 用 `sin/cos` 生成步态），`anim_speed` 调频；起步/急停靠 `lean_pitch` 补偿。
- 改为**位移驱动相位**：`stride_len(role/属性) ≈ 1.2–1.6 m`，`anim_phase += (horizontal_speed / stride_len + |turn_rate|·k) · dt`；冲刺时 `stride_len` 拉长、步频略降，慢速带球步频提高——脚落地瞬间与地面相对速度趋近 0。
- 同时约束：急停（`desired_speed < 0.12` 且仍有速度）时相位不要继续前摆而是切"刹车步"（可用现有 `lean_pitch > 0.08` 的刹车分支扩展一个 `stride_brake` 系数）。
- 不新增状态枚举，只给 `Player` 加 `stride_phase: f32`（或复用 `anim_phase` 的累加方式），渲染签名不变（`renderer.rs:816` 入参不变）。

#### 3.2 加速原型分型（AcceleRATE 式，只调曲线不改上限）
- 用现有属性算一个 0..1 的 `explosiveness = f(accel, speed, dribble)`，把 `steer_with_inertia`（`sim.rs:394`）的三段加速映射到 3–4 个原型：**爆发型**（前 2.5 m/s 段系数 ×1.15，5.2+ 段 ×0.92）、**控制型**（默认）、**长距型**（前段 ×0.9，5.2+ 段 ×1.12）；总极速不变。
- 保持现有 `player_locomotion_has_realistic_accel_decel_and_inertia` 与 `game_pace_is_measured_and_not_arcade_fast` 通过；新增一个"爆发型和长距型 10 m / 30 m 用时交叉"的测试。

#### 3.3 贴身对抗的动量交换（轻量）
- 现状：抢断/铲球是概率判定；`Stumbled` 状态已有，但主要来自铲球/被过。
- 新增仅在"非铲球的贴身接触"（`resolve_ball_interactions` 附近已有球员间距处理）时：按 `closing_speed × mass_index`（`mass_index` 由 `speed/defense/header` 等派生，0.85–1.15）给被撞方一个水平冲量并触发 `Stumbled`（带 0.25 s 冷却），同时球权判定保持不变以免破坏自动逼抢测试。
- 这是可选项：如果与现有自动抢断/带球保护冲突，可只保留"踉跄不改球权"的最轻版本。

#### 3.4 门将预判误差旋钮
- `predict_ball_intercept` 升级为含旋内核后，给门将/后卫调用加 `prediction_error = (1 - gk/defense) × rand`（当前若已存在类似噪声则合并），并把"扑救范围/倒地上限"显式参数化（`gk_reach = f(gk, dive)`），对齐`long_shots_are_saved_by_keeper_according_to_ability` 的阈值。

#### 3.5 验收
- `foot_slide_metric_below_threshold`：满速直线跑 1 s，每帧"落地脚"在 XZ 平面相对地面位移均值 < 0.12 m（改造前记录基线，目标降 40%+）
- `accel_archetypes_cross_over_between_10m_and_30m`
- 51 测全绿；`dribble_engine_has_no_floating_teleports_or_rubber_band` 等手感测不回归。

---

### 阶段 4｜工具、性能与验证（贯穿，约 1 天）

- **调参开关**：`MatchConfig` 增加（或环境变量 `KIDBOX_SOCCER_PHYS=legacy|v2`）以便线上 A/B；默认在阶段 1–3 完成后切 `v2`。
- **轨迹金样**：`physics::tests` 内固化 6 组 launch（地滚、挑传、普通射门、搓射、无旋高速、回旋吊射）的落点/弧顶/飞行时间表，任何参数改动都可 diff。
- **性能**：`--headless 600` 与原有 `fps` 采样对比，单帧 `MatchSim::step` 平均耗时增幅 < 5%；`predict_ball_intercept` 保持 64 步上限、求解器只在出手时调用（≤ 3 次 × ≤ 360 步）。
- **回放**：慢动作回放（`ReplayFrame` 300 帧）与 `rng` 的配合——knuckle 噪声必须可在回放中重现（回放只存结果状态，不重算物理，所以天然安全；但若将来做"确定性重演"需把 `rng` 状态纳入 `ReplayFrame`）。
- **文档**：`examples/soccer/README.md` 增加"物理参数（BallTuning）与开关"一节；`docs/PROJECT_STRUCTURE.md` 的 soccer 模块表补 `physics.rs`。

---

## 4. 明确不做（避免过度工程）

| 想法 | 不做的理由 |
|---|---|
| 真实 `Re` 阻力危机 / `r=0.11 m` / `g=9.81` | 与现有街机量纲（`R=0.22`、`G=13.0`、球速 20–45 m/s）冲突，会推翻 51 个已校准测试与全部手感；街机缩放后的 `C_d(v)` 已能表达同一现象 |
| Motion Matching / 神经网络动画（FC 的 HyperMotion 路线） | 无动捕库、无训练/推理预算；2D 俯视 + 16 段 FK 下边际收益极低 |
| 全身布娃娃 / 软体球（SPH/软刚体） | 与 60 FPS GLES2 目标冲突，且破坏判定确定性 |
| 联网同步 / 权威服务器 | 当前为本地单机；无网络层 |
| 每帧全量轨迹回放校验 | 运行期开销高；改为单测 + 出手时求解即可 |

---

## 5. 测试与指标总表

| 阶段 | 新增测试（建议名） | 既有风险测试 | 指标 |
|---|---|---|---|
| 0 | `legacy_tuning_matches_old_trajectory`（金样） | 全部 51 测 | 逐位/1e-4 一致 |
| 1 | `drag_crisis_produces_late_dip`、`finesse_shot_lands_on_aim_point`、`predict_intercept_matches_flight_with_spin`、`low_spin_fast_shot_wobbles` | `ball_gravity_bounce_and_magnus_spin`、`shot_and_long_pass_power_are_punchy`、`lofted_long_pass_arc_height_and_landing_range`、`long_shots_are_saved_...` | 求解落点误差 < 0.4 m；预测 vs 实际 < 0.25 m / 0.08 s |
| 2 | `backspin_topspin_bounce_coupling`、`roll_matches_omega_r`、`fast_shot_never_tunnels_post` | `ground_pass_first_touch_settles_at_feet_without_bounce`、`pass_receiver_automatically_runs_to_intercept_pass` | 零穿透；滚动约束误差 < 5% |
| 3 | `foot_slide_metric_below_threshold`、`accel_archetypes_cross_over`、`shoulder_charge_momentum_stumble` | `player_locomotion_has_realistic_accel_decel_and_inertia`、`game_pace_is_measured_and_not_arcade_fast`、`dribble_engine_has_no_floating_teleports...`、`auto_press_steals_while_steering_manually` | 滑步均值降 40%；总测数 51 → 约 64 |
| 4 | `trajectory_golden_set`（6 组） | `--headless 600` 冒烟 | 单帧 step 耗时 +<5% |

> 测试文件说明：现有 51 测全部位于 `examples/soccer/src/main.rs:759` 的 `mod tests`；新增纯物理测放 `physics.rs` 内部（`#[cfg(test)]`），涉及比赛流程的放 `main.rs` 现有 `mod tests` 末尾。

---

## 6. 实施顺序与提交拆分（建议）

| 序 | 提交信息（沿用仓库风格） | 内容 | 依赖 |
|---|---|---|---|
| 1 | `refactor(soccer): 抽取 physics.rs 统一球飞行内核与 BallTuning` | 阶段 0/1.1；零行为变化 + 金样测试 | — |
| 2 | `feat(soccer): 球飞行加入阻力危机曲线与无旋球噪声` | 1.2 / 1.4 | 1 |
| 3 | `feat(soccer): 传球射门求解与落点预测统一计入旋转与阻力` | 1.3（求解器 + `predict_ball_intercept`）；`finesse` 瞄准点修正 | 1,2 |
| 4 | `feat(soccer): 弹跳切向摩擦带自转耦合、滚动与门柱防穿透` | 2.1–2.4 | 1 |
| 5 | `feat(soccer): 脚步相位速度匹配与加速原型分型` | 3.1 / 3.2 | — |
| 6 | `feat(soccer): 贴身对抗动量交换与门将预判误差旋钮` | 3.3 / 3.4（可裁剪） | 4 |
| 7 | `docs(soccer): 补充物理调参与开关说明` | README + 本规划回填实测参数 | 全部 |

每步都执行：`cargo test -p kidbox-soccer --target x86_64-unknown-linux-gnu` → 交叉编译 → `boxctl push examples/soccer ...`（或先 `--headless` 自检）→ 实机目测。预计 6–9 人天；阶段 1 单独就占一半收益，若时间有限做完 1 即可停手。

---

## 7. 风险与回退

| 风险 | 缓解 |
|---|---|
| 手感变"飘"/传球变短 | 所有系数在 `BallTuning`；`legacy()` 一键回退；先跑金样与 600 帧冒烟；`drag_k`/`magnus_k` 分步调 |
| 求解器迭代导致偶发"瞄准抖动" | 固定 2–3 次迭代 + 失败时回退无旋闭式解；误差钳位 |
| AI 接应点依赖旧的无旋预测，统一后反而跑错位 | 先改 `predict_ball_intercept` 并跑 `pass_receiver_automatically_runs_to_intercept_pass`、`through_ball_rendezvous_is_reliably_caught`；必要时保留 AI 侧 lead 系数单独调 |
| 滚动段改后 600 帧总比分/射门数偏移 | 视为重新标定而非缺陷；用金样记录新基线，阈值测试按"区间"而非"精确值" |
| 高速子步拉高 CPU | 子步只在 `|v|·dt > 0.18` 触发（≥11 m/s），常态 1 步；无头实测 step 耗时 <+5% |
| `spin` 接入碰撞后出现"回旋球弹不出去"等怪异球 | 冲量模型加滑动/粘着判定；`ground_mu` 上限 0.45；先只在射门/长传的引出球上启用，普通短传 `spin≈0` 不受影响 |
