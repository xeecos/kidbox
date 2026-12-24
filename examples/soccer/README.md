# KidBox 实况足球 3D（`examples/soccer`）

WE2002 风格原生 Rust 3D 11v11 实况足球，针对 RK3528（Mali-450 / Lima，OpenGL ES 2.0）深度优化，60 FPS 满帧运行。

## 核心特性

- **16 支经典 WE2002 国家队与明星队**：巴西、法国、阿根廷、意大利、英格兰、德国、西班牙、荷兰、葡萄牙、日本、韩国、中国（2002 经典阵容）、捷克、瑞典、世界明星队、欧洲明星队；含双色球衣防撞色、经典五色状态箭头与 6 大阵型。
- **WE2002 操作手感**：蓄力短传/直塞/挑传/长传/边路传中、支持 **传球模式切换（半自动默认 / 自动 / 手动）** 与实时目标预览环、力量槽射门/搓射/吊射/头球（真实头球力量；**红色力量条过蓄力射高会越过横梁，满红大概率踢飞**）、二过一、铲球犯规、红黄牌、点球、任意球人墙、角球、界外球、球门球、精确越位判定。
- **3D 渲染、骨骼动作与慢动作回放**：程序化 2048×2048 草坪 + **1/4 细线（线宽 `8.5 cm`）解析抗锯齿白线**（SDF 覆盖率 + mipmap/三线性过滤，可选各向异性过滤）、场边广告牌、22 名 **双段脊柱（腰+胸+侧弯）+ 髋/肩多自由度 `yaw/roll/pitch` 3D FK 动态骨骼球员**，并具备**精确顶点级地面防穿模解算**（倒地扑救/起身/滑铲绝不嵌入草皮）；动作支持走路/慢跑/冲刺三档步态与加速驱动姿态、**三段式停球**（脚内侧/大腿/胸部缓冲）、**五类出脚风格**（短传/直塞/长传/射门/站立抢断）、**左右脚交替高低速带球**与 **C 型弧线门将飞身扑救/低姿屈膝缓冲起身**；波纹形变球网、300 帧慢动作进球回放、日/黄昏/夜光影切换、4 种转播视角（默认**标准视角 `CameraMode::Normal`**，支持 `Select` / `V` 切换）。
- **FIFA 真实规则与活体死球过渡**：两阶段死球（`FollowThrough → Ready`），界外球/角球/球门球/任意球/点球/越位均不瞬切镜头、不冻住球员，先延续惯性滚球、动作收尾、发球手慢跑与裁判冲刺跑位；支持**有利原则**（`2.4s` 失球吹回）、**DOGSO 直红/黄点降级与红牌慢步离场**、**动态 1–5 分钟伤停补时 + 末攻延后吹哨**、乌龙球标记、角球/球门球无越位、球门球对手退出禁区与角球对手退距 `≥9.15 m`；死球/中场/加时/终场均保持活体微动作与平滑镜头过渡。
- **完整赛事模式**：友谊赛、**五大联赛模式（2026-27 真实数据）**、8 强国际杯淘汰赛（含加时与点球）、点球大战、**自动比赛（CPU vs CPU）**。
- **门将抱球规则**：门将控住球（下蹲捡球 / 倒地抱球起身 / 站立抱球）期间，对方球员（含玩家当前操控的光标球员）会被**强制全速退出禁区**并从门将正前方让开，期间禁止抢断与铲抢；该规则优先于射门随摆（`Kicking`）、铲球滑行、踉跄、蓄力引腿等一切动作状态——立刻取消并剥离朝门将 / 朝球门方向的速度惯性，接球后任何阶段都不允许再向门将靠近；禁区或发球通道未清空时门将暂缓发球（最长等 1.75s 兜底），避免对手堵在门将面前发球。
- **本地录像（`record.rs`）**：F9 随时开始/停止（或 `--record <path>` 启动即录），把 3D 比赛画面 + HUD + 角标逐帧截取、纯 Rust JPEG 编码封装为 MJPEG AVI 落盘（含 `idx1` 索引，VLC/ffmpeg 可直接播放）；独立编码线程 + 有界丢帧队列不卡游戏，右上角显示 `● REC 时长 · 帧数`。
- **统一球体物理内核（`physics.rs`）**：`BallTuning` 集中全部系数；二次阻力 + **阻力危机 `C_d(v)`**（高速低阻、减速穿越临界区后阻力骤增）+ Magnus 旋转弧线 + 旋减 + 无旋高速球确定性侧向扰动（电梯球）+ 高速子步；**落地库仑摩擦冲量带自转耦合**（回旋球落地减速/倒转、上旋球落地前窜、侧旋在草皮上快速衰减）；**滚动锁定 `v=ω×r`**（自转与速度一致、草皮滚动阻力）；**击球纵向旋转**：挑射回旋、过蓄力附加下坠上旋、高球长传回旋；**门柱/横梁连续扫掠碰撞**（44 m/s 也不穿透）；传球/射门初速反推、落点预测与真实飞行**共用同一内核**，带旋射门闭环瞄准；可切回旧参数做 A/B（`MatchConfig::legacy_ball_physics`）。
- **球员动作与对抗（阶段 3）**：脚步相位按“前进距离 / 速度匹配步长”驱动（鞋底滑移约降 50%）；三段加速按 `burst_index` 分**爆发型 / 长距型**原型（不改极速上限）；无球贴身冲撞按 `mass_index` 做一维动量交换（轻者被顶开并踉跄，不改球权）；门将扑救预判改用同一物理内核（看得见弧线/上下旋）并带**读球误差旋钮**（`gk` 越低、难度越低、距离越远误判越大）。
- **战术 AI 调优**：防守分工不再往球边扎堆（协防退到球后 7.5m、封线离球 ≥6.5m、球周 6.5m 内的对手不另派人盯防、无球目标点与 6.5m 内队友互斥）；**每队任意时刻只派 1 名指定追球者**：松球由最近/最快的非门将球员追（不再有 1.10s 距离上限，球落在无人区也会有人上前），传球飞行中只设 1 名拦截者（无人可拦截才兜底 1 名主逼抢），松球/拦截不再与 Press 叠加，射门飞行中不派外场追球；前场射门机会每帧评估、禁区弧顶/禁区内半空位优先起脚、前场回传重罚并禁止无意义回敲；直塞更具侵略性：AI 提前 11m/3.8m 空间判定 + 加成 0.70~0.90；提前量 `3.2+13·power+0.3·接球前插速度`（约 7~14m），落点对原地接球人做 **≥1.08m 侧向避脚偏移**（不撞脚），到点仍保 4.8~9.5m/s 穿透防线，**接球人向落点前插 ≥70% 剩余距离迎球而不是在脚下等球**（自动比赛审计：直塞平均领先 7~9.6m、落点距接球人约 10m）；远距离长传进入传球效用并按目标距离反推力量；因此直塞、长传与射门显著增多。
- **射门精度与射高（不再指哪打哪）**：横向散布 `±((0.85+(1-acc)·5.0)·距离缩放 + 贴身压迫(≤1.15m) + 高速跑动(≤0.85m) + 红区加罚)`，纵向 `±((1-acc)·1.6·距离缩放 + 压迫 + 红区)`——22m 瞄死角普通射术(0.80) 约 9/24 偏出/打高、被贴身逼抢时散布再增 ~50%，顶级射术仍有 0.35m+ 可感误差（旧版误差小于门柱余量，几乎必中门框）。射高 `0.15+1.35·power+red^1.25·1.3`，HUD 从 0.82 起变红：0.88 基本在门框，0.95+ 开始打横梁/高出，满红条约 10/12 直接飞过横梁。
- **头球与半自动传球**：头球出球速度回归真实（`(8+8·power)·(0.85+0.28·header)` ≈ 7~19m/s，旧版最高 39m/s），目标高度压低贴近头球顶射；半自动传球在方向锥内无队友（如摇杆对着边线）时**兜底传给最近队友**，且摇杆与目标方向偏差越大越自动收敛为纯目标方向，不再把球直接传出边线。
- **球门网连续扫掠碰撞**：侧网/顶网/后网按帧内 `prev→cur` 线段求交（内外两侧都拦截），高速射门不会一帧穿过边网/顶网飞出，也不会从门侧外穿透侧网钻进网内。
- **程序化球场音效**：PipeWire（`pw-play`）44.1kHz 立体声动态球迷环境音 + 踢球/门柱/球网/哨声/欢呼/嘘声。

## 五大联赛模式（2026-27 真实数据）

整合 **2026-27 赛季五大联赛最新现实数据**（积分榜快照截至 2026-12-23，详见 [docs/LEAGUE_MODE.md](../../docs/LEAGUE_MODE.md)）：英超 / 西甲 / 意甲 / 德甲 / 法甲共 **96 家俱乐部**，每队 11 人首发的真实姓名、号码与能力来自 EA FC 26 数据，剩余 **1000 场真实赛程**来自 openfootball 2026-27 赛程库。

- **流程**：主菜单「联赛模式」→ 选择联赛 → 选择俱乐部（按现实积分榜排列，显示战绩与 ★评分）→ 联赛中心。
- **联赛中心**：左侧完整积分榜（欧冠区 / 降级区 / 玩家球队高亮），右侧玩家卡片、当前轮次真实对阵（玩家比赛高亮 + 日期）与操作菜单：**开始本轮比赛**（实踢 11v11，平局保留、无加时点球，终场自动回写并模拟同轮其余比赛）/ **模拟本轮**（CPU 完成整轮）/ 返回主菜单。赛季结束后结算冠军并展示最终积分榜与末轮赛果。
- **数据榜 / 赛季奖项**：联赛中心「数据榜」查看射手榜 TOP15 与助攻榜 TOP12（开局为 2026-12-23 现实榜单种子，CPU 模拟按位置/射术权重分配进球与助攻，玩家实踢由 `MatchSim.goals` 记到真实进球者名下并累加）；赛季结束后显示奖项条（冠军 / 金靴 / 助攻王），积分榜欧战区/降级区与冠军行带呼吸高亮动画。
- **多赛季**：赛季结束后联赛中心可选「开启下一赛季」——同级别联赛、积分与射手榜清零、按圆圈法重新生成主客场双循环赛程（`2027-28`、`2028-29` …；升降级待二线联赛数据）。
- **球队管理（阵型 / 首发 / 替补 / 技战术风格）**：每队 18 人比赛名单（11 首发 + 7 替补，真实球员）；联赛中心「球队管理」进入：`←→` 切换 6 种阵型（自动重排首发，门将固定 0 号位）与 4 种技战术风格（均衡 / 传控 / 高压逼抢 / 防守反击，决定心态与防线/压迫/宽度/冒险四滑块）；`×/Enter` 选中球员后移动到另一名球员再按确认即可交换（首发↔首发换位 / 首发↔替补对换 / 替补调序）；界面右下实时显示首发战力（进攻/防守，模拟 xG 换算）。变更立即生效并自动保存：实踢直接使用当前阵型、首发 11 人与风格预设；「模拟本轮」按首发/阵型/风格换算攻防评分并从当前首发记进球/助攻。
- **多存档槽（自动保存）**：默认 3 个存档槽 `league_save.txt / league_save_2.txt / league_save_3.txt`（目录 `$KIDBOX_SOCCER_DATA_DIR` → `$HOME/kidbox_data/soccer` → `./kidbox_data/soccer`，`--league-save <path>` 覆盖为单槽）。进入「联赛模式」先到存档槽界面：`×/Enter` 读取已有存档或在空槽开始新联赛，`□` 连续按两次删除该槽存档；每轮结算/开启新赛季/球队管理变更后自动写盘（`KBSL4` 文本格式，兼容读取 `KBSL3` / `KBSL2` / `KBSL1` 旧档，损坏档按空槽忽略）。
- **真实数据与引擎**：`crates/football-core/src/league_data.rs`（自动生成：96 家俱乐部 `TeamDef`、积分榜种子、真实剩余赛程）；`crates/football-core/src/league.rs`（`LeagueState` 积分榜/赛程/主客场录入/泊松模拟/整季结算）；`team_def(idx)` 统一解析 16 支国家队与 96 家俱乐部。数据更新脚本：`tools/league_data/build_league_data.py`。
- **直接进入联赛界面（演示 / 冒烟）**：

```bash
# 直接进入英超联赛中心（默认选中第 1 支球队，可用 --league-club 0..19 指定）
soccer --league pl
# 预览三个新界面
soccer --league ll --league-screen select
soccer --league ll --league-screen clubs --league-club 3
soccer --league pl --league-club 19 --league-screen hub
soccer --league pl --league-club 0 --league-screen stats        # 数据榜（进行中）
soccer --league pl --league-club 0 --league-screen team         # 球队管理（阵型/首发/替补/风格）
soccer --league-screen slots                                   # 3 个存档槽
soccer --league pl --league-club 0 --league-screen stats --league-sim 22   # 赛季结束奖项条
# 用固定种子快进 22 轮，预览赛季结束/冠军画面（可继续选择「开启下一赛季」）
soccer --league pl --league-club 0 --league-sim 22
```

## 纯 Rust 神经策略（6 套 `.kbm` 权重包，默认启用 + 分配置持续自学习）

客户端已默认内嵌 **6 套轻量化 `.kbm` 难度/风格权重包**（总包 **`1.94 MB`**，单模型 `140–369 KB`，涵盖 4 档难度 × 5 种流派，兼容 `DeepSets` 与 `AttnGru` 两种架构，并映射 16 支经典球队），经 `crates/football-ai-runtime`（纯 Rust、零 C++ 依赖）在本地 10 Hz 批量推理：

- **默认启用与战术护栏**：无参数启动即生效（若本地存在对应配置的 `evolved_<profile_id>.kbm` 则优先自动加载）；人机对战时玩家操控主队、神经 AI 接管客队外场；自动比赛与标题演示由神经 AI 接管双方外场（门将始终走规则 AI）。默认开启**战术动作掩码**与软 **`TeamBlock` 阵型间距护栏**，避免无球全员扎堆抢球。
- **分配置持续自学习（中场 + 终场）**：每场真实比赛及自动比赛在**中场和终场**于后台线程独立触发 PPO-Clipped 微调（经验池上限 `8192`、22 名球员独立回报链、安全门禁校验后原子写入 `evolved_<profile_id>.kbm` 与 `evolution.log`）；自动比赛默认启用**双队后台 `sep-CMA-ES` 局内自适应**（单指令 `AtomicU64` 无锁双缓冲发布），标题背景演示不触发落盘。
  - 默认持久化目录：`$KIDBOX_SOCCER_DATA_DIR/models/` → `$HOME/kidbox_data/soccer/models/` → `./kidbox_data/soccer/models/`（按 `evolved_<profile_id>.kbm` 分配置隔离）。
- **可选开关**：
  - `--ai-roster <auto|id>`：选择内置权重包自动匹配或指定配置 ID。
  - `--ai-teammates`：人机对战下让己方非光标队友也由神经策略配合战术指令接管。
  - `--ai-scripted`（或 `--no-neural`）：禁用默认内嵌神经 AI，回退经典规则 AI。
  - `--no-self-learn`：关闭局间端侧自学习；`--self-learn`：在 `--headless --auto` 下启用同步自学习验证。
  - `--no-cmaes` / `--cmaes`：在 GUI 下关闭 / 在 `--headless` 下启用后台 `sep-CMA-ES` 自适应演化。
  - `--evolved-path <path>`：手动指定单文件 `evolved.kbm` 路径（覆盖默认按配置分目录）。
  - `--ai-model` / `--ai-model-away`：手动指定主队/客队 `.kbm` 权重（覆盖默认权重包）。

```bash
# 无头验证：连续比赛 + 局间同步自学习落盘
soccer --headless 22000 --auto --match-mins 1.0 --self-learn --evolved-path evolved_test.kbm --seed 13

# 3v3 小场：主队神经策略（m2_3v3）对抗客队脚本 AI（无头验证）
soccer --headless 7200 --auto --scenario 3v3 --ai-model examples/soccer/assets/models/m2_3v3.kbm --match-mins 2 --seed 4242
# → 2-1 胜；射门 3-4、射正 3-4；906 次决策 avg 19.1 µs / max 55.1 µs

# 3v3 双方神经自博弈
soccer --headless 15000 --auto --scenario 3v3 \
  --ai-model examples/soccer/assets/models/m2_3v3.kbm \
  --ai-model-away examples/soccer/assets/models/m2_3v3.kbm --match-mins 3 --seed 77777
# → 1-1；射门 6-5、射正 5-5；2075 次决策 avg 39.1 µs

# 图形界面自动比赛 + 录像（玩家操控主队时仅客队神经模型生效）
soccer --auto --scenario 3v3 --ai-model examples/soccer/assets/models/m2_3v3.kbm \
  --ai-model-away examples/soccer/assets/models/m2_3v3.kbm --record neural.avi --record-seconds 20
```

- 决策节奏与训练一致（每 `decision_interval`=6 帧 = 10 Hz），动作编码 `[kind, move_dir, flags, param]` 与训练端逐字节一致；`assets/models/` 保留 `m2_11v11.kbm`、`m2_1v0.kbm`、`m2_2v1.kbm`、`m2_3v3.kbm`（各 35,774 参数 / 140.5 KB）。
- 可用 `--scenario 1v0|2v1|2v2|3v3|5v5|11v11` 选择小场场景（默认 11v11）。
- `--headless` 结束会打印 `[soccer] 纯 Rust 神经推理统计: home=... away=... gen=... learned_matches=... decisions=... avg=...us max=...us`。

## 操作

| 按键（键盘 / 手柄） | 功能 |
|---|---|
| 方向键 / 左摇杆 | 移动 / 瞄准 / 菜单导航 |
| `Z` / 空格 / `×`（南） | 短传 / 防守按住自动逼抢抢断 / 确认 |
| `X` / `○`（东） | 长传 / 传中（双击低平传中）/ 防守铲球 / 返回 |
| `A` / `□`（北） | 射门 / 头球 / 防守按住第二协防 |
| `S` / `△`（西） | 直塞身后球（`L1+△` 挑传）· 守门员全自动出击分球 |
| `Q` / `L1` | 切人 / `L1+×` 二过一 / `L1+□` 吊射 |
| `E` / `Shift` / `R1` | 冲刺（双击趟球突破） |
| `W` / `L2` | 切换攻守心态 |
| `R` / `R2` | 精密盘带 / 点按踩单车 / `R2+□` 弧线搓射 |
| `Enter` / `Start` | 暂停 / 跳过回放 |
| `Backspace` / `V` / `Select` | 切换 4 种视角（默认标准视角） |
| `1/2/3/4` / `L2+△×□○` / 右摇杆轻拨 | 战术微指令（前插 / 回撤 / 逼抢 / 要球） |
| `5/6/7/8` / 暂停菜单 | 调整四维战术滑块 |
| 自动比赛中 `L1` / `R1`（`Q` / `E`） | 减速 / 加速倍速（`1× / 2× / 4× / 8× / 16× / 32×`，默认 `4×`） |
| `Esc` / 右键 / `F3` | 退出回 KidBox / 切换 FPS OSD |
| `F9` | 开始 / 停止本地录像（MJPEG AVI，默认存 `~/kidbox_data/soccer/records/soccer_<时间戳>.avi`，可用 `KIDBOX_SOCCER_RECORD_DIR` 改目录） |

## 自动比赛（CPU vs CPU）与命令行

用于演示、自学习进化与整机验证：双方球队均由 AI 自主比赛（默认职业级多流派并跨 16 队轮换），中场与终场自动触发分配置自学习，终场显示技术统计后自动开下一场（`×` / `Start` 可立即开下一场，`Start` 暂停，`Esc` 回主菜单）。自动比赛中可用 **`R1`/`E` 加速、`L1`/`Q` 减速**，支持 **`1× / 2× / 4× / 8× / 16× / 32×`**（默认 **`4×`**，也可用 `--auto-speed <倍速>` 指定；`≥4×` 自动跳过进球回放，`≥8×` 仅保留关键音效）。

```bash
# 标题菜单第 4 项「自动比赛 CPU vs CPU」
# 或直接启动：图形界面自动连播（默认 4× 倍速，可指定 --auto-speed 16）
soccer --auto --auto-speed 4

# 无头整机验证：自动踢满并连跑多场，每场完场打印比分/射门/传球/铲球/犯规/角球/越位/黄牌/控球率，
# 结束时输出汇总（完场数、总进球、场均进球与射门）；任何 NaN/Inf 直接报错退出
soccer --headless 40000 --auto
```

说明：自动比赛沿用当前「友谊赛设置」里的球队、阵型、难度与时段；`--headless --auto` 默认 Professional 难度、4 分钟一场并让两队逐场轮换。`--seed <整数>` 指定首场模拟随机种子、`--difficulty <beginner|amateur|professional|top>` 覆盖 AI 难度，图形界面与 `--headless` 共用同一模拟，可先在无头模式下用同样的 `--seed/--difficulty/--match-mins` 预览结果再录视频。需要对照旧球体物理时，可在代码里把 `MatchConfig::legacy_ball_physics` 置为 `true`（`BallTuning::legacy()` 与旧版逐位一致，`physics.rs` 有金样测试保证）。

## 本地录像（MJPEG AVI）

```bash
# 录一段自动比赛短片：录满 20 秒自动停录并退出
soccer --auto --match-mins 0.25 --record demo.avi --record-seconds 20

# 录完整一场：--quit-after-match 在首次终场统计停留约 4 秒后退出（不自动开下一场），
# --record-seconds 只是安全上限；配合 --seed/--difficulty 可复现同一场比赛
soccer --auto --seed 13 --match-mins 3.0 --difficulty amateur --record full_match.avi --quit-after-match --record-seconds 330

# 可选参数：--record-fps <1-60>（默认 30）、--record-width <px|0>（默认 960，0=窗口原生分辨率）、
#           --seed <整数>（首场种子）、--difficulty <beginner|amateur|professional|top>、--window <宽>x<高>
# 图形界面里也可随时按 F9 开始/停止，默认保存到 ~/kidbox_data/soccer/records/
```

- 编码：每帧经 egui/eframe 整窗截图（glow 后端读回帧缓冲，含 3D 场景、HUD、REC 角标）→ 后台线程 `image` 纯 Rust JPEG 编码（超宽画面先 `thumbnail` 快速等比缩放）→ 自写 RIFF AVI 1.0（单 `vids` 流、fourcc `MJPG`、`idx1` 索引）。
- 不依赖 ffmpeg / C++ 库，桌面与 RK3528 通用；`--record` 必须走图形界面，`--headless` 不能录像。
- 转 H.264 MP4（体积约缩小 10 倍）：`ffmpeg -i full_match.avi -c:v libx264 -crf 23 -preset veryfast -pix_fmt yuv420p full_match.mp4`。
- 慢机器渲染帧率低于目标视频帧率时，编码线程按采集时间戳把画面铺到固定 fps 时间线（补重复帧，单帧最多铺 1 秒），成片时长与真实时间一致；采集快于目标帧率则跳过冗余帧，编码队列满时丢新帧并计入“丢 N 帧”，不阻塞比赛。
- 桌面窗口默认 1280×720，可用 `--window <宽>x<高>`（如 `960x540`）调整；`--record-width` 只影响输出缩放。

## 构建与部署

```bash
# WSL 运行单元测试与无头模拟自检
export PATH="$HOME/.cargo/bin:$PATH"
cd /mnt/d/Projects/kidbox
CARGO_TARGET_DIR=$HOME/kidbox-target cargo test -p kidbox-soccer --target x86_64-unknown-linux-gnu

# 交叉编译 RK3528 aarch64 release
CARGO_TARGET_DIR=$HOME/kidbox-target cargo build -p kidbox-soccer --release --target aarch64-unknown-linux-gnu
cp $HOME/kidbox-target/aarch64-unknown-linux-gnu/release/soccer examples/soccer/bin/soccer

# 推送至 KidBox 设备
~/kidbox-target/x86_64-unknown-linux-gnu/debug/boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs
```
