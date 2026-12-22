# KidBox 实况足球 3D（`examples/soccer`）

WE2002 风格原生 Rust 3D 11v11 实况足球，针对 RK3528（Mali-450 / Lima，OpenGL ES 2.0）深度优化，60 FPS 满帧运行。

## 核心特性

- **16 支经典 WE2002 国家队与明星队**：巴西、法国、阿根廷、意大利、英格兰、德国、西班牙、荷兰、葡萄牙、日本、韩国、中国（2002 经典阵容）、捷克、瑞典、世界明星队、欧洲明星队；含双色球衣防撞色、经典五色状态箭头与 6 大阵型。
- **WE2002 操作手感**：蓄力短传/直塞/挑传/长传/边路传中、支持 **传球模式切换（半自动默认 / 自动 / 手动）** 与实时目标预览环、力量槽射门/搓射/吊射/头球（真实头球力量；**红色力量条过蓄力射高会越过横梁，满红大概率踢飞**）、二过一、铲球犯规、红黄牌、点球、任意球人墙、角球、界外球、球门球、精确越位判定。
- **3D 渲染与慢动作回放**：程序化 2048×2048 草坪 + **解析抗锯齿白线**（SDF 覆盖率 + mipmap/三线性过滤，可选各向异性过滤，彻底消除白线锯齿）、场边广告牌、22 名 **16 段多关节 3D FK 动态骨骼球员**（含 **走路/慢跑/冲刺三档步态**：走路直立小步小幅摆臂、慢跑中等前倾屈肘、冲刺大前倾高抬腿大摆臂，加速蹬地时切入更前倾、高抬腿、猛摆臂的加速跑姿态；挥腿射门、贴地滑铲、飞身扑救）、波纹形变球网、300 帧慢动作进球回放、日/黄昏/夜光影切换、4 种转播视角；已移除观众看台/雨棚/泛光灯塔与裁判渲染。
- **完整赛事模式**：友谊赛、8 强国际杯淘汰赛（含加时与点球）、点球大战、**自动比赛（CPU vs CPU）**。
- **门将抱球规则**：门将控住球（下蹲捡球 / 倒地抱球起身 / 站立抱球）期间，对方球员（含玩家当前操控的光标球员）会被**强制全速退出禁区**并从门将正前方让开，期间禁止抢断与铲抢；该规则优先于射门随摆（`Kicking`）、铲球滑行、踉跄、蓄力引腿等一切动作状态——立刻取消并剥离朝门将 / 朝球门方向的速度惯性，接球后任何阶段都不允许再向门将靠近；禁区或发球通道未清空时门将暂缓发球（最长等 1.75s 兜底），避免对手堵在门将面前发球。
- **本地录像（`record.rs`）**：F9 随时开始/停止（或 `--record <path>` 启动即录），把 3D 比赛画面 + HUD + 角标逐帧截取、纯 Rust JPEG 编码封装为 MJPEG AVI 落盘（含 `idx1` 索引，VLC/ffmpeg 可直接播放）；独立编码线程 + 有界丢帧队列不卡游戏，右上角显示 `● REC 时长 · 帧数`。
- **统一球体物理内核（`physics.rs`）**：`BallTuning` 集中全部系数；二次阻力 + **阻力危机 `C_d(v)`**（高速低阻、减速穿越临界区后阻力骤增）+ Magnus 旋转弧线 + 旋减 + 无旋高速球确定性侧向扰动（电梯球）+ 高速子步；**落地库仑摩擦冲量带自转耦合**（回旋球落地减速/倒转、上旋球落地前窜、侧旋在草皮上快速衰减）；**滚动锁定 `v=ω×r`**（自转与速度一致、草皮滚动阻力）；**击球纵向旋转**：挑射回旋、过蓄力附加下坠上旋、高球长传回旋；**门柱/横梁连续扫掠碰撞**（44 m/s 也不穿透）；传球/射门初速反推、落点预测与真实飞行**共用同一内核**，带旋射门闭环瞄准；可切回旧参数做 A/B（`MatchConfig::legacy_ball_physics`）。
- **球员动作与对抗（阶段 3）**：脚步相位按“前进距离 / 速度匹配步长”驱动（鞋底滑移约降 50%）；三段加速按 `burst_index` 分**爆发型 / 长距型**原型（不改极速上限）；无球贴身冲撞按 `mass_index` 做一维动量交换（轻者被顶开并踉跄，不改球权）；门将扑救预判改用同一物理内核（看得见弧线/上下旋）并带**读球误差旋钮**（`gk` 越低、难度越低、距离越远误判越大）。
- **战术 AI 调优**：防守分工不再往球边扎堆（协防退到球后 7.5m、封线离球 ≥6.5m、球周 6.5m 内的对手不另派人盯防、无球目标点与 6.5m 内队友互斥）；**每队任意时刻只派 1 名指定追球者**：松球由最近/最快的非门将球员追（不再有 1.10s 距离上限，球落在无人区也会有人上前），传球飞行中只设 1 名拦截者（无人可拦截才兜底 1 名主逼抢），松球/拦截不再与 Press 叠加，射门飞行中不派外场追球；前场射门机会每帧评估、禁区弧顶/禁区内半空位优先起脚、前场回传重罚并禁止无意义回敲；直塞更具侵略性：AI 提前 11m/3.8m 空间判定 + 加成 0.70~0.90；提前量 `3.2+13·power+0.3·接球前插速度`（约 7~14m），落点对原地接球人做 **≥1.08m 侧向避脚偏移**（不撞脚），到点仍保 4.8~9.5m/s 穿透防线，**接球人向落点前插 ≥70% 剩余距离迎球而不是在脚下等球**（自动比赛审计：直塞平均领先 7~9.6m、落点距接球人约 10m）；远距离长传进入传球效用并按目标距离反推力量；因此直塞、长传与射门显著增多。
- **射门精度与射高（不再指哪打哪）**：横向散布 `±((0.85+(1-acc)·5.0)·距离缩放 + 贴身压迫(≤1.15m) + 高速跑动(≤0.85m) + 红区加罚)`，纵向 `±((1-acc)·1.6·距离缩放 + 压迫 + 红区)`——22m 瞄死角普通射术(0.80) 约 9/24 偏出/打高、被贴身逼抢时散布再增 ~50%，顶级射术仍有 0.35m+ 可感误差（旧版误差小于门柱余量，几乎必中门框）。射高 `0.15+1.35·power+red^1.25·1.3`，HUD 从 0.82 起变红：0.88 基本在门框，0.95+ 开始打横梁/高出，满红条约 10/12 直接飞过横梁。
- **头球与半自动传球**：头球出球速度回归真实（`(8+8·power)·(0.85+0.28·header)` ≈ 7~19m/s，旧版最高 39m/s），目标高度压低贴近头球顶射；半自动传球在方向锥内无队友（如摇杆对着边线）时**兜底传给最近队友**，且摇杆与目标方向偏差越大越自动收敛为纯目标方向，不再把球直接传出边线。
- **球门网连续扫掠碰撞**：侧网/顶网/后网按帧内 `prev→cur` 线段求交（内外两侧都拦截），高速射门不会一帧穿过边网/顶网飞出，也不会从门侧外穿透侧网钻进网内。
- **程序化球场音效**：PipeWire（`pw-play`）44.1kHz 立体声动态球迷环境音 + 踢球/门柱/球网/哨声/欢呼/嘘声。

## 纯 Rust 神经策略（`.kbm`，M2.4）

`--ai-model` / `--ai-model-away` 可加载由 `training/export/export_kbm.py` 导出的 `.kbm` 权重，经 `crates/football-ai-runtime`（纯 Rust、零 C++ 依赖）在本地 10 Hz 批量推理，接管指定队伍的外场球员（门将始终走规则 AI）。

```bash
# 3v3 小场：主队神经策略（m2_3v3）对抗客队脚本 AI（无头验证）
soccer --headless 7200 --auto --scenario 3v3 --ai-model examples/soccer/assets/models/m2_3v3.kbm --match-mins 2 --seed 4242
# → 2-1 胜；射门 3-4、射正 3-4；906 次决策 avg 19.1 µs / max 55.1 µs

# 3v3 双方神经自博弈
soccer --headless 15000 --auto --scenario 3v3 \
  --ai-model examples/soccer/assets/models/m2_3v3.kbm \
  --ai-model-away examples/soccer/assets/models/m2_3v3.kbm --match-mins 3 --seed 77777
# → 1-1；射门 6-5、射正 5-5；2075 次决策 avg 39.1 µs

# 图形界面自动比赛 + 录像（玩家操控主队时仅 --ai-model-away 生效）
soccer --auto --scenario 3v3 --ai-model examples/soccer/assets/models/m2_3v3.kbm \
  --ai-model-away examples/soccer/assets/models/m2_3v3.kbm --record neural.avi --record-seconds 20
```

- 决策节奏与训练一致（每 `decision_interval`=6 帧 = 10 Hz），动作编码 `[kind, move_dir, flags, param]` 与训练端逐字节一致；`m2_1v0/m2_2v1/m2_3v3` 为 M2.3 课程权重（各 35,774 参数 / 140.5 KB）。
- 可用 `--scenario 1v0|2v1|2v2|3v3|5v5|11v11` 选择小场场景（默认 11v11）；`m2_3v3` 面向 3v3 前场压缩训练，11v11 下仅验证接入稳定性，完整 11v11 泛化在 M3。
- `--headless` 结束会打印 `[soccer] 纯 Rust 神经推理统计: home=... away=... decisions=... avg=...us max=...us`。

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
| `Backspace` / `V` / `Select` | 切换视角 |
| `Esc` / 右键 / `F3` | 退出回 KidBox / 切换 FPS OSD |
| `F9` | 开始 / 停止本地录像（MJPEG AVI，默认存 `~/kidbox_data/soccer/records/soccer_<时间戳>.avi`，可用 `KIDBOX_SOCCER_RECORD_DIR` 改目录） |

## 自动比赛（CPU vs CPU）与命令行

用于演示与整机验证：双方球队均由 AI 自主比赛，半场 / 加时休息按计时自动推进，终场显示技术统计后 8 秒自动开下一场（`×` / `Start` 可立即开下一场，`Start` 暂停，`Esc` 回主菜单）。

```bash
# 标题菜单第 4 项「自动比赛 CPU vs CPU」
# 或直接启动：图形界面自动连播
soccer --auto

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
