# KidBox 实况足球 3D（`examples/soccer`）

WE2002 风格原生 Rust 3D 11v11 实况足球，针对 RK3528（Mali-450 / Lima，OpenGL ES 2.0）深度优化，60 FPS 满帧运行。

## 核心特性

- **16 支经典 WE2002 国家队与明星队**：巴西、法国、阿根廷、意大利、英格兰、德国、西班牙、荷兰、葡萄牙、日本、韩国、中国（2002 经典阵容）、捷克、瑞典、世界明星队、欧洲明星队；含双色球衣防撞色、经典五色状态箭头与 6 大阵型。
- **WE2002 操作手感**：蓄力短传/直塞/挑传/长传/边路传中、支持 **传球模式切换（半自动默认 / 自动 / 手动）** 与实时目标预览环、力量槽射门/搓射/吊射/头球、二过一、铲球犯规、红黄牌、点球、任意球人墙、角球、界外球、球门球、精确越位判定。
- **3D 渲染与慢动作回放**：程序化 1024×1024 草坪与白线、双层观众看台、广告牌、四角泛光灯塔、22 名 **16 段多关节 3D FK 动态骨骼球员** 与裁判（含前倾冲刺、屈膝摆腿、屈肘摆臂、挥腿射门、贴地滑铲、飞身扑救）、波纹形变球网、300 帧慢动作进球回放、日/黄昏/夜光影切换、4 种转播视角。
- **完整赛事模式**：友谊赛、8 强国际杯淘汰赛（含加时与点球）、点球大战、**自动比赛（CPU vs CPU）**。
- **统一球体物理内核（`physics.rs`）**：`BallTuning` 集中全部系数；二次阻力 + **阻力危机 `C_d(v)`**（高速低阻、减速穿越临界区后阻力骤增）+ Magnus 旋转弧线 + 旋减 + 无旋高速球确定性侧向扰动（电梯球）+ 高速子步；传球/射门初速反推、落点预测与真实飞行**共用同一内核**，搓射会按旋转闭环瞄准；可切回旧参数做 A/B（`MatchConfig::legacy_ball_physics`）。
- **程序化球场音效**：PipeWire（`pw-play`）44.1kHz 立体声动态球迷环境音 + 踢球/门柱/球网/哨声/欢呼/嘘声。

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

说明：自动比赛沿用当前「友谊赛设置」里的球队、阵型、难度与时段；`--headless --auto` 默认 Professional 难度、4 分钟一场并让两队逐场轮换。需要对照旧球体物理时，可在代码里把 `MatchConfig::legacy_ball_physics` 置为 `true`（`BallTuning::legacy()` 与旧版逐位一致，`physics.rs` 有金样测试保证）。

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
