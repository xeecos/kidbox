# kidbox 项目结构文档

> 生成日期：2026-12-21 · 依据仓库当前工作区源码（基线 HEAD `8538fa1` + 未提交的 `docs/`、`physics.rs` 与 auto-play 改动；未跟踪的 `.workbuddy/`、`ballsim_tmp.py`）
> 统计口径：`wc -l` 行数；测试数为源码中 `#[test]` 标注的单元测试。

## 1. 项目定位

**KidBox** 是一个面向儿童的编程学习主机生态（目标硬件 **RK3528 / W132D 电视棒**，四核 A53 + Mali-450，仅 OpenGL ES 2.0），由三部分组成：

| 组成 | 说明 |
|---|---|
| **kidbox-host** | 主机端桌面（掌机式启动器）：应用仓库、子进程监管、音量/WiFi/蓝牙/系统信息、局域网 HTTP + WebSocket + mDNS 服务 |
| **boxctl** | PC 开发端 CLI：mDNS 发现主机、打包热部署 `.tar.gz`、Cargo Runner、实时日志 |
| **examples/** | 5 个示例/原生应用：`soccer`（WE2002 风格 3D 足球，1.7 万行）、`planet3d`（3D 星球）、`ps1`（PS1 模拟器前端，核心 vendored 自 PSoXide）、`hello-py`（Python 测试应用）、`cargo-runner-config.toml` 模板 |

统一技术底座：**纯 Rust + eframe/egui 0.38（glow 后端，强制 GLES2/GLSL ES 1.00）+ gilrs 手柄 + PipeWire(`pw-play`) 音频**；桌面（Windows/macOS/Linux x86_64）与板端（Linux aarch64）同一套代码，硬件能力缺失时优雅降级。

- 许可证：根目录 MIT；`examples/ps1` 链接 GPL-2.0-or-later 的 PSoXide 核心，整体按 GPL-2.0-or-later 分发（见 `vendor/psoxide/LICENSE`）。
- 根 `README.md` 目前仅 `# kidbox`（8 字节），尚无总体说明。

---

## 2. 目录总览

```text
kidbox/
├── Cargo.toml                  # workspace 根：5 个成员 + release 优化配置
├── Cargo.lock
├── LICENSE                     # MIT
├── README.md                   # 仅标题占位
├── ballsim_tmp.py              # 未跟踪：长传抛物线调参草稿脚本
├── .cargo/config.toml          # aarch64 交叉编译：libudev pkg-config 环境
├── .gitignore                  # 忽略 target/ bin/ games/ .ui-shots/ kidbox_data/ 等
├── .ui-shots/                  # 143 张 UI 验证截图（本地生成，已忽略）
├── .workbuddy/                 # 工作区记忆（已忽略）
├── crates/
│   ├── kidbox-host/            # 主机端（14 文件，11,371 行，37 测试）
│   │   ├── Cargo.toml
│   │   └── src/{main,apps,config,supervisor,server,hotkey,input,audio,
│   │            theme,ui,settings,wifi,bluetooth,sysmon}.rs
│   └── boxctl/                 # 开发端 CLI（4 文件，1,633 行，6 测试）
│       ├── Cargo.toml
│       └── src/{main,client,discover,pack}.rs
├── examples/
│   ├── cargo-runner-config.toml        # 复制到项目 .cargo/config.toml 的模板
│   ├── hello-py/                       # Python 测试应用（47 行）
│   │   ├── main.py
│   │   └── manifest.toml
│   ├── planet3d/                       # 3D 星球（1,316 行）
│   │   ├── Cargo.toml / manifest.toml / icon.png
│   │   ├── src/main.rs
│   │   └── bin/planet3d                # 构建产物（已忽略，5.4 MB）
│   ├── ps1/                            # PS1 模拟器前端（2,430 行，1 测试）
│   │   ├── Cargo.toml / manifest.toml / icon.png / README.md
│   │   ├── src/{main,emu,input,audio}.rs
│   │   ├── bin/ps1                     # 构建产物（已忽略）
│   │   └── games/                      # 测试镜像/自制程序（454 MB，已忽略）
│   │       ├── game-pong.exe / hello-audio.exe / showcase-3d.exe
│   │       └── we2002/{BIOS.BIN, we2002.bin, we2002.cue}
│   └── soccer/                         # WE2002 风格 3D 足球（21,342 行，96 测试）
│       ├── Cargo.toml / manifest.toml / icon.png / README.md
│       ├── src/{main,sim,ai,renderer,teams,hud,input,audio,math,physics,record}.rs
│       └── bin/soccer                  # 构建产物（已忽略，7.1 MB）
└── vendor/psoxide/             # 移植的 PSoXide 无头核心（194 MB，不在 workspace）
    ├── crates/{psx-hw, psx-iso, psx-trace}
    ├── emu/crates/{emulator-core, psoxide-jit, psoxide-settings}
    ├── sdk/ · Cargo.lock · LICENSE
```

### 2.1 代码规模一览

| 单元 | 文件数 | 行数 | 单元测试 | 入口 |
|---|---:|---:|---:|---|
| `crates/kidbox-host` | 14 | 11,371 | 37 | `kidbox-host` 二进制 |
| `crates/boxctl` | 4 | 1,633 | 6 | `boxctl` 二进制 |
| `examples/soccer` | 11 | 21,342 | 96 | `soccer` |
| `examples/ps1` | 4 (+前端) | 2,430 | 1 | `ps1` |
| `examples/planet3d` | 1 | 1,316 | 0 | `planet3d` |
| `examples/hello-py` | 1 | 47 | — | `main.py`（python3） |
| **Rust 合计** | 34 | **38,092** | **140** | — |

---

## 3. 运行时架构

```text
┌──────────────────────── PC / 开发机 ────────────────────────┐
│  boxctl scan / push / run-bin / stop / logs                 │
│    ├─ mDNS 浏览 _kidbox._tcp.local.（3s）                   │
│    ├─ pack：目录/二进制 → 内存 .tar.gz（含 manifest.toml）  │
│    └─ HTTP POST /api/deploy、WS /api/logs                   │
└───────────────┬─────────────────────────────────────────────┘
                │ 局域网 HTTP(8765) + WebSocket + mDNS
┌───────────────▼────────────── RK3528 / W132D（Linux aarch64）──────────────┐
│ kidbox-host 进程                                                           │
│  ├─ 主线程：eframe/egui 桌面 UI（卡片网格/音量/设置/弹窗）                 │
│  ├─ Tokio 主运行时（2 worker，kidbox-core）：Supervisor 进程监管          │
│  ├─ 独立 OS 线程 + Tokio：Axum 服务（/api/* + WS 日志）+ mDNS 广播         │
│  ├─ 后台线程：evdev 硬件热键（Select+Start / Super+Esc 长按 1.5s 强杀）    │
│  └─ 输入线程：gilrs 手柄 → NavAction；UI 内键盘轮询                       │
│        │ spawn 子进程（process_group(0)），按 runtime 选择命令             │
│        ▼                                                                   │
│  <data_dir>/apps/<app_id>/<entry>                                         │
│    ├─ native：soccer / ps1 / planet3d                                     │
│    ├─ python：python3 main.py（hello-py）                                 │
│    └─ lua：lua <entry>                                                    │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 主机启动流程（`kidbox-host/src/main.rs`）

1. `Config::parse_env()` 解析参数（`--data-dir` 默认 `./kidbox_data`；`--port` 默认 8765；`--device-name`；`--font`；`--gles2`；`-h/--help`）。
2. 创建数据目录 → 启动 2 worker 的 Tokio 运行时（线程名 `kidbox-core`）。
3. `AppRepository::new(data_dir)` + `Supervisor::new(repo)`。
4. `hotkey::spawn_hotkey_listener(supervisor)`（Linux `evdev` 扫描 `/dev/input/event*`；非 Linux 空实现）。
5. `server::spawn_server_thread(cfg, repo, supervisor)`（独立 OS 线程内跑 Tokio：mDNS + Axum）。
6. 渲染约束：`linux + aarch64`（RK3528）或 `--gles2`/`KIDBOX_GLES2=1` → 强制 `ShaderVersion::Es100`；RK3528 全屏，桌面 1280×720 窗口（最小 960×540）。
7. `theme::install(ctx, font)` 安装儿童友好主题与中文字体（候选：`--font` > `<data_dir>/font.ttf`，缺失回退内置字体并打日志）。
8. `eframe::run_native` 启动 `ui::KidBoxApp`；退出后 `supervisor.shutdown()` 清理子进程（进程组 SIGTERM → 2s 后 SIGKILL）。

### 3.2 应用生命周期与状态机

- `RuntimeState`：`Idle` / `Running(app_id)` / `Crashed { app_id, exit_code, tail_logs }`（崩溃保留最近 50 行日志；广播通道保留 512 条；内存最近 300 条）。
- 应用运行期间主窗口隐藏且停止主动重绘，由 Supervisor 的 `WakeCallback`（`request_repaint`）唤醒。
- `Supervisor::start_app`：校验应用 → 停当前应用 → 按 `RuntimeKind` 启动（工作目录 = 应用目录）；异步逐行泵送 stdout/stderr → `LogEvent`（同时进 `broadcast` 与最近缓冲）。
- 非 Unix 平台降级为 `child.kill()`，保证桌面调试可用。

### 3.3 局域网 API（`server.rs`，Axum 0.8）

| 方法与路径 | 作用 |
|---|---|
| `GET /api/info` | 设备名、局域网 IP、运行状态、内存信息 |
| `GET /api/apps` | 已安装应用列表 |
| `GET /api/apps/{id}/icon` | 应用封面字节（按文件类型返回 MIME） |
| `POST /api/deploy?auto_launch=` | 上传 `.tar.gz` 安装（可选自动停旧启新） |
| `POST /api/apps/{id}/launch` | 启动应用 |
| `POST /api/apps/stop` | 停止当前应用，回桌面 |
| `DELETE /api/apps/{id}` | 卸载应用 |
| `GET /api/logs`（WebSocket） | 实时推送 `LogEvent` JSON（先补发最近 20 条） |

- 错误统一 `{ "ok": false, "error": "..." }`（4xx/5xx）。
- mDNS 服务类型 `_kidbox._tcp.local.`，TXT 记录 `device/version/port/api/os`。

### 3.4 数据目录与 manifest

```text
<data_dir>/                        # 默认 ./kidbox_data，板端 /home/indream/kidbox_data
├── font.ttf                       # 可选：主机中文字体
├── apps/<app_id>/                 # 已安装应用（manifest.toml + entry + icon.png ...）
├── tmp/                           # 解压与备份暂存（与 apps 同文件系统，保证 rename 原子）
└── ps1/                           # PS1 应用用户目录：镜像、BIOS.BIN、memcard1.mcd、font.ttf
```

`manifest.toml`（`AppManifest`，上限 256 KiB）：

```toml
id = "soccer"                # [a-z0-9-_] 合法 ID；解压安装时缺省取唯一顶层目录名
name = "实况足球 3D"
version = "1.0.0"            # 缺省 "0.1.0"
description = "..."
author = "KidBox"
runtime = "native"           # native | python | lua
entry = "bin/soccer"         # 相对路径，必须存在；native 自动补 +x
icon = "icon.png"            # 可选
```

安全约束（`apps.rs::extract_tar_gz_safely` + `validate_rel_path`/`safe_join`）：拒绝路径穿越、绝对路径、符号链接条目；解压后审计整棵目录树。

---

## 4. 各 crate / 模块详解

### 4.1 `crates/kidbox-host`（主机端桌面，11,371 行）

| 文件 | 行数 | 职责与要点 |
|---|---:|---|
| `main.rs` | 165 | 入口：参数解析 → 运行时 → Supervisor → 热键 → 服务线程 → eframe；RK3528 判定、字体候选解析 |
| `config.rs` | 258 | 手写 CLI 解析（不引入 clap）：`--data-dir/--port/--device-name/--font/--gles2/-h`；`ParseOutcome::{Run,Help}` |
| `apps.rs` | 842 | 应用仓库：扫描/校验 manifest、读取封面、`install_from_tar_gz`（安全解压+审计）、`remove_app`、`resolve_app`；6 测试 |
| `supervisor.rs` | 662 | 子进程守护：状态机、进程组信号、日志泵与广播、`start_app/stop_current/trigger_*/shutdown`、`WakeCallback` |
| `server.rs` | 582 | Axum 路由与处理函数、WS 日志、mDNS 注册、本机 IP 探测、内存读取 |
| `ui.rs` | 2,212 | egui 掌机桌面：顶部状态栏（Logo/手柄数/时间/音量/设置）、自适应卡片网格、选中放大与焦点描边、音量面板、崩溃弹窗、卸载确认、操作提示条 |
| `settings.rs` | 2,852 | 设置页：WiFi 网络 / 蓝牙设备 / 系统信息三 Tab；屏幕键盘密码输入、确认弹窗、焦点管理（体量最大） |
| `wifi.rs` | 969 | WiFi 后端：`wpa_cli` 扫描/连接/断开/保存网络；PBKDF2-HMAC-SHA1 生成 PSK；后台线程 + `WifiEvent`；9 测试 |
| `bluetooth.rs` | 814 | 蓝牙后端：`bluetoothctl` 状态/扫描/配对/连接/移除；`BtEvent`；非 Linux 降级提示；6 测试 |
| `audio.rs` | 814 | 系统音量：`wpctl get-volume/set-volume/set-mute`，worker 线程合并高频拖动，解锁/调节后播放 0.2s 中央 C 试听音；5 测试 |
| `input.rs` | 386 | 统一输入：键盘 + gilrs 手柄 → `NavAction`；左摇杆 0.55/0.30 迟滞防抖；Select+Start 1.5s 兜底强退 |
| `hotkey.rs` | 256 | 硬件热键：Linux evdev 监听 `BTN_SELECT+BTN_START`、`KEY_LEFTMETA+KEY_ESC` 长按 1.5s 触发强杀；非 Linux 空实现 |
| `theme.rs` | 261 | 儿童友好主题：奶白/米色底、大圆角、卡片 8 色板、焦点青+橙双描边、字体安装 |
| `sysmon.rs` | 298 | 系统信息采样：CPU/内存/存储/运行时间（按需启动，CPU 1s、磁盘 5s 刷新）；3 测试 |

主要依赖：`eframe 0.38(glow)`、`tokio 1`、`axum 0.8(ws)`、`mdns-sd 0.23`、`gilrs 0.11`、`sysinfo 0.40`、`image 0.25`、`tar/flate2`、`serde/toml/serde_json`、`hmac/sha1`、`anyhow`、`chrono`；Unix 额外 `libc`，Linux 额外 `evdev`。

### 4.2 `crates/boxctl`（开发端 CLI，1,633 行）

| 文件 | 行数 | 职责与要点 |
|---|---:|---|
| `main.rs` | 477 | 子命令解析与调度：`scan / push / run-bin / stop / logs`；`--host`（可自动 mDNS 发现）、`--no-color` 等 |
| `client.rs` | 348 | HTTP/WS 客户端：`info/deploy/stop/follow_logs`；`TermStyle` 终端配色（尊重 `NO_COLOR`/非 TTY）；状态与日志格式化 |
| `discover.rs` | 163 | mDNS 浏览 `_kidbox._tcp.local.`（服务类型/默认端口 8765/默认 3s）；`normalize_host`；2 测试 |
| `pack.rs` | 645 | 打包：`pack_dir` 校验 manifest、排除 `.git/target/__pycache__/node_modules` 等、保留权限位；`pack_binary` 为 Cargo Runner 在内存生成 manifest；4 测试 |

**Cargo Runner 流程**（`examples/cargo-runner-config.toml`）：项目 `.cargo/config.toml` 配 `runner = "boxctl run-bin"` → `cargo run --release` 编出 aarch64 二进制 → `run-bin` 读取二进制路径与 `Cargo.toml` 元数据 → 内存生成合法 manifest + 打包 → `POST /api/deploy?auto_launch=true` → 连接 WS `/api/logs` 实时打印 → Ctrl+C 退出（可加 `--stop-on-exit`）；`--no-logs` 只部署；额外程序参数暂不支持（忽略并警告）。

### 4.3 `examples/soccer`（WE2002 风格 3D 11v11，21,342 行）

| 文件 | 行数 | 职责与要点 |
|---|---:|---|
| `sim.rs` | 6,341 | **核心**：球场常量、`MatchConfig`（含 `auto_play` / `legacy_ball_physics`）、`Player/Ball/MatchSim` 数据结构（`burst_index`/`mass_index`/`bump_cd`/`pass_lead_pos`）、`step()` 主循环、球物理调用 `physics.rs`、门柱/横梁连续碰撞 `resolve_goal_frame`（皮肤层去穿透、贴柱只消法向不卡死、三胶囊按时间迭代、柱顶扰动滚落）、**球门网连续扫掠碰撞 `sweep_goal_net`（侧网/顶网/后网，内外两侧拦截高速球防穿网）**、三档步态位移相位（ω=4.2+0.58v，走/慢跑/冲刺 FK 标定）、加速原型缩放、无球贴身冲量对抗、门将抱球判定/强制退区/等清场发球、**真实力量头球（≤19m/s）**、**红区过蓄力射高 + 射门散布（射术×距离×压迫×跑动→横向 ±0.8~2.8m/纵向误差；满红大概率越过横梁）**、**侵略性直塞（提前量 3.2+13p+前插速度、≥1.08m 侧向避脚、到点 4.8~9.5m/s、接球人前插≥70%）**、**直塞落点记忆 + `predict_ball_intercept_lead` 前插迎球**、**半自动传球最近队友兜底与自适应方向混合 `semi_auto_blend`**、传球/射门/铲球/二过一（挑射回旋/过蓄力上旋/长传回旋）、定位球、越位判定、点球大战、回放缓冲、相机、统计 |
| `physics.rs` | 794 | **球体物理统一内核**：`BallTuning`（`legacy()` 旧手感 / `v2()` 默认：阻力危机 + 无旋扰动 + 子步 + 自转耦合弹跳 `bounce_friction_mu=0.42` + 滚动锁定 `v=ω×r`）、`DragCrisis`、`drag_coeff`、`step_flight/ground_contact/roll_visual/step_ball_free`、`solve_shot_velocity`、`predict_landing`、`air_pass_vh_for`、`lofted_pass_velocity_for(spin)`、`ground_pass_v0_for`；**10 个单元测试**（旧公式逐位金样、阻力危机、无旋扰动、旋转瞄准、落点预测、反推一致性、弹跳摩擦耦合、回旋/上旋落地差异、滚动约束、带旋高球落点） |
| `record.rs` | 653 | **本地录像**：`Recorder` 按目标帧率 `Context::request_screenshot` 整窗截图（含 3D+HUD+REC 角标，回调执行时才取共享发送端，`stop()` 先释放避免在途截图导致 join 死锁）→ 有界通道丢帧不阻塞 → 独立线程按采集时间戳补重复帧到固定 fps 时间线（慢机成片时长仍与真实时间一致）→ `image` 纯 Rust JPEG 编码（`thumbnail` 快速等比缩放，>960px 才缩）→ 自写 RIFF AVI 1.0（`MJPG` 单视频流 + `idx1` 索引）；`RecordOptions/RecordSummary`、`default_record_path()`；2 个单测（AVI 容器、在途截图停录不死锁） |
| `main.rs` | 6,031 | `SoccerApp`（eframe 集成、固定步长 1/60s 累加器、glow 回调、输入→sim、音频派发、CPU vs CPU 自动比赛循环/自动重开、主界面空闲 30 秒自动进入自动比赛（`tick_title_idle`）、录像控制与 F9/自动退出）、CLI（`--auto/--headless/--demo/--shot/--font/--stats/--record/--record-fps/--record-width/--record-seconds/--quit-after-match/--match-mins/--seed/--difficulty/--window`）、无头多场自动验证与统计汇总、PPM 输出；含 **78 个单元测试**（含球门边网/顶网/后网内外两侧高速拦截、头球力量、红条满蓄力过横梁/正常力量在门框、射门散布/压迫增散布/射术区分、远处松球两侧必追、单追球者、直塞深处前插接球、半自动边走线兜底） |
| `renderer.rs` | 2,212 | OpenGL ES 2.0 渲染器：约 7 次 draw call、`u16` 索引、VAO/无 VAO 回退；程序化 2048² 草坪 + **解析 SDF 抗锯齿白线**（像素足迹覆盖率混合、mipmap/三线性过滤/可选各向异性过滤；`pitch_line_sdf` 含边线/中线/中圈/禁区/点球点/罚球弧/角球弧）、广告牌、足球纹理；22 名多关节球员动态 VBO（**已移除看台/雨棚/灯塔与裁判渲染**）；**三档步态 FK**（走路 swing 0.30/直立小摆臂→慢跑 0.64/屈肘→冲刺 1.12/大前倾高抬腿大摆臂 + 加速蹬地 drive 姿态，速度 smoothstep 混合）、球网波纹、软阴影、P1 指示环、瞄准轨迹、日/黄昏/夜光影；2 个单测（白线抗锯齿、走/慢跑/冲刺/加速姿态差异） |
| `ai.rs` | 2,172 | 现代战术 AI（门将 `predict_ball_cross_x` 接入统一物理内核 + `gk_read_error` 读球误差旋钮 + 门将抱球期间强制退区/让位、跳过逼抢分工、玩家光标同样接管 + 反扎堆站位 `spread_off_ball_target`/协防 7.5m/封线≥6.5m/球边不重复盯防、前场每帧射门评估与回传抑制、直塞空间扩展(11m/3.8m, 加成0.70~0.90)与接球人向 `pass_lead_pos` 前插、长传加成与按距反推力量 + **每队唯一追球者 `select_loose_chaser`（松球无距离上限、无 Press/Intercept 叠加、射门飞行不追、玩家光标仅在自动追球范围内接管）** + 4 单测）：动态紧凑阵型线（`TeamBlock`）、防守角色（Zone/Press/Cover/Screen/Mark/Intercept）、无球跑位（接应/斜插/包抄）、效用函数持球决策、避障盘带、任意球/界外球/门将逻辑 |
| `teams.rs` | 1,057 | 16 支 WE2002 经典国家队/明星队数据（球员属性、肤色发色、球衣配色与花纹 `KitPattern`、`Condition` 状态箭头、6 大 `Formation`）、客场撞色处理 |
| `hud.rs` | 875 | egui 2D 界面（含右上角录像 `REC` 角标）：标题页（7 项菜单，含「自动比赛 CPU vs CPU」与空闲自动比赛倒计时提示）、友谊赛设置、国际杯选择/对阵图、操作说明、比赛 HUD、暂停、技术统计、点球大战 UI、`CupState` |
| `math.rs` | 479 | 向量 `Vec2/Vec3`、`Quat`、列主序 `Mat4`、透视/`look_at`/`world_to_screen`、插值与角度工具、确定性 `Rng` |
| `audio.rs` | 405 | 44.1kHz 立体声程序化合成：动态观众环境音 + 多声道音效（踢球/头球/门柱/入网/哨声/欢呼/嘘声），`pw-play --raw` 流式播放，无 `pw-play` 时静音降级 |
| `input.rs` | 323 | 键盘 + gilrs → `FrameInput`/`BtnState`（held/pressed/released/hold_secs），按键映射 WE2002 风格（×○□△/L1/R1/L2/R2/Start/Select）；`F3` 帧率 / `F9` 录像开关；`FrameInput::any_activity()` 空闲检测 |

**模拟核心数据模型**（`sim.rs`）：

- 尺寸常量：球场 105×68 m（`PITCH_HALF_X=52.5`、`PITCH_HALF_Z=34.0`）、球门 7.32×2.44 m、`BALL_RADIUS=0.22`、`PLAYER_RADIUS=0.44`、`GRAVITY=13.0`（街机化调参，非真实 9.81）、`MAX_REPLAY_FRAMES=300`。
- `Ball`：`pos/vel/spin(Vec3，y 分量→香蕉球，x/z→落叶/回旋)/rot(Quat)/owner: Option<usize>/last_touch_* /pass_* /offside_mask/in_goal/was_shot` —— 持球时 `owner` 驱动“吸附/脚前跟随”，无主时走 `step_ball_physics`（空气阻力、重力、旋转弧线、弹跳、门柱/球网/边线）。
- `Player`：身份（id/team/slot/name/number/role）、属性（speed/accel/shoot_power/shoot_acc/pass/dribble/defense/header/gk/stamina 等 0.0..~1.12）、物理状态（pos/vel/facing/anchor）、表现状态（lean_pitch 惯性前倾/后仰、lean_roll 转弯侧倾、shot_windup_frac、dribble_touch_cd、possession_time、ai_react_timer、knock_on_timer 等）。
- `PlayerAction`（17 种）：`Normal/Trapping/ShotWindup/Kicking/Sliding/Stumbled/Jumping/GkDiving/GkDiveRecover/GkPickup/GkHolding/GkThrowing/Celebrating/SetPiece/ThrowInHold/ThrowInRelease/Feint`。
- `MatchPhase`（14 种）：`KickOff/Playing/GoalScored/Replay/ThrowIn/CornerKick/GoalKick/FreeKick/PenaltyKick/Offside/HalfTime/ExtraTimeBreak/PenaltyShootout/FullTime`。
- `MatchSim` 聚合：双方球衣、22 名球员、球、裁判状态（仅模拟数据，画面不渲染）、比分/统计/进球、半场与时钟、定位球与蓄力状态、球网波纹、回放、点球大战、相机/观众兴奋度/音效队列、传球辅助与预输入队列、自由练习模式等。
- `MatchConfig` 可配：难度、时段、相机模式、心态、传球模式（半自动/自动/手动）、练习项目、阵型等。
- 比赛模式：友谊赛、8 队国际杯（小组/淘汰/加时/点球）、点球大战、自由练习（短传/直传/长传/射门等）、**自动比赛 CPU vs CPU**（双方 AI、半场/加时自动推进、点球双方 AI 主罚、终场 8 秒后自动开下一场；标题菜单第 4 项或 `--auto`，无头验证 `--headless N --auto` 可连跑多场并输出汇总）。
- 本地录像（2026-12-21 起）：F9 或 `--record <path.avi>`；`--record-fps`（默认 30）、`--record-width`（默认 960）、`--record-seconds`（录满自动停并退出，拍短片）、`--quit-after-match`（自动比赛终场统计约 4s 后退出，拍整场）；`--record` 与 `--headless` 互斥；默认存 `~/kidbox_data/soccer/records/soccer_<时间戳>.avi`，`KIDBOX_SOCCER_RECORD_DIR` 可改目录；`--seed`/`--difficulty`/`--window` 用于复现与调优单场录制；产物 MJPEG AVI（约 3.5MB/s @960×540，30fps 时间线），可用 ffmpeg 转 H.264 MP4。
- 球体物理（2026-12-21 起）：`physics.rs` 统一内核替换了原先散落 4 处的飞行公式；`BallTuning::v2()` 默认启用阻力危机（20–27 m/s 带，0.0180/0.0140）、旋减 0.65、无旋扰动 0.55 m/s²、0.18m 子步、自转耦合弹跳（库仑摩擦冲量 μ=0.42，回旋/上旋落地差异）、滚动锁定 `ω=(v_z/R,0,-v_x/R)`；挑射回旋 / 过蓄力上旋 / 高球长传回旋；门柱/横梁连续扫掠防穿透；`MatchConfig::legacy_ball_physics = true` 可逐位回退旧版。

### 4.4 `examples/ps1`（PS1 模拟器前端，2,430 行；GPL-2.0-or-later）

| 文件 | 行数 | 职责与要点 |
|---|---:|---|
| `main.rs` | 1,431 | 前端入口：CLI（`--disc/--font/--headless <帧数>/--shot <ppm>`）、镜像查找与优先级、字体安装、三线程渲染流水线（模拟线程 / GPU 软件光栅线程 / UI 线程）、`GlBlitter` OpenGL ES 2.0 乒乓直绘、OSD/错误界面、环境变量开关 |
| `emu.rs` | 487 | `Emulator` 封装：启动镜像（`.cue/.bin/.ccd/.exe/.cpe`）、逐帧执行（单帧上限 1200 万步）、异步 GPU 接口、音频/画面导出、记忆卡自动落盘（每 ≥2s，128 KiB `.mcd`）；1 测试 |
| `input.rs` | 174 | 键盘 + gilrs → PS1 数字手柄位图；退出/重启/统计热键 |
| `audio.rs` | 338 | SPU 44.1kHz 立体声 → `pw-play --raw` 流式播放；8 块队列、110ms 预填、Linux `FIONREAD` 水位监测 + 紧急垫音；无播放器时静音 |

- 核心来自 `vendor/psoxide`（`emulator-core`、`psx-iso`、`psoxide-settings`，aarch64 额外 `psoxide-jit`），只保留所需 crate，去掉 wgpu 前端。
- 镜像查找顺序：`--disc` / `KIDBOX_PS1_DISC` → `$HOME/kidbox_data/ps1/` → 应用自带 `games/`；目录内优先级 `.cue > .ccd > .bin > .iso > .exe > .cpe`；不支持 `.chd/.pbp/压缩包/PS2 镜像`。
- 默认开启 PSoXide AArch64 原生 JIT 与非对齐访问兼容（WE2002 需要），其余开关见 `examples/ps1/README.md`。

### 4.5 `examples/planet3d`（3D 星球，1,316 行单文件）

- 纯 `main.rs`：内置 `V3/Quat/Mat4` 数学、确定性噪声（`hash3/noise3/fbm3`）、程序化星球纹理与星空纹理、球体网格构建、`supports_vao` 探测、GLES2 着色器管线、拖拽旋转（带惯性）/滚轮缩放/双击复位、HUD。
- 仅依赖 `eframe 0.38(glow)`，无 gilrs/音频；作为最简 3D 渲染示例。

### 4.6 `examples/hello-py`（测试应用）

- `runtime = "python"`，`main.py` 打印欢迎语并每秒一条 tick，5 秒后向 stderr 报错并以退出码 3 退出 —— 用于验证 `boxctl push` 实时日志链路与主机“程序崩溃弹窗（退出码 3）”；把 `TICKS` 改为 0 可持续运行。

### 4.7 `vendor/psoxide`（vendored 模拟器核心，194 MB）

- 保留 crate：`crates/{psx-hw, psx-iso, psx-trace}`、`emu/crates/{emulator-core, psoxide-jit, psoxide-settings}`（另有 `sdk/`、`target/` 缓存）。
- 根 `Cargo.toml` 的 workspace 将其 `exclude`，由 `examples/ps1` 用路径依赖引用；release 为 `emulator-core/psx-gte-core/psx-math/psx-hw/psoxide-jit` 单独开 `opt-level = 3`（PS1 是纯计算热点）。
- 许可证 GPL-2.0-or-later（`vendor/psoxide/LICENSE`）。

### 4.8 杂项文件

| 路径 | 说明 |
|---|---|
| `ballsim_tmp.py` | 未跟踪的临时脚本：用与 `sim.rs` 相同的常量（G=13.0、R=0.22、dt=1/60）模拟长传抛物线的飞行距离/弧顶/落地，用于调长传力度与仰角参数 |
| `.cargo/config.toml` | 交叉编译辅助：`PKG_CONFIG_ALLOW_CROSS=1`、`PKG_CONFIG_PATH_aarch64_unknown_linux_gnu` 指向 sysroot 中 aarch64 `libudev` 的 pkgconfig |
| `examples/cargo-runner-config.toml` | 给其他 Rust 项目复制的 Cargo Runner 配置模板（含三种 `runner` 写法与说明） |
| `.ui-shots/` | 143 张 UI 走查截图，已忽略 |
| `examples/*/bin/`、`examples/ps1/games/`、`target/`、`vendor/psoxide/target/` | 构建产物与版权镜像，均已被 `.gitignore` 忽略 |

---

## 5. 构建、测试与部署

### 5.1 构建配置（根 `Cargo.toml`）

- workspace 成员：`crates/kidbox-host`、`crates/boxctl`、`examples/planet3d`、`examples/ps1`、`examples/soccer`；`exclude = ["vendor/psoxide"]`。
- `[workspace.package]`：version 0.1.0、edition 2021、license MIT。
- `[profile.release]`：`opt-level = "s"`、`lto = "fat"`、`codegen-units = 1`、`strip = true`；对 `emulator-core`、`psx-gte-core`、`psx-math`、`psx-hw`、`psoxide-jit`、`kidbox-soccer` 单独覆盖为 `opt-level = 3`。

### 5.2 常用命令（来自各 README）

```bash
# 足球：WSL 单测 + 无头自检
CARGO_TARGET_DIR=$HOME/kidbox-target cargo test -p kidbox-soccer --target x86_64-unknown-linux-gnu

# 交叉编译 RK3528（aarch64）并把产物拷进应用 bin/，再热部署
CARGO_TARGET_DIR=$HOME/kidbox-target cargo build -p kidbox-soccer --release --target aarch64-unknown-linux-gnu
cp $HOME/kidbox-target/aarch64-unknown-linux-gnu/release/soccer examples/soccer/bin/soccer
boxctl push examples/soccer --host 192.168.31.164:8765 --no-logs
boxctl stop --host 192.168.31.164:8765
```

### 5.3 目标平台约束

| 平台 | 行为 |
|---|---|
| RK3528 / W132D（Linux aarch64） | 全屏、强制 `ShaderVersion::Es100`（GLES2）、host 按预期启用 `evdev/wpctl/wpa_cli/bluetoothctl/pw-play`，PS1 启用 JIT |
| 桌面 Linux / macOS / Windows（调试） | 1280×720 窗口；渲染后端自动探测（可 `--gles2` 强制）；硬件相关后端缺失时返回明确“不可用”提示/空实现，不 panic；PS1 无 JIT（非 aarch64） |

---

## 6. 约定与注意事项

1. **GLES2 是硬约束**：所有 GL 代码（host/soccer/planet3d/ps1）不得依赖 GLES3/wgpu/Vulkan 特性；`egui` 仅启 `glow` feature。
2. **渲染与逻辑分层**：soccer/ps1 均把重活放后台线程（soccer 为固定 1/60s 逻辑 + 渲染插值；ps1 为 emu/gpu/UI 三线程），UI 线程只做提交与 egui 绘制。
3. **跨平台降级**：`wifi/bluetooth/audio/hotkey` 四个硬件模块在非 Linux 或工具缺失时给明确提示，不阻断桌面运行；测试可通过环境变量覆盖外部命令（`KIDBOX_WPCTL`、`KIDBOX_WPA_CLI`、`KIDBOX_BLUETOOTHCTL`、`KIDBOX_PW_PLAY` 等）。
4. **测试布局**：主机侧单测贴近模块（`#[cfg(test)]` 在各自文件末尾）；soccer 现有 96 个测试（`main.rs` 78 个流程/手感/AI 测试 + `ai.rs` 4 个 AI/门将测试 + `physics.rs` 10 个物理内核测试 + `record.rs` 2 个录像测试 + `renderer.rs` 2 个渲染测试）；测试常用“假外部命令脚本 + 临时目录”验证。
5. **二进制产物不入库**：`examples/*/bin/` 与 `examples/ps1/games/` 已在 `.gitignore`；部署前需先交叉编译并手动拷贝产物。
6. **许可证差异**：根 MIT，但 `examples/ps1` + `vendor/psoxide` 为 GPL-2.0-or-later，分发固件/整包时需注意合规。
7. **待整理项**：根 `README.md` 仅有标题；`ballsim_tmp.py` 为未跟踪草稿（若还需用于长传调参，建议归档为 `tools/` 下脚本或删除）；`.workbuddy/`、`.ui-shots/` 为本地数据。

---

## 7. 演进脉络（git 历史摘要）

| 提交 | 内容 |
|---|---|
| `a19cc90` / `f767ac8` | 初始化仓库；导入 KidBox 主机、PS1 模拟器、3D 星球与足球源码 |
| `e502705` … `ced816d` | 足球手感迭代：停球缓冲、短传力度按距离反推、接球转身不拖球、短传练习加防守者 |
| `bac4d85` … `87a4c57` | 视角与阵型：近边线视角、长传弧线重标（弧顶 10~14 m）、广角相机、隐藏操控球员姓名 |
| `d754a0f` / `8538fa1` | 防守按住 × 自动抢断更灵敏（按防守水平决定范围/频率/成功率）；增强守门员、压制过远射 |
