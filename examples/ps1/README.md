# KidBox PS1 模拟器（examples/ps1）

Rust 写的 PlayStation 1 模拟器，集成进 KidBox 作为原生应用。

- **核心**：移植 [PSoXide](https://github.com/EBonura/PSoXide-emulator) 的无头核心（Rust，GPL-2.0-or-later），
  摘取所需 crate 放在仓库根目录 `vendor/psoxide/`（只保留 `emulator-core`/`psx-hw`/`psx-iso`/`psx-trace`/
  `psx-gte-core`/`psx-math`/`psx-telemetry`/`psoxide-settings`/`psoxide-jit`，去掉 wgpu 前端）。
  核心包含 MIPS R3000A CPU、GTE、GPU 软件光栅器、SPU、CD-ROM、DMA、定时器、手柄/记忆卡和
  **HLE 内核（免 BIOS）**；AArch64 上启用自带的原生 JIT 层（`psoxide-jit`，设 `PSOXIDE_JIT=0` 可退回解释器）。
- **前端**（本目录）：eframe + egui/glow（RK3528 强制 `ShaderVersion::Es100` / OpenGL ES 2.0，全屏 4:3 居中
  整数倍放大 960×720）、键盘 + gilrs 手柄（数字手柄）、PipeWire（`pw-play --raw` 流式 PCM）音频、
  记忆卡自动存盘、中文提示/错误界面。
- **许可证**：本应用链接了 GPL-2.0-or-later 的 PSoXide 核心，整体按 GPL-2.0-or-later 分发
  （见 `vendor/psoxide/LICENSE`）。

## 游戏镜像

自动查找顺序：

1. 命令行 `--disc <路径>` 或环境变量 `KIDBOX_PS1_DISC`
2. 用户目录 `$HOME/kidbox_data/ps1/`（电视棒上是 `/home/indream/kidbox_data/ps1/`）
3. 应用自带 `games/`（没有游戏时播放自带演示：`game-pong.exe`，还有 `showcase-3d.exe`、`hello-audio.exe`）

目录内优先级：`.cue` > `.ccd` > `.bin` > `.iso` > `.exe` > `.cpe`（同名/多文件时自动选最高优先级）。
支持格式：`.cue`+`.bin`（多音轨 CD-DA）、`.bin`（2352 原始扇区）、`.ccd`+`.img`、`.iso`
（2048 用户数据 ISO 会在内存中按需合成 Mode 2 Form 1 原始扇区）、PSX-EXE/CPE 自制程序。
不支持：`.chd`、`.pbp`、压缩包；PS2 镜像（>900MB 会给出明确提示）。

**放入实况足球（PS1 版）**：

```bash
scp "Winning Eleven 2002.bin" "Winning Eleven 2002.cue" w132d:/home/indream/kidbox_data/ps1/
```

（电视棒密码 `0okm`，也可用 U 盘/scp 任选；只要把 `.bin` + `.cue` 放到该目录，然后在 KidBox 打开
「PS1 模拟器」即可。PS1 版实况镜像一般为 `.bin/.cue` 或 `.ccd/.img`，大小不超过 700MB。）
注意：`D:\Downloads\[PS2]World Soccer Winning Eleven 10[CN].iso` 是 **PS2** 游戏（1.9GB UDF），
PS1 模拟器不能运行；需要 PS1 版镜像。

仓库里的 `examples/ps1/games/we2002/` 已放置本地验证用的 WE2002 镜像与配套 `we2002.cue`
（`FILE "we2002.bin" BINARY / TRACK 01 MODE2/2352`）；该目录不随应用包推送，实际运行前把
`we2002.cue` 与 `we2002.bin` 复制到电视棒 `~/kidbox_data/ps1/`（或 U 盘/`scp`）即可，启动时
用户目录优先于应用自带演示。`BIOS.BIN` 不需要（核心使用 HLE 免 BIOS 启动）。

**WE2002 兼容说明**：原版 WE2002 的打包脚本表里 32 位指针位于 2 字节对齐地址，游戏代码直接
`lw` 读取，R3000A 真机会触发 AdEL。KidBox 前端默认开启核心的“非对齐访问兼容”
（`Cpu::set_allow_unaligned(true)`，小端字节组合读取/拆分写入，支持 LW/LH/LHU/SW/SH）；
需要严格硬件对齐行为时设置 `KIDBOX_PS1_STRICT_ALIGN=1`，核心默认仍保持严格模式。

## 操作

| 功能 | 键盘 | 手柄（gilrs 标准映射） |
|---|---|---|
| 十字键 | 方向键 | 十字键 / 左摇杆（死区 0.5） |
| × / ○ / □ / △ | Z / X / A / S（空格也 = ×） | 南 / 东 / 北 / 西（X/Y 交换） |
| L1 / R1 / L2 / R2 | Q / E / W / R | 左肩键 / 右肩键 / 左扳机 / 右扳机 |
| Start / Select | Enter / Backspace | Start / Select（Mode 也映射为 Select） |
| 退出回 KidBox | Esc / 鼠标右键 | 电视棒热键 Select+Start 长按 1.5s（KidBox 全局热键） |
| 重启当前镜像 | F5 | — |
| 帧率/状态覆盖层 | F3（`KIDBOX_PS1_STATS=1` 同时每 5 秒写日志） | — |

存档：记忆卡 1 自动保存到 `<用户目录>/memcard1.mcd`（游戏写入后 2 秒内落盘，退出时再保存一次）。

## 在 KidBox 上部署

```bash
# 先在 WSL 交叉编译 aarch64 release
cd /mnt/d/Projects/kidbox
cargo build -p kidbox-ps1 --release --target aarch64-unknown-linux-gnu
cp target/aarch64-unknown-linux-gnu/release/ps1 examples/ps1/bin/ps1

# 打包推送 + 自动启动（带文件：bin/ps1、games/*.exe、manifest.toml、icon.png）
~/kidbox-target/x86_64-unknown-linux-gnu/debug/boxctl push examples/ps1 --host 192.168.31.164:8765 --no-logs

# 停止回桌面
~/kidbox-target/x86_64-unknown-linux-gnu/debug/boxctl stop --host 192.168.31.164:8765
```

也可以直接在板子上运行（不经过 KidBox 启动器）：

```bash
ssh w132d 'HOME=/home/indream XDG_RUNTIME_DIR=/run/kidbox WAYLAND_DISPLAY=wayland-kb \
  KIDBOX_PS1_STATS=1 ~/kidbox_data/apps/ps1/bin/ps1'
```

## 构建 / 自检 / 测试

```bash
# WSL 桌面版（1280x720 窗口）
cargo build -p kidbox-ps1 --release --target x86_64-unknown-linux-gnu
./target/x86_64-unknown-linux-gnu/release/ps1 --disc examples/ps1/games/showcase-3d.exe

# 无窗口自检 + PPM 截图（板子上排查镜像是否兼容时很有用）
./target/aarch64-unknown-linux-gnu/release/ps1 --headless 300 --disc /path/game.cue --shot /tmp/shot.ppm

# 单元测试（生成带 SYSTEM.CNF + PSX.EXE 的测试盘，验证 .bin 与用户态 .iso 合成路径）
cargo test -p kidbox-ps1 --target x86_64-unknown-linux-gnu
```

汉化字库：PSoXide 内置 HLE 字体只画了 ASCII/全角字母数字，日文假名/汉字会显示成空心方格。
把用户提供的 512 KiB PS1 BIOS 镜像（如实况足球 WECN 汉化版附带的 `BIOS.BIN`）放到
游戏镜像同目录或用户数据目录（`~/kidbox_data/ps1/BIOS.BIN`），启动时会自动取其中的
`0x66000..0x80000` 字库两页替换 HLE 字体（也可用 `KIDBOX_PS1_BIOS_BIN` 指定路径），
汉化菜单即可正常显示中文。不提供 BIOS 时仍可照常启动，只是非 ASCII 字符显示为方格。

其他环境变量：`KIDBOX_PS1_DIR`（覆盖用户镜像/记忆卡目录）、`KIDBOX_PS1_AUDIO=off`（关闭音频）、
`KIDBOX_PW_PLAY` / `KIDBOX_PS1_PW_PLAY`（覆盖 pw-play 路径）、`KIDBOX_PS1_FONT` / `--font`（指定中文字体，
默认查找 `<data>/font.ttf`）、`KIDBOX_PS1_STRICT_ALIGN=1`（关闭非对齐访问兼容，按真机抛 AdEL/AdES）、
`KIDBOX_PS1_STRICT_TIMING=1`（切回严格硬件周期与 4 KiB I-cache 模拟）、`KIDBOX_PS1_SYNC_GPU=1`（关闭异步软件 GPU 光栅线程，退回同线程渲染）、`KIDBOX_PS1_FPS=<数值|native>`（自定义锁帧目标，默认对齐电视 60Hz 硬件 VSync，也可按需指定 `50`/`55`/`60`）、`KIDBOX_PS1_NEAREST=1`（切回最近邻采样，默认启用硬件双线性过滤 `LINEAR` 消除草坪平移闪烁）、`PSOXIDE_JIT=0`（关闭 AArch64 原生 JIT）、
`KIDBOX_PS1_INPUT_DEBUG=1`（日志打印手柄按键位图变化，排查手柄映射）。

## 性能参考（W132D / RK3528 四核 A53 2.0GHz、Mali-450）

- 渲染/执行结构：采用三线程多核并行流水线——`ps1-emu` 专责 CPU/GTE/SPU/CDROM 模拟、`ps1-gpu`
  异步软件 GPU 光栅线程独立执行 GP0/GP1 绘制并直接输出无损 **RGB565** 缓冲（1 帧流水线、3 槽缓冲池复用，
  `GP0(C0h)` 显存回读与存档自动同步，`KIDBOX_PS1_SYNC_GPU=1` 可退回同步）；主线程通过 **直通 OpenGL ES 2.0
  乒乓直绘（`GlBlitter`）** 直接以 `GL_RGB` / `GL_UNSIGNED_SHORT_5_6_5` 硬件双线性过滤（`LINEAR`）呈现
  （关闭 `GL_BLEND` 与 `egui` 抖动着色器、硬件清屏省去全屏过绘、隐藏电视端光标），把 Mali-450 实际显示帧率
  `ui_fps` 从 31.5 fps 拉升至 **48–60 fps**。480i 游戏（如实况 368×480）按行选择当前场/保留场并用 32K 色表拷贝，
  避免整帧克隆 1MB VRAM。
- 默认启用 AArch64 原生 JIT 性能模式（`Cpu::set_fast_mode(true)` + `Bus::set_gpu_limit_free_draw(true)`）：
  块缓存以 512 字节 RAM 写计数（SMC）验证取代 4 KiB 模拟 I-cache 驱逐；JIT 生成紧凑热路径（4 指令主存读、
  12 指令主存写、所有冷路径外置避免 32 KiB L1I 抖动、块级预算检查、静态 load-delay 跟踪、内联
  `MULT/DIV/HI/LO`），并针对 Timer 轮询与 GTE/COP2 指令提供轻量直通路径。设
  `KIDBOX_PS1_STRICT_TIMING=1` 可随时切回周期精确模式。
- 自带 `game-pong.exe`：headless 94+ fps，KidBox GUI 60 fps（音画正常）。
- 自带 `showcase-3d.exe`（重 3D 演示）：headless 154.8 fps（异步 GPU，像素与同步模式逐比特一致；原 36 fps）。
- 实况足球 WE2002（`we2002.cue`）：板端（aarch64 release，cortex-a53）实测：异步 GPU 下 `ps1-emu`
  占用从单核 96% 降至 ~36–42%、`ps1-gpu` 占 ~18–40%、UI 占 ~15%，整机仍余 60%+ 空闲算力，
  实机比赛全程稳锁全速且无掉帧抖动。
- 音视频同步与锁帧：默认采用 **60 Hz 电视 VSync 锁相 + 2 槽帧缓冲队列 + 硬件双线性过滤（`LINEAR`）**
  （`KIDBOX_PS1_FPS=50|55|60`、`KIDBOX_PS1_NEAREST=1` 可按需覆盖），消除 59.3Hz/60Hz 拍频跳帧与
  `512×240→960×720` 非整数倍像素爬行闪烁，保证大范围草坪平移顺滑、动作与音高完全正常；音频采用连续线性重采样 + 动态速率控制
  （DRC）：通过 Linux `FIONREAD` 实时监测 `pw-play` 管道水位（预填 110ms、低通平滑目标 ~105ms、跌破 45ms
  自动垫 25ms 静音），仅微调音频重采样率（`0.97×..1.04×`）锁定蓝牙硬件时钟而绝不晃动视频帧率；通过
  `pw-play --raw --format s16 --rate 44100 --channels 2 --latency 120ms --volume 1.0 -` 输出，
  板端蓝牙音箱稳定播放期间 `pw-top` `ERR` 零增长（`BUSY≈0.7–1.5ms`），无爆音欠载。
