//! kidbox-host：KidBox 儿童编程学习主机（RK3528）主机端入口。
//!
//! 阶段 3 完整入口：解析参数 → 启动后台 Tokio（Supervisor）与独立线程 HTTP/WS/mDNS 服务
//! → 启动硬件热键监听 → `eframe::run_native` 展示 egui 掌机桌面。
//!
//! 渲染约束（Mali-450 / Lima 仅 OpenGL ES 2.0）：
//! - 仅使用 eframe `glow` 后端（Cargo 已禁用默认特性与 wgpu）
//! - RK3528（linux aarch64）或 `--gles2` / `KIDBOX_GLES2=1` 时强制
//!   `egui_glow::ShaderVersion::Es100`；其他桌面调试环境自动探测
//! - RK3528 上默认全屏；桌面（macOS/Windows/Linux x86_64）默认 1280x720 窗口化

mod apps;
mod audio;
mod bluetooth;
mod config;
mod hotkey;
mod input;
mod server;
mod settings;
mod supervisor;
mod sysmon;
mod theme;
mod ui;
mod wifi;

use anyhow::Context;
use apps::AppRepository;
use config::{Config, ParseOutcome};
use eframe::egui;
use std::path::PathBuf;
use std::sync::Arc;
use supervisor::Supervisor;

fn main() {
    if let Err(e) = run() {
        eprintln!("[kidbox-host] 启动失败: {e:#}");
        std::process::exit(1);
    }
}

/// RK3528 目标判定：Linux aarch64（W132D 板上）默认全屏 + GLES2 着色器。
fn is_rk3528_target() -> bool {
    cfg!(all(target_os = "linux", target_arch = "aarch64"))
}

/// 解析字体候选：`--font` 优先；否则 `<data_dir>/font.ttf`（存在才用，否则 None 让主题回退默认并打印日志）。
fn resolve_font_candidate(cfg: &Config) -> Option<PathBuf> {
    if let Some(path) = &cfg.font {
        return Some(path.clone());
    }
    let default_font = cfg.data_dir.join("font.ttf");
    if default_font.is_file() {
        Some(default_font)
    } else {
        None
    }
}

fn run() -> anyhow::Result<()> {
    let cfg = match Config::parse_env() {
        Ok(ParseOutcome::Run(c)) => c,
        Ok(ParseOutcome::Help(text)) => {
            print!("{text}");
            return Ok(());
        }
        Err(msg) => {
            eprintln!("[kidbox-host] 参数错误: {msg}");
            std::process::exit(2);
        }
    };

    std::fs::create_dir_all(&cfg.data_dir)
        .with_context(|| format!("无法创建数据目录: {}", cfg.data_dir.display()))?;

    // 主运行时：承载 Supervisor（子进程监管/日志泵）与后续异步任务
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .thread_name("kidbox-core")
        .build()
        .context("创建 Tokio 运行时失败")?;
    let _guard = rt.enter();

    let repo = Arc::new(AppRepository::new(cfg.data_dir.clone())?);
    let supervisor = Supervisor::new(repo.clone())?;

    // 硬件级强制退出热键（Linux evdev；其他平台空实现桩）
    hotkey::spawn_hotkey_listener(supervisor.clone());

    // 局域网服务：独立 OS 线程里的 Tokio Runtime（mDNS + HTTP + WebSocket）
    let _server_thread =
        server::spawn_server_thread(cfg.clone(), repo.clone(), supervisor.clone())?;

    // ---- 渲染后端与窗口参数 ----
    let on_rk3528 = is_rk3528_target();
    let force_gles2 = on_rk3528 || cfg.gles2;
    eprintln!(
        "[kidbox-host] v{} | 设备名: {} | 数据目录: {} | 端口: {}",
        env!("CARGO_PKG_VERSION"),
        cfg.device_name,
        cfg.data_dir.display(),
        cfg.port
    );
    eprintln!(
        "[kidbox-host] 渲染后端: eframe glow（OpenGL ES 2.0 {}）| 窗口模式: {}",
        if force_gles2 {
            "ShaderVersion::Es100 已强制启用（Mali-450 兼容）"
        } else {
            "由桌面驱动自动探测；--gles2 可强制 Es100"
        },
        if on_rk3528 {
            "全屏（RK3528）"
        } else {
            "1280x720 窗口化（桌面调试）"
        }
    );

    // eframe::NativeOptions 的 glow_options 字段仅在 glow feature 下存在
    let mut glow_options = eframe::egui_glow::GlowConfiguration::default();
    if force_gles2 {
        // 关键防坑：Mali-450/Lima 仅 GLES2，强制 ES 1.00 着色器（GLES2 对应 es100）
        glow_options.shader_version = Some(eframe::egui_glow::ShaderVersion::Es100);
    }

    let viewport = egui::ViewportBuilder::default()
        .with_title(format!("KidBox · {}", cfg.device_name))
        .with_app_id("kidbox-host")
        .with_inner_size([1280.0, 720.0])
        .with_min_inner_size([960.0, 540.0])
        // 桌面调试：窗口化 1280x720；RK3528：全屏
        .with_fullscreen(on_rk3528);

    let native_options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        glow_options,
        centered: true,
        ..Default::default()
    };

    let font_candidate = resolve_font_candidate(&cfg);
    let app_cfg = cfg.clone();
    let app_repo = repo.clone();
    let app_supervisor = supervisor.clone();

    let run_result = eframe::run_native(
        "KidBox",
        native_options,
        Box::new(move |cc| {
            // 主题与字体在 egui 上下文创建后立即安装（字体缺失自动回退默认并打日志）
            theme::install(&cc.egui_ctx, font_candidate.as_deref());
            Ok(Box::new(ui::KidBoxApp::new(
                cc,
                app_cfg,
                app_repo,
                app_supervisor,
            )))
        }),
    );

    // 窗口关闭/退出后清理正在运行的应用子进程（含进程组强杀）
    rt.block_on(supervisor.shutdown());
    run_result.map_err(|e| anyhow::anyhow!("图形界面启动失败: {e}"))?;
    Ok(())
}
