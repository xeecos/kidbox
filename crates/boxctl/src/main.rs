//! boxctl — KidBox 开发端 CLI（运行在 PC / Mac / Linux x86_64）。
//!
//! 子命令：
//!   scan       mDNS 扫描局域网 `_kidbox._tcp.local.` 主机（默认 3 秒）
//!   push       打包目录（manifest.toml + 自动排除垃圾目录）并热部署 + 实时日志
//!   run-bin    Cargo runner：把编出的 ARM64 二进制在内存中封装成应用包并部署/运行/挂日志
//!   stop       停止电视棒上当前应用
//!   logs       仅连接 WebSocket 实时日志

mod client;
mod discover;
mod pack;

use anyhow::{bail, Context, Result};
use client::{format_state, Client, TermStyle};
use discover::{DiscoveredHost, DEFAULT_SCAN_TIMEOUT};
use pack::{human_size, pack_binary, pack_dir, read_project_meta};
use std::path::PathBuf;
use std::time::Duration;

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        let style = TermStyle::detect(false);
        eprintln!("{} {e:#}", style.bold_red("错误:"));
        std::process::exit(1);
    }
}

#[derive(Default, Debug)]
struct Options {
    host: Option<String>,
    no_launch: bool,
    no_logs: bool,
    stop_on_exit: bool,
    no_color: bool,
    timeout_secs: Option<f64>,
    name: Option<String>,
    positionals: Vec<String>,
    help: bool,
}

async fn run() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() {
        print_help();
        return Ok(());
    }
    let cmd = argv[0].as_str();
    if matches!(cmd, "help" | "-h" | "--help") {
        print_help();
        return Ok(());
    }
    if matches!(cmd, "-V" | "--version") {
        println!("boxctl {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let opts = parse_opts(&argv[1..])?;
    if opts.help {
        print_help();
        return Ok(());
    }
    let style = TermStyle::detect(opts.no_color);

    match cmd {
        "scan" => cmd_scan(&opts, &style).await,
        "push" => cmd_push(&opts, &style).await,
        "run-bin" => cmd_run_bin(&opts, &style).await,
        "stop" => cmd_stop(&opts, &style).await,
        "logs" => cmd_logs(&opts, &style).await,
        other => {
            print_help();
            bail!("未知子命令: {other}（可用: scan / push / run-bin / stop / logs）");
        }
    }
}

// ============================================================================
// 子命令实现
// ============================================================================

async fn cmd_scan(opts: &Options, style: &TermStyle) -> Result<()> {
    if !opts.positionals.is_empty() {
        bail!("scan 不接受位置参数: {:?}", opts.positionals);
    }
    if opts.host.is_some() {
        bail!("scan 不需要 --host（它的职责就是发现主机）");
    }
    let timeout = match opts.timeout_secs {
        Some(s) => Duration::from_secs_f64(s),
        None => DEFAULT_SCAN_TIMEOUT,
    };
    println!(
        "{}",
        style.bold_cyan(&format!(
            "正在扫描局域网 KidBox 主机（_kidbox._tcp.local.，{:.1} 秒）...",
            timeout.as_secs_f64()
        ))
    );
    let hosts = discover::discover(timeout).await?;
    if hosts.is_empty() {
        println!(
            "{}",
            style.bold_yellow(
                "未发现 KidBox 主机：请确认开发机与电视棒在同一 Wi-Fi/局域网，且主机端 kidbox-host 正在运行"
            )
        );
        return Ok(());
    }
    println!(
        "{}",
        style.bold_green(&format!("发现 {} 台 KidBox 主机：", hosts.len()))
    );
    print_host_table(&hosts);
    Ok(())
}

async fn cmd_push(opts: &Options, style: &TermStyle) -> Result<()> {
    if opts.positionals.len() > 1 {
        bail!(
            "push 最多接受一个目录参数，收到: {:?}",
            opts.positionals
        );
    }
    let dir = PathBuf::from(opts.positionals.first().map(String::as_str).unwrap_or("."));
    if !dir.is_dir() {
        bail!("应用目录不存在或不是目录: {}", dir.display());
    }

    let dir_for_task = dir.clone();
    let packed = tokio::task::spawn_blocking(move || pack_dir(&dir_for_task))
        .await
        .context("打包任务异常退出")??;

    println!(
        "{} {} v{} (id={}, runtime={})",
        style.bold_cyan("打包完成:"),
        packed.name,
        packed.version,
        packed.app_id,
        packed.runtime
    );
    println!(
        "  {} 个文件 | 原始 {} → tar.gz {}",
        packed.file_count,
        human_size(packed.raw_bytes),
        human_size(packed.archive.len() as u64)
    );

    let host = resolve_host(opts.host.as_deref(), style).await?;
    let client = Client::new(&host)?;
    let auto_launch = !opts.no_launch;
    println!(
        "{}",
        style.dim(&format!(
            "上传到 http://{}/api/deploy?auto_launch={} ...",
            client.addr, auto_launch
        ))
    );
    let dep = client.deploy(&packed.archive, auto_launch).await?;
    println!(
        "{} {} ({}, {}) v{} | 状态: {}",
        style.bold_green("部署成功:"),
        dep.app.name,
        dep.app.id,
        dep.app.runtime,
        dep.app.version,
        format_state(&dep.state)
    );

    if opts.no_launch {
        println!(
            "{}",
            style.yellow("提示: 已指定 --no-launch，仅安装未启动；可在主机桌面选择启动")
        );
        return Ok(());
    }
    if opts.no_logs {
        println!("{}", style.yellow("提示: 已指定 --no-logs，不连接实时日志"));
        return Ok(());
    }
    if !dep.launched {
        println!(
            "{}",
            style.yellow("主机未自动启动应用（launched=false），跳过实时日志")
        );
        return Ok(());
    }
    client
        .follow_logs_for_app(style, opts.stop_on_exit, &dep.app.id)
        .await
}

async fn cmd_run_bin(opts: &Options, style: &TermStyle) -> Result<()> {
    let Some(bin_arg) = opts.positionals.first() else {
        bail!("run-bin 需要 <binary_path>（通常由 .cargo/config.toml 的 runner 自动传入）");
    };
    if opts.no_launch {
        bail!("run-bin 固定为部署后自动启动，不支持 --no-launch");
    }
    let bin = PathBuf::from(bin_arg);
    if !opts.positionals[1..].is_empty() {
        eprintln!(
            "{}",
            style.yellow(&format!(
                "警告: 已忽略传给目标程序的额外参数: {:?}",
                &opts.positionals[1..]
            ))
        );
    }

    let meta = read_project_meta(&bin);
    let packed = pack_binary(&bin, &meta, opts.name.as_deref())?;
    println!(
        "{} 项目 {} v{} → app_id={} (runtime={}) | {} 个文件 | 原始 {} → tar.gz {}",
        style.bold_cyan("run-bin:"),
        meta.name,
        meta.version,
        packed.app_id,
        packed.runtime,
        packed.file_count,
        human_size(packed.raw_bytes),
        human_size(packed.archive.len() as u64)
    );

    let host = resolve_host(opts.host.as_deref(), style).await?;
    let client = Client::new(&host)?;
    println!(
        "{}",
        style.dim(&format!(
            "上传并启动: http://{}/api/deploy?auto_launch=true ...",
            client.addr
        ))
    );
    let dep = client.deploy(&packed.archive, true).await?;
    println!(
        "{} {} ({}, {}) v{} | 状态: {}",
        style.bold_green("部署并启动:"),
        dep.app.name,
        dep.app.id,
        dep.app.runtime,
        dep.app.version,
        format_state(&dep.state)
    );

    if opts.no_logs {
        return Ok(());
    }
    client
        .follow_logs_for_app(style, opts.stop_on_exit, &dep.app.id)
        .await
}

async fn cmd_stop(opts: &Options, style: &TermStyle) -> Result<()> {
    if !opts.positionals.is_empty() {
        bail!("stop 不接受位置参数: {:?}", opts.positionals);
    }
    let host = resolve_host(opts.host.as_deref(), style).await?;
    let client = Client::new(&host)?;
    let v = client.stop().await?;
    println!(
        "{} 主机 {} | 状态: {}",
        style.bold_green("已停止当前应用:"),
        client.addr,
        format_state(&v)
    );
    Ok(())
}

async fn cmd_logs(opts: &Options, style: &TermStyle) -> Result<()> {
    if !opts.positionals.is_empty() {
        bail!("logs 不接受位置参数: {:?}", opts.positionals);
    }
    let host = resolve_host(opts.host.as_deref(), style).await?;
    let client = Client::new(&host)?;
    // 先做一次 HTTP 探测，确认主机可达并展示设备信息（也便于排查 mDNS 结果）
    let info = client.info().await?;
    println!(
        "{} 主机 {} | 设备: {} | 状态: {}",
        style.bold_green("已连接:"),
        client.addr,
        info.get("device_name").and_then(|v| v.as_str()).unwrap_or("KidBox"),
        format_state(&info)
    );
    client.follow_logs(style, opts.stop_on_exit).await
}

/// `--host` 存在则规范化；否则 mDNS 自动发现第一台主机（3 秒）。
async fn resolve_host(host_arg: Option<&str>, style: &TermStyle) -> Result<String> {
    if let Some(h) = host_arg {
        return discover::normalize_host(h);
    }
    println!(
        "{}",
        style.dim(&format!(
            "未指定 --host，正在通过 mDNS 自动发现 KidBox 主机（{:.0} 秒）...",
            DEFAULT_SCAN_TIMEOUT.as_secs_f64()
        ))
    );
    let hosts = discover::discover(DEFAULT_SCAN_TIMEOUT).await?;
    let Some(first) = hosts.into_iter().next() else {
        bail!(
            "未发现 KidBox 主机。请确认开发机与电视棒连接同一局域网，或使用 --host <ip:port> 手动指定"
        );
    };
    let addr = first.addr();
    println!(
        "{}",
        style.cyan(&format!("已发现主机: {} → {}", first.name, addr))
    );
    Ok(addr)
}

// ============================================================================
// 参数解析 / 帮助 / 表格输出
// ============================================================================

fn parse_opts(args: &[String]) -> Result<Options> {
    let mut o = Options::default();
    let mut i = 0;
    let mut end_of_opts = false;
    while i < args.len() {
        let a = &args[i];
        if end_of_opts {
            o.positionals.push(a.clone());
            i += 1;
            continue;
        }
        let (key, inline) = match a.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        match key {
            "--" => end_of_opts = true,
            "-h" | "--help" => o.help = true,
            "--no-launch" => o.no_launch = true,
            "--no-logs" => o.no_logs = true,
            "--stop-on-exit" => o.stop_on_exit = true,
            "--no-color" => o.no_color = true,
            "--host" => {
                let v = take_value(args, &mut i, inline, "--host")?;
                o.host = Some(v);
            }
            "--name" => {
                let v = take_value(args, &mut i, inline, "--name")?;
                o.name = Some(v);
            }
            "--timeout" => {
                let v = take_value(args, &mut i, inline, "--timeout")?;
                let secs: f64 = v
                    .parse()
                    .with_context(|| format!("--timeout 需要数字（秒），收到: {v:?}"))?;
                if !(secs > 0.0 && secs <= 120.0) {
                    bail!("--timeout 需在 0~120 秒之间，收到: {secs}");
                }
                o.timeout_secs = Some(secs);
            }
            other if other.starts_with('-') => {
                bail!("未知参数: {other}（执行 boxctl --help 查看用法）");
            }
            _ => o.positionals.push(a.clone()),
        }
        i += 1;
    }
    Ok(o)
}

fn take_value(
    args: &[String],
    i: &mut usize,
    inline: Option<String>,
    flag: &str,
) -> Result<String> {
    if let Some(v) = inline {
        if v.trim().is_empty() {
            bail!("{flag} 缺少参数值");
        }
        return Ok(v);
    }
    *i += 1;
    match args.get(*i) {
        Some(v) if !v.trim().is_empty() && !v.starts_with("--") => Ok(v.clone()),
        _ => bail!("{flag} 缺少参数值"),
    }
}

fn display_width(s: &str) -> usize {
    s.chars()
        .map(|c| if c.is_ascii() { 1 } else { 2 })
        .sum::<usize>()
}

fn pad_right(s: &str, width: usize) -> String {
    let w = display_width(s);
    format!("{s}{}", " ".repeat(width.saturating_sub(w)))
}

fn print_host_table(hosts: &[DiscoveredHost]) {
    let headers = ["设备名", "IP 地址", "端口"];
    let rows: Vec<[String; 3]> = hosts
        .iter()
        .map(|h| [h.name.clone(), h.ip.clone(), h.port.to_string()])
        .collect();

    let mut widths = [display_width(headers[0]), display_width(headers[1]), display_width(headers[2])];
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(display_width(cell));
        }
    }
    // 留出两格间隔
    println!(
        "  {}  {}  {}",
        pad_right(headers[0], widths[0]),
        pad_right(headers[1], widths[1]),
        pad_right(headers[2], widths[2])
    );
    println!(
        "  {}  {}  {}",
        "-".repeat(widths[0]),
        "-".repeat(widths[1]),
        "-".repeat(widths[2])
    );
    for row in &rows {
        println!(
            "  {}  {}  {}",
            pad_right(&row[0], widths[0]),
            pad_right(&row[1], widths[1]),
            row[2]
        );
    }
}

fn print_help() {
    println!(
        "boxctl {} — KidBox 开发端工具（PC / Mac / Linux）\n\
\n\
用法:\n\
  boxctl scan [--timeout <秒>]\n\
      扫描局域网 _kidbox._tcp.local. 主机（默认 3 秒），输出 设备名 / IP / 端口\n\
\n\
  boxctl push [目录] [--host <ip:port>] [--no-launch] [--no-logs] [--stop-on-exit]\n\
      校验 <目录>/manifest.toml，打包为内存 .tar.gz（排除 .git/target/__pycache__ 等）\n\
      上传 POST /api/deploy，默认自动启动并连接 WS /api/logs 实时彩色打印日志\n\
      Ctrl+C 退出日志监听；--stop-on-exit 同时 POST /api/apps/stop\n\
\n\
  boxctl run-bin <binary_path> [--host <ip:port>] [--name <显示名>] [--no-logs] [--stop-on-exit]\n\
      Cargo runner 专用：读取二进制与当前 Cargo.toml 的包名/版本，内存生成 manifest.toml\n\
      (runtime=native, entry=bin/app) + .tar.gz，一键部署、启动并挂接实时日志\n\
\n\
  boxctl stop [--host <ip:port>]\n\
      停止电视棒上当前应用（回 Home 桌面）\n\
\n\
  boxctl logs [--host <ip:port>] [--stop-on-exit]\n\
      只连接实时日志（不部署）\n\
\n\
选项:\n\
  --host <ip:port>   指定主机；缺省通过 mDNS 自动发现第一台\n\
  --no-launch        push 时只安装不启动\n\
  --no-logs          不连接实时日志（push / run-bin）\n\
  --stop-on-exit     日志监听按 Ctrl+C 时顺便停止当前应用\n\
  --timeout <秒>     scan 扫描时长（默认 3）\n\
  --name <显示名>    run-bin 的展示名（默认用 Cargo 包名）\n\
  --no-color         关闭 ANSI 颜色（也尊重 NO_COLOR 环境变量）\n\
  -h, --help         显示本帮助\n\
  -V, --version      显示版本号\n\
\n\
示例:\n\
  boxctl scan\n\
  boxctl push examples/hello-py --host 192.168.31.164:8765\n\
  boxctl push examples/hello-py --no-launch\n\
  boxctl stop --host 127.0.0.1:8765\n\
  boxctl logs --host 127.0.0.1:8765 --stop-on-exit\n",
        env!("CARGO_PKG_VERSION")
    );
}
