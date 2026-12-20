//! KidBox 主机 HTTP / WebSocket 客户端 + 终端配色辅助。

use anyhow::{bail, Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::Value;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

use crate::discover::normalize_host;

/// 极简终端颜色辅助（自动尊重 `NO_COLOR` 与非 TTY）。
#[derive(Clone, Copy, Debug)]
pub struct TermStyle {
    enabled: bool,
}

impl TermStyle {
    pub fn detect(no_color_flag: bool) -> Self {
        let enabled = !no_color_flag
            && std::env::var_os("NO_COLOR").is_none()
            && std::io::IsTerminal::is_terminal(&std::io::stdout());
        Self { enabled }
    }

    pub fn paint(&self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn dim(&self, s: &str) -> String {
        self.paint("2", s)
    }
    pub fn green(&self, s: &str) -> String {
        self.paint("32", s)
    }
    pub fn red(&self, s: &str) -> String {
        self.paint("31", s)
    }
    pub fn yellow(&self, s: &str) -> String {
        self.paint("33", s)
    }
    pub fn cyan(&self, s: &str) -> String {
        self.paint("36", s)
    }
    pub fn bold_cyan(&self, s: &str) -> String {
        self.paint("1;36", s)
    }
    pub fn bold_green(&self, s: &str) -> String {
        self.paint("1;32", s)
    }
    pub fn bold_yellow(&self, s: &str) -> String {
        self.paint("1;33", s)
    }
    pub fn bold_red(&self, s: &str) -> String {
        self.paint("1;31", s)
    }
}

/// 主机部署响应（`POST /api/deploy`）。
#[derive(Debug, Clone, Deserialize)]
pub struct DeployResponse {
    #[serde(default)]
    pub ok: bool,
    pub app: AppBrief,
    #[serde(default)]
    pub launched: bool,
    #[serde(default)]
    pub state: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AppBrief {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub runtime: String,
}

/// 主机 WebSocket 推送的日志事件（与 kidbox-host `LogEvent` 对应）。
#[derive(Debug, Clone, Deserialize)]
pub struct LogEvent {
    /// 毫秒时间戳（保留字段，供后续本地时间显示/过滤使用）
    #[allow(dead_code)]
    #[serde(default)]
    pub ts_ms: u64,
    #[serde(default)]
    pub app_id: Option<String>,
    #[serde(default)]
    pub stream: String,
    #[serde(default)]
    pub line: String,
}

/// 指向单台 KidBox 主机的客户端。
#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    /// 规范化后的 `ip:port`。
    pub addr: String,
    http_base: String,
    ws_base: String,
}

impl Client {
    pub fn new(host: &str) -> Result<Self> {
        let addr = normalize_host(host)?;
        let http = reqwest::Client::builder()
            // 局域网直连：绕过系统/环境代理（Clash 等），避免 http_proxy 把内网请求带偏
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(180))
            .build()
            .context("创建 HTTP 客户端失败")?;
        Ok(Self {
            http,
            http_base: format!("http://{addr}"),
            ws_base: format!("ws://{addr}"),
            addr,
        })
    }

    pub async fn info(&self) -> Result<Value> {
        let url = format!("{}/api/info", self.http_base);
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .with_context(|| format!("无法连接 KidBox 主机 {url}（请确认 kidbox-host 已启动且在同一局域网）"))?;
        read_json(resp).await
    }

    /// 上传 `.tar.gz` 部署；`auto_launch=true` 时主机自动停旧启新。
    pub async fn deploy(&self, tar_gz: &[u8], auto_launch: bool) -> Result<DeployResponse> {
        let url = format!(
            "{}/api/deploy?auto_launch={}",
            self.http_base,
            if auto_launch { "true" } else { "false" }
        );
        let resp = self
            .http
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/gzip")
            .body(tar_gz.to_vec())
            .send()
            .await
            .with_context(|| format!("上传部署包失败: {url}"))?;
        let v = read_json(resp).await?;
        let dep: DeployResponse =
            serde_json::from_value(v).context("主机返回了无法识别的部署响应")?;
        if !dep.ok {
            bail!("主机报告部署失败（ok=false）");
        }
        Ok(dep)
    }

    /// 停止当前应用（回桌面）。
    pub async fn stop(&self) -> Result<Value> {
        let url = format!("{}/api/apps/stop", self.http_base);
        let resp = self
            .http
            .post(&url)
            .send()
            .await
            .with_context(|| format!("请求停止应用失败: {url}"))?;
        read_json(resp).await
    }

    /// 连接 `WS /api/logs` 实时打印日志（不过滤 app），直到 Ctrl+C 或服务端关闭。
    ///
    /// `stop_on_exit=true` 时按 Ctrl+C 会顺便调用 `POST /api/apps/stop`。
    pub async fn follow_logs(&self, style: &TermStyle, stop_on_exit: bool) -> Result<()> {
        self.follow_logs_opt(style, stop_on_exit, None).await
    }

    /// 只打印指定 `app_id` 的日志（push / run-bin 部署后使用，过滤掉服务端
    /// 历史缓冲中上一个应用的残留日志；仍保留本次应用启动早期补发的日志）。
    pub async fn follow_logs_for_app(
        &self,
        style: &TermStyle,
        stop_on_exit: bool,
        app_id: &str,
    ) -> Result<()> {
        self.follow_logs_opt(style, stop_on_exit, Some(app_id.to_string()))
            .await
    }

    async fn follow_logs_opt(
        &self,
        style: &TermStyle,
        stop_on_exit: bool,
        app_filter: Option<String>,
    ) -> Result<()> {
        let url = format!("{}/api/logs", self.ws_base);
        println!(
            "{}",
            style.bold_cyan(&format!(
                "── 实时日志 {} ──{}{}",
                url,
                match app_filter.as_deref() {
                    Some(id) => format!(" 仅显示应用 {id} ──"),
                    None => String::new(),
                },
                if stop_on_exit {
                    " Ctrl+C 退出（并停止当前应用）"
                } else {
                    " Ctrl+C 退出"
                }
            ))
        );

        let (ws_stream, _resp) = tokio_tungstenite::connect_async(url.as_str())
            .await
            .with_context(|| format!("连接日志 WebSocket 失败: {url}"))?;
        let (mut write, mut read) = ws_stream.split();

        let mut ctrl_c = Box::pin(tokio::signal::ctrl_c());
        loop {
            tokio::select! {
                biased;
                _ = &mut ctrl_c => {
                    println!();
                    println!("{}", style.yellow("⏹ 已退出日志监听"));
                    let _ = write.close().await;
                    if stop_on_exit {
                        match self.stop().await {
                            Ok(v) => println!(
                                "{} {}",
                                style.bold_green("⏹ 已请求停止当前应用:"),
                                format_state(&v)
                            ),
                            Err(e) => eprintln!("{} 停止应用失败: {e:#}", style.bold_red("错误:")),
                        }
                    }
                    break;
                }
                msg = read.next() => match msg {
                    Some(Ok(Message::Text(text))) => {
                        print_log_line_filtered(style, text.as_str(), app_filter.as_deref());
                    }
                    Some(Ok(Message::Binary(_))) => {}
                    Some(Ok(Message::Ping(payload))) => {
                        let _ = write.send(Message::Pong(payload)).await;
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        println!();
                        println!("{}", style.yellow("! 主机日志流已关闭"));
                        break;
                    }
                    Some(Err(e)) => {
                        eprintln!();
                        eprintln!("{} 日志流读取失败: {e}", style.yellow("!"));
                        break;
                    }
                    Some(Ok(_)) => {}
                }
            }
        }
        Ok(())
    }
}

async fn read_json(resp: reqwest::Response) -> Result<Value> {
    let status = resp.status();
    let text = resp.text().await.context("读取 HTTP 响应体失败")?;
    if !status.is_success() {
        // 主机错误统一为 { "ok": false, "error": "..." }
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string))
            .unwrap_or_else(|| text.trim().to_string());
        bail!("主机返回 HTTP {}: {}", status.as_u16(), msg);
    }
    serde_json::from_str(&text).with_context(|| format!("解析主机响应 JSON 失败: {text}"))
}

/// 把主机日志事件按流类型彩色打印到终端；`app_filter=Some(id)` 时只打印该应用的日志事件。
pub fn print_log_line_filtered(style: &TermStyle, json_text: &str, app_filter: Option<&str>) {
    let ev: LogEvent = match serde_json::from_str(json_text) {
        Ok(ev) => ev,
        Err(_) => {
            if app_filter.is_none() {
                println!("{}", style.dim(json_text));
            }
            return;
        }
    };
    if let Some(filter) = app_filter {
        if ev.app_id.as_deref() != Some(filter) {
            return;
        }
    }
    let stream = ev.stream.as_str();
    let (tag, colored) = match stream {
        "stdout" => ("stdout", style.green(&ev.line)),
        "stderr" => ("stderr", style.red(&ev.line)),
        _ => ("system", style.yellow(&ev.line)),
    };
    let tag_text = format!("[{tag}]");
    let painted_tag = match stream {
        "stdout" => style.bold_green(&tag_text),
        "stderr" => style.bold_red(&tag_text),
        _ => style.bold_yellow(&tag_text),
    };
    match ev.app_id.as_deref() {
        Some(id) if !id.is_empty() => {
            println!("{} {} {}", painted_tag, style.dim(&format!("[{id}]")), colored);
        }
        _ => println!("{} {}", painted_tag, colored),
    }
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
}

/// 把 `/api/info` 或 `/api/*` 响应里的 `state` 字段转成简短中文描述。
pub fn format_state(v: &Value) -> String {
    // 兼容三种输入：
    // - /api/info 响应：{ device_name, state: { state: "running", ... } }
    // - /api/deploy 的 state 字段：{ state: "running", app_id: ... }
    // - /api/apps/stop 响应：{ ok, state: { state: "idle" } }
    let state = match v.get("state") {
        Some(inner) if inner.is_object() => inner,
        _ => v,
    };
    match state.get("state").and_then(|s| s.as_str()) {
        Some("running") => {
            let id = state.get("app_id").and_then(|x| x.as_str()).unwrap_or("?");
            format!("运行中（{id}）")
        }
        Some("crashed") => {
            let id = state.get("app_id").and_then(|x| x.as_str()).unwrap_or("?");
            let code = state
                .get("exit_code")
                .and_then(|x| x.as_i64())
                .map(|c| c.to_string())
                .unwrap_or_else(|| "?".to_string());
            format!("崩溃（{id}, 退出码 {code}）")
        }
        Some("idle") | None => "空闲（Home 桌面）".to_string(),
        Some(other) => other.to_string(),
    }
}
