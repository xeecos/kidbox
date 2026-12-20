//! 局域网通信服务：mDNS 广播 + HTTP/WebSocket API。
//!
//! 运行在独立 OS 线程的 Tokio Runtime 中，与 egui 主线程解耦：
//! - `GET  /api/info`                 设备名、局域网 IP、运行状态、内存占用
//! - `GET  /api/apps`                 已安装应用列表
//! - `GET  /api/apps/{id}/icon`       应用封面图片字节
//! - `POST /api/deploy?auto_launch=`  上传 `.tar.gz` 安装（可选自动停旧启新）
//! - `POST /api/apps/{id}/launch`     启动应用
//! - `POST /api/apps/stop`            停止当前应用（回桌面）
//! - `DELETE /api/apps/{id}`          卸载应用
//! - `GET  /api/logs`                 WebSocket，实时推送 `LogEvent` JSON（先补发最近 20 条）
//!
//! 所有错误统一返回 `{ "ok": false, "error": "..." }`（HTTP 4xx/5xx）。

use crate::apps::{AppInfo, AppRepository};
use crate::config::Config;
use crate::supervisor::{LogEvent, RuntimeState, Supervisor};
use anyhow::{Context, Result};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::stream::SplitSink;
use futures_util::{SinkExt, StreamExt};
use mdns_sd::{ServiceDaemon, ServiceInfo};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::{SocketAddr, UdpSocket};
use std::sync::Arc;
use std::time::Instant;
use sysinfo::System;
use tokio::net::TcpListener;
use tokio::sync::broadcast;

/// 部署包最大 256 MiB（紧凑的游戏/资源包足够，避免 2GB 设备被单请求打爆内存）。
const MAX_DEPLOY_BYTES: usize = 256 * 1024 * 1024;
/// WebSocket 连接时补发的历史日志条数。
const WS_HISTORY_LINES: usize = 20;
/// mDNS 服务类型。
pub const MDNS_SERVICE_TYPE: &str = "_kidbox._tcp.local.";

/// 在独立 OS 线程中启动 Tokio Runtime 并运行服务器（不阻塞调用方）。
pub fn spawn_server_thread(
    config: Config,
    repo: Arc<AppRepository>,
    supervisor: Arc<Supervisor>,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("kidbox-server".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .thread_name("kidbox-net")
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("[server] 创建网络运行时失败: {e}");
                    return;
                }
            };
            if let Err(e) = rt.block_on(run_server(config, repo, supervisor)) {
                eprintln!("[server] 服务异常退出: {e:#}");
            }
        })
}

#[derive(Clone)]
struct ApiState {
    config: Arc<Config>,
    repo: Arc<AppRepository>,
    supervisor: Arc<Supervisor>,
    started_at: Instant,
    ip: String,
}

async fn run_server(
    config: Config,
    repo: Arc<AppRepository>,
    supervisor: Arc<Supervisor>,
) -> Result<()> {
    let ip = detect_local_ip();
    let addr = SocketAddr::from(([0u8, 0, 0, 0], config.port));
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("无法监听 0.0.0.0:{}（端口被占用？）", config.port))?;

    // 保持 mdns 守护进程存活（drop 时会注销服务）
    let _mdns = start_mdns(&config, &ip);

    let state = ApiState {
        config: Arc::new(config.clone()),
        repo,
        supervisor,
        started_at: Instant::now(),
        ip,
    };
    let router = build_router(state.clone());

    eprintln!(
        "[server] KidBox '{}' 已就绪: http://{}:{}/api/info | mDNS {} | 设备 {}",
        state.config.device_name,
        state.ip,
        state.config.port,
        MDNS_SERVICE_TYPE,
        state.config.device_name,
    );

    axum::serve(listener, router)
        .await
        .context("HTTP 服务运行失败")?;
    Ok(())
}

fn build_router(state: ApiState) -> Router {
    Router::new()
        .route("/api/info", get(info_handler))
        .route("/api/apps", get(apps_handler))
        .route("/api/deploy", post(deploy_handler))
        .route("/api/apps/stop", post(stop_handler))
        .route("/api/apps/{id}/launch", post(launch_handler))
        .route("/api/apps/{id}/icon", get(icon_handler))
        .route("/api/apps/{id}", delete(delete_handler))
        .route("/api/logs", get(ws_logs_handler))
        .layer(DefaultBodyLimit::max(MAX_DEPLOY_BYTES))
        .with_state(state)
}

// ============================================================================
// 错误响应
// ============================================================================

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }

    /// 把 anyhow 错误映射成 HTTP 状态：业务/校验错误 400，找不到应用 404。
    fn from_app(err: anyhow::Error) -> Self {
        let message = format!("{err:#}");
        let status = if message.contains("不存在") {
            StatusCode::NOT_FOUND
        } else {
            StatusCode::BAD_REQUEST
        };
        Self { status, message }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(serde_json::json!({ "ok": false, "error": self.message })),
        )
            .into_response()
    }
}

// ============================================================================
// 响应结构
// ============================================================================

#[derive(Debug, Serialize)]
struct MemoryInfo {
    total_mb: u64,
    used_mb: u64,
    available_mb: u64,
}

#[derive(Debug, Serialize)]
struct InfoResponse {
    device_name: String,
    version: String,
    ip: String,
    port: u16,
    state: RuntimeState,
    memory: MemoryInfo,
    uptime_secs: u64,
}

#[derive(Debug, Serialize)]
struct AppsResponse {
    apps: Vec<AppInfo>,
}

#[derive(Debug, Serialize)]
struct DeployResponse {
    ok: bool,
    app: AppInfo,
    launched: bool,
    state: RuntimeState,
}

#[derive(Debug, Serialize)]
struct LaunchResponse {
    ok: bool,
    state: RuntimeState,
}

#[derive(Debug, Serialize)]
struct StopResponse {
    ok: bool,
    state: RuntimeState,
}

#[derive(Debug, Serialize)]
struct DeleteResponse {
    ok: bool,
    removed: String,
    state: RuntimeState,
}

// ============================================================================
// 各接口处理
// ============================================================================

async fn info_handler(State(st): State<ApiState>) -> Json<InfoResponse> {
    let memory = read_memory_info();
    Json(InfoResponse {
        device_name: st.config.device_name.clone(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        ip: st.ip.clone(),
        port: st.config.port,
        state: st.supervisor.state(),
        memory,
        uptime_secs: st.started_at.elapsed().as_secs(),
    })
}

async fn apps_handler(State(st): State<ApiState>) -> Result<Json<AppsResponse>, ApiError> {
    let repo = st.repo.clone();
    let apps = tokio::task::spawn_blocking(move || repo.list_apps())
        .await
        .map_err(|e| ApiError::internal(format!("扫描应用任务失败: {e}")))?
        .map_err(|e| ApiError::internal(format!("扫描应用失败: {e:#}")))?;
    Ok(Json(AppsResponse { apps }))
}

async fn launch_handler(
    State(st): State<ApiState>,
    Path(id): Path<String>,
) -> Result<Json<LaunchResponse>, ApiError> {
    st.supervisor.start_app(&id).await.map_err(ApiError::from_app)?;
    let state = st.supervisor.state();
    Ok(Json(LaunchResponse { ok: true, state }))
}

async fn stop_handler(State(st): State<ApiState>) -> Result<Json<StopResponse>, ApiError> {
    st.supervisor
        .stop_current()
        .await
        .map_err(|e| ApiError::internal(format!("停止应用失败: {e:#}")))?;
    let state = st.supervisor.state();
    Ok(Json(StopResponse { ok: true, state }))
}

#[derive(Debug, Deserialize)]
struct DeployQuery {
    #[serde(default, deserialize_with = "de_boolish")]
    auto_launch: Option<bool>,
}

/// 接受 `true/false`、`1/0`、`yes/no`、`on/off`（大小写不敏感）。
fn de_boolish<'de, D>(de: D) -> std::result::Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Option::<String>::deserialize(de)?;
    match raw {
        None => Ok(None),
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(Some(true)),
            "false" | "0" | "no" | "off" | "" => Ok(Some(false)),
            other => Err(serde::de::Error::custom(format!(
                "auto_launch 需要布尔值，收到: {other}"
            ))),
        },
    }
}

async fn deploy_handler(
    State(st): State<ApiState>,
    Query(q): Query<DeployQuery>,
    body: axum::body::Bytes,
) -> Result<Json<DeployResponse>, ApiError> {
    if body.is_empty() {
        return Err(ApiError::bad("请求体为空：请把 .tar.gz 字节流作为请求体上传"));
    }
    let auto_launch = q.auto_launch.unwrap_or(false);

    // 解压 + 校验 + 原子替换在阻塞线程执行（避免卡住 async worker）
    let repo = st.repo.clone();
    let data = body.to_vec();
    let app = tokio::task::spawn_blocking(move || repo.install_from_tar_gz(&data))
        .await
        .map_err(|e| ApiError::internal(format!("安装任务失败: {e}")))?
        .map_err(ApiError::from_app)?;

    // 若部署的正是当前运行应用，或要求自动启动：先停掉当前应用
    let deploying_running = matches!(
        st.supervisor.state(),
        RuntimeState::Running { ref app_id } if app_id == &app.id
    );
    if auto_launch || deploying_running {
        st.supervisor
            .stop_current()
            .await
            .map_err(|e| ApiError::internal(format!("停止当前应用失败: {e:#}")))?;
    }

    let mut launched = false;
    if auto_launch {
        st.supervisor
            .start_app(&app.id)
            .await
            .map_err(ApiError::from_app)?;
        launched = true;
    }

    let state = st.supervisor.state();
    Ok(Json(DeployResponse {
        ok: true,
        app,
        launched,
        state,
    }))
}

async fn delete_handler(
    State(st): State<ApiState>,
    Path(id): Path<String>,
) -> Result<Json<DeleteResponse>, ApiError> {
    AppRepository::validate_id(&id).map_err(ApiError::from_app)?;

    // 卸载运行中的应用前先停掉（正在运行的同一应用 / 任何当前应用都以回桌面为准）
    let busy = match st.supervisor.state() {
        RuntimeState::Running { app_id } if app_id == id => true,
        RuntimeState::Crashed { app_id, .. } if app_id == id => true,
        _ => false,
    };
    if busy {
        st.supervisor
            .stop_current()
            .await
            .map_err(|e| ApiError::internal(format!("停止应用失败: {e:#}")))?;
    }

    let repo = st.repo.clone();
    let id_for_task = id.clone();
    tokio::task::spawn_blocking(move || repo.remove_app(&id_for_task))
        .await
        .map_err(|e| ApiError::internal(format!("卸载任务失败: {e}")))?
        .map_err(ApiError::from_app)?;

    let state = st.supervisor.state();
    Ok(Json(DeleteResponse {
        ok: true,
        removed: id,
        state,
    }))
}

async fn icon_handler(
    State(st): State<ApiState>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let repo = st.repo.clone();
    let id_for_task = id.clone();
    let cover = tokio::task::spawn_blocking(move || repo.read_cover(&id_for_task))
        .await
        .map_err(|e| ApiError::internal(format!("读取封面任务失败: {e}")))?
        .map_err(ApiError::from_app)?;

    match cover {
        None => Err(ApiError::not_found(format!("应用 {id} 没有封面"))),
        Some(c) => Ok((
            [
                (header::CONTENT_TYPE, c.content_type),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            c.bytes,
        )
            .into_response()),
    }
}

async fn ws_logs_handler(State(st): State<ApiState>, ws: WebSocketUpgrade) -> Response {
    // 先订阅再补发历史，避免中间漏事件
    let rx = st.supervisor.subscribe_logs();
    let history = st.supervisor.recent_logs(WS_HISTORY_LINES);
    ws.on_upgrade(move |socket| log_socket(socket, rx, history))
}

async fn log_socket(
    socket: WebSocket,
    mut rx: broadcast::Receiver<LogEvent>,
    history: Vec<LogEvent>,
) {
    let (mut tx, mut rx_ws) = socket.split();

    // 连上先补发最近 20 条历史
    for ev in &history {
        if !send_log_event(&mut tx, ev).await {
            return;
        }
    }

    loop {
        tokio::select! {
            ev = rx.recv() => match ev {
                Ok(ev) => {
                    if !send_log_event(&mut tx, &ev).await {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    let ev = LogEvent::system(format!("[日志流] 客户端消费过慢，已跳过 {skipped} 条日志"));
                    if !send_log_event(&mut tx, &ev).await {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Closed) => break,
            },
            incoming = rx_ws.next() => match incoming {
                None => break,
                Some(Err(_)) => break,
                Some(Ok(Message::Close(_))) => break,
                Some(Ok(Message::Ping(payload))) => {
                    if tx.send(Message::Pong(payload)).await.is_err() {
                        break;
                    }
                }
                Some(Ok(_)) => {} // 忽略客户端文本/二进制/Pong
            },
        }
    }
}

async fn send_log_event(
    tx: &mut SplitSink<WebSocket, Message>,
    ev: &LogEvent,
) -> bool {
    let Ok(text) = serde_json::to_string(ev) else {
        return true; // 序列化失败（理论上不会）不中断连接
    };
    tx.send(Message::Text(text.into())).await.is_ok()
}

// ============================================================================
// 系统信息 / mDNS / 网络辅助
// ============================================================================

fn read_memory_info() -> MemoryInfo {
    // sysinfo 0.40：System::new() 返回 Result；失败时返回 0 占位而不让接口 500
    let mut sys = match System::new() {
        Ok(s) => s,
        Err(_) => {
            return MemoryInfo {
                total_mb: 0,
                used_mb: 0,
                available_mb: 0,
            }
        }
    };
    sys.refresh_memory();
    const MB: u64 = 1024 * 1024;
    MemoryInfo {
        total_mb: sys.total_memory() / MB,
        used_mb: sys.used_memory() / MB,
        available_mb: sys.available_memory() / MB,
    }
}

/// 探测本机局域网 IP：UDP connect 只做路由选择不会真的发包；失败回退 127.0.0.1。
pub fn detect_local_ip() -> String {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("8.8.8.8:80").is_ok() {
            if let Ok(addr) = sock.local_addr() {
                let ip = addr.ip();
                if !ip.is_unspecified() && !ip.is_loopback() {
                    return ip.to_string();
                }
            }
        }
    }
    "127.0.0.1".to_string()
}

fn sanitize_mdns_label(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    let short: String = trimmed.chars().take(32).collect();
    if short.is_empty() {
        "kidbox".to_string()
    } else {
        short
    }
}

/// 注册 `_kidbox._tcp.local.` 服务（含设备名、端口、版本 TXT 记录）。
/// 失败只打印警告并返回 `None`，不影响 HTTP API 使用。
fn start_mdns(config: &Config, ip: &str) -> Option<ServiceDaemon> {
    let daemon = match ServiceDaemon::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[server] mDNS 守护进程创建失败（LAN 自动发现不可用，HTTP API 正常）: {e}");
            return None;
        }
    };

    let label = sanitize_mdns_label(&config.device_name);
    let hostname = format!("{label}.local.");
    let instance = config.device_name.trim();
    let instance = if instance.is_empty() { "KidBox" } else { instance };

    let mut props: HashMap<String, String> = HashMap::new();
    props.insert("device".to_string(), config.device_name.clone());
    props.insert("version".to_string(), env!("CARGO_PKG_VERSION").to_string());
    props.insert("port".to_string(), config.port.to_string());
    props.insert("api".to_string(), "/api".to_string());
    props.insert("os".to_string(), std::env::consts::OS.to_string());

    let loopback = ip == "127.0.0.1" || ip.is_empty();
    let base = if loopback {
        ServiceInfo::new(MDNS_SERVICE_TYPE, instance, &hostname, "", config.port, props)
    } else {
        ServiceInfo::new(MDNS_SERVICE_TYPE, instance, &hostname, ip, config.port, props)
    };
    let service_info = match base {
        Ok(info) => {
            if loopback {
                info.enable_addr_auto()
            } else {
                info
            }
        }
        Err(e) => {
            eprintln!("[server] mDNS 服务信息构造失败（设备名含非法字符？）: {e}");
            return None;
        }
    };

    if let Err(e) = daemon.register(service_info) {
        eprintln!("[server] mDNS 注册失败: {e}");
        return None;
    }
    Some(daemon)
}
