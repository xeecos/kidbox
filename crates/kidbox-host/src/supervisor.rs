//! 子进程守护与监管引擎。
//!
//! 职责：
//! - 维护主机全局状态：`Idle` / `Running(app_id)` / `Crashed { app_id, exit_code, tail_logs }`
//! - 按应用的 `runtime` 启动子进程（native / python3 / lua），工作目录为应用目录
//! - Unix：子进程单独成组（`process_group(0)`），停止时对**整个进程组**发 `SIGTERM`，
//!   2 秒后仍未退出则 `SIGKILL`，避免脚本/游戏派生的孙进程残留
//! - 非 Unix（Windows 调试）：降级为 `child.kill()`，保证桌面 `cargo check` / 运行可用
//! - 异步逐行捕获 stdout/stderr：最近 50 行留在内存用于崩溃弹窗，同时通过
//!   `broadcast` 实时推给 WebSocket 客户端
//! - 状态变化通过 `watch` 通道 + 可选唤醒回调（例如 `egui::Context::request_repaint`）
//!   通知主线程刷新界面

use crate::apps::{AppRepository, RuntimeKind};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::runtime::Handle;
use tokio::sync::{broadcast, oneshot, watch, Mutex as AsyncMutex};
use tokio::time::timeout;

/// 最近日志环形缓冲容量（供 WebSocket 补发等）。
pub const RECENT_LOG_CAPACITY: usize = 300;
/// 崩溃时保留的最近输出行数。
pub const CRASH_TAIL_LINES: usize = 50;
/// 日志广播通道容量。
pub const LOG_BROADCAST_CAPACITY: usize = 512;
/// 停止子进程时 SIGTERM 到 SIGKILL 的宽限时间。
pub const STOP_GRACE: Duration = Duration::from_secs(2);
/// 单行日志的最大字节数（超出截断，防止刷屏占内存）。
const MAX_LINE_BYTES: usize = 8 * 1024;

/// 当前 Unix 毫秒时间戳（只用于日志/展示，不参与安全判断）。
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// 全局运行状态。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum RuntimeState {
    /// 桌面空闲，没有应用运行。
    Idle,
    /// 某个应用正在运行。
    Running { app_id: String },
    /// 应用异常退出，等待界面弹窗展示 tail_logs 或用户重启/返回桌面。
    Crashed {
        app_id: String,
        exit_code: Option<i32>,
        tail_logs: Vec<String>,
    },
}

/// 日志流来源。
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogStream {
    Stdout,
    Stderr,
    /// 主机自身产生的系统消息（启动/停止/崩溃等）。
    System,
}

impl std::fmt::Display for LogStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LogStream::Stdout => "stdout",
            LogStream::Stderr => "stderr",
            LogStream::System => "system",
        })
    }
}

/// 实时日志事件（WebSocket 推送 JSON）。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LogEvent {
    pub ts_ms: u64,
    pub app_id: Option<String>,
    pub stream: LogStream,
    pub line: String,
}

impl LogEvent {
    pub fn system(line: impl Into<String>) -> Self {
        Self {
            ts_ms: now_ms(),
            app_id: None,
            stream: LogStream::System,
            line: line.into(),
        }
    }
}

/// 状态变化时的 UI 唤醒回调（桌面端通常调用 `egui::Context::request_repaint`）。
pub type WakeCallback = Arc<dyn Fn() + Send + Sync>;

/// 正在运行的应用句柄（内部使用）。
struct RunningApp {
    app_id: String,
    pid: u32,
    generation: u64,
    stopped: Arc<AtomicBool>,
    stop_tx: Option<oneshot::Sender<()>>,
    done_rx: watch::Receiver<bool>,
}

struct SupervisorInner {
    repo: Arc<AppRepository>,
    /// 创建时所在 Tokio runtime 的句柄，供同步 API（热键线程）派生异步任务。
    rt: Handle,
    state_tx: watch::Sender<RuntimeState>,
    log_tx: broadcast::Sender<LogEvent>,
    recent_logs: Mutex<VecDeque<LogEvent>>,
    /// 当前运行应用的最近 50 行输出（崩溃时快照）。
    tail_logs: Mutex<VecDeque<String>>,
    current: AsyncMutex<Option<RunningApp>>,
    generation: AtomicU64,
    wake_cb: Mutex<Option<WakeCallback>>,
}

impl SupervisorInner {
    fn push_recent(&self, ev: &LogEvent) {
        let mut q = self.recent_logs.lock().unwrap_or_else(|e| e.into_inner());
        while q.len() >= RECENT_LOG_CAPACITY {
            q.pop_front();
        }
        q.push_back(ev.clone());
    }

    /// 记录一条日志：写环形缓冲、推 broadcast；子进程输出还会写入崩溃尾部缓冲。
    fn emit_log(&self, app_id: Option<&str>, stream: LogStream, line: String) {
        let ev = LogEvent {
            ts_ms: now_ms(),
            app_id: app_id.map(|s| s.to_string()),
            stream,
            line,
        };
        self.push_recent(&ev);
        if matches!(stream, LogStream::Stdout | LogStream::Stderr) {
            let mut tail = self.tail_logs.lock().unwrap_or_else(|e| e.into_inner());
            while tail.len() >= CRASH_TAIL_LINES {
                tail.pop_front();
            }
            tail.push_back(format!("[{stream}] {}", ev.line));
        }
        // 没有接收者时 send 返回 Err（忽略即可）
        let _ = self.log_tx.send(ev);
    }

    fn wake_ui(&self) {
        let cb = self.wake_cb.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(cb) = cb {
            cb();
        }
    }

    fn set_state(&self, new_state: RuntimeState) {
        let _ = self.state_tx.send_replace(new_state);
        self.wake_ui();
    }
}

/// 监管引擎句柄（Clone 廉价，可跨线程共享）。
#[derive(Clone)]
pub struct Supervisor {
    inner: Arc<SupervisorInner>,
}

impl Supervisor {
    /// 必须在 Tokio runtime 上下文内调用（如 `#[tokio::main]` 或 `rt.enter()` 之后）。
    pub fn new(repo: Arc<AppRepository>) -> Result<Arc<Self>> {
        let rt = Handle::try_current()
            .map_err(|_| anyhow!("Supervisor::new 必须在 Tokio Runtime 上下文中创建"))?;
        let (state_tx, _) = watch::channel(RuntimeState::Idle);
        let (log_tx, _) = broadcast::channel(LOG_BROADCAST_CAPACITY);
        Ok(Arc::new(Self {
            inner: Arc::new(SupervisorInner {
                repo,
                rt,
                state_tx,
                log_tx,
                recent_logs: Mutex::new(VecDeque::with_capacity(RECENT_LOG_CAPACITY)),
                tail_logs: Mutex::new(VecDeque::with_capacity(CRASH_TAIL_LINES)),
                current: AsyncMutex::new(None),
                generation: AtomicU64::new(0),
                wake_cb: Mutex::new(None),
            }),
        }))
    }

    /// 当前全局状态快照。
    pub fn state(&self) -> RuntimeState {
        self.inner.state_tx.borrow().clone()
    }

    /// 订阅状态变化（`watch` 通道，egui 线程可 `try_changed()` 或配合唤醒回调）。
    #[allow(dead_code)] // 阶段 3 UI 主循环使用
    pub fn subscribe_state(&self) -> watch::Receiver<RuntimeState> {
        self.inner.state_tx.subscribe()
    }

    /// 订阅实时日志广播。
    pub fn subscribe_logs(&self) -> broadcast::Receiver<LogEvent> {
        self.inner.log_tx.subscribe()
    }

    /// 最近 `limit` 条历史日志（按时间顺序，最多返回全部环形缓冲）。
    pub fn recent_logs(&self, limit: usize) -> Vec<LogEvent> {
        let q = self.inner.recent_logs.lock().unwrap_or_else(|e| e.into_inner());
        let skip = q.len().saturating_sub(limit);
        q.iter().skip(skip).cloned().collect()
    }

    /// 注入界面唤醒回调（状态变化时触发，可在其中调用 `ctx.request_repaint()`）。
    #[allow(dead_code)] // 阶段 3 UI 主循环注入 egui 重绘回调
    pub fn set_wake_callback<F>(&self, cb: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        *self.inner.wake_cb.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(cb));
    }

    /// 主动写一条主机系统日志（启动/停止/崩溃/热键等）。
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn push_system_log(&self, line: impl Into<String>) {
        let ev = LogEvent::system(line);
        self.inner.push_recent(&ev);
        let _ = self.inner.log_tx.send(ev);
    }

    /// 当前正在运行的应用 ID（Crashed/Idle 时返回 None）。
    #[allow(dead_code)] // 阶段 3 UI 使用
    pub fn current_app_id(&self) -> Option<String> {
        match self.state() {
            RuntimeState::Running { app_id } => Some(app_id),
            _ => None,
        }
    }

    /// 启动应用（会先停掉当前运行的应用/清掉崩溃提示）。
    pub async fn start_app(&self, app_id: &str) -> Result<()> {
        // 先停掉旧应用，避免两个应用同时占屏/占音频
        self.stop_current().await?;

        let (info, dir, entry_abs) = self.inner.repo.resolve_app(app_id)?;

        // 准备命令行：按 runtime 选择解释器 / 直接执行
        let mut cmd = match info.runtime {
            RuntimeKind::Native => {
                #[cfg(unix)]
                {
                    // 自动赋予可执行权限（+x），保留已有权限位
                    use std::os::unix::fs::PermissionsExt;
                    let meta = std::fs::metadata(&entry_abs)
                        .with_context(|| format!("读取入口文件属性失败: {}", entry_abs.display()))?;
                    let mut perm = meta.permissions();
                    let mode = perm.mode();
                    if mode & 0o111 == 0 {
                        perm.set_mode(mode | 0o755);
                        std::fs::set_permissions(&entry_abs, perm).with_context(|| {
                            format!("为入口文件添加 +x 权限失败: {}", entry_abs.display())
                        })?;
                    }
                }
                Command::new(&entry_abs)
            }
            RuntimeKind::Python => {
                let mut c = Command::new("python3");
                c.arg(&entry_abs);
                c
            }
            RuntimeKind::Lua => {
                let mut c = Command::new("lua");
                c.arg(&entry_abs);
                c
            }
        };

        cmd.current_dir(&dir)
            .env("KIDBOX_APP_ID", &info.id)
            .env("KIDBOX_APP_DIR", &dir)
            .env("KIDBOX_APP_NAME", &info.name)
            .env("KIDBOX_DATA_DIR", self.inner.repo.data_dir())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        // Unix：放进独立进程组，便于整组清理；Windows：创建新进程组（仅用于调试降级）
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        #[cfg(windows)]
        {
            // CREATE_NEW_PROCESS_GROUP = 0x00000200
            cmd.creation_flags(0x0000_0200);
        }

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "启动应用失败: {} (runtime={}, entry={})",
                info.id,
                info.runtime,
                entry_abs.display()
            )
        })?;
        let pid = child.id().ok_or_else(|| anyhow!("子进程已退出，无法获取 PID"))?;

        // 新一轮运行：清空旧 tail 缓冲
        self.inner
            .tail_logs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();

        let generation = self.inner.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let stopped = Arc::new(AtomicBool::new(false));
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (done_tx, done_rx) = watch::channel(false);

        {
            let mut cur = self.inner.current.lock().await;
            *cur = Some(RunningApp {
                app_id: info.id.clone(),
                pid,
                generation,
                stopped: stopped.clone(),
                stop_tx: Some(stop_tx),
                done_rx,
            });
        }

        // 异步逐行泵出 stdout / stderr
        if let Some(out) = child.stdout.take() {
            tokio::spawn(pump_reader(
                out,
                info.id.clone(),
                LogStream::Stdout,
                self.inner.clone(),
            ));
        }
        if let Some(err) = child.stderr.take() {
            tokio::spawn(pump_reader(
                err,
                info.id.clone(),
                LogStream::Stderr,
                self.inner.clone(),
            ));
        }

        // 先通知界面 Running，再写启动日志
        self.inner.set_state(RuntimeState::Running {
            app_id: info.id.clone(),
        });
        self.inner.emit_log(
            Some(&info.id),
            LogStream::System,
            format!(
                "启动应用 {} ({}) runtime={} pid={}",
                info.name, info.id, info.runtime, pid
            ),
        );

        // 监管任务：等退出或等停止信号
        tokio::spawn(monitor_child(
            self.inner.clone(),
            child,
            pid,
            info.id.clone(),
            generation,
            stopped,
            stop_rx,
            done_tx,
        ));

        Ok(())
    }

    /// 停止当前应用（或清除 Crashed 状态回到 Idle）。
    ///
    /// Unix 上向整个进程组发 SIGTERM，2 秒未退出则 SIGKILL 并等待回收，
    /// 保证子进程派生的孙进程一起结束。
    pub async fn stop_current(&self) -> Result<()> {
        let running = { self.inner.current.lock().await.take() };
        if let Some(mut run) = running {
            // 使该代际的 monitor 不再发布 Crashed 状态
            self.inner.generation.fetch_add(1, Ordering::SeqCst);
            run.stopped.store(true, Ordering::SeqCst);
            if let Some(tx) = run.stop_tx.take() {
                let _ = tx.send(());
            }
            // 等 monitor 完成终止与回收（最多 6 秒；正常最多 2 秒 + 回收时间）
            let mut done = run.done_rx.clone();
            if !*done.borrow() {
                let _ = timeout(Duration::from_secs(6), async {
                    while !*done.borrow() {
                        if done.changed().await.is_err() {
                            break;
                        }
                    }
                })
                .await;
            }
            self.inner.emit_log(
                Some(&run.app_id),
                LogStream::System,
                format!("已停止应用 {} (pid {})", run.app_id, run.pid),
            );
            self.inner.set_state(RuntimeState::Idle);
        } else if self.state() != RuntimeState::Idle {
            // Crashed 状态下点"返回桌面"或新部署前清理
            self.inner.set_state(RuntimeState::Idle);
        }
        Ok(())
    }

    /// 同步触发启动应用（供 egui UI 线程调用）；失败时进入 `Crashed` 让界面展示错误。
    pub fn trigger_start_app(&self, app_id: &str) {
        let me = self.clone();
        let id = app_id.to_string();
        self.inner.rt.spawn(async move {
            if let Err(e) = me.start_app(&id).await {
                let msg = format!("启动应用 {id} 失败: {e:#}");
                eprintln!("[supervisor] {msg}");
                me.inner.emit_log(Some(&id), LogStream::System, msg.clone());
                me.inner.set_state(RuntimeState::Crashed {
                    app_id: id,
                    exit_code: None,
                    tail_logs: vec![msg],
                });
            }
        });
    }

    /// 同步触发停止当前应用（供热键线程 / 非 async 上下文调用）。
    /// 实际停止任务 spawn 到创建 Supervisor 时的 Tokio runtime 中执行。
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn trigger_stop_current(&self) {
        let me = self.clone();
        self.inner.rt.spawn(async move {
            if let Err(e) = me.stop_current().await {
                eprintln!("[supervisor] 强制停止当前应用失败: {e:#}");
            }
        });
    }

    /// 进程退出前清理。
    pub async fn shutdown(&self) {
        let _ = self.stop_current().await;
    }
}

/// 逐行泵出子进程输出：按字节读到 `\n`，避免非 UTF-8 导致任务中断。
async fn pump_reader<R>(mut reader: R, app_id: String, stream: LogStream, inner: Arc<SupervisorInner>)
where
    R: AsyncRead + Unpin,
{
    let mut line_buf: Vec<u8> = Vec::with_capacity(256);
    let mut chunk = [0u8; 2048];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) => break,
            Ok(n) => {
                for &b in &chunk[..n] {
                    if b == b'\n' {
                        let line = String::from_utf8_lossy(&line_buf)
                            .trim_end_matches('\r')
                            .to_string();
                        inner.emit_log(Some(&app_id), stream, line);
                        line_buf.clear();
                    } else if line_buf.len() < MAX_LINE_BYTES {
                        line_buf.push(b);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    if !line_buf.is_empty() {
        let line = String::from_utf8_lossy(&line_buf)
            .trim_end_matches('\r')
            .to_string();
        inner.emit_log(Some(&app_id), stream, line);
    }
}

/// 监管一个子进程的生命周期：自然退出 → Crashed/Idle；收到停止信号 → 杀进程组。
#[allow(clippy::too_many_arguments)]
async fn monitor_child(
    inner: Arc<SupervisorInner>,
    mut child: Child,
    pid: u32,
    app_id: String,
    generation: u64,
    stopped: Arc<AtomicBool>,
    stop_rx: oneshot::Receiver<()>,
    done_tx: watch::Sender<bool>,
) {
    enum WaitOutcome {
        Exited(std::io::Result<std::process::ExitStatus>),
        StopRequested,
    }

    // pid 在非 Unix 平台只用于占位（Windows 降级用 child.kill()）
    let _ = pid;

    let outcome = tokio::select! {
        res = child.wait() => WaitOutcome::Exited(res),
        _ = stop_rx => WaitOutcome::StopRequested,
    };

    let status = match outcome {
        WaitOutcome::Exited(Ok(st)) => Some(st),
        WaitOutcome::Exited(Err(e)) => {
            inner.emit_log(
                Some(&app_id),
                LogStream::System,
                format!("等待子进程退出失败: {e}"),
            );
            None
        }
        WaitOutcome::StopRequested => {
            // 先礼后兵：整个进程组 SIGTERM
            #[cfg(unix)]
            signal_group(pid, libc::SIGTERM);
            #[cfg(not(unix))]
            {
                let _ = child.start_kill();
            }

            match timeout(STOP_GRACE, child.wait()).await {
                Ok(Ok(st)) => Some(st),
                Ok(Err(e)) => {
                    inner.emit_log(
                        Some(&app_id),
                        LogStream::System,
                        format!("等待子进程终止失败: {e}"),
                    );
                    None
                }
                Err(_) => {
                    // 2 秒宽限已到：强制 SIGKILL 整个进程组
                    #[cfg(unix)]
                    signal_group(pid, libc::SIGKILL);
                    #[cfg(not(unix))]
                    {
                        let _ = child.kill().await;
                    }
                    match child.wait().await {
                        Ok(st) => Some(st),
                        Err(e) => {
                            inner.emit_log(
                                Some(&app_id),
                                LogStream::System,
                                format!("强制终止后回收子进程失败: {e}"),
                            );
                            None
                        }
                    }
                }
            }
        }
    };

    let was_stopped = stopped.load(Ordering::SeqCst);
    if !was_stopped {
        let exit_code = status.as_ref().and_then(|s| s.code());
        // 只处理仍是当前代际的进程（避免与 stop_current/新启动竞态）
        let mut cur = inner.current.lock().await;
        let owns = matches!(cur.as_ref(), Some(r) if r.generation == generation);
        if owns {
            *cur = None;
            drop(cur);
            if exit_code == Some(0) {
                inner.emit_log(
                    Some(&app_id),
                    LogStream::System,
                    format!("应用 {app_id} 正常退出（exit_code=0），返回桌面"),
                );
                inner.set_state(RuntimeState::Idle);
            } else {
                let tail_logs: Vec<String> = inner
                    .tail_logs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .cloned()
                    .collect();
                inner.emit_log(
                    Some(&app_id),
                    LogStream::System,
                    format!(
                        "应用 {app_id} 异常退出（exit_code={:?}），等待用户处理",
                        exit_code
                    ),
                );
                inner.set_state(RuntimeState::Crashed {
                    app_id,
                    exit_code,
                    tail_logs,
                });
            }
        }
    }
    let _ = done_tx.send(true);
}

/// 向 `pid` 所在的**整个进程组**发送信号（负数 pid）。
#[cfg(unix)]
fn signal_group(pid: u32, sig: i32) {
    let pgid = pid as libc::pid_t;
    if pgid > 0 {
        // 子进程以 process_group(0) 启动，其 PGID == PID；忽略 ESRCH（已退出）
        unsafe {
            libc::kill(-pgid, sig);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn state_is_initially_idle() {
        let data = std::env::temp_dir().join(format!("kidbox-sup-test-{}", std::process::id()));
        let repo = Arc::new(AppRepository::new(&data).unwrap());
        let sup = Supervisor::new(repo).unwrap();
        assert_eq!(sup.state(), RuntimeState::Idle);
        assert!(sup.recent_logs(20).is_empty());
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn runtime_state_json_shape() {
        let idle = serde_json::to_string(&RuntimeState::Idle).unwrap();
        assert_eq!(idle, r#"{"state":"idle"}"#);
        let running = serde_json::to_string(&RuntimeState::Running {
            app_id: "x".into(),
        })
        .unwrap();
        assert!(running.contains(r#""state":"running""#));
        let crashed = serde_json::to_string(&RuntimeState::Crashed {
            app_id: "x".into(),
            exit_code: Some(1),
            tail_logs: vec!["[stderr] boom".into()],
        })
        .unwrap();
        assert!(crashed.contains(r#""state":"crashed""#));
    }
}
