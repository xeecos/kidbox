//! WiFi 管理后端：Linux `wpa_supplicant`（`wpa_cli`） + 跨平台优雅降级。
//!
//! W132D 上的 Armbian 用 `wpa_supplicant@wlan0` 管理无线，`systemd-networkd`
//! 负责 DHCP。`wpa_cli` 的控制 socket（`/run/wpa_supplicant`）对 `netdev` 组可访问，
//! 主机进程 `indream` 在 `netdev` 组中，因此无需提权即可扫描、连接、保存配置。
//!
//! - 所有耗时操作（扫描 ~2s、连接 15s+）都在独立后台线程执行，不阻塞 egui UI 线程；
//! - 结果通过 `WifiEvent` 返回，worker 同时调用 `egui::Context::request_repaint()` 唤醒界面；
//! - 密码在本地用 PBKDF2-HMAC-SHA1 转成 64 位十六进制 PSK，避免 wpa_cli 参数转义问题；
//! - 没有 `wpa_cli`（macOS / Windows / 普通桌面）或非 Linux 平台时返回清晰提示，不影响桌面调试。

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use hmac::{Hmac, Mac};
use sha1::Sha1;

type HmacSha1 = Hmac<Sha1>;

/// wpa_supplicant 控制 socket 目录。
pub const CTRL_DIR: &str = "/run/wpa_supplicant";
/// 测试/特殊环境可覆盖 wpa_cli 路径。
pub const WPA_CLI_ENV: &str = "KIDBOX_WPA_CLI";
/// 测试/特殊环境可覆盖无线网卡名。
pub const WIFI_IFACE_ENV: &str = "KIDBOX_WIFI_IFACE";

/// 发起扫描后等待结果刷新的时间（wpa_supplicant 扫描通常 1~3 秒完成）。
const SCAN_WAIT: Duration = Duration::from_millis(2400);
/// 等待 `wpa_state=COMPLETED` 的最长时间。
const CONNECT_TIMEOUT: Duration = Duration::from_secs(18);
/// 关联成功后等待 DHCP 拿到 IP 的最长时间。
const IP_WAIT: Duration = Duration::from_secs(8);
/// 连接过程中轮询 `status` 的间隔。
const STATUS_POLL: Duration = Duration::from_millis(450);

/// WiFi 当前状态快照（供设置页显示）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WifiStatus {
    /// 本机是否可用 WiFi 管理（有 wpa_cli 且支持）。
    pub available: bool,
    /// 是否已关联并拿到 wpa_supplicant 的 COMPLETED 状态。
    pub connected: bool,
    /// 当前 SSID。
    pub ssid: Option<String>,
    /// 当前获取到的 IP。
    pub ip: Option<String>,
    /// wpa_supplicant 的 `wpa_state`（COMPLETED / DISCONNECTED / ...）。
    pub wpa_state: String,
    /// 不可用/出错时的说明。
    pub note: Option<String>,
    /// 已保存（之前成功连接过）的 WiFi 名称列表（来自 `list_networks`）。
    pub saved: Vec<String>,
}

impl WifiStatus {
    /// 不可用状态（无 wpa_cli、平台不支持等）。
    pub fn unavailable(note: impl Into<String>) -> Self {
        Self {
            available: false,
            connected: false,
            ssid: None,
            ip: None,
            wpa_state: "UNAVAILABLE".to_string(),
            note: Some(note.into()),
            saved: Vec::new(),
        }
    }
}

/// 网络加密类型（简化为是否需要密码）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WifiSecurity {
    Open,
    Secured,
}

/// 扫描到的一个 WiFi 网络（按 SSID 去重，保留最强信号）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WifiNetwork {
    pub ssid: String,
    /// 信号强度 dBm（一般 -30 很强，-85 很弱）。
    pub signal: i32,
    pub security: WifiSecurity,
    /// 原始 flags 串（如 `[WPA2-PSK-CCMP][ESS]`），便于调试与后续细分。
    pub flags: String,
}

impl WifiNetwork {
    /// 0..=4 的信号格数（供 UI 画信号条）。
    pub fn signal_bars(&self) -> u8 {
        match self.signal {
            s if s >= -55 => 4,
            s if s >= -67 => 3,
            s if s >= -78 => 2,
            s if s >= -88 => 1,
            _ => 0,
        }
    }
}

/// wpa_supplicant 里已保存的网络配置（`wpa_cli list_networks` 的一行）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedNetwork {
    pub id: u32,
    pub ssid: String,
    pub disabled: bool,
    pub current: bool,
}

/// 从已保存网络里挑出与 `ssid` 匹配的一条：优先当前启用中的，其次 id 最小。
pub fn best_saved_for_ssid<'a>(
    nets: &'a [SavedNetwork],
    ssid: &str,
) -> Option<&'a SavedNetwork> {
    nets.iter()
        .filter(|n| n.ssid == ssid)
        .min_by_key(|n| (n.disabled, n.id))
}

/// 后台线程回传给 UI 的事件。
#[derive(Debug)]
pub enum WifiEvent {
    Status(WifiStatus),
    ScanFinished(Result<Vec<WifiNetwork>, String>),
    ConnectFinished {
        ssid: String,
        result: Result<WifiStatus, String>,
    },
    DisconnectFinished(Result<WifiStatus, String>),
}

enum WifiCmd {
    Status,
    Scan,
    Connect { ssid: String, password: String },
    /// 使用 wpa_supplicant 里已保存的密码直接重连（不再询问密码）
    ConnectSaved { ssid: String },
    Disconnect,
}

/// WiFi 服务句柄：持有发往后台线程的通道与结果接收端。
pub struct WifiService {
    tx: Sender<WifiCmd>,
    rx: Receiver<WifiEvent>,
}

impl WifiService {
    /// 创建服务并启动后台 worker 线程；`wake` 会在每次事件到达时触发重绘。
    pub fn new(wake: Option<egui::Context>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WifiCmd>();
        let (evt_tx, evt_rx) = mpsc::channel::<WifiEvent>();
        let _ = thread::Builder::new()
            .name("kidbox-wifi".to_string())
            .spawn(move || worker_loop(cmd_rx, evt_tx, wake));
        Self {
            tx: cmd_tx,
            rx: evt_rx,
        }
    }

    /// 请求最新状态快照。
    pub fn refresh_status(&self) {
        let _ = self.tx.send(WifiCmd::Status);
    }

    /// 请求扫描周边 WiFi。
    pub fn scan(&self) {
        let _ = self.tx.send(WifiCmd::Scan);
    }

    /// 请求连接指定 WiFi（空密码表示开放网络）。
    pub fn connect(&self, ssid: impl Into<String>, password: impl Into<String>) {
        let _ = self.tx.send(WifiCmd::Connect {
            ssid: ssid.into(),
            password: password.into(),
        });
    }

    /// 请求用已保存的密码连接指定 WiFi（无需密码参数）。
    pub fn connect_saved(&self, ssid: impl Into<String>) {
        let _ = self.tx.send(WifiCmd::ConnectSaved { ssid: ssid.into() });
    }

    /// 请求断开当前 WiFi（仅运行期断开，不修改磁盘配置，下次开机仍会自动连接）。
    pub fn disconnect(&self) {
        let _ = self.tx.send(WifiCmd::Disconnect);
    }

    /// 非阻塞取出一个事件（UI 每帧调用）。
    pub fn try_recv(&self) -> Option<WifiEvent> {
        self.rx.try_recv().ok()
    }
}

fn worker_loop(rx: Receiver<WifiCmd>, tx: Sender<WifiEvent>, wake: Option<egui::Context>) {
    let backend = Backend::detect();
    let send = |ev: WifiEvent| {
        let _ = tx.send(ev);
        if let Some(ctx) = &wake {
            ctx.request_repaint();
        }
    };
    while let Ok(cmd) = rx.recv() {
        match cmd {
            WifiCmd::Status => {
                let st = backend.read_status();
                send(WifiEvent::Status(st));
            }
            WifiCmd::Scan => {
                let res = backend.scan();
                send(WifiEvent::ScanFinished(res));
            }
            WifiCmd::Connect { ssid, password } => {
                let result = backend.connect(&ssid, &password);
                send(WifiEvent::ConnectFinished { ssid, result });
            }
            WifiCmd::ConnectSaved { ssid } => {
                let result = backend.connect_saved(&ssid);
                send(WifiEvent::ConnectFinished { ssid, result });
            }
            WifiCmd::Disconnect => {
                let result = backend.disconnect();
                send(WifiEvent::DisconnectFinished(result));
            }
        }
    }
}

/// 平台后端探测结果。
struct Backend {
    cli: Option<PathBuf>,
    iface: String,
    /// 不可用时的固定提示（平台不支持 / 找不到 wpa_cli）。
    unavailable_note: Option<String>,
}

impl Backend {
    fn detect() -> Self {
        if cfg!(not(target_os = "linux")) {
            return Self {
                cli: None,
                iface: String::new(),
                unavailable_note: Some(
                    "WiFi 设置目前仅支持电视棒上的 Linux 系统（桌面调试环境仅预览界面）".to_string(),
                ),
            };
        }
        let cli = find_wpa_cli();
        let iface = find_wireless_iface();
        let unavailable_note = if cli.is_none() {
            Some("未找到 wpa_cli：当前环境不支持 WiFi 管理（电视棒自带 wpa_supplicant）".to_string())
        } else {
            None
        };
        Self {
            cli,
            iface,
            unavailable_note,
        }
    }

    fn note(&self) -> String {
        self.unavailable_note
            .clone()
            .unwrap_or_else(|| "WiFi 管理不可用".to_string())
    }

    /// 执行一条 wpa_cli 命令，返回去掉空行/提示行后的输出。
    fn run(&self, args: &[&str]) -> Result<Vec<String>, String> {
        let cli = self.cli.as_ref().ok_or_else(|| self.note())?;
        let out = Command::new(cli)
            .args(["-p", CTRL_DIR, "-i", &self.iface])
            .args(args)
            .output()
            .map_err(|e| format!("无法执行 wpa_cli: {e}"))?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let lines: Vec<String> = stdout
            .lines()
            .map(|l| l.trim_end_matches(['\r', '\n']).to_string())
            .filter(|l| !l.trim().is_empty() && !l.starts_with("Selected interface"))
            .collect();
        if !out.status.success() && lines.is_empty() {
            let msg = stderr.trim();
            return Err(format!(
                "wpa_cli 执行失败: {}",
                if msg.is_empty() { "未知错误" } else { msg }
            ));
        }
        Ok(lines)
    }

    /// 执行一条应返回 `OK` 的命令。
    fn run_ok(&self, args: &[&str]) -> Result<(), String> {
        let lines = self.run(args)?;
        if lines.iter().any(|l| l.trim() == "OK") {
            Ok(())
        } else {
            Err(format!(
                "wpa_cli {} 失败: {}",
                args.join(" "),
                if lines.is_empty() {
                    "无响应".to_string()
                } else {
                    lines.join(" / ")
                }
            ))
        }
    }

    /// 读取当前状态（附带已保存网络列表，供 UI 标记“已保存”与免密重连）。
    fn read_status(&self) -> WifiStatus {
        if self.cli.is_none() {
            return WifiStatus::unavailable(self.note());
        }
        let mut st = match self.run(&["status"]) {
            Ok(lines) if !lines.is_empty() => parse_status(&lines),
            Ok(_) => WifiStatus {
                available: true,
                connected: false,
                ssid: None,
                ip: None,
                wpa_state: "UNKNOWN".to_string(),
                note: Some("wpa_supplicant 未返回状态（服务未运行？）".to_string()),
                saved: Vec::new(),
            },
            Err(e) => WifiStatus {
                available: false,
                connected: false,
                ssid: None,
                ip: None,
                wpa_state: "ERROR".to_string(),
                note: Some(e),
                saved: Vec::new(),
            },
        };
        if st.available {
            st.saved = self
                .list_networks()
                .map(|nets| {
                    let mut names: Vec<String> = nets.into_iter().map(|n| n.ssid).collect();
                    names.sort();
                    names.dedup();
                    names
                })
                .unwrap_or_default();
        }
        st
    }

    /// 读取 `wpa_cli list_networks`（已保存的网络配置）。
    fn list_networks(&self) -> Result<Vec<SavedNetwork>, String> {
        let lines = self.run(&["list_networks"])?;
        Ok(parse_list_networks(&lines))
    }

    /// 按 wpa_supplicant 的配置顺序重新启用一组网络（仅内存态）。
    fn reenable(&self, ids: &[String]) {
        for id in ids {
            let _ = self.run_ok(&["enable_network", id]);
        }
    }

    /// 把某个已保存网络的优先级提到最高，下次多网络同时在范围内时优先连它。
    fn bump_priority(&self, id: &str) {
        let mut max_prio = 0i32;
        if let Ok(nets) = self.list_networks() {
            for n in &nets {
                if let Ok(lines) = self.run(&["get_network", &n.id.to_string(), "priority"]) {
                    if let Some(v) = lines
                        .first()
                        .and_then(|l| l.trim().parse::<i32>().ok())
                    {
                        max_prio = max_prio.max(v);
                    }
                }
            }
        }
        let next = (max_prio + 1).min(100).max(1);
        let _ = self.run_ok(&["set_network", id, "priority", &next.to_string()]);
    }

    /// 切换/连接成功后的收尾：刷新优先级、恢复其他已启用网络、保存到磁盘配置。
    fn finalize_success(&self, id: &str, enabled_before: &[String]) {
        self.bump_priority(id);
        self.reenable(enabled_before);
        let _ = self.run_ok(&["save_config"]);
    }

    /// 切换/连接失败后的回滚：把之前启用中的其他网络恢复为启用态（不写磁盘配置，
    /// 避免把 `select_network` 造成的临时 DISABLED 状态持久化）。
    /// 如果之前有正在使用的网络，则直接切回它。
    fn restore_previous(&self, prev_id: Option<&str>, enabled_before: &[String]) {
        if let Some(prev) = prev_id {
            let _ = self.run_ok(&["select_network", prev]);
        }
        self.reenable(enabled_before);
    }

    /// 扫描并解析周边 WiFi。错误（工具缺失/执行失败）通过 `Err` 返回。
    fn scan(&self) -> Result<Vec<WifiNetwork>, String> {
        if self.cli.is_none() {
            return Err(self.note());
        }
        // `scan` 在已有扫描进行中会返回 FAIL-BUSY，这不影响随后读取缓存/新结果
        let first = self.run(&["scan"])?;
        if !first.iter().any(|l| l == "OK" || l.starts_with("FAIL-BUSY")) {
            return Err(format!("发起扫描失败: {}", first.join(" / ")));
        }
        thread::sleep(SCAN_WAIT);
        let mut best = parse_scan_results(&self.run(&["scan_results"])?);
        // 网络数量 ≥3 视为扫描已完成（常规环境）；结果很少时可能是扫描仍在进行
        // （UWE5622 首次扫描可能较慢）或周边网络确实稀少，再等一会重读几次取更完整的一份。
        if best.len() < 3 {
            for _ in 0..3 {
                thread::sleep(Duration::from_millis(700));
                let more = parse_scan_results(&self.run(&["scan_results"])?);
                if more.len() > best.len() {
                    best = more;
                }
                if best.len() >= 3 {
                    break;
                }
            }
        }
        Ok(best)
    }

    /// 记住当前正在使用的网络 id（连接失败时用于恢复）。
    fn current_network_id(&self) -> Option<String> {
        let lines = self.run(&["list_networks"]).ok()?;
        for line in lines.iter().skip(1) {
            let mut cols = line.split('\t');
            let id = cols.next()?.trim().to_string();
            if line.contains("CURRENT") && id.chars().all(|c| c.is_ascii_digit()) && !id.is_empty() {
                return Some(id);
            }
        }
        None
    }

    /// 连接指定 SSID（空密码表示开放网络），成功返回已更新（尽量含 IP）的状态。
    ///
    /// 行为约定：
    /// - 同 SSID 已有配置时复用那一条（不再重复 add_network），并更新密码；
    /// - 只有真正连上后才 `save_config`（持久化密码），失败不污染磁盘配置；
    /// - 成功后把此前启用中的其他已保存网络重新启用，使它们下次开机/回到范围内也能自动连接；
    /// - 刚连上的网络优先级提到最高，多个已知网络同时在范围内时优先连它。
    fn connect(&self, ssid: &str, password: &str) -> Result<WifiStatus, String> {
        if self.cli.is_none() {
            return Err(self.note());
        }
        if ssid.is_empty() {
            return Err("WiFi 名称为空".to_string());
        }
        if !password.is_empty() {
            validate_passphrase(password)?;
        }

        let nets = self.list_networks().unwrap_or_default();
        let prev_id = self.current_network_id();
        let existing = best_saved_for_ssid(&nets, ssid).cloned();
        let (id, created) = match existing {
            Some(n) => (n.id, false),
            None => {
                let lines = self.run(&["add_network"])?;
                let id = lines
                    .iter()
                    .find_map(|l| l.trim().parse::<u32>().ok())
                    .ok_or_else(|| format!("添加 WiFi 配置失败: {}", lines.join(" / ")))?;
                (id, true)
            }
        };
        let id_s = id.to_string();
        let enabled_before: Vec<String> = nets
            .iter()
            .filter(|n| n.id != id && !n.disabled)
            .map(|n| n.id.to_string())
            .collect();

        let apply = (|| -> Result<(), String> {
            // ssid 用十六进制形式传入，规避中文/空格/引号的转义问题
            self.run_ok(&[
                "set_network",
                &id_s,
                "ssid",
                &hex_encode(ssid.as_bytes()),
            ])?;
            if password.is_empty() {
                self.run_ok(&["set_network", &id_s, "key_mgmt", "NONE"])?;
            } else {
                let psk = psk_from_passphrase(ssid, password)?;
                self.run_ok(&["set_network", &id_s, "psk", &psk])?;
            }
            self.run_ok(&["select_network", &id_s])?;
            Ok(())
        })();

        if let Err(e) = apply {
            if created {
                let _ = self.run_ok(&["remove_network", &id_s]);
            }
            self.restore_previous(prev_id.as_deref(), &enabled_before);
            return Err(e);
        }

        let deadline = Instant::now() + CONNECT_TIMEOUT;
        loop {
            thread::sleep(STATUS_POLL);
            let st = self.read_status();
            if st.connected && st.ssid.as_deref() == Some(ssid) {
                self.finalize_success(&id_s, &enabled_before);
                return Ok(self.wait_ip(st));
            }
            if Instant::now() >= deadline {
                if created {
                    let _ = self.run_ok(&["remove_network", &id_s]);
                }
                self.restore_previous(prev_id.as_deref(), &enabled_before);
                let detail = if st.wpa_state.is_empty() {
                    "未关联".to_string()
                } else {
                    format!("wpa_state={}", st.wpa_state)
                };
                return Err(format!(
                    "连接超时（{detail}）：请检查 WiFi 密码是否正确、信号是否足够强"
                ));
            }
        }
    }

    /// 用已保存的密码重连指定 WiFi（`wpa_supplicant` 配置里已有 psk，无需再次输入）。
    fn connect_saved(&self, ssid: &str) -> Result<WifiStatus, String> {
        if self.cli.is_none() {
            return Err(self.note());
        }
        let nets = self.list_networks()?;
        let Some(target) = best_saved_for_ssid(&nets, ssid).cloned() else {
            return Err("没有保存这个 WiFi 的密码，请输入密码连接".to_string());
        };
        let id_s = target.id.to_string();
        let prev_id = self.current_network_id();
        let enabled_before: Vec<String> = nets
            .iter()
            .filter(|n| n.id != target.id && !n.disabled)
            .map(|n| n.id.to_string())
            .collect();

        self.run_ok(&["select_network", &id_s])?;

        let deadline = Instant::now() + CONNECT_TIMEOUT;
        loop {
            thread::sleep(STATUS_POLL);
            let st = self.read_status();
            if st.connected && st.ssid.as_deref() == Some(ssid) {
                self.finalize_success(&id_s, &enabled_before);
                return Ok(self.wait_ip(st));
            }
            if Instant::now() >= deadline {
                if let Some(prev) = prev_id.as_deref() {
                    let _ = self.run_ok(&["select_network", prev]);
                } else {
                    let _ = self.run_ok(&["disable_network", &id_s]);
                    let _ = self.run_ok(&["disconnect"]);
                }
                self.reenable(&enabled_before);
                return Err(format!(
                    "连接超时（wpa_state={}）：保存的密码可能已失效，请输入新的密码",
                    if st.wpa_state.is_empty() { "未知" } else { st.wpa_state.as_str() }
                ));
            }
        }
    }

    /// 关联成功后继续等待 DHCP 分配 IP（最多 `IP_WAIT`）。
    fn wait_ip(&self, mut st: WifiStatus) -> WifiStatus {
        let deadline = Instant::now() + IP_WAIT;
        while st.ip.is_none() && Instant::now() < deadline {
            thread::sleep(STATUS_POLL);
            let next = self.read_status();
            if next.connected {
                st = next;
            } else {
                break;
            }
        }
        st
    }

    /// 断开当前 WiFi：仅在运行期禁用+断开，**不写磁盘配置**。
    /// 因此这次连接仍被记住，重新选择即可免密重连，下次开机也会按保存的配置自动连接。
    fn disconnect(&self) -> Result<WifiStatus, String> {
        if self.cli.is_none() {
            return Err(self.note());
        }
        if let Some(id) = self.current_network_id() {
            let _ = self.run_ok(&["disable_network", &id]);
        }
        let _ = self.run_ok(&["disconnect"]);
        thread::sleep(Duration::from_millis(500));
        Ok(self.read_status())
    }
}

fn find_wpa_cli() -> Option<PathBuf> {
    if let Ok(p) = std::env::var(WPA_CLI_ENV) {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = vec![
        PathBuf::from("/sbin/wpa_cli"),
        PathBuf::from("/usr/sbin/wpa_cli"),
        PathBuf::from("/usr/bin/wpa_cli"),
    ];
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            cands.push(dir.join("wpa_cli"));
        }
    }
    cands.into_iter().find(|p| p.is_file())
}

fn find_wireless_iface() -> String {
    if let Ok(v) = std::env::var(WIFI_IFACE_ENV) {
        if !v.trim().is_empty() {
            return v.trim().to_string();
        }
    }
    if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with("wl"))
            .collect();
        names.sort();
        if let Some(first) = names.into_iter().next() {
            return first;
        }
    }
    "wlan0".to_string()
}

/// 解析 `wpa_cli status` 输出。
pub fn parse_status(lines: &[String]) -> WifiStatus {
    let mut ssid: Option<String> = None;
    let mut ip: Option<String> = None;
    let mut state = String::new();
    for line in lines {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim_end_matches('\r');
        match k.trim() {
            "ssid" => ssid = Some(v.to_string()),
            "ip_address" => {
                if !v.is_empty() {
                    ip = Some(v.to_string());
                }
            }
            "wpa_state" => state = v.trim().to_string(),
            _ => {}
        }
    }
    let connected = state == "COMPLETED" && ssid.is_some();
    WifiStatus {
        available: true,
        connected,
        ssid: if connected { ssid } else { None },
        ip: if connected { ip } else { None },
        wpa_state: state,
        note: None,
        saved: Vec::new(),
    }
}

/// 解析 `wpa_cli list_networks` 输出。
///
/// 行格式：`<id>\t<ssid>\t<bssid>\t[flags]`，flags 可能包含 `[CURRENT]`、`[DISABLED]`。
pub fn parse_list_networks(lines: &[String]) -> Vec<SavedNetwork> {
    let mut out = Vec::new();
    for line in lines {
        let l = line.trim_end_matches(['\r', '\n']);
        if l.trim().is_empty() || l.starts_with("network id") {
            continue;
        }
        let mut it = l.splitn(4, '\t');
        let (Some(id), Some(ssid), Some(_bssid), Some(flags)) =
            (it.next(), it.next(), it.next(), it.next())
        else {
            continue;
        };
        let Ok(id) = id.trim().parse::<u32>() else {
            continue;
        };
        if ssid.is_empty() {
            continue;
        }
        out.push(SavedNetwork {
            id,
            ssid: ssid.to_string(),
            disabled: flags.contains("DISABLED"),
            current: flags.contains("CURRENT"),
        });
    }
    out
}

/// 解析 `wpa_cli scan_results` 输出：跳过隐藏 SSID，按 SSID 去重并保留最强信号，按信号降序排列。
pub fn parse_scan_results(lines: &[String]) -> Vec<WifiNetwork> {
    let mut map: HashMap<String, WifiNetwork> = HashMap::new();
    for line in lines {
        let l = line.trim_end_matches(['\r', '\n']);
        if l.trim().is_empty() || l.starts_with("bssid") {
            continue;
        }
        let mut it = l.splitn(5, '\t');
        let (Some(_bssid), Some(_freq), Some(sig), Some(flags), Some(ssid)) =
            (it.next(), it.next(), it.next(), it.next(), it.next())
        else {
            continue;
        };
        // 隐藏网络在 scan_results 中 SSID 为空
        if ssid.is_empty() {
            continue;
        }
        let signal = sig.trim().parse::<i32>().unwrap_or(-100);
        let secured = ["WPA", "SAE", "WEP", "EAP", "OWE"]
            .iter()
            .any(|tag| flags.contains(tag));
        let net = WifiNetwork {
            ssid: ssid.to_string(),
            signal,
            security: if secured {
                WifiSecurity::Secured
            } else {
                WifiSecurity::Open
            },
            flags: flags.to_string(),
        };
        match map.get(&net.ssid) {
            Some(old) if old.signal >= net.signal => {}
            _ => {
                map.insert(net.ssid.clone(), net);
            }
        }
    }
    let mut list: Vec<WifiNetwork> = map.into_values().collect();
    list.sort_by(|a, b| {
        b.signal
            .cmp(&a.signal)
            .then_with(|| a.ssid.cmp(&b.ssid))
    });
    list
}

/// 校验 WPA/WPA2 密码（8~63 字节可见 ASCII，或 64 位十六进制 PSK）。
pub fn validate_passphrase(pass: &str) -> Result<(), String> {
    let bytes = pass.as_bytes();
    if bytes.len() == 64 && bytes.iter().all(|b| b.is_ascii_hexdigit()) {
        return Ok(());
    }
    if !(8..=63).contains(&bytes.len()) {
        return Err("WiFi 密码需要 8～63 位哦".to_string());
    }
    if !bytes.iter().all(|b| (0x20..=0x7e).contains(b)) {
        return Err("WiFi 密码只能包含英文字母、数字和常见英文符号".to_string());
    }
    Ok(())
}

/// 将 SSID + 密码推导为 wpa_supplicant 的 64 位十六进制 PSK。
pub fn psk_from_passphrase(ssid: &str, pass: &str) -> Result<String, String> {
    validate_passphrase(pass)?;
    if pass.len() == 64 && pass.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok(pass.to_ascii_lowercase());
    }
    let key = pbkdf2_hmac_sha1(pass.as_bytes(), ssid.as_bytes(), 4096, 32);
    Ok(hex_encode(&key))
}

fn pbkdf2_hmac_sha1(password: &[u8], salt: &[u8], iterations: u32, out_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(out_len);
    let mut block: u32 = 1;
    while out.len() < out_len {
        let mut mac = HmacSha1::new_from_slice(password).expect("HMAC 接受任意长度密钥");
        mac.update(salt);
        mac.update(&block.to_be_bytes());
        let mut u = mac.finalize().into_bytes().to_vec();
        let mut t = u.clone();
        for _ in 1..iterations {
            let mut m = HmacSha1::new_from_slice(password).expect("HMAC 接受任意长度密钥");
            m.update(&u);
            u = m.finalize().into_bytes().to_vec();
            for (a, b) in t.iter_mut().zip(u.iter()) {
                *a ^= *b;
            }
        }
        out.extend_from_slice(&t);
        block += 1;
    }
    out.truncate(out_len);
    out
}

/// 字节转小写十六进制字符串。
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(s: &str) -> Vec<String> {
        s.lines().map(|l| l.to_string()).collect()
    }

    #[test]
    fn parse_status_completed_from_real_board() {
        let st = parse_status(&lines(
            "bssid=cc:d8:43:0e:77:5a\n\
             freq=2452\n\
             ssid=makeblock.cc\n\
             id=0\n\
             mode=station\n\
             pairwise_cipher=CCMP\n\
             group_cipher=CCMP\n\
             key_mgmt=WPA2-PSK\n\
             wpa_state=COMPLETED\n\
             ip_address=192.168.31.164\n\
             address=a8:a0:92:6e:77:2c",
        ));
        assert!(st.available && st.connected);
        assert_eq!(st.ssid.as_deref(), Some("makeblock.cc"));
        assert_eq!(st.ip.as_deref(), Some("192.168.31.164"));
        assert_eq!(st.wpa_state, "COMPLETED");
    }

    #[test]
    fn parse_status_disconnected_hides_ssid() {
        let st = parse_status(&lines("wpa_state=DISCONNECTED\naddress=aa:bb\n"));
        assert!(!st.connected);
        assert!(st.ssid.is_none() && st.ip.is_none());
        assert_eq!(st.wpa_state, "DISCONNECTED");
    }

    #[test]
    fn parse_scan_results_real_board_sample() {
        let raw = "bssid / frequency / signal level / flags / ssid\n\
cc:d8:43:0e:77:5a\t2452\t-25\t[WPA2-PSK-CCMP][WPS][ESS][FILS]\tmakeblock.cc\n\
cc:d8:43:0e:77:5b\t5200\t-30\t[WPA2-PSK-CCMP][WPS][ESS][FILS]\tmakeblock.cc\n\
42:51:b2:9b:f4:59\t5220\t-68\t[WPA2-PSK-CCMP][WPS][ESS][UTF-8]\tHUAWEI-1B9T4H\n\
28:e5:b0:90:d9:f0\t5180\t-70\t[WPA2-PSK-CCMP][WPS][ESS]\tDanDan\n\
fc:37:2b:0d:02:59\t2452\t-47\t[WPA-PSK-CCMP+TKIP][WPA2-PSK-CCMP+TKIP][WPS][ESS]\tmakeblock.com\n\
56:46:17:b2:ac:09\t2427\t-74\t[WPA-PSK-CCMP][WPA2-PSK-CCMP][ESS]\t\n\
24:5a:5f:32:9b:14\t2412\t-67\t[WPA-PSK-CCMP][WPA2-PSK-CCMP][ESS]\tTP-LINK_1-13D\n\
42:51:b2:9b:f4:59\t5220\t-64\t[WPA2-PSK-CCMP][WPS][ESS][UTF-8]\tHUAWEI-1B9T4H\n\
dead:be:ef:00:00:01\t2412\t-80\t[ESS]\tFreeWiFi\n";
        let nets = parse_scan_results(&lines(raw));
        // 隐藏 SSID 被跳过；makeblock.cc / HUAWEI 各留最强一条
        assert_eq!(nets.len(), 6, "{nets:?}");
        // 按信号降序
        let signals: Vec<i32> = nets.iter().map(|n| n.signal).collect();
        assert!(signals.windows(2).all(|w| w[0] >= w[1]), "{signals:?}");
        assert_eq!(nets[0].ssid, "makeblock.cc");
        assert_eq!(nets[0].signal, -25);
        // 同名取更强信号（HUAWEI: -64 胜出）
        let huawei = nets.iter().find(|n| n.ssid == "HUAWEI-1B9T4H").unwrap();
        assert_eq!(huawei.signal, -64);
        assert_eq!(nets.iter().filter(|n| n.ssid == "makeblock.cc").count(), 1);
        // 安全类型判定：FreeWiFi 只有 [ESS] 是开放网络，其余带 WPA 标志的都需要密码
        let free = nets.iter().find(|n| n.ssid == "FreeWiFi").unwrap();
        assert_eq!(free.security, WifiSecurity::Open);
        assert!(free.signal_bars() <= 2);
        assert!(nets
            .iter()
            .filter(|n| n.ssid != "FreeWiFi")
            .all(|n| n.security == WifiSecurity::Secured));
    }

    #[test]
    fn parse_scan_results_open_network() {
        let raw = "bssid / frequency / signal level / flags / ssid\n\
aa:bb:cc:dd:ee:ff\t2437\t-50\t[ESS]\tOpen_Cafe\n";
        let nets = parse_scan_results(&lines(raw));
        assert_eq!(nets.len(), 1);
        assert_eq!(nets[0].security, WifiSecurity::Open);
        assert_eq!(nets[0].signal_bars(), 4);
    }

    #[test]
    fn psk_matches_ieee_test_vector() {
        // IEEE 802.11 标准测试向量（与 `wpa_passphrase IEEE password` 输出一致）
        assert_eq!(
            psk_from_passphrase("IEEE", "password").unwrap(),
            "f42c6fc52df0ebef9ebb4b90b38a5f902e83fe1b135a70e23aed762e9710a12e"
        );
        let board = psk_from_passphrase("makeblock.cc", "password").unwrap();
        assert_eq!(board.len(), 64);
        // 64 位十六进制直接作为 PSK
        let raw = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert_eq!(psk_from_passphrase("any", raw).unwrap(), raw);
    }

    #[test]
    fn validate_passphrase_bounds() {
        assert!(validate_passphrase("short").is_err());
        assert!(validate_passphrase("12345678").is_ok());
        assert!(validate_passphrase(&"a".repeat(63)).is_ok());
        // 64 个 'z' 既不是 8~63 位，也不是十六进制 PSK
        assert!(validate_passphrase(&"z".repeat(64)).is_err());
        // 64 位十六进制直接作为 PSK 接受
        assert!(validate_passphrase(&"f".repeat(64)).is_ok());
        assert!(validate_passphrase("密码密码密码").is_err());
        assert!(validate_passphrase("good pass!").is_ok());
    }

    #[test]
    fn parse_list_networks_real_board_sample() {
        // 真实板子输出（同名网络存在重复条目，且有 disabled/current 标记）
        let raw = "network id / ssid / bssid / flags\n\
0\tmakeblock.cc\tany\t[DISABLED]\n\
1\tmakeblock.cc_5G\tany\t[DISABLED]\n\
2\tmakeblock.cc\tany\t[CURRENT]\n";
        let nets = parse_list_networks(&lines(raw));
        assert_eq!(nets.len(), 3);
        assert!(nets[0].disabled && !nets[0].current);
        assert!(nets[2].current && !nets[2].disabled);
        assert_eq!(nets[2].ssid, "makeblock.cc");
        // 同名重复条目：优先选启用中的（id=2），而不是 disabled 的 id=0
        let best = best_saved_for_ssid(&nets, "makeblock.cc").unwrap();
        assert_eq!(best.id, 2);
        assert!(best_saved_for_ssid(&nets, "nope").is_none());
        // 只有 disabled 条目时也能选中它
        let only_disabled = parse_list_networks(&lines(
            "network id / ssid / bssid / flags\n0\tkidbox-test\tany\t[DISABLED]\n",
        ));
        let best = best_saved_for_ssid(&only_disabled, "kidbox-test").unwrap();
        assert_eq!(best.id, 0);
    }

    #[test]
    fn parse_list_networks_empty_and_current_without_disabled() {
        let raw = "network id / ssid / bssid / flags\n3\tMy Net\tany\t[CURRENT]\n4\tCafe\tany\t\n";
        let nets = parse_list_networks(&lines(raw));
        assert_eq!(nets.len(), 2);
        assert!(nets[0].current && !nets[0].disabled && nets[0].ssid == "My Net");
        assert!(!nets[1].disabled && !nets[1].current);
    }

    #[test]
    fn hex_encoding_for_ssid() {
        assert_eq!(hex_encode(b"hi"), "6869");
        assert_eq!(hex_encode("中文".as_bytes()), "e4b8ade69687");
    }
}
