//! 蓝牙设备管理后端：Linux BlueZ（`bluetoothctl`） + 跨平台优雅降级。
//!
//! W132D 上的 Armbian 使用 BlueZ 5.82（`bluetoothd` 由 UWE5622 蓝牙模块提供 hci0），
//! 当前用户 `indream` 在 `bluetooth` 组内，可以免 root 调用 `bluetoothctl` 完成
//! 状态查询、扫描、配对、信任、连接/断开与移除设备。
//!
//! 与 `wifi` 模块相同的设计：
//! - 所有耗时操作（扫描约 5 秒、配对/连接最长二十多秒）都在独立后台线程执行；
//! - 结果通过 `BtEvent` 返回并 `egui::Context::request_repaint()` 唤醒界面；
//! - 非 Linux / 没有 `bluetoothctl` 时返回明确的不可用提示，不影响桌面调试；
//! - 测试可用环境变量 `KIDBOX_BLUETOOTHCTL` 指向假的 bluetoothctl 脚本。

use eframe::egui;
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

/// 测试/特殊环境可覆盖 bluetoothctl 路径。
pub const BLUETOOTHCTL_ENV: &str = "KIDBOX_BLUETOOTHCTL";
/// 单次扫描时长（秒）。
// 蓝牙扫描时长：经典蓝牙（音箱/耳机等 BR/EDR 设备）的 inquiry 扫描通常需要 5~10 秒，
// 5 秒常常刚好扫不到（实测 soundcore Motion 300 约 5.5 秒才出现），因此延长到 12 秒。
const SCAN_SECS: u32 = 12;

/// 蓝牙适配器状态。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BtStatus {
    pub available: bool,
    pub powered: bool,
    pub discovering: bool,
    pub address: Option<String>,
    pub name: Option<String>,
    pub note: Option<String>,
}

impl Default for BtStatus {
    fn default() -> Self {
        Self {
            available: true,
            powered: false,
            discovering: false,
            address: None,
            name: None,
            note: None,
        }
    }
}


/// 一个蓝牙设备（缓存中已知的设备，含已配对 / 已连接 / 刚扫描到的）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BtDevice {
    pub address: String,
    pub name: String,
    pub paired: bool,
    pub connected: bool,
    /// 名字是否像人类可读名称（否则可能是 `AA-BB-CC-DD-EE-FF` 这类自动名）。
    pub friendly: bool,
}

impl BtDevice {
    /// 界面显示名：匿名设备统一显示为「未知设备」，地址在第二行展示。
    pub fn display_name(&self) -> &str {
        if self.friendly {
            &self.name
        } else {
            "未知设备"
        }
    }
}

/// 适配器 + 设备列表的一次快照。
#[derive(Clone, Debug)]
pub struct BtSnapshot {
    pub status: BtStatus,
    pub devices: Vec<BtDevice>,
}

/// 设备操作类型（用于 UI 显示「正在配对…」等文案与日志）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BtOp {
    PairConnect,
    Connect,
    Disconnect,
    Remove,
}

impl BtOp {
    pub fn label(self) -> &'static str {
        match self {
            BtOp::PairConnect => "配对",
            BtOp::Connect => "连接",
            BtOp::Disconnect => "断开",
            BtOp::Remove => "忘记",
        }
    }
}

/// 后台线程回传给 UI 的事件。
#[derive(Debug)]
pub enum BtEvent {
    /// 普通刷新 / 操作后的最新快照。
    Snapshot(Result<BtSnapshot, String>),
    /// 扫描结束后的快照。
    ScanFinished(Result<BtSnapshot, String>),
    /// 某项设备操作结束（随后还会跟着一条 `Snapshot`）。
    ActionFinished {
        op: BtOp,
        address: String,
        name: String,
        result: Result<(), String>,
    },
}

enum BtCmd {
    Refresh,
    Scan,
    PairConnect { address: String, name: String },
    Connect { address: String, name: String },
    Disconnect { address: String, name: String },
    Remove { address: String, name: String },
}

/// 蓝牙服务句柄（持有后台命令通道与事件接收端）。
pub struct BluetoothService {
    tx: Sender<BtCmd>,
    rx: Receiver<BtEvent>,
}

impl BluetoothService {
    /// 创建服务并启动后台 worker 线程；`wake` 会在事件到达时触发重绘。
    pub fn new(wake: Option<egui::Context>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<BtCmd>();
        let (evt_tx, evt_rx) = mpsc::channel::<BtEvent>();
        let _ = thread::Builder::new()
            .name("kidbox-bluetooth".to_string())
            .spawn(move || worker_loop(cmd_rx, evt_tx, wake));
        Self {
            tx: cmd_tx,
            rx: evt_rx,
        }
    }

    /// 刷新状态与设备列表（快）。
    pub fn refresh(&self) {
        let _ = self.tx.send(BtCmd::Refresh);
    }

    /// 扫描附近蓝牙设备（自动在适配器关闭时尝试开启）。
    pub fn scan(&self) {
        let _ = self.tx.send(BtCmd::Scan);
    }

    /// 配对 + 信任 + 连接（用于未配对设备）。
    pub fn pair_connect(&self, address: &str, name: &str) {
        let _ = self.tx.send(BtCmd::PairConnect {
            address: address.to_string(),
            name: name.to_string(),
        });
    }

    /// 连接已配对设备。
    pub fn connect(&self, address: &str, name: &str) {
        let _ = self.tx.send(BtCmd::Connect {
            address: address.to_string(),
            name: name.to_string(),
        });
    }

    /// 断开当前连接。
    pub fn disconnect(&self, address: &str, name: &str) {
        let _ = self.tx.send(BtCmd::Disconnect {
            address: address.to_string(),
            name: name.to_string(),
        });
    }

    /// 移除/忘记设备（若已连接会一并断开）。
    pub fn remove(&self, address: &str, name: &str) {
        let _ = self.tx.send(BtCmd::Remove {
            address: address.to_string(),
            name: name.to_string(),
        });
    }

    /// 非阻塞取出一个事件（UI 每帧调用）。
    pub fn try_recv(&self) -> Option<BtEvent> {
        self.rx.try_recv().ok()
    }
}

fn worker_loop(rx: Receiver<BtCmd>, tx: Sender<BtEvent>, wake: Option<egui::Context>) {
    let backend = Backend::detect();
    let send = |ev: BtEvent| {
        let _ = tx.send(ev);
        if let Some(ctx) = &wake {
            ctx.request_repaint();
        }
    };
    while let Ok(cmd) = rx.recv() {
        match cmd {
            BtCmd::Refresh => {
                send(BtEvent::Snapshot(backend.snapshot()));
            }
            BtCmd::Scan => {
                send(BtEvent::ScanFinished(backend.scan()));
            }
            BtCmd::PairConnect { address, name } => {
                let result = backend.pair_connect(&address);
                if let Err(e) = &result {
                    eprintln!("[bluetooth] 配对 {address}（{name}）失败: {e}");
                }
                send(BtEvent::ActionFinished {
                    op: BtOp::PairConnect,
                    address,
                    name,
                    result,
                });
                send(BtEvent::Snapshot(backend.snapshot()));
            }
            BtCmd::Connect { address, name } => {
                let result = backend.connect(&address);
                if let Err(e) = &result {
                    eprintln!("[bluetooth] 连接 {address}（{name}）失败: {e}");
                }
                send(BtEvent::ActionFinished {
                    op: BtOp::Connect,
                    address,
                    name,
                    result,
                });
                send(BtEvent::Snapshot(backend.snapshot()));
            }
            BtCmd::Disconnect { address, name } => {
                let result = backend.disconnect(&address);
                if let Err(e) = &result {
                    eprintln!("[bluetooth] 断开 {address}（{name}）失败: {e}");
                }
                send(BtEvent::ActionFinished {
                    op: BtOp::Disconnect,
                    address,
                    name,
                    result,
                });
                send(BtEvent::Snapshot(backend.snapshot()));
            }
            BtCmd::Remove { address, name } => {
                let result = backend.remove(&address);
                if let Err(e) = &result {
                    eprintln!("[bluetooth] 移除 {address}（{name}）失败: {e}");
                }
                send(BtEvent::ActionFinished {
                    op: BtOp::Remove,
                    address,
                    name,
                    result,
                });
                send(BtEvent::Snapshot(backend.snapshot()));
            }
        }
    }
}

/// 平台后端探测结果。
struct Backend {
    cli: Option<PathBuf>,
    unavailable_note: Option<String>,
}

impl Backend {
    fn detect() -> Self {
        if cfg!(not(target_os = "linux")) {
            return Self {
                cli: None,
                unavailable_note: Some(
                    "蓝牙设置目前仅支持电视棒上的 Linux 系统（桌面调试环境仅预览界面）".to_string(),
                ),
            };
        }
        let cli = find_bluetoothctl();
        let unavailable_note = if cli.is_none() {
            Some(
                "未找到 bluetoothctl：当前环境不支持蓝牙管理（电视棒自带 BlueZ / bluetoothd）"
                    .to_string(),
            )
        } else {
            None
        };
        Self {
            cli,
            unavailable_note,
        }
    }

    fn note(&self) -> String {
        self.unavailable_note
            .clone()
            .unwrap_or_else(|| "蓝牙管理不可用".to_string())
    }

    /// 执行 bluetoothctl 命令，合并 stdout/stderr 并去掉 ANSI 颜色序列。
    fn run(&self, args: &[&str]) -> Result<Vec<String>, String> {
        let cli = self.cli.as_ref().ok_or_else(|| self.note())?;
        let out = Command::new(cli)
            .args(args)
            .output()
            .map_err(|e| format!("无法执行 bluetoothctl: {e}"))?;
        let mut lines = Vec::new();
        for raw in [
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ] {
            for line in raw.lines() {
                let clean = strip_ansi(line);
                let t = clean.trim_end_matches(['\r', '\n']);
                if !t.trim().is_empty() {
                    lines.push(t.to_string());
                }
            }
        }
        Ok(lines)
    }

    /// 带硬超时的命令执行：超时后杀掉子进程，并在输出末尾追加一条 timeout 标记。
    ///
    /// 注意：不能用 `bluetoothctl --timeout N <cmd>` 来做超时——该参数会让
    /// bluetoothctl 无论命令是否提前完成都固定等待 N 秒（实测 `--timeout 3 show`
    /// 耗时 3.15 秒），导致配对/连接界面长时间卡在“正在…”。
    fn run_timeout(&self, args: &[&str], timeout: Duration) -> Result<Vec<String>, String> {
        let cli = self.cli.as_ref().ok_or_else(|| self.note())?;
        let mut child = Command::new(cli)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("无法执行 bluetoothctl: {e}"))?;
        let deadline = Instant::now() + timeout;
        let mut timed_out = false;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        timed_out = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(40));
                }
                Err(_) => break,
            }
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("等待 bluetoothctl 结束失败: {e}"))?;
        let mut lines = Vec::new();
        for raw in [
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        ] {
            for line in raw.lines() {
                let clean = strip_ansi(line);
                let t = clean.trim_end_matches(['\r', '\n']);
                if !t.trim().is_empty() {
                    lines.push(t.to_string());
                }
            }
        }
        if timed_out {
            lines.push("Failed: timeout while waiting for bluetoothctl".to_string());
        }
        Ok(lines)
    }

    /// 读取适配器状态。
    fn read_status(&self) -> Result<BtStatus, String> {
        let lines = self.run(&["show"])?;
        if lines
            .iter()
            .any(|l| l.contains("No default controller") || l.contains("No controller available"))
        {
            return Ok(BtStatus {
                available: true,
                note: Some("没有找到蓝牙控制器（hci0 未就绪？）".to_string()),
                ..Default::default()
            });
        }
        Ok(parse_show(&lines))
    }

    /// 读取已知设备并补充已连接 / 已配对状态，排序后返回。
    fn read_devices(&self) -> Result<Vec<BtDevice>, String> {
        let base = self.run(&["devices"])?;
        let connected_lines = self.run(&["devices", "Connected"]).unwrap_or_default();
        let paired_lines = self.run(&["devices", "Paired"]).unwrap_or_default();
        let connected: HashSet<String> = parse_device_lines(&connected_lines)
            .into_iter()
            .map(|(addr, _)| addr)
            .collect();
        let paired: HashSet<String> = parse_device_lines(&paired_lines)
            .into_iter()
            .map(|(addr, _)| addr)
            .collect();

        let mut map: BTreeMap<String, BtDevice> = BTreeMap::new();
        for (addr, name) in parse_device_lines(&base) {
            let friendly = name_is_friendly(&name, &addr);
            let display = if name.is_empty() {
                addr.clone()
            } else {
                name
            };
            let is_connected = connected.contains(&addr);
            map.insert(
                addr.clone(),
                BtDevice {
                    paired: paired.contains(&addr) || is_connected,
                    connected: is_connected,
                    friendly,
                    name: display,
                    address: addr,
                },
            );
        }
        let mut list: Vec<BtDevice> = map.into_values().collect();
        list.sort_by(|a, b| {
            b.connected
                .cmp(&a.connected)
                .then_with(|| b.paired.cmp(&a.paired))
                .then_with(|| b.friendly.cmp(&a.friendly))
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
                .then_with(|| a.address.cmp(&b.address))
        });
        Ok(list)
    }

    fn snapshot(&self) -> Result<BtSnapshot, String> {
        let status = self.read_status()?;
        let devices = self.read_devices()?;
        Ok(BtSnapshot { status, devices })
    }

    /// 扫描附近蓝牙设备，随后返回最新状态与设备列表。
    fn scan(&self) -> Result<BtSnapshot, String> {
        if self.cli.is_none() {
            return Err(self.note());
        }
        // 适配器关闭时自动尝试打开（电视棒正常开机状态即为 on）
        let st = self.read_status()?;
        if st.available && !st.powered {
            let _ = self.run(&["power", "on"]);
            thread::sleep(Duration::from_millis(500));
        }
        // `--timeout N` 让非交互扫描在 N 秒后自动结束（正常退出）
        let _ = self.run(&["--timeout", &SCAN_SECS.to_string(), "scan", "on"]);
        let status = self.read_status()?;
        let devices = self.read_devices()?;
        Ok(BtSnapshot { status, devices })
    }

    fn pair_connect(&self, address: &str) -> Result<(), String> {
        // 适配器空闲时 Pairable=false；BR/EDR HID 手柄在不可绑定状态下配对可能
        // 只建立临时认证而不保存 LinkKey（Paired/Bonded=no），之后 BlueZ HIDP
        // 会以 "Rejected connection from !bonded device" 拒绝创建输入节点。
        // 配对期间临时打开 Pairable（使适配器 bondable），结束后恢复关闭。
        let _ = self.run(&["pairable", "on"]);
        let result = self.pair_connect_inner(address);
        let _ = self.run(&["pairable", "off"]);
        result
    }

    fn pair_connect_inner(&self, address: &str) -> Result<(), String> {
        // 1) 配对：NoInputNoOutput 代理自动处理 Just Works 免确认配对
        let out = self.run_timeout(
            &["--agent", "NoInputNoOutput", "pair", address],
            Duration::from_secs(25),
        )?;
        if !out.iter().any(|l| {
            l.contains("Pairing successful")
                || l.contains("AlreadyExists")
                || l.contains("Already paired")
                || l.contains("AlreadyPaired")
        }) {
            return Err(friendly_bt_error("配对", &out));
        }
        // 2) 信任（失败不致命：仍尝试连接）
        let _ = self.run(&["trust", address]);
        // 3) 连接
        let out = self.run_timeout(&["connect", address], Duration::from_secs(20))?;
        if !out.iter().any(|l| {
            l.contains("Connection successful")
                || l.contains("AlreadyConnected")
                || l.contains("Already Connected")
        }) {
            // 有些设备配对后会自动连上：查一次 Connected 列表确认
            let conn = self.run(&["devices", "Connected"]).unwrap_or_default();
            if parse_device_lines(&conn)
                .iter()
                .any(|(a, _)| a.eq_ignore_ascii_case(address))
            {
                return Ok(());
            }
            return Err(friendly_bt_error("连接", &out));
        }
        Ok(())
    }

    fn connect(&self, address: &str) -> Result<(), String> {
        let out = self.run_timeout(&["connect", address], Duration::from_secs(20))?;
        if out
            .iter()
            .any(|l| l.contains("Connection successful") || l.contains("Already Connected"))
        {
            return Ok(());
        }
        let conn = self.run(&["devices", "Connected"]).unwrap_or_default();
        if parse_device_lines(&conn)
            .iter()
            .any(|(a, _)| a.eq_ignore_ascii_case(address))
        {
            return Ok(());
        }
        Err(friendly_bt_error("连接", &out))
    }

    fn disconnect(&self, address: &str) -> Result<(), String> {
        let out = self.run_timeout(&["disconnect", address], Duration::from_secs(10))?;
        if out.iter().any(|l| {
            l.contains("Successful disconnected")
                || l.contains("Disconnected")
                || l.contains("not connected")
        }) {
            return Ok(());
        }
        Err(friendly_bt_error("断开", &out))
    }

    fn remove(&self, address: &str) -> Result<(), String> {
        let out = self.run(&["remove", address])?;
        if out.iter().any(|l| {
            l.contains("Device has been removed")
                || l.contains("removed")
                || l.contains("not available")
        }) {
            return Ok(());
        }
        Err(friendly_bt_error("忘记", &out))
    }
}

fn find_bluetoothctl() -> Option<PathBuf> {
    if let Ok(p) = std::env::var(BLUETOOTHCTL_ENV) {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = vec![
        PathBuf::from("/usr/bin/bluetoothctl"),
        PathBuf::from("/bin/bluetoothctl"),
        PathBuf::from("/usr/local/bin/bluetoothctl"),
    ];
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            cands.push(dir.join("bluetoothctl"));
        }
    }
    cands.into_iter().find(|p| p.is_file())
}

/// 去掉 ANSI 转义序列（bluetoothctl 在某些环境会输出颜色码）。
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                // 跳过 CSI 参数直至终结字节 @..~
                for x in chars.by_ref() {
                    if ('@'..='~').contains(&x) {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// 解析 `bluetoothctl show` 的输出。
pub fn parse_show(lines: &[String]) -> BtStatus {
    let mut st = BtStatus {
        available: true,
        ..Default::default()
    };
    let mut got_controller = false;
    for line in lines {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Controller ") {
            st.address = rest.split_whitespace().next().map(|s| s.to_string());
            got_controller = true;
        } else if let Some(v) = t.strip_prefix("Name:") {
            if st.name.is_none() {
                st.name = Some(v.trim().to_string());
            }
        } else if let Some(v) = t.strip_prefix("Alias:") {
            st.name = Some(v.trim().to_string());
        } else if let Some(v) = t.strip_prefix("Powered:") {
            st.powered = v.trim().eq_ignore_ascii_case("yes");
        } else if let Some(v) = t.strip_prefix("Discovering:") {
            st.discovering = v.trim().eq_ignore_ascii_case("yes");
        }
    }
    if !got_controller {
        st.available = false;
        st.note = Some("未找到蓝牙控制器（hci0 未就绪？）".to_string());
    }
    st
}

/// 解析 `Device AA:BB:CC:DD:EE:FF Name` 形式的行。
pub fn parse_device_lines(lines: &[String]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in lines {
        let t = line.trim();
        let Some(rest) = t.strip_prefix("Device ") else {
            continue;
        };
        let mut parts = rest.splitn(2, ' ');
        let addr = parts.next().unwrap_or("").trim().to_ascii_uppercase();
        let name = parts.next().unwrap_or("").trim().to_string();
        if is_mac(&addr) {
            out.push((addr, name));
        }
    }
    out
}

/// 大小写无关的 MAC 格式检查 `XX:XX:XX:XX:XX:XX`。
fn is_mac(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 17 {
        return false;
    }
    for (i, b) in bytes.iter().enumerate() {
        if i % 3 == 2 {
            if *b != b':' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// 判断名字是否像人类可读名称：排除与地址相同或 `AA-BB-CC-DD-EE-FF` 这类自动生成名。
fn name_is_friendly(name: &str, address: &str) -> bool {
    let n = name.trim();
    if n.is_empty() {
        return false;
    }
    if n.eq_ignore_ascii_case(address) || n.eq_ignore_ascii_case(&address.replace(':', "-")) {
        return false;
    }
    // 形如 XX-XX-XX-XX-XX-XX 的自动名
    let b = n.as_bytes();
    if b.len() == 17 && b.iter().enumerate().all(|(i, c)| {
        if i % 3 == 2 {
            *c == b'-'
        } else {
            c.is_ascii_hexdigit()
        }
    }) {
        return false;
    }
    // 只由十六进制与分隔符组成、且不含其他字母上下文的名字（如 4A-79-CB...）已覆盖；
    // 字母数字混合的短名（如 L1250）仍视为可读。
    n.chars().any(|c| c.is_alphabetic() || c.is_numeric())
}

/// 把 BlueZ 的英文错误归类成适合孩子/家长看的提示。
fn friendly_bt_error(op: &str, lines: &[String]) -> String {
    eprintln!("[bluetooth] {op} 原始输出: {}", lines.join(" | "));
    let raw = lines
        .iter()
        .rev()
        .find(|l| {
            let l = l.to_lowercase();
            l.contains("failed")
                || l.contains("error")
                || l.contains("not available")
                || l.contains("timeout")
                || l.contains("not ready")
        })
        .cloned()
        .unwrap_or_else(|| lines.join(" "));
    let lower = raw.to_lowercase();
    let hint = if lower.contains("not available") || lower.contains("not found") {
        "没找到这个设备，靠近一点重新扫描试试"
    } else if lower.contains("authenticationfailed")
        || lower.contains("authenticationtimeout")
        || lower.contains("authentication")
        || lower.contains("rejected")
    {
        "设备没有通过配对验证（它可能要求输入配对码）"
    } else if lower.contains("connectionattemptfailed")
        || lower.contains("page timeout")
        || lower.contains("timeout")
        || lower.contains("host is down")
    {
        "设备没有响应，确认它已开机并靠近电视棒"
    } else if lower.contains("not ready") {
        "蓝牙还没准备好，请稍后再试"
    } else if lower.contains("in progress") {
        "上一次操作还没结束，请稍等一下"
    } else if lower.contains("already connected") {
        "设备已经连接上了"
    } else if lower.contains("not connected") {
        "设备现在没有连接"
    } else {
        "设备可能拒绝了这个操作，或距离太远"
    };
    format!("{op}失败：{hint}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(s: &str) -> Vec<String> {
        s.lines().map(|l| l.to_string()).collect()
    }

    #[test]
    fn parse_show_from_real_board_sample() {
        let raw = "Controller A8:A0:92:6E:77:2D (public)\n\
\tManufacturer: 0x01ec (492)\n\
\tVersion: 0x09 (9)\n\
\tName: w132d\n\
\tAlias: w132d\n\
\tClass: 0x00400000 (4194304)\n\
\tPowered: yes\n\
\tPowerState: on\n\
\tDiscoverable: no\n\
\tDiscoverableTimeout: 0x000000b4 (180)\n\
\tPairable: no\n\
\tDiscovering: no\n";
        let st = parse_show(&lines(raw));
        assert!(st.available && st.powered && !st.discovering);
        assert_eq!(st.address.as_deref(), Some("A8:A0:92:6E:77:2D"));
        assert_eq!(st.name.as_deref(), Some("w132d"));
    }

    #[test]
    fn parse_show_powered_off_and_missing_controller() {
        let st = parse_show(&lines("Controller AA:BB:CC:DD:EE:FF (public)\n\tPowered: no\n"));
        assert!(st.available && !st.powered);
        let st = parse_show(&lines("No default controller available"));
        assert!(!st.available);
        assert!(st.note.is_some());
    }

    #[test]
    fn parse_device_lines_real_board_names() {
        let raw = "Device D8:BC:38:2D:39:A2 T_CL23161676805\n\
Device 66:c6:d2:36:1f:1f L1250 Series\n\
Device 62:33:9F:DE:11:6F 62-33-9F-DE-11-6F\n\
Device 44:35:D3:FB:55:A5 midea\n\
Bogus line\n\
Device not-a-mac Foo\n";
        let list = parse_device_lines(&lines(raw));
        assert_eq!(list.len(), 4);
        assert_eq!(list[0], ("D8:BC:38:2D:39:A2".into(), "T_CL23161676805".into()));
        // MAC 统一转大写
        assert_eq!(list[1].0, "66:C6:D2:36:1F:1F");
    }

    #[test]
    fn friendly_name_heuristics() {
        assert!(name_is_friendly("T_CL23161676805", "D8:BC:38:2D:39:A2"));
        assert!(name_is_friendly("L1250 Series", "66:C6:D2:36:1F:1F"));
        assert!(!name_is_friendly("62-33-9F-DE-11-6F", "62:33:9F:DE:11:6F"));
        assert!(!name_is_friendly("62:33:9F:DE:11:6F", "62:33:9F:DE:11:6F"));
        assert!(!name_is_friendly("", "62:33:9F:DE:11:6F"));
        assert!(name_is_friendly("小米手环", "62:33:9F:DE:11:6F"));
    }

    #[test]
    fn ansi_is_stripped() {
        assert_eq!(strip_ansi("\u{1b}[0;94m[bluetooth]\u{1b}[0m# "), "[bluetooth]# ");
    }

    #[test]
    fn error_classification_is_friendly() {
        let e = friendly_bt_error(
            "配对",
            &["Attempting to pair with AA:BB\nFailed to pair: org.bluez.Error.AuthenticationTimeout".into()],
        );
        assert!(e.contains("配对失败") && e.contains("配对验证"), "{e}");
        let e = friendly_bt_error("连接", &["Failed to connect: org.bluez.Error.Failed".into()]);
        assert!(e.contains("连接失败"), "{e}");
        let e = friendly_bt_error("连接", &["Device AA:BB not available".into()]);
        assert!(e.contains("没找到"), "{e}");
    }
}
