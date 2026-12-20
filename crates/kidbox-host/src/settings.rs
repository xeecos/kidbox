//! 设置页：WiFi 网络 + 蓝牙设备 + 系统信息（CPU / 内存 / 存储）。
//!
//! 交互约定：
//! - 顶部三个 Tab（WiFi 网络 / 蓝牙设备 / 系统信息）：◀ ▶ 循环切换（也可鼠标点击），↑↓ 选择列表项，确认/A 执行，返回/B 回桌面
//! - WiFi 密码弹窗支持两种输入：
//!   1. 手柄/方向键 + 屏幕键盘：方向键选字母，A 输入，「连接」键提交，B 取消
//!   2. 物理键盘：直接打字，Backspace 删除，Enter 连接，Esc 取消
//! - 蓝牙列表：确认/A 对未配对设备「配对+连接」、对已配对设备「连接/断开」；X/Delete 忘记已配对设备（带确认弹窗）

use crate::bluetooth::{BtDevice, BtEvent, BtOp, BtSnapshot, BtStatus, BluetoothService};
use crate::input::NavAction;
use crate::sysmon::{format_bytes, format_uptime, usage_percent, SysMonitor, SysSnapshot};
use crate::theme;
use crate::wifi::{self, WifiEvent, WifiNetwork, WifiSecurity, WifiService, WifiStatus};
use eframe::egui::{
    self, pos2, vec2, Align, Align2, Color32, CornerRadius, Event, FontId, Frame, Key, Layout,
    Margin, Modifiers, Painter, Rect, RichText, ScrollArea, Sense, Shape, Stroke, StrokeKind, Ui,
};
use std::time::{Duration, Instant};

/// 屏幕键盘布局（最后一行是功能键）。
const OSK_ROWS: &[&[&str]] = &[
    &["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
    &["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
    &["a", "s", "d", "f", "g", "h", "j", "k", "l", "-"],
    &["z", "x", "c", "v", "b", "n", "m", "_", ".", "!"],
    &["Shift", "空格", "退格", "连接"],
];

/// 设置页交互结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsAction {
    None,
    /// 关闭设置页回到 Home。
    Close,
}

/// 设置页列表行标识（用 SSID 作为稳定选择键，列表刷新后仍能保持选中）。
#[derive(Clone, Debug, PartialEq, Eq)]
enum RowKey {
    Rescan,
    Net(String),
}

/// 物理键盘在密码弹窗中的一次输入快照。
#[derive(Clone, Debug, Default)]
pub struct KbdInput {
    /// 本帧输入的可见 ASCII 字符（已经过过滤）。
    pub text: String,
    /// 方向键（用于移动屏幕键盘焦点）。
    pub nav: Vec<NavAction>,
    /// Backspace / Delete：删除一个字符。
    pub backspace: bool,
    /// Enter：提交连接。
    pub submit: bool,
    /// Esc：取消弹窗。
    pub cancel: bool,
}

/// 密码弹窗状态。
struct WifiDialog {
    ssid: String,
    password: String,
    submitting: bool,
    error: Option<String>,
    osk_row: usize,
    osk_col: usize,
    shift: bool,
}

impl WifiDialog {
    fn new(ssid: String) -> Self {
        Self {
            ssid,
            password: String::new(),
            submitting: false,
            error: None,
            // 默认停在 q 键（第 2 行第 1 个），符合大多数 WiFi 密码以字母开头
            osk_row: 1,
            osk_col: 0,
            shift: false,
        }
    }

    fn move_osk(&mut self, action: NavAction) {
        let row_len = |r: usize| OSK_ROWS[r].len();
        match action {
            NavAction::Up => {
                if self.osk_row > 0 {
                    self.osk_row -= 1;
                    self.osk_col = self.osk_col.min(row_len(self.osk_row) - 1);
                }
            }
            NavAction::Down => {
                if self.osk_row + 1 < OSK_ROWS.len() {
                    self.osk_row += 1;
                    self.osk_col = self.osk_col.min(row_len(self.osk_row) - 1);
                }
            }
            NavAction::Left => {
                if self.osk_col > 0 {
                    self.osk_col -= 1;
                }
            }
            NavAction::Right => {
                if self.osk_col + 1 < row_len(self.osk_row) {
                    self.osk_col += 1;
                }
            }
            _ => {}
        }
    }

    /// 触发当前选中的屏幕键盘按键；返回 true 表示按到了「连接」需要提交。
    fn activate_selected(&mut self) -> bool {
        let key = OSK_ROWS[self.osk_row][self.osk_col];
        self.activate(key)
    }

    /// 输入一个屏幕键盘按键；返回 true 表示按下「连接」。
    fn activate(&mut self, key: &str) -> bool {
        match key {
            "Shift" => {
                self.shift = !self.shift;
            }
            "空格" => {
                self.password.push(' ');
                self.error = None;
            }
            "退格" => {
                self.password.pop();
                self.error = None;
            }
            "连接" => return true,
            ch => {
                let upper = self.shift
                    && ch.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false);
                if upper {
                    self.password.push_str(&ch.to_ascii_uppercase());
                    self.shift = false; // 一次性大写
                } else {
                    self.password.push_str(ch);
                }
                self.error = None;
            }
        }
        false
    }
}

/// 设置页的三个分类。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsTab {
    Wifi,
    Bluetooth,
    System,
}

impl SettingsTab {
    fn next(self) -> Self {
        match self {
            SettingsTab::Wifi => SettingsTab::Bluetooth,
            SettingsTab::Bluetooth => SettingsTab::System,
            SettingsTab::System => SettingsTab::Wifi,
        }
    }

    fn prev(self) -> Self {
        match self {
            SettingsTab::Wifi => SettingsTab::System,
            SettingsTab::Bluetooth => SettingsTab::Wifi,
            SettingsTab::System => SettingsTab::Bluetooth,
        }
    }
}

/// 蓝牙列表的选择键（地址稳定，刷新后保持选中）。
#[derive(Clone, Debug, PartialEq, Eq)]
enum BtRowKey {
    Rescan,
    Device(String),
}

/// 正在进行的蓝牙操作（用于遮罩与请求防重复）。
struct BtBusy {
    op: BtOp,
    name: String,
}

/// 「忘记蓝牙设备」确认弹窗状态。
#[derive(Clone)]
struct BtConfirm {
    device: BtDevice,
    /// false = 选中「取消」，true = 选中「忘记」
    choose_remove: bool,
}

/// 蓝牙标签页的界面状态（持有 BlueZ 后台服务）。
struct BtPanel {
    service: BluetoothService,
    status: BtStatus,
    devices: Vec<BtDevice>,
    scanning: bool,
    /// 是否已在本设置页会话里首次进入蓝牙 Tab（首次进入自动扫描）
    loaded: bool,
    busy: Option<BtBusy>,
    confirm: Option<BtConfirm>,
    banner_error: Option<String>,
    selected: BtRowKey,
    scroll_to_selected: bool,
    last_refresh: Instant,
}

impl BtPanel {
    fn new(ctx: &egui::Context) -> Self {
        Self {
            service: BluetoothService::new(Some(ctx.clone())),
            status: BtStatus::default(),
            devices: Vec::new(),
            scanning: false,
            loaded: false,
            busy: None,
            confirm: None,
            banner_error: None,
            selected: BtRowKey::Rescan,
            scroll_to_selected: false,
            last_refresh: Instant::now(),
        }
    }

    fn rows(&self) -> Vec<BtRowKey> {
        let mut rows = vec![BtRowKey::Rescan];
        for d in &self.devices {
            rows.push(BtRowKey::Device(d.address.clone()));
        }
        rows
    }

    fn ensure_selection(&mut self) {
        let rows = self.rows();
        if !rows.contains(&self.selected) {
            self.selected = BtRowKey::Rescan;
        }
    }

    /// 首次进入蓝牙 Tab：立刻刷新一次状态（快），同时开始扫描（约 5 秒）。
    fn ensure_loaded(&mut self) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        self.scanning = true;
        self.banner_error = None;
        self.last_refresh = Instant::now();
        eprintln!("[ui] 打开蓝牙设置页（扫描中）");
        self.service.refresh();
        self.service.scan();
    }

    fn refresh_now(&mut self) {
        self.last_refresh = Instant::now();
        self.service.refresh();
    }

    fn apply_snapshot(&mut self, snap: BtSnapshot) {
        self.status = snap.status;
        self.devices = snap.devices;
        self.ensure_selection();
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Some(ev) = self.service.try_recv() {
            match ev {
                BtEvent::Snapshot(res) => match res {
                    Ok(snap) => self.apply_snapshot(snap),
                    Err(e) => eprintln!("[bluetooth] 刷新失败: {e}"),
                },
                BtEvent::ScanFinished(res) => {
                    self.scanning = false;
                    match res {
                        Ok(snap) => {
                            let paired = snap.devices.iter().filter(|d| d.paired).count();
                            eprintln!(
                                "[bluetooth] 扫描完成，发现 {} 个设备（其中已配对 {} 个）",
                                snap.devices.len(),
                                paired
                            );
                            self.banner_error = None;
                            self.apply_snapshot(snap);
                        }
                        Err(e) => {
                            eprintln!("[bluetooth] 扫描失败: {e}");
                            self.banner_error = Some(e);
                        }
                    }
                }
                BtEvent::ActionFinished {
                    op,
                    address,
                    name,
                    result,
                } => {
                    self.busy = None;
                    match result {
                        Ok(()) => {
                            eprintln!("[bluetooth] {}成功: {name}（{address}）", op.label());
                            self.banner_error = None;
                        }
                        Err(e) => {
                            eprintln!(
                                "[bluetooth] {}失败: {name}（{address}） -> {e}",
                                op.label()
                            );
                            self.banner_error = Some(format!("{name}：{e}"));
                        }
                    }
                }
            }
        }

        // 空闲时低频刷新（外部连接/断开也能同步，约 8 秒一次）
        let idle = self.loaded
            && !self.scanning
            && self.busy.is_none()
            && self.confirm.is_none();
        if idle && self.last_refresh.elapsed() >= Duration::from_secs(8) {
            self.last_refresh = Instant::now();
            self.service.refresh();
        }
        if self.scanning || self.busy.is_some() {
            ctx.request_repaint_after(Duration::from_millis(150));
        }
    }

    fn start_scan(&mut self) {
        if self.scanning || self.busy.is_some() {
            return;
        }
        self.scanning = true;
        self.banner_error = None;
        self.service.scan();
    }

    fn set_selected(&mut self, key: BtRowKey) {
        self.selected = key;
        self.scroll_to_selected = false;
    }

    /// 触发当前选中行的主操作（Rescan / 配对+连接 / 连接 / 断开）。
    fn activate_selected(&mut self) {
        if self.busy.is_some() || self.confirm.is_some() {
            return;
        }
        let key = self.selected.clone();
        match key {
            BtRowKey::Rescan => self.start_scan(),
            BtRowKey::Device(addr) => {
                if self.scanning {
                    return;
                }
                let Some(d) = self.devices.iter().find(|d| d.address == addr).cloned() else {
                    return;
                };
                let name = d.display_name().to_string();
                if d.connected {
                    self.banner_error = None;
                    self.busy = Some(BtBusy {
                        op: BtOp::Disconnect,
                        name: name.clone(),
                    });
                    eprintln!("[bluetooth] 正在断开: {name}");
                    self.service.disconnect(&d.address, &name);
                } else if d.paired {
                    self.banner_error = None;
                    self.busy = Some(BtBusy {
                        op: BtOp::Connect,
                        name: name.clone(),
                    });
                    eprintln!("[bluetooth] 正在连接: {name}");
                    self.service.connect(&d.address, &name);
                } else {
                    self.banner_error = None;
                    self.busy = Some(BtBusy {
                        op: BtOp::PairConnect,
                        name: name.clone(),
                    });
                    eprintln!("[bluetooth] 正在配对并连接: {name}");
                    self.service.pair_connect(&d.address, &name);
                }
            }
        }
    }

    /// X / Delete：对已配对设备弹出「忘记设备」确认框。
    fn request_forget_selected(&mut self) {
        if self.busy.is_some() || self.confirm.is_some() || self.scanning {
            return;
        }
        let BtRowKey::Device(addr) = &self.selected else {
            return;
        };
        let Some(d) = self.devices.iter().find(|d| &d.address == addr).cloned() else {
            return;
        };
        if !d.paired {
            return; // 只有已配对/已连接设备支持忘记
        }
        self.confirm = Some(BtConfirm {
            device: d,
            choose_remove: false,
        });
    }

    fn start_remove(&mut self, d: &BtDevice) {
        let name = d.display_name().to_string();
        self.banner_error = None;
        self.busy = Some(BtBusy {
            op: BtOp::Remove,
            name: name.clone(),
        });
        eprintln!("[bluetooth] 正在忘记设备: {name} ({})", d.address);
        self.service.remove(&d.address, &name);
    }

    fn take_view(&mut self) -> BtView {
        let scroll = self.scroll_to_selected;
        self.scroll_to_selected = false;
        BtView {
            status: self.status.clone(),
            devices: self.devices.clone(),
            scanning: self.scanning,
            selected: self.selected.clone(),
            banner: if self.status.available {
                self.banner_error.clone()
            } else {
                None
            },
            scroll,
        }
    }
}

/// 渲染蓝牙 Tab 时使用的只读视图（避免闭包与 `&mut self` 冲突）。
struct BtView {
    status: BtStatus,
    devices: Vec<BtDevice>,
    scanning: bool,
    selected: BtRowKey,
    banner: Option<String>,
    scroll: bool,
}

/// 设置页状态（持有 WiFi 与蓝牙后台服务）。
pub struct SettingsState {
    wifi: WifiService,
    status: WifiStatus,
    networks: Vec<WifiNetwork>,
    scanning: bool,
    /// 连接开放网络（无密码）时的 SSID，用于显示连接中遮罩
    connecting_open: Option<String>,
    /// 正在断开
    disconnecting: bool,
    /// 列表顶部/底部的错误提示
    banner_error: Option<String>,
    selected: RowKey,
    dialog: Option<WifiDialog>,
    /// 只有键盘改变选中项时才滚动到可见位置，避免干扰鼠标滚轮
    scroll_to_selected: bool,
    last_status_refresh: Instant,
    /// 当前这次连接是否使用了“已保存密码”免密重连（失败时自动弹密码框重输）
    connecting_saved: bool,
    /// 当前选中的设置分类
    tab: SettingsTab,
    /// 蓝牙设备管理面板
    bt: BtPanel,
    /// 系统信息（CPU / 内存 / 存储）采样器，首次进入分类时启动
    sys: SysMonitor,
}

impl SettingsState {
    /// 进入设置页：创建 WiFi 服务并立即查询状态 + 扫描网络。
    pub fn new(ctx: &egui::Context) -> Self {
        let wifi = WifiService::new(Some(ctx.clone()));
        wifi.refresh_status();
        wifi.scan();
        eprintln!("[ui] 打开设置页（WiFi 扫描中）");
        Self {
            wifi,
            status: WifiStatus {
                available: true,
                connected: false,
                ssid: None,
                ip: None,
                wpa_state: "INIT".to_string(),
                note: None,
                saved: Vec::new(),
            },
            networks: Vec::new(),
            scanning: true,
            connecting_open: None,
            disconnecting: false,
            banner_error: None,
            selected: RowKey::Rescan,
            dialog: None,
            scroll_to_selected: false,
            last_status_refresh: Instant::now(),
            connecting_saved: false,
            tab: SettingsTab::Wifi,
            bt: BtPanel::new(ctx),
            sys: SysMonitor::new(),
        }
    }

    /// 当前设置分类。
    pub fn tab(&self) -> SettingsTab {
        self.tab
    }

    /// 蓝牙「忘记设备」确认框是否打开。
    pub fn bt_confirm_active(&self) -> bool {
        self.bt.confirm.is_some()
    }

    /// 是否有蓝牙操作正在进行（配对/连接/断开/忘记）。
    pub fn bt_busy_active(&self) -> bool {
        self.bt.busy.is_some()
    }

    /// 切换设置分类：首次进入蓝牙会立即刷新并扫描；系统信息进入时启动采样并立即刷新。
    fn set_tab(&mut self, tab: SettingsTab) {
        if self.tab == tab {
            return;
        }
        self.tab = tab;
        match tab {
            SettingsTab::Bluetooth => {
                if !self.bt.loaded {
                    self.bt.ensure_loaded();
                } else {
                    self.bt.refresh_now();
                }
            }
            SettingsTab::System => {
                self.sys.refresh_now();
            }
            SettingsTab::Wifi => {}
        }
    }

    /// 左右键在各分类之间循环切换。
    fn cycle_tab(&mut self, forward: bool) {
        let next = if forward {
            self.tab.next()
        } else {
            self.tab.prev()
        };
        self.set_tab(next);
    }

    /// 当前是否已连接 WiFi（提示条据此显示断开快捷键）。
    pub fn connected_wifi(&self) -> bool {
        self.status.connected
    }

    /// 密码弹窗处于可输入状态（此时由物理键盘/屏幕键盘接管输入）。
    pub fn password_input_active(&self) -> bool {
        self.dialog.as_ref().map(|d| !d.submitting).unwrap_or(false)
    }

    /// 是否有覆盖在设置页上的弹窗（WiFi 密码 / 连接中 / 蓝牙操作中 / 蓝牙忘记确认）。
    pub fn modal_active(&self) -> bool {
        self.dialog.is_some()
            || self.connecting_open.is_some()
            || self.bt.busy.is_some()
            || self.bt.confirm.is_some()
    }

    fn rows(&self) -> Vec<RowKey> {
        let mut rows = vec![RowKey::Rescan];
        for net in &self.networks {
            rows.push(RowKey::Net(net.ssid.clone()));
        }
        rows
    }

    fn ensure_selection(&mut self) {
        let rows = self.rows();
        if !rows.contains(&self.selected) {
            self.selected = RowKey::Rescan;
        }
    }

    fn apply_status(&mut self, st: WifiStatus) {
        self.status = st;
        self.ensure_selection();
    }

    /// 每帧处理 WiFi / 蓝牙后台事件 + 定时状态刷新。
    pub fn poll(&mut self, ctx: &egui::Context) {
        self.bt.poll(ctx);
        while let Some(ev) = self.wifi.try_recv() {
            match ev {
                WifiEvent::Status(st) => {
                    self.apply_status(st);
                }
                WifiEvent::ScanFinished(res) => {
                    self.scanning = false;
                    match res {
                        Ok(list) => {
                            eprintln!("[wifi] 扫描完成，发现 {} 个网络", list.len());
                            self.networks = list;
                            self.banner_error = None;
                            self.ensure_selection();
                        }
                        Err(e) => {
                            eprintln!("[wifi] 扫描失败: {e}");
                            self.banner_error = Some(e);
                        }
                    }
                }
                WifiEvent::ConnectFinished { ssid, result } => {
                    self.connecting_open = None;
                    let was_saved = self.connecting_saved;
                    self.connecting_saved = false;
                    match result {
                        Ok(st) => {
                            eprintln!(
                                "[wifi] 已连接到 WiFi: {}（IP {}，已保存密码）",
                                ssid,
                                st.ip.as_deref().unwrap_or("获取中")
                            );
                            self.dialog = None;
                            self.banner_error = None;
                            self.apply_status(st);
                        }
                        Err(e) => {
                            eprintln!("[wifi] 连接 {ssid} 失败: {e}");
                            // 已保存密码失效：自动弹出密码框让用户重新输入（仅加密网络）
                            let opened_dialog = if was_saved && self.dialog.is_none() {
                                let secured = self
                                    .networks
                                    .iter()
                                    .find(|n| n.ssid == ssid)
                                    .map(|n| n.security == WifiSecurity::Secured)
                                    .unwrap_or(true);
                                if secured {
                                    let mut d = WifiDialog::new(ssid.clone());
                                    d.error = Some("记住的密码连不上啦，请输入新的密码".to_string());
                                    self.dialog = Some(d);
                                    eprintln!("[wifi] 已保存的密码连接失败，转为重新输入密码: {ssid}");
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if opened_dialog {
                                self.banner_error = None;
                            } else if let Some(d) = self.dialog.as_mut() {
                                if d.ssid == ssid {
                                    d.submitting = false;
                                    d.error = Some(e);
                                } else {
                                    self.banner_error = Some(e);
                                }
                            } else {
                                self.banner_error = Some(e);
                            }
                        }
                    }
                }
                WifiEvent::DisconnectFinished(res) => {
                    self.disconnecting = false;
                    match res {
                        Ok(st) => {
                            eprintln!("[wifi] 已断开 WiFi");
                            self.apply_status(st);
                        }
                        Err(e) => {
                            eprintln!("[wifi] 断开 WiFi 失败: {e}");
                            self.banner_error = Some(e);
                        }
                    }
                }
            }
        }

        // 设置页打开期间定期刷新状态（外部网络变化时同步；连接/扫描中不打扰）
        let idle = self.dialog.is_none()
            && self.connecting_open.is_none()
            && !self.scanning
            && !self.disconnecting;
        if idle && self.last_status_refresh.elapsed() >= Duration::from_secs(6) {
            self.last_status_refresh = Instant::now();
            self.wifi.refresh_status();
        }

        // 进行中的操作需要持续轮询（事件本身也会唤醒，这里只是兜底）
        let busy = self.scanning
            || self.connecting_open.is_some()
            || self.disconnecting
            || self.dialog.as_ref().map(|d| d.submitting).unwrap_or(false);
        if busy {
            ctx.request_repaint_after(Duration::from_millis(150));
        }

        // 系统信息分类：每秒采样 CPU / 内存 / 存储，并定时重绘卡片
        if self.tab == SettingsTab::System {
            self.sys.poll();
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    fn start_scan(&mut self) {
        if self.scanning {
            return;
        }
        self.scanning = true;
        self.banner_error = None;
        self.wifi.scan();
    }

    /// 请求断开当前 WiFi（状态卡片右侧「断开」按钮 / 手柄 X 键共用）。
    fn start_disconnect(&mut self) {
        if self.disconnecting || !self.status.connected {
            return;
        }
        self.disconnecting = true;
        self.connecting_saved = false;
        self.banner_error = None;
        eprintln!("[wifi] 请求断开当前 WiFi");
        self.wifi.disconnect();
    }

    fn activate_row(&mut self, row: &RowKey) {
        match row {
            RowKey::Rescan => self.start_scan(),
            RowKey::Net(ssid) => {
                let Some(net) = self.networks.iter().find(|n| &n.ssid == ssid).cloned() else {
                    return;
                };
                if self.status.connected && self.status.ssid.as_deref() == Some(net.ssid.as_str()) {
                    return; // 已经连着这个网络
                }
                let saved = self.status.saved.iter().any(|s| s == &net.ssid);
                match net.security {
                    WifiSecurity::Open => {
                        self.banner_error = None;
                        self.connecting_saved = false;
                        self.connecting_open = Some(net.ssid.clone());
                        eprintln!("[wifi] 正在连接开放网络: {}", net.ssid);
                        self.wifi.connect(net.ssid, String::new());
                    }
                    WifiSecurity::Secured => {
                        if saved {
                            // 之前成功连接过：直接用 wpa_supplicant 保存的密码重连
                            self.banner_error = None;
                            self.connecting_saved = true;
                            self.connecting_open = Some(net.ssid.clone());
                            eprintln!("[wifi] 正在用已保存的密码连接: {}", net.ssid);
                            self.wifi.connect_saved(net.ssid);
                        } else {
                            self.dialog = Some(WifiDialog::new(net.ssid));
                        }
                    }
                }
            }
        }
    }

    /// 设置页（非密码弹窗时）的导航处理：WiFi / 蓝牙 / 系统信息三个分类。
    pub fn handle_actions(&mut self, actions: &[NavAction]) -> SettingsAction {
        match self.tab {
            SettingsTab::Wifi => self.handle_wifi_actions(actions),
            SettingsTab::Bluetooth => self.handle_bt_actions(actions),
            SettingsTab::System => self.handle_sys_actions(actions),
        }
    }

    /// 系统信息分类没有列表项：左右键循环切换分类，返回键回桌面。
    fn handle_sys_actions(&mut self, actions: &[NavAction]) -> SettingsAction {
        for a in actions {
            match a {
                NavAction::Left => {
                    self.cycle_tab(false);
                    return SettingsAction::None;
                }
                NavAction::Right => {
                    self.cycle_tab(true);
                    return SettingsAction::None;
                }
                NavAction::Back => return SettingsAction::Close,
                _ => {}
            }
        }
        SettingsAction::None
    }

    fn handle_wifi_actions(&mut self, actions: &[NavAction]) -> SettingsAction {
        if self.dialog.is_some() || self.connecting_open.is_some() || self.disconnecting {
            return SettingsAction::None;
        }
        let rows = self.rows();
        let mut idx = rows.iter().position(|r| r == &self.selected).unwrap_or(0);
        for a in actions {
            match a {
                NavAction::Up => {
                    if idx > 0 {
                        idx -= 1;
                        self.scroll_to_selected = true;
                    }
                }
                NavAction::Down => {
                    if idx + 1 < rows.len() {
                        idx += 1;
                        self.scroll_to_selected = true;
                    }
                }
                NavAction::Confirm => {
                    if let Some(key) = rows.get(idx).cloned() {
                        self.selected = key.clone();
                        self.activate_row(&key);
                    }
                    break;
                }
                NavAction::Delete => {
                    if self.status.connected {
                        self.start_disconnect();
                        break;
                    }
                }
                NavAction::Back => return SettingsAction::Close,
                // ◀ ▶ 在三个设置分类间循环切换
                NavAction::Left | NavAction::Right => {
                    self.cycle_tab(matches!(a, NavAction::Right));
                    return SettingsAction::None;
                }
            }
        }
        if let Some(key) = rows.get(idx) {
            self.selected = key.clone();
        }
        SettingsAction::None
    }

    fn handle_bt_actions(&mut self, actions: &[NavAction]) -> SettingsAction {
        // 蓝牙操作进行中：忽略所有按键（避免重复触发）
        if self.bt.busy.is_some() {
            return SettingsAction::None;
        }
        // 「忘记蓝牙设备」确认框
        if self.bt.confirm.is_some() {
            let mut do_remove = false;
            let mut cancel = false;
            {
                let Some(confirm) = self.bt.confirm.as_mut() else {
                    return SettingsAction::None;
                };
                for a in actions {
                    match a {
                        NavAction::Left | NavAction::Right => {
                            confirm.choose_remove = !confirm.choose_remove;
                        }
                        NavAction::Confirm => {
                            if confirm.choose_remove {
                                do_remove = true;
                            } else {
                                cancel = true;
                            }
                            break;
                        }
                        NavAction::Back => {
                            cancel = true;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            if do_remove {
                if let Some(c) = self.bt.confirm.take() {
                    self.bt.start_remove(&c.device);
                }
            } else if cancel {
                self.bt.confirm = None;
            }
            return SettingsAction::None;
        }

        let rows = self.bt.rows();
        let mut idx = rows
            .iter()
            .position(|r| r == &self.bt.selected)
            .unwrap_or(0);
        for a in actions {
            match a {
                NavAction::Up => {
                    if idx > 0 {
                        idx -= 1;
                        self.bt.scroll_to_selected = true;
                    }
                }
                NavAction::Down => {
                    if idx + 1 < rows.len() {
                        idx += 1;
                        self.bt.scroll_to_selected = true;
                    }
                }
                NavAction::Confirm => {
                    if let Some(key) = rows.get(idx).cloned() {
                        self.bt.set_selected(key);
                        self.bt.activate_selected();
                    }
                    break;
                }
                NavAction::Delete => {
                    self.bt.request_forget_selected();
                    break;
                }
                NavAction::Back => return SettingsAction::Close,
                // ◀ ▶ 在三个设置分类间循环切换
                NavAction::Left | NavAction::Right => {
                    self.cycle_tab(matches!(a, NavAction::Right));
                    return SettingsAction::None;
                }
            }
        }
        if let Some(key) = rows.get(idx) {
            self.bt.set_selected(key.clone());
        }
        SettingsAction::None
    }

    /// 密码弹窗输入处理：物理键盘（kbd）与手柄（pad）并行生效。
    pub fn handle_password_input(&mut self, pad: &[NavAction], kbd: &KbdInput) -> SettingsAction {
        let mut submit = kbd.submit;
        let mut cancel = kbd.cancel;
        {
            let Some(dialog) = self.dialog.as_mut() else {
                return SettingsAction::None;
            };
            if dialog.submitting {
                return SettingsAction::None;
            }
            if !kbd.text.is_empty() {
                for ch in kbd.text.chars() {
                    if (' '..='~').contains(&ch) {
                        dialog.password.push(ch);
                    }
                }
                dialog.error = None;
            }
            if kbd.backspace {
                dialog.password.pop();
                dialog.error = None;
            }
            for a in &kbd.nav {
                match a {
                    NavAction::Back => cancel = true,
                    NavAction::Up
                    | NavAction::Down
                    | NavAction::Left
                    | NavAction::Right => dialog.move_osk(*a),
                    NavAction::Delete => {
                        dialog.password.pop();
                        dialog.error = None;
                    }
                    NavAction::Confirm => {}
                }
            }
            for a in pad {
                match a {
                    NavAction::Up
                    | NavAction::Down
                    | NavAction::Left
                    | NavAction::Right => dialog.move_osk(*a),
                    NavAction::Confirm => {
                        if dialog.activate_selected() {
                            submit = true;
                        }
                    }
                    NavAction::Back => cancel = true,
                    NavAction::Delete => {
                        dialog.password.pop();
                        dialog.error = None;
                    }
                }
            }
        }
        if cancel {
            self.dialog = None;
            return SettingsAction::None;
        }
        if submit {
            self.submit_dialog();
        }
        SettingsAction::None
    }

    fn submit_dialog(&mut self) {
        let Some(dialog) = self.dialog.as_mut() else {
            return;
        };
        if dialog.submitting {
            return;
        }
        if dialog.password.is_empty() {
            dialog.error = Some("先输入 WiFi 密码哦".to_string());
            return;
        }
        if let Err(e) = wifi::validate_passphrase(&dialog.password) {
            dialog.error = Some(e);
            return;
        }
        let ssid = dialog.ssid.clone();
        let password = dialog.password.clone();
        dialog.submitting = true;
        dialog.error = None;
        self.connecting_saved = false;
        self.banner_error = None;
        eprintln!("[wifi] 正在连接 WiFi: {ssid}");
        self.wifi.connect(ssid, password);
    }

    // ------------------------------------------------------------------
    // 渲染
    // ------------------------------------------------------------------

    pub fn render(&mut self, ui: &mut Ui) {
        let status = self.status.clone();
        let scanning = self.scanning;
        self.ensure_selection();
        let selected = self.selected.clone();
        let networks = self.networks.clone();
        // 不可用状态下状态卡片已说明原因，不再重复显示红色错误条
        let banner = if status.available {
            self.banner_error.clone()
        } else {
            None
        };
        let scroll = self.scroll_to_selected;
        self.scroll_to_selected = false;
        let rows = self.rows();
        let tab = self.tab;
        let bt_view = self.bt.take_view();
        let disconnecting = self.disconnecting;
        let sys_snap = self.sys.snapshot().clone();

        let avail = ui.available_size();
        let width = avail.x.min(1100.0);
        let pad = ((avail.x - width) * 0.5).max(0.0);
        let sidebar_w = 232.0;
        let gap = 24.0;
        let content_w = (width - sidebar_w - gap).max(320.0);
        let mut activated: Option<RowKey> = None;
        let mut bt_activated: Option<BtRowKey> = None;
        let mut clicked_tab: Option<SettingsTab> = None;
        let mut disconnect_clicked = false;

        ui.horizontal(|ui| {
            ui.add_space(pad);
            ui.allocate_ui_with_layout(
                vec2(width, avail.y),
                Layout::left_to_right(Align::Min),
                |ui| {
                    // 左侧栏：标题 + 分类导航（WiFi 网络 / 蓝牙设备 / 系统信息）
                    Frame::new()
                        .fill(Color32::from_rgb(0xFF, 0xFA, 0xF0))
                        .corner_radius(CornerRadius::same(22))
                        .stroke(Stroke::new(2.0, Color32::from_rgb(0xF0, 0xD5, 0xAE)))
                        .inner_margin(Margin::same(18))
                        .show(ui, |ui| {
                            // 外层是横向布局：侧栏内部必须显式改为纵向排列
                            ui.vertical(|ui| {
                                ui.set_width(sidebar_w - 36.0);
                                ui.set_min_height((avail.y - 36.0).max(120.0));
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new("设置")
                                        .size(40.0)
                                        .strong()
                                        .color(theme::INK),
                                );
                                ui.add_space(18.0);
                                if sidebar_tab(
                                    ui,
                                    SidebarIcon::Wifi,
                                    "WiFi 网络",
                                    tab == SettingsTab::Wifi,
                                ) {
                                    clicked_tab = Some(SettingsTab::Wifi);
                                }
                                ui.add_space(10.0);
                                if sidebar_tab(
                                    ui,
                                    SidebarIcon::Bluetooth,
                                    "蓝牙设备",
                                    tab == SettingsTab::Bluetooth,
                                ) {
                                    clicked_tab = Some(SettingsTab::Bluetooth);
                                }
                                ui.add_space(10.0);
                                if sidebar_tab(
                                    ui,
                                    SidebarIcon::System,
                                    "系统信息",
                                    tab == SettingsTab::System,
                                ) {
                                    clicked_tab = Some(SettingsTab::System);
                                }
                            });
                        });
                    ui.add_space(gap);

                    // 右侧内容区：当前分类标题 + 对应内容
                    ui.allocate_ui_with_layout(
                        vec2(content_w, avail.y),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.set_width(content_w);
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(match tab {
                                    SettingsTab::Wifi => "WiFi 网络",
                                    SettingsTab::Bluetooth => "蓝牙设备",
                                    SettingsTab::System => "系统信息",
                                })
                                .size(30.0)
                                .strong()
                                .color(theme::INK),
                            );
                            ui.add_space(10.0);

                            if tab == SettingsTab::Wifi {
                                if render_status_card(ui, &status, scanning, disconnecting) {
                                    disconnect_clicked = true;
                                }

                        if let Some(err) = &banner {
                            ui.add_space(10.0);
                            Frame::new()
                                .fill(Color32::from_rgb(0xFF, 0xE3, 0xDD))
                                .corner_radius(CornerRadius::same(14))
                                .inner_margin(Margin::symmetric(16, 10))
                                .stroke(Stroke::new(2.0, theme::DANGER_RED))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(format!("哎呀：{err}"))
                                            .size(19.0)
                                            .color(Color32::from_rgb(0xA3, 0x2E, 0x1C)),
                                    );
                                });
                        }

                        ui.add_space(12.0);
                        if !status.available {
                            ui.label(
                                RichText::new("WiFi 连接需要在电视棒（Linux + wpa_supplicant）上使用")
                                    .size(19.0)
                                    .color(theme::INK_SOFT),
                            );
                            return;
                        }

                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("附近的 WiFi")
                                    .size(20.0)
                                    .strong()
                                    .color(theme::INK_SOFT),
                            );
                            if scanning {
                                ui.label(
                                    RichText::new("扫描中…")
                                        .size(18.0)
                                        .color(theme::FOCUS_ORANGE),
                                );
                            }
                        });
                        ui.add_space(6.0);

                        let list_h = ui.available_height().max(120.0);
                        ScrollArea::vertical()
                            .auto_shrink([false, false])
                            .max_height(list_h)
                            .show(ui, |ui| {
                                let row_w = ui.available_width();
                                // 给选中行向外扩展的焦点描边（橙色外圈）留出空间，
                                // 否则列表第一行的外圈上半部分会被 ScrollArea 裁剪，看起来下边更粗/更多。
                                ui.add_space(5.0);
                                for key in &rows {
                                    let row_h = match key {
                                        RowKey::Rescan => 58.0,
                                        RowKey::Net(_) => 70.0,
                                    };
                                    let (rect, resp) = ui.allocate_exact_size(
                                        vec2(row_w, row_h),
                                        Sense::click(),
                                    );
                                    let p = ui.painter().clone();
                                    let is_sel = *key == selected;
                                    paint_row_bg(&p, rect, is_sel);

                                    let cy = rect.center().y;
                                    match key {
                                        RowKey::Rescan => {
                                            paint_refresh_icon(
                                                &p,
                                                pos2(rect.left() + 34.0, cy),
                                                theme::FOCUS_CYAN,
                                            );
                                            p.text(
                                                pos2(rect.left() + 62.0, cy),
                                                Align2::LEFT_CENTER,
                                                "重新扫描网络",
                                                FontId::proportional(23.0),
                                                theme::INK,
                                            );
                                            let hint = if scanning {
                                                "正在扫描…".to_string()
                                            } else {
                                                format!("共 {} 个网络", networks.len())
                                            };
                                            p.text(
                                                pos2(rect.right() - 24.0, cy),
                                                Align2::RIGHT_CENTER,
                                                hint,
                                                FontId::proportional(18.0),
                                                if scanning {
                                                    theme::FOCUS_ORANGE
                                                } else {
                                                    theme::INK_SOFT
                                                },
                                            );
                                        }
                                        RowKey::Net(ssid) => {
                                            let net = networks.iter().find(|n| &n.ssid == ssid);
                                            let bars = net.map(|n| n.signal_bars()).unwrap_or(0);
                                            paint_signal_bars(
                                                &p,
                                                pos2(rect.left() + 24.0, cy - 12.0),
                                                bars,
                                            );
                                            let name = truncate_chars(ssid, 22);
                                            p.text(
                                                pos2(rect.left() + 82.0, cy),
                                                Align2::LEFT_CENTER,
                                                name,
                                                FontId::proportional(24.0),
                                                theme::INK,
                                            );
                                            let connected = status.connected
                                                && status.ssid.as_deref() == Some(ssid.as_str());
                                            if connected {
                                                let badge = Rect::from_center_size(
                                                    pos2(rect.right() - 62.0, cy),
                                                    vec2(92.0, 32.0),
                                                );
                                                p.rect_filled(
                                                    badge,
                                                    CornerRadius::same(16),
                                                    theme::SUCCESS_GREEN,
                                                );
                                                p.text(
                                                    badge.center(),
                                                    Align2::CENTER_CENTER,
                                                    "已连接",
                                                    FontId::proportional(17.0),
                                                    Color32::WHITE,
                                                );
                                            } else {
                                                let saved = status
                                                    .saved
                                                    .iter()
                                                    .any(|s| s == ssid);
                                                let secured = net
                                                    .map(|n| n.security == WifiSecurity::Secured)
                                                    .unwrap_or(true);
                                                if saved {
                                                    // 已记住密码，下次可直接免密连接
                                                    let badge = Rect::from_center_size(
                                                        pos2(rect.right() - 46.0, cy),
                                                        vec2(74.0, 28.0),
                                                    );
                                                    p.rect_filled(
                                                        badge,
                                                        CornerRadius::same(14),
                                                        Color32::from_rgb(0xE3, 0xF0, 0xFF),
                                                    );
                                                    p.text(
                                                        badge.center(),
                                                        Align2::CENTER_CENTER,
                                                        "已保存",
                                                        FontId::proportional(15.0),
                                                        Color32::from_rgb(0x2F, 0x6F, 0xD8),
                                                    );
                                                } else if secured {
                                                    paint_lock_icon(
                                                        &p,
                                                        pos2(rect.right() - 36.0, cy),
                                                        theme::INK_SOFT,
                                                    );
                                                } else {
                                                    let badge = Rect::from_center_size(
                                                        pos2(rect.right() - 42.0, cy),
                                                        vec2(56.0, 28.0),
                                                    );
                                                    p.rect_filled(
                                                        badge,
                                                        CornerRadius::same(14),
                                                        Color32::from_rgb(0xE3, 0xF6, 0xEF),
                                                    );
                                                    p.text(
                                                        badge.center(),
                                                        Align2::CENTER_CENTER,
                                                        "开放",
                                                        FontId::proportional(15.0),
                                                        theme::SUCCESS_GREEN,
                                                    );
                                                }
                                            }
                                        }
                                    }

                                    if is_sel && scroll {
                                        ui.scroll_to_rect(rect, Some(Align::Center));
                                    }
                                    if resp.clicked() {
                                        activated = Some(key.clone());
                                    }
                                    ui.add_space(10.0);
                                }
                            });
                            } else if tab == SettingsTab::Bluetooth {
                                render_bt_content(ui, &bt_view, &mut bt_activated);
                            } else {
                                render_sys_content(ui, &sys_snap);
                            }
                        },
                    );
                },
            );
        });

        if let Some(t) = clicked_tab {
            self.set_tab(t);
        }
        if let Some(key) = activated {
            self.selected = key.clone();
            self.scroll_to_selected = false;
            self.activate_row(&key);
        }
        if let Some(key) = bt_activated {
            self.bt.set_selected(key);
            self.bt.activate_selected();
        }
        if disconnect_clicked {
            self.start_disconnect();
        }
    }

    /// 渲染覆盖在设置页上的弹窗（密码输入 / 连接中）。调用前请先画暗化遮罩。
    pub fn render_overlays(&mut self, ctx: &egui::Context) {
        if let Some(ssid) = self.connecting_open.clone() {
            egui::Window::new("kb-wifi-connecting")
                .title_bar(false)
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
                .frame(theme::modal_frame())
                .show(ctx, |ui| {
                    ui.set_width(420.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("正在连接 WiFi…")
                                .size(30.0)
                                .strong()
                                .color(theme::INK),
                        );
                        ui.add_space(6.0);
                        ui.label(RichText::new(format!("「{ssid}」")).size(24.0).color(theme::FOCUS_CYAN));
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("请稍等片刻，马上就好")
                                .size(18.0)
                                .color(theme::INK_SOFT),
                        );
                    });
                });
            return;
        }

        let Some(mut dialog) = self.dialog.take() else {
            self.render_bt_overlays(ctx);
            return;
        };
        let mut want_submit = false;

        egui::Window::new("kb-wifi-password")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
            .frame(theme::modal_frame())
            .show(ctx, |ui| {
                ui.set_width(660.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("连接到 WiFi")
                            .size(32.0)
                            .strong()
                            .color(theme::INK),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("「{}」", dialog.ssid))
                            .size(24.0)
                            .color(theme::FOCUS_CYAN),
                    );
                });
                ui.add_space(12.0);

                // 密码显示框（明文显示，方便检查是否输错；显示末尾 27 个字符）
                Frame::new()
                    .fill(Color32::from_rgb(0xFF, 0xFF, 0xFA))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::symmetric(18, 12))
                    .stroke(Stroke::new(
                        2.5,
                        if dialog.error.is_some() {
                            theme::DANGER_RED
                        } else {
                            theme::FOCUS_CYAN
                        },
                    ))
                    .show(ui, |ui| {
                        ui.set_width(620.0);
                        let (shown, color) = if dialog.password.is_empty() {
                            (
                                "输入 WiFi 密码（至少 8 位）".to_string(),
                                theme::INK_SOFT,
                            )
                        } else {
                            let chars: Vec<char> = dialog.password.chars().collect();
                            let tail: String = if chars.len() > 27 {
                                format!("…{}", chars[chars.len() - 27..].iter().collect::<String>())
                            } else {
                                dialog.password.clone()
                            };
                            (format!("{tail}|"), theme::INK)
                        };
                        ui.label(
                            RichText::new(shown)
                                .monospace()
                                .size(25.0)
                                .color(color),
                        );
                    });

                if let Some(err) = &dialog.error {
                    ui.add_space(6.0);
                    ui.vertical_centered(|ui| {
                        ui.label(RichText::new(err).size(19.0).color(theme::DANGER_RED));
                    });
                }

                if dialog.submitting {
                    ui.add_space(16.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("正在连接，请稍等…")
                                .size(24.0)
                                .color(theme::FOCUS_CYAN),
                        );
                    });
                } else {
                    ui.add_space(10.0);
                    let shift = dialog.shift;
                    let sel_r = dialog.osk_row;
                    let sel_c = dialog.osk_col;
                    let mut pressed: Option<&'static str> = None;

                    ui.spacing_mut().item_spacing = vec2(6.0, 8.0);
                    for (r, keys) in OSK_ROWS.iter().enumerate() {
                        ui.horizontal(|ui| {
                            let row_w: f32 = keys
                                .iter()
                                .map(|k| key_size(k).x + 6.0)
                                .sum::<f32>()
                                - 6.0;
                            let cw = ui.available_width();
                            ui.add_space(((cw - row_w) * 0.5).max(0.0));
                            for (c, key) in keys.iter().enumerate() {
                                let label = key_label(key, shift);
                                let tint = key_tint(key, shift);
                                if osk_key(
                                    ui,
                                    &label,
                                    r == sel_r && c == sel_c,
                                    tint,
                                    key_size(key),
                                ) {
                                    pressed = Some(key);
                                }
                            }
                        });
                    }
                    if let Some(key) = pressed {
                        if dialog.activate(key) {
                            want_submit = true;
                        }
                    }
                    ui.add_space(6.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new(
                                "方向键选择 · A/Enter 输入 · 选「连接」提交 · B/Esc 取消（也可直接用键盘打字，Enter 连接）",
                            )
                            .size(14.5)
                            .color(theme::INK_SOFT),
                        );
                    });
                }
            });

        if want_submit {
            self.dialog = Some(dialog);
            self.submit_dialog();
        } else {
            self.dialog = Some(dialog);
        }
    }

    /// 蓝牙相关弹窗：操作进度遮罩 / 「忘记设备」确认框。
    fn render_bt_overlays(&mut self, ctx: &egui::Context) {
        // 1) 正在配对/连接/断开/忘记：进度遮罩
        if let Some(busy) = &self.bt.busy {
            let op_label = busy.op.label();
            let name = busy.name.clone();
            egui::Window::new("kb-bt-busy")
                .title_bar(false)
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
                .frame(theme::modal_frame())
                .show(ctx, |ui| {
                    ui.set_width(440.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new(format!("正在{op_label}蓝牙设备…"))
                                .size(30.0)
                                .strong()
                                .color(theme::INK),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(format!("「{name}」"))
                                .size(24.0)
                                .color(theme::FOCUS_CYAN),
                        );
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("请稍等片刻，马上就好")
                                .size(18.0)
                                .color(theme::INK_SOFT),
                        );
                    });
                });
            return;
        }

        // 2) 忘记蓝牙设备确认框
        let Some(confirm) = self.bt.confirm.take() else {
            return;
        };
        let device = confirm.device.clone();
        let mut clicked: Option<bool> = None; // Some(true)=忘记，Some(false)=取消
        egui::Window::new("kb-bt-forget")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
            .frame(theme::modal_frame())
            .show(ctx, |ui| {
                ui.set_width(560.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("忘记蓝牙设备？")
                            .size(32.0)
                            .strong()
                            .color(theme::INK),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(device.display_name())
                            .size(26.0)
                            .strong()
                            .color(theme::FOCUS_CYAN),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(&device.address)
                            .monospace()
                            .size(17.0)
                            .color(theme::INK_SOFT),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("忘记后需要重新配对才能再连接它")
                            .size(19.0)
                            .color(theme::INK_SOFT),
                    );
                    ui.add_space(18.0);
                    ui.horizontal(|ui| {
                        let row_w = 150.0 * 2.0 + 24.0;
                        ui.add_space(((ui.available_width() - row_w) * 0.5).max(0.0));
                        if choice_button(ui, "取消", !confirm.choose_remove, theme::FOCUS_CYAN) {
                            clicked = Some(false);
                        }
                        ui.add_space(24.0);
                        if choice_button(ui, "忘记", confirm.choose_remove, theme::DANGER_RED) {
                            clicked = Some(true);
                        }
                    });
                });
            });
        match clicked {
            Some(true) => self.bt.start_remove(&device),
            Some(false) => { /* 取消：confirm 不恢复 */ }
            None => self.bt.confirm = Some(confirm),
        }
    }
}

/// 读取物理键盘输入（密码弹窗模式）。只消费文本/方向/退格/Enter/Esc 事件，
/// 其余事件（鼠标点击等）保留给 egui 处理屏幕键盘按钮。
pub fn poll_password_keyboard(ctx: &egui::Context) -> KbdInput {
    let mut inp = KbdInput::default();
    ctx.input_mut(|i| {
        let mut keep = Vec::with_capacity(i.events.len());
        for ev in i.events.drain(..) {
            match ev {
                Event::Text(t) => {
                    for ch in t.chars() {
                        if (' '..='~').contains(&ch) {
                            inp.text.push(ch);
                        }
                    }
                }
                other => keep.push(other),
            }
        }
        i.events = keep;

        if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
            inp.nav.push(NavAction::Up);
        }
        if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
            inp.nav.push(NavAction::Down);
        }
        if i.consume_key(Modifiers::NONE, Key::ArrowLeft) {
            inp.nav.push(NavAction::Left);
        }
        if i.consume_key(Modifiers::NONE, Key::ArrowRight) {
            inp.nav.push(NavAction::Right);
        }
        if i.consume_key(Modifiers::NONE, Key::Backspace)
            || i.consume_key(Modifiers::NONE, Key::Delete)
        {
            inp.backspace = true;
        }
        if i.consume_key(Modifiers::NONE, Key::Enter) {
            inp.submit = true;
        }
        if i.consume_key(Modifiers::NONE, Key::Escape) {
            inp.cancel = true;
        }
    });
    inp
}

// ----------------------------------------------------------------------------
// 绘制辅助
// ----------------------------------------------------------------------------

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| -> u8 { (x as f32 * (1.0 - t) + y as f32 * t).round() as u8 };
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn key_label(key: &str, shift: bool) -> String {
    if shift && key.chars().count() == 1 && key.chars().next().unwrap().is_ascii_alphabetic() {
        key.to_ascii_uppercase()
    } else {
        key.to_string()
    }
}

fn key_size(key: &str) -> egui::Vec2 {
    match key {
        "Shift" => vec2(108.0, 50.0),
        "空格" => vec2(150.0, 50.0),
        "退格" => vec2(108.0, 50.0),
        "连接" => vec2(150.0, 50.0),
        _ => vec2(56.0, 50.0),
    }
}

fn key_tint(key: &str, shift: bool) -> Option<Color32> {
    match key {
        "连接" => Some(theme::SUCCESS_GREEN),
        "退格" => Some(Color32::from_rgb(0xFF, 0xB4, 0x6E)),
        "Shift" if shift => Some(theme::FOCUS_ORANGE),
        _ => None,
    }
}

fn osk_key(
    ui: &mut Ui,
    label: &str,
    selected: bool,
    tint: Option<Color32>,
    size: egui::Vec2,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter().clone();
    let base = tint.unwrap_or(Color32::from_rgb(0xFF, 0xE6, 0xC4));
    let fill = if selected {
        if tint.is_some() {
            base
        } else {
            theme::FOCUS_CYAN
        }
    } else if resp.hovered() {
        mix(base, Color32::WHITE, 0.35)
    } else {
        base
    };
    p.rect_filled(rect, CornerRadius::same(12), fill);
    if selected {
        p.rect_stroke(
            rect,
            CornerRadius::same(12),
            theme::focus_stroke(),
            StrokeKind::Inside,
        );
    } else {
        p.rect_stroke(
            rect,
            CornerRadius::same(12),
            Stroke::new(2.0, Color32::from_rgb(0xF0, 0xC4, 0x8A)),
            StrokeKind::Inside,
        );
    }
    let text_color = if tint.is_some() || (selected && tint.is_none()) {
        Color32::WHITE
    } else {
        theme::INK
    };
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(20.0),
        text_color,
    );
    resp.clicked()
}

/// 系统信息页：概览卡片 + CPU / 内存 / 存储三张使用率卡片 + 设备详情。
fn render_sys_content(ui: &mut Ui, snap: &SysSnapshot) {
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            // 全局 item_spacing 为 (14, 12)、interact_size.y 为 48（为手柄焦点按钮预留），
            // 系统信息页全是只读卡片，改用紧凑间距与行高以在 720p 内完整显示。
            ui.spacing_mut().item_spacing = vec2(8.0, 4.0);
            ui.spacing_mut().interact_size.y = 24.0;

            if !snap.available {
                Frame::new()
                    .fill(theme::CARD_CREAM)
                    .corner_radius(CornerRadius::same(20))
                    .inner_margin(Margin::same(18))
                    .stroke(Stroke::new(2.0, Color32::from_rgb(0xF0, 0xCF, 0x9E)))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("系统信息暂不可用")
                                .size(26.0)
                                .strong()
                                .color(theme::INK),
                        );
                        if let Some(note) = &snap.note {
                            ui.label(RichText::new(note).size(18.0).color(theme::INK_SOFT));
                        }
                    });
                return;
            }

            // 概览卡片：设备名 + 已运行时间 + 架构胶囊
            Frame::new()
                .fill(theme::CARD_CREAM)
                .corner_radius(CornerRadius::same(20))
                .inner_margin(Margin::same(18))
                .stroke(Stroke::new(2.0, Color32::from_rgb(0xF0, 0xCF, 0x9E)))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let (icon_rect, _) =
                            ui.allocate_exact_size(vec2(66.0, 60.0), Sense::hover());
                        let p = ui.painter().clone();
                        paint_chip_icon(&p, icon_rect.center(), 36.0, theme::FOCUS_CYAN);
                        ui.add_space(10.0);
                        ui.vertical(|ui| {
                            let host = if snap.hostname.is_empty() {
                                "KidBox"
                            } else {
                                snap.hostname.as_str()
                            };
                            ui.label(
                                RichText::new(host)
                                    .size(27.0)
                                    .strong()
                                    .color(theme::INK),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "已运行 {}",
                                    format_uptime(snap.uptime_secs)
                                ))
                                .size(18.5)
                                .color(theme::INK_SOFT),
                            );
                        });
                        if !snap.arch.is_empty() {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                Frame::new()
                                    .fill(Color32::from_rgb(0xE3, 0xF6, 0xFA))
                                    .corner_radius(CornerRadius::same(12))
                                    .inner_margin(Margin::symmetric(14, 6))
                                    .stroke(Stroke::new(1.5, theme::FOCUS_CYAN))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(&snap.arch)
                                                .size(16.5)
                                                .strong()
                                                .color(Color32::from_rgb(0x0A, 0x7F, 0x99)),
                                        );
                                    });
                            });
                        }
                    });
                });

            ui.add_space(12.0);

            let spacing = 12.0_f32;
            let avail_w = ui.available_width();
            let card_w = ((avail_w - spacing * 2.0) / 3.0).max(160.0);
            let cpu_pct = snap.cpu_usage.clamp(0.0, 100.0);
            let mem_pct = usage_percent(snap.mem_used, snap.mem_total);
            let disk_pct = usage_percent(snap.disk_used, snap.disk_total);
            let cpu_color = theme::FOCUS_CYAN;
            let mem_color = Color32::from_rgb(0x6B, 0x8C, 0xF7);
            let disk_color = theme::SUCCESS_GREEN;

            let cores = snap.cpu_cores.max(1);
            let cpu_detail = format!("{cores} 核 · 实时使用率");
            let cpu_note = truncate_chars(&snap.cpu_brand, 20);
            let mem_detail = format!(
                "已用 {} / 共 {}",
                format_bytes(snap.mem_used),
                format_bytes(snap.mem_total)
            );
            let mem_note = format!(
                "可用 {}",
                format_bytes(snap.mem_total.saturating_sub(snap.mem_used))
            );
            let disk_detail = if snap.disk_total == 0 {
                "未检测到存储设备".to_string()
            } else {
                format!(
                    "已用 {} / 共 {}",
                    format_bytes(snap.disk_used),
                    format_bytes(snap.disk_total)
                )
            };
            let disk_note = if snap.disk_total == 0 {
                String::new()
            } else {
                format!(
                    "可用 {}",
                    format_bytes(snap.disk_total.saturating_sub(snap.disk_used))
                )
            };

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = spacing;
                metric_card(
                    ui,
                    card_w,
                    "CPU",
                    cpu_pct,
                    cpu_color,
                    &cpu_detail,
                    Some(&cpu_note),
                );
                metric_card(
                    ui,
                    card_w,
                    "内存",
                    mem_pct,
                    mem_color,
                    &mem_detail,
                    Some(&mem_note),
                );
                metric_card(
                    ui,
                    card_w,
                    "存储",
                    disk_pct,
                    disk_color,
                    &disk_detail,
                    Some(&disk_note),
                );
            });
            // horizontal 默认垂直居中，改为顶对齐避免子项高度差引起错位
            // （metric_card 内部按固定高度绘制，三者始终对齐）

            ui.add_space(12.0);

            // 设备与系统详情
            Frame::new()
                .fill(theme::CARD_CREAM)
                .corner_radius(CornerRadius::same(20))
                .inner_margin(Margin::same(14))
                .stroke(Stroke::new(2.0, Color32::from_rgb(0xF0, 0xCF, 0x9E)))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("设备信息")
                            .size(19.0)
                            .strong()
                            .color(theme::INK_SOFT),
                    );
                    ui.add_space(2.0);

                    let mut cpu_line = snap.cpu_brand.clone();
                    if snap.cpu_cores > 0 {
                        if !cpu_line.is_empty() {
                            cpu_line.push_str(" · ");
                        }
                        cpu_line.push_str(&format!("{} 核", snap.cpu_cores));
                    }
                    if snap.cpu_freq_mhz > 0 {
                        cpu_line.push_str(&format!(" · {:.1} GHz", snap.cpu_freq_mhz as f32 / 1000.0));
                    }
                    if cpu_line.is_empty() {
                        cpu_line = "未知".to_string();
                    }
                    detail_row(ui, "处理器", &cpu_line);
                    detail_row(
                        ui,
                        "系统版本",
                        if snap.os_name.is_empty() {
                            "未知"
                        } else {
                            &snap.os_name
                        },
                    );
                    detail_row(
                        ui,
                        "内核版本",
                        if snap.kernel.is_empty() {
                            "未知"
                        } else {
                            &snap.kernel
                        },
                    );
                    let host = if snap.hostname.is_empty() {
                        "未知"
                    } else {
                        &snap.hostname
                    };
                    detail_row(ui, "设备名称", host);
                });
        });
}

/// 使用率卡片：标签 + 大号百分比 + 进度条 + 已用/总量说明。
/// 直接按固定尺寸绘制，三张卡片高度一致且顶对齐。
fn metric_card(
    ui: &mut Ui,
    width: f32,
    label: &str,
    pct: f32,
    color: Color32,
    detail: &str,
    note: Option<&str>,
) {
    const CARD_H: f32 = 154.0;
    let (rect, _) = ui.allocate_exact_size(vec2(width, CARD_H), Sense::hover());
    let p = ui.painter().clone();
    p.rect_filled(rect, CornerRadius::same(20), theme::CARD_CREAM);
    p.rect_stroke(
        rect,
        CornerRadius::same(20),
        Stroke::new(
            2.0,
            mix(color, Color32::from_rgb(0xF0, 0xCF, 0x9E), 0.45),
        ),
        StrokeKind::Inside,
    );

    let inner = rect.shrink2(vec2(16.0, 12.0));
    let mut ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(Layout::top_down(Align::Min)),
    );
    ui.spacing_mut().item_spacing = vec2(6.0, 2.0);
    ui.set_width(inner.width());

    ui.horizontal(|ui| {
        let (dot, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
        ui.painter().circle_filled(dot.center(), 5.0, color);
        ui.add_space(2.0);
        ui.label(
            RichText::new(label)
                .size(19.0)
                .strong()
                .color(theme::INK_SOFT),
        );
    });
    ui.add_space(2.0);
    ui.label(
        RichText::new(format!("{pct:.0}%"))
            .size(34.0)
            .strong()
            .color(if pct >= 90.0 {
                theme::DANGER_RED
            } else {
                color
            }),
    );
    ui.add_space(3.0);
    let (bar_rect, _) = ui.allocate_exact_size(vec2(inner.width(), 13.0), Sense::hover());
    paint_usage_bar(&ui.painter().clone(), bar_rect, pct, color);
    ui.add_space(5.0);
    ui.label(RichText::new(detail).size(15.0).color(theme::INK_SOFT));
    if let Some(note) = note {
        if !note.is_empty() {
            ui.label(RichText::new(note).size(13.0).color(theme::INK_SOFT));
        }
    }
}

fn paint_usage_bar(p: &Painter, rect: Rect, pct: f32, color: Color32) {
    p.rect_filled(
        rect,
        CornerRadius::same(7),
        mix(color, Color32::from_rgb(0xFF, 0xF3, 0xDF), 0.82),
    );
    let pct = pct.clamp(0.0, 100.0);
    if pct > 0.0 {
        let w = (rect.width() * pct / 100.0)
            .max(14.0)
            .min(rect.width());
        let fill = Rect::from_min_size(rect.min, vec2(w, rect.height()));
        let fill_color = if pct >= 90.0 {
            theme::DANGER_RED
        } else {
            color
        };
        p.rect_filled(fill, CornerRadius::same(7), fill_color);
    }
}

fn detail_row(ui: &mut Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            vec2(88.0, 22.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.label(RichText::new(label).size(17.0).color(theme::INK_SOFT));
            },
        );
        ui.label(
            RichText::new(truncate_chars(value, 56))
                .size(18.0)
                .color(theme::INK),
        );
    });
}

fn paint_row_bg(p: &Painter, rect: Rect, selected: bool) {
    // 吸附到整像素再绘制：布局给出的 y 常带 .5 小数，直接描边会让上下两条描边
    // 的亚像素覆盖率不同（看起来下边的间隙/描边比上边略大）。
    let rect = Rect::from_min_max(
        pos2(rect.min.x.round(), rect.min.y.round()),
        pos2(rect.max.x.round(), rect.max.y.round()),
    );
    p.rect_filled(
        rect,
        CornerRadius::same(16),
        if selected {
            Color32::from_rgb(0xFF, 0xFF, 0xFB)
        } else {
            theme::CARD_CREAM
        },
    );
    if selected {
        p.rect_stroke(
            rect,
            CornerRadius::same(16),
            theme::focus_stroke(),
            StrokeKind::Inside,
        );
    } else {
        p.rect_stroke(
            rect,
            CornerRadius::same(16),
            Stroke::new(2.0, Color32::from_rgb(0xF1, 0xD9, 0xB8)),
            StrokeKind::Inside,
        );
    }
}

/// 状态卡片（WiFi 概览）：已连接时在最右侧显示「断开」按钮；返回是否点击了断开。
fn render_status_card(
    ui: &mut Ui,
    status: &WifiStatus,
    scanning: bool,
    disconnecting: bool,
) -> bool {
    let mut disconnect_clicked = false;
    Frame::new()
        .fill(theme::CARD_CREAM)
        .corner_radius(CornerRadius::same(20))
        .inner_margin(Margin::same(18))
        .stroke(Stroke::new(2.0, Color32::from_rgb(0xF0, 0xCF, 0x9E)))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let (icon_rect, _) = ui.allocate_exact_size(vec2(66.0, 62.0), Sense::hover());
                let color = if status.connected {
                    theme::SUCCESS_GREEN
                } else {
                    theme::INK_SOFT
                };
                paint_wifi_icon(&ui.painter().clone(), icon_rect, color, status.connected);
                ui.add_space(12.0);
                ui.vertical(|ui| {
                    if !status.available {
                        ui.label(
                            RichText::new("WiFi 暂不可用")
                                .size(26.0)
                                .strong()
                                .color(theme::INK),
                        );
                        if let Some(note) = &status.note {
                            ui.label(RichText::new(note).size(17.5).color(theme::INK_SOFT));
                        }
                    } else if status.connected {
                        let ssid = status.ssid.as_deref().unwrap_or("?");
                        ui.label(
                            RichText::new(format!("已连接：{ssid}"))
                                .size(27.0)
                                .strong()
                                .color(theme::INK),
                        );
                        // 只显示 IP，不附加多余说明文案
                        let sub = match &status.ip {
                            Some(ip) => format!("IP {ip}"),
                            None => "正在获取 IP…".to_string(),
                        };
                        ui.label(RichText::new(sub).size(18.5).color(theme::INK_SOFT));
                    } else {
                        ui.label(
                            RichText::new("还没有连接 WiFi")
                                .size(27.0)
                                .strong()
                                .color(theme::INK),
                        );
                        let sub = if scanning {
                            "正在扫描附近的 WiFi…"
                        } else {
                            "请从下方选择一个网络"
                        };
                        ui.label(RichText::new(sub).size(18.5).color(theme::INK_SOFT));
                    }
                });
                // 已连接 WiFi 面板内最右侧：「断开」按钮
                if status.available && status.connected {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if card_disconnect_button(ui, disconnecting) && !disconnecting {
                            disconnect_clicked = true;
                        }
                    });
                }
            });
        });
    disconnect_clicked
}

/// 已连接面板最右侧的「断开」按钮（危险色胶囊；断开进行中置灰不可重复点击）。
fn card_disconnect_button(ui: &mut Ui, busy: bool) -> bool {
    let label = if busy { "断开中…" } else { "断开" };
    let ink = if busy {
        theme::INK_SOFT
    } else {
        theme::DANGER_RED
    };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(20.0), ink);
    let size = vec2((galley.size().x + 40.0).max(92.0), 42.0);
    let sense = if busy {
        Sense::hover()
    } else {
        Sense::click()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = !busy && resp.hovered();
    let pressed = !busy && resp.is_pointer_button_down_on();
    let p = ui.painter().clone();
    let base = theme::DANGER_RED;
    let fill = if busy {
        Color32::from_rgb(0xF1, 0xE3, 0xCE)
    } else if pressed {
        mix(base, Color32::WHITE, 0.62)
    } else if hovered {
        mix(base, Color32::WHITE, 0.76)
    } else {
        mix(base, Color32::WHITE, 0.86)
    };
    let stroke = if busy {
        Stroke::new(1.5, Color32::from_rgb(0xE0, 0xCF, 0xB8))
    } else if hovered {
        Stroke::new(2.0, base)
    } else {
        Stroke::new(2.0, mix(base, Color32::WHITE, 0.35))
    };
    p.rect_filled(rect, CornerRadius::same(13), fill);
    p.rect_stroke(rect, CornerRadius::same(13), stroke, StrokeKind::Inside);
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(20.0),
        ink,
    );
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    !busy && resp.clicked()
}

fn paint_wifi_icon(p: &Painter, rect: Rect, color: Color32, active: bool) {
    let cx = rect.center().x;
    let cy = rect.bottom() - 9.0;
    for r in [15.0_f32, 27.0, 39.0] {
        let mut pts = Vec::with_capacity(25);
        for k in 0..=24 {
            let a = -std::f32::consts::PI + 0.35 + (std::f32::consts::PI - 0.7) * (k as f32 / 24.0);
            pts.push(pos2(cx + r * a.cos(), cy + r * a.sin()));
        }
        p.add(Shape::line(pts, Stroke::new(5.0, color)));
    }
    p.circle_filled(pos2(cx, cy), 5.5, if active { color } else { theme::INK_SOFT });
}

fn paint_signal_bars(p: &Painter, left_top: egui::Pos2, bars: u8) {
    for i in 0..4u8 {
        let h = 6.0 + i as f32 * 4.0;
        let x = left_top.x + i as f32 * 8.0;
        let r = Rect::from_min_size(pos2(x, left_top.y + (19.0 - h)), vec2(5.0, h));
        let color = if i < bars {
            if bars >= 3 {
                theme::SUCCESS_GREEN
            } else {
                theme::FOCUS_ORANGE
            }
        } else {
            Color32::from_rgb(0xE0, 0xD0, 0xBA)
        };
        p.rect_filled(r, CornerRadius::same(2), color);
    }
}

fn paint_lock_icon(p: &Painter, center: egui::Pos2, color: Color32) {
    let body = Rect::from_center_size(pos2(center.x, center.y + 5.0), vec2(18.0, 14.0));
    p.rect_filled(body, CornerRadius::same(4), color);
    let mut pts = Vec::with_capacity(13);
    for k in 0..=12 {
        let a = std::f32::consts::PI + std::f32::consts::PI * (k as f32 / 12.0);
        pts.push(pos2(center.x + 6.5 * a.cos(), center.y - 2.0 + 6.5 * a.sin()));
    }
    p.add(Shape::line(pts, Stroke::new(3.0, color)));
}

fn paint_refresh_icon(p: &Painter, center: egui::Pos2, color: Color32) {
    // 圆弧+顶部箭头整体重心偏上，向下微调 2px，让图标在行内视觉居中
    let center = pos2(center.x, center.y + 2.0);
    let mut pts = Vec::with_capacity(25);
    for k in 0..=24 {
        let a = -std::f32::consts::FRAC_PI_2 + 0.5 + (std::f32::consts::PI * 1.6) * (k as f32 / 24.0);
        pts.push(pos2(center.x + 12.0 * a.cos(), center.y + 12.0 * a.sin()));
    }
    p.add(Shape::line(pts, Stroke::new(3.5, color)));
    // 箭头（沿着弧线末端切线方向的小三角）
    let tip = pos2(center.x + 10.0, center.y - 12.0);
    p.add(Shape::convex_polygon(
        vec![
            tip,
            pos2(tip.x - 8.0, tip.y - 6.0),
            pos2(tip.x - 8.5, tip.y + 5.0),
        ],
        color,
        Stroke::NONE,
    ));
}

fn render_bt_content(ui: &mut Ui, v: &BtView, activated: &mut Option<BtRowKey>) {
    // 适配器状态卡片
    Frame::new()
        .fill(theme::CARD_CREAM)
        .corner_radius(CornerRadius::same(20))
        .inner_margin(Margin::same(18))
        .stroke(Stroke::new(2.0, Color32::from_rgb(0xF0, 0xCF, 0x9E)))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let (icon_rect, _) = ui.allocate_exact_size(vec2(66.0, 60.0), Sense::hover());
                let p = ui.painter().clone();
                let color = if !v.status.available {
                    theme::INK_SOFT
                } else if v.status.powered {
                    Color32::from_rgb(0x4D, 0x7D, 0xF5)
                } else {
                    theme::INK_SOFT
                };
                paint_bt_icon_centered(&p, icon_rect.center(), 34.0, color);
                ui.add_space(10.0);
                ui.vertical(|ui| {
                    if !v.status.available {
                        ui.label(
                            RichText::new("蓝牙暂不可用")
                                .size(26.0)
                                .strong()
                                .color(theme::INK),
                        );
                        if let Some(note) = &v.status.note {
                            ui.label(RichText::new(note).size(17.5).color(theme::INK_SOFT));
                        }
                    } else if v.status.powered {
                        let name = v.status.name.as_deref().unwrap_or("蓝牙");
                        ui.label(
                            RichText::new(format!("蓝牙已开启 · {name}"))
                                .size(27.0)
                                .strong()
                                .color(theme::INK),
                        );
                        let sub = if v.scanning {
                            "正在扫描附近的蓝牙设备…".to_string()
                        } else if let Some(addr) = &v.status.address {
                            format!("{addr} · 可以连接手柄、耳机和音箱")
                        } else {
                            "可以连接手柄、耳机和音箱".to_string()
                        };
                        ui.label(RichText::new(sub).size(18.5).color(if v.scanning {
                            theme::FOCUS_ORANGE
                        } else {
                            theme::INK_SOFT
                        }));
                    } else {
                        ui.label(
                            RichText::new("蓝牙已关闭")
                                .size(27.0)
                                .strong()
                                .color(theme::INK),
                        );
                        ui.label(
                            RichText::new("扫描时会自动尝试打开蓝牙")
                                .size(18.5)
                                .color(theme::INK_SOFT),
                        );
                    }
                });
            });
        });

    if let Some(err) = &v.banner {
        ui.add_space(10.0);
        Frame::new()
            .fill(Color32::from_rgb(0xFF, 0xE3, 0xDD))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(16, 10))
            .stroke(Stroke::new(2.0, theme::DANGER_RED))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    RichText::new(format!("哎呀：{err}"))
                        .size(19.0)
                        .color(Color32::from_rgb(0xA3, 0x2E, 0x1C)),
                );
            });
    }

    ui.add_space(12.0);
    if !v.status.available {
        ui.label(
            RichText::new("蓝牙管理需要在电视棒（Linux + BlueZ / bluetoothctl）上使用")
                .size(19.0)
                .color(theme::INK_SOFT),
        );
        return;
    }

    ui.horizontal(|ui| {
        ui.label(
            RichText::new("附近的蓝牙设备")
                .size(20.0)
                .strong()
                .color(theme::INK_SOFT),
        );
        if v.scanning {
            ui.label(
                RichText::new("扫描中…")
                    .size(18.0)
                    .color(theme::FOCUS_ORANGE),
            );
        }
    });
    ui.add_space(6.0);

    let rows = {
        let mut r = vec![BtRowKey::Rescan];
        for d in &v.devices {
            r.push(BtRowKey::Device(d.address.clone()));
        }
        r
    };
    let list_h = ui.available_height().max(120.0);
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .max_height(list_h)
        .show(ui, |ui| {
            let row_w = ui.available_width();
            ui.add_space(5.0);
            for key in &rows {
                let row_h = match key {
                    BtRowKey::Rescan => 58.0,
                    BtRowKey::Device(_) => 74.0,
                };
                let (rect, resp) = ui.allocate_exact_size(vec2(row_w, row_h), Sense::click());
                let p = ui.painter().clone();
                let is_sel = *key == v.selected;
                paint_row_bg(&p, rect, is_sel);
                let cy = rect.center().y;
                match key {
                    BtRowKey::Rescan => {
                        paint_refresh_icon(
                            &p,
                            pos2(rect.left() + 34.0, cy),
                            Color32::from_rgb(0x4D, 0x7D, 0xF5),
                        );
                        p.text(
                            pos2(rect.left() + 62.0, cy),
                            Align2::LEFT_CENTER,
                            "重新扫描蓝牙设备",
                            FontId::proportional(23.0),
                            theme::INK,
                        );
                        let hint = if v.scanning {
                            "正在扫描…".to_string()
                        } else {
                            format!("共 {} 个设备", v.devices.len())
                        };
                        p.text(
                            pos2(rect.right() - 24.0, cy),
                            Align2::RIGHT_CENTER,
                            hint,
                            FontId::proportional(18.0),
                            if v.scanning {
                                theme::FOCUS_ORANGE
                            } else {
                                theme::INK_SOFT
                            },
                        );
                    }
                    BtRowKey::Device(addr) => {
                        let dev = v.devices.iter().find(|d| &d.address == addr);
                        let (connected, paired, friendly, name) = dev
                            .map(|d| {
                                (
                                    d.connected,
                                    d.paired,
                                    d.friendly,
                                    d.display_name().to_string(),
                                )
                            })
                            .unwrap_or((false, false, false, addr.clone()));

                        // 左侧设备图标底座
                        let chip = Rect::from_center_size(pos2(rect.left() + 40.0, cy), vec2(44.0, 44.0));
                        let chip_fill = if connected {
                            theme::SUCCESS_GREEN
                        } else if paired {
                            Color32::from_rgb(0x4D, 0x7D, 0xF5)
                        } else if friendly {
                            Color32::from_rgb(0x9B, 0x7E, 0xFF)
                        } else {
                            Color32::from_rgb(0xE3, 0xD3, 0xBC)
                        };
                        p.rect_filled(chip, CornerRadius::same(13), chip_fill);
                        paint_bt_icon_centered(
                            &p,
                            chip.center(),
                            24.0,
                            if connected || paired || friendly {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(0x8A, 0x6F, 0x5C)
                            },
                        );

                        // 名称 + 地址
                        let display = truncate_chars(&name, 20);
                        p.text(
                            pos2(rect.left() + 78.0, cy - 12.0),
                            Align2::LEFT_CENTER,
                            display,
                            FontId::proportional(23.0),
                            if friendly { theme::INK } else { theme::INK_SOFT },
                        );
                        p.text(
                            pos2(rect.left() + 78.0, cy + 13.0),
                            Align2::LEFT_CENTER,
                            addr,
                            FontId::monospace(15.5),
                            theme::INK_SOFT,
                        );

                        // 右侧状态
                        if connected {
                            let badge = Rect::from_center_size(
                                pos2(rect.right() - 62.0, cy),
                                vec2(92.0, 32.0),
                            );
                            p.rect_filled(badge, CornerRadius::same(16), theme::SUCCESS_GREEN);
                            p.text(
                                badge.center(),
                                Align2::CENTER_CENTER,
                                "已连接",
                                FontId::proportional(17.0),
                                Color32::WHITE,
                            );
                        } else if paired {
                            let badge = Rect::from_center_size(
                                pos2(rect.right() - 58.0, cy),
                                vec2(84.0, 32.0),
                            );
                            p.rect_filled(
                                badge,
                                CornerRadius::same(16),
                                Color32::from_rgb(0x4D, 0x7D, 0xF5),
                            );
                            p.text(
                                badge.center(),
                                Align2::CENTER_CENTER,
                                "已配对",
                                FontId::proportional(17.0),
                                Color32::WHITE,
                            );
                        } else {
                            p.text(
                                pos2(rect.right() - 24.0, cy),
                                Align2::RIGHT_CENTER,
                                "按 A 配对",
                                FontId::proportional(16.0),
                                theme::INK_SOFT,
                            );
                        }
                    }
                }

                if is_sel && v.scroll {
                    ui.scroll_to_rect(rect, Some(Align::Center));
                }
                if resp.clicked() {
                    *activated = Some(key.clone());
                }
                ui.add_space(10.0);
            }

            if v.devices.is_empty() && !v.scanning && v.status.powered {
                ui.add_space(4.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("没有发现蓝牙设备，把设备打开并靠近电视棒再扫描试试")
                            .size(18.0)
                            .color(theme::INK_SOFT),
                    );
                });
                ui.add_space(8.0);
            }
        });
}

/// 设置页左侧栏的分类图标。
#[derive(Clone, Copy)]
enum SidebarIcon {
    Wifi,
    Bluetooth,
    System,
}

/// 设置页左侧栏的分类导航项（整行可点，选中青底白字）。
fn sidebar_tab(ui: &mut Ui, icon: SidebarIcon, label: &str, active: bool) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 56.0), Sense::click());
    let p = ui.painter().clone();
    let fill = if active {
        theme::FOCUS_CYAN
    } else if resp.hovered() {
        Color32::from_rgb(0xFF, 0xEE, 0xD6)
    } else {
        Color32::from_rgb(0xFF, 0xFC, 0xF4)
    };
    p.rect_filled(rect, CornerRadius::same(16), fill);
    if active {
        p.rect_stroke(
            rect,
            CornerRadius::same(16),
            Stroke::new(3.0, Color32::WHITE),
            StrokeKind::Inside,
        );
    } else {
        p.rect_stroke(
            rect,
            CornerRadius::same(16),
            Stroke::new(1.5, Color32::from_rgb(0xF0, 0xD8, 0xB8)),
            StrokeKind::Inside,
        );
    }
    let fg = if active { Color32::WHITE } else { theme::INK };
    let icon_center = pos2(rect.left() + 28.0, rect.center().y);
    match icon {
        SidebarIcon::Wifi => paint_small_wifi_icon(&p, icon_center, fg),
        SidebarIcon::Bluetooth => paint_bt_icon_centered(&p, icon_center, 21.0, fg),
        SidebarIcon::System => paint_chip_icon(&p, icon_center, 21.0, fg),
    }
    p.text(
        pos2(rect.left() + 54.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(22.0),
        fg,
    );
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp.clicked()
}

/// 侧栏用的小号 WiFi 图标（三段弧 + 圆点）。
fn paint_small_wifi_icon(p: &Painter, center: egui::Pos2, color: Color32) {
    let cx = center.x;
    let cy = center.y + 8.0;
    for r in [6.0_f32, 10.0, 14.0] {
        let mut pts = Vec::with_capacity(17);
        for k in 0..=16 {
            let a = -std::f32::consts::PI + 0.45
                + (std::f32::consts::PI - 0.9) * (k as f32 / 16.0);
            pts.push(pos2(cx + r * a.cos(), cy + r * a.sin()));
        }
        p.add(Shape::line(pts, Stroke::new(2.4, color)));
    }
    p.circle_filled(pos2(cx, cy), 2.5, color);
}

/// 确认弹窗里的选项按钮（取消 / 忘记）。
fn choice_button(ui: &mut Ui, label: &str, selected: bool, accent: Color32) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(150.0, 54.0), Sense::click());
    let p = ui.painter().clone();
    let fill = if selected {
        accent
    } else if resp.hovered() {
        Color32::from_rgb(0xFF, 0xF1, 0xD6)
    } else {
        Color32::from_rgb(0xFF, 0xFC, 0xF4)
    };
    p.rect_filled(rect, CornerRadius::same(16), fill);
    if selected {
        p.rect_stroke(
            rect,
            CornerRadius::same(16),
            Stroke::new(3.0, Color32::WHITE),
            StrokeKind::Inside,
        );
    } else {
        p.rect_stroke(
            rect,
            CornerRadius::same(16),
            Stroke::new(2.0, Color32::from_rgb(0xF0, 0xC4, 0x8A)),
            StrokeKind::Inside,
        );
    }
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(23.0),
        if selected { Color32::WHITE } else { theme::INK },
    );
    resp.clicked()
}

/// 芯片图标（系统信息分类：方框 + 中心核心 + 四周引脚）。
fn paint_chip_icon(p: &Painter, center: egui::Pos2, size: f32, color: Color32) {
    let s = size / 24.0;
    let half = 7.5 * s;
    let pin = 3.2 * s;
    let stroke = Stroke::new((2.2 * s).max(1.6), color);
    let body = Rect::from_center_size(center, vec2(2.0 * half, 2.0 * half));
    p.rect_stroke(
        body,
        CornerRadius::same((3.0 * s).round().max(1.0) as u8),
        stroke,
        StrokeKind::Inside,
    );
    let core = Rect::from_center_size(center, vec2(5.0 * s, 5.0 * s));
    p.rect_filled(core, CornerRadius::same((1.5 * s).round().max(1.0) as u8), color);
    for offset in [-4.5_f32, 0.0, 4.5] {
        let off = offset * s;
        p.line_segment(
            [
                pos2(center.x + off, center.y - half - pin),
                pos2(center.x + off, center.y - half),
            ],
            stroke,
        );
        p.line_segment(
            [
                pos2(center.x + off, center.y + half),
                pos2(center.x + off, center.y + half + pin),
            ],
            stroke,
        );
        p.line_segment(
            [
                pos2(center.x - half - pin, center.y + off),
                pos2(center.x - half, center.y + off),
            ],
            stroke,
        );
        p.line_segment(
            [
                pos2(center.x + half, center.y + off),
                pos2(center.x + half + pin, center.y + off),
            ],
            stroke,
        );
    }
}

/// 蓝牙符文图标（lucide bluetooth 路径，24x24 归一化）。
fn paint_bt_icon_centered(p: &Painter, center: egui::Pos2, size: f32, color: Color32) {
    let s = size / 24.0;
    let pt = |x: f32, y: f32| pos2(center.x + (x - 12.0) * s, center.y + (y - 12.0) * s);
    let pts = vec![
        pt(6.5, 6.5),
        pt(17.5, 17.5),
        pt(12.0, 23.0),
        pt(12.0, 1.0),
        pt(17.5, 6.5),
        pt(6.5, 17.5),
    ];
    p.add(Shape::line(pts, Stroke::new((2.6 * s).max(2.0), color)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osk_shift_is_one_shot_and_edits_work() {
        let mut d = WifiDialog::new("kidbox-test".into());
        // 默认停在 q（第 2 行第 1 个）
        assert_eq!((d.osk_row, d.osk_col), (1, 0));
        assert!(!d.activate_selected());
        assert_eq!(d.password, "q");
        assert!(!d.activate("Shift"));
        assert!(d.shift);
        assert!(!d.activate_selected());
        assert_eq!(d.password, "qQ");
        assert!(!d.shift, "Shift 应该是一次性大写");
        assert!(!d.activate_selected());
        assert_eq!(d.password, "qQq");
        assert!(!d.activate("退格"));
        assert_eq!(d.password, "qQ");
        assert!(!d.activate("空格"));
        assert_eq!(d.password, "qQ ");
        assert!(d.activate("连接"), "「连接」键应返回提交信号");
    }

    #[test]
    fn settings_tabs_cycle_both_ways() {
        assert_eq!(SettingsTab::Wifi.next(), SettingsTab::Bluetooth);
        assert_eq!(SettingsTab::Bluetooth.next(), SettingsTab::System);
        assert_eq!(SettingsTab::System.next(), SettingsTab::Wifi);
        assert_eq!(SettingsTab::Wifi.prev(), SettingsTab::System);
        assert_eq!(SettingsTab::System.prev(), SettingsTab::Bluetooth);
        assert_eq!(SettingsTab::Bluetooth.prev(), SettingsTab::Wifi);
    }

    #[test]
    fn osk_navigation_clamps_to_row_lengths() {
        let mut d = WifiDialog::new("x".into());
        d.osk_row = 3;
        d.osk_col = 9;
        d.move_osk(NavAction::Down); // 第 5 行只有 4 个键：列应被夹到 3（连接）
        assert_eq!((d.osk_row, d.osk_col), (4, 3));
        d.move_osk(NavAction::Right);
        assert_eq!(d.osk_col, 3, "最右侧不再越界");
        d.move_osk(NavAction::Left);
        assert_eq!(d.osk_col, 2);
        d.move_osk(NavAction::Up);
        assert_eq!(d.osk_row, 3);
        // 回到第一行后再往上不越界
        for _ in 0..6 {
            d.move_osk(NavAction::Up);
        }
        assert_eq!(d.osk_row, 0);
    }
}
