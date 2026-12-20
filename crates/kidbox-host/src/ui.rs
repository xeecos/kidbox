//! KidBox 掌机桌面前端（egui / eframe）。
//!
//! 界面结构：
//! - 顶部状态栏：Logo + 名称 / 已连接手柄数量图标 / 当前时间 / 音量喇叭按钮 / 设置按钮
//! - 音量调节：右上角默认只显示喇叭按钮；点击或聚焦后垂直展开音量条与百分比（静音红叉）；
//!   ↑↓ 直接调节或拖动滑块、A/Enter 静音/取消静音、B/Esc 或点击外部收起
//! - 主区域：自适应卡片网格（圆角封面/哈希图标卡、名称、作者、runtime 徽标、选中放大+焦点描边）
//! - 空状态：本机 IP、mDNS 名称与 `boxctl push` 引导
//! - 运行态：子应用 `Running` 时隐藏窗口且停止主动 `request_repaint`，仅靠 Supervisior 唤醒回调恢复
//! - 崩溃弹窗：温和卡片 + 最后 20 行日志滚动，任意确认/返回关闭
//! - 卸载二次确认弹窗：手柄/键盘选择 取消 / 确认删除

use crate::apps::{AppInfo, AppRepository, RuntimeKind};
use crate::audio::{AudioControl, AudioState};
use crate::config::Config;
use crate::input::{InputHub, NavAction};
use crate::settings::{self, SettingsAction, SettingsState, SettingsTab};
use crate::supervisor::{RuntimeState, Supervisor};
use crate::theme;
use chrono::Local;
use eframe::egui::{
    self, pos2, vec2, Align, Align2, Color32, ColorImage, CornerRadius, FontId, Frame, Layout,
    Margin, Painter, Rect, RichText, ScrollArea, Sense, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Ui, Vec2, ViewportCommand,
};
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// 卡片基础尺寸（逻辑像素）。
const CARD_W: f32 = 250.0;
/// 封面高度 = 卡片宽 * 0.60（150px），加上标题/作者/徽标区域。
const COVER_RATIO: f32 = 0.60;
const CARD_H: f32 = 220.0 * COVER_RATIO + 104.0; // 236
const CARD_GAP: f32 = 22.0;
const CARD_RADIUS: u8 = 20;

/// 空闲状态下重新扫描 `apps/` 的间隔（发现 boxctl push 新部署的应用）。
const APPS_RESCAN_INTERVAL: Duration = Duration::from_secs(2);
/// 音量每次调节步进（5%）。
const VOLUME_STEP: f32 = 0.05;

// ============================================================================
// 封面纹理缓存（后台线程读取字节，UI 线程解码为 TextureHandle）
// ============================================================================

enum CoverSlot {
    Loading,
    Ready(TextureHandle),
    Missing,
}

struct CoverResult {
    app_id: String,
    bytes: Option<Vec<u8>>,
}

struct CoverBook {
    slots: HashMap<String, CoverSlot>,
    tx: Sender<CoverResult>,
    rx: Receiver<CoverResult>,
}

impl CoverBook {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            slots: HashMap::new(),
            tx,
            rx,
        }
    }

    fn prune(&mut self, apps: &[AppInfo]) {
        self.slots
            .retain(|id, _| apps.iter().any(|a| &a.id == id));
    }

    /// 为应用发起一次封面加载（已有 Loading/Ready/Missing 则不重复）。
    fn request(&mut self, repo: &Arc<AppRepository>, app: &AppInfo) {
        if app.icon.is_none() || self.slots.contains_key(&app.id) {
            return;
        }
        self.slots.insert(app.id.clone(), CoverSlot::Loading);
        let tx = self.tx.clone();
        let repo = Arc::clone(repo);
        let id = app.id.clone();
        let _ = std::thread::Builder::new()
            .name(format!("kb-cover-{id}"))
            .spawn(move || {
                let bytes = match repo.read_cover(&id) {
                    Ok(Some(c)) => Some(c.bytes),
                    Ok(None) => None,
                    Err(e) => {
                        eprintln!("[ui] 读取封面失败 {id}: {e:#}");
                        None
                    }
                };
                let _ = tx.send(CoverResult { app_id: id, bytes });
            });
    }

    /// 在 UI 线程轮询后台结果并解码为纹理；返回是否有新纹理可用。
    fn poll(&mut self, ctx: &egui::Context) -> bool {
        let mut changed = false;
        while let Ok(res) = self.rx.try_recv() {
            let slot = match res.bytes {
                Some(bytes) => match image::load_from_memory(&bytes) {
                    Ok(img) => {
                        let rgba = img.to_rgba8();
                        let (w, h) = rgba.dimensions();
                        if w == 0 || h == 0 {
                            CoverSlot::Missing
                        } else {
                            let image =
                                ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
                            let tex = ctx.load_texture(
                                format!("kb-cover-{}", res.app_id),
                                image,
                                TextureOptions::LINEAR,
                            );
                            CoverSlot::Ready(tex)
                        }
                    }
                    Err(e) => {
                        eprintln!("[ui] 封面图片解码失败 {}: {e}", res.app_id);
                        CoverSlot::Missing
                    }
                },
                None => CoverSlot::Missing,
            };
            self.slots.insert(res.app_id, slot);
            changed = true;
        }
        changed
    }

    fn get(&self, app: &AppInfo) -> Option<&CoverSlot> {
        self.slots.get(&app.id)
    }
}

// ============================================================================
// 应用主状态
// ============================================================================

/// Home 页当前焦点（作品网格 / 右上角音量按钮 / 右上角设置按钮）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HomeFocus {
    Grid,
    Volume,
    Settings,
}

#[derive(Clone)]
struct DeleteConfirm {
    app_id: String,
    app_name: String,
    /// false = 取消（默认安全项），true = 确认删除
    confirm_selected: bool,
}

pub struct KidBoxApp {
    config: Config,
    repo: Arc<AppRepository>,
    supervisor: Arc<Supervisor>,
    input: InputHub,
    state_rx: tokio::sync::watch::Receiver<RuntimeState>,
    state: RuntimeState,

    apps: Vec<AppInfo>,
    selected: usize,
    /// 上一次渲染计算出的列数，用于方向键上下移动
    grid_cols: usize,
    covers: CoverBook,

    pending_delete: Option<DeleteConfirm>,
    /// 已触发 `stop_current`（崩溃弹窗/卸载）的防重入标记
    stop_requested: bool,

    /// 主窗口是否处于"因应用运行而隐藏"的状态
    window_hidden: bool,
    /// 本机局域网 IP（状态栏/空状态展示）
    ip: String,
    last_apps_scan: Instant,
    last_ip_refresh: Instant,

    /// Home 页焦点：卡片网格 / 右上角音量 / 右上角设置按钮
    home_focus: HomeFocus,
    /// 设置页状态（Some = 正在显示设置页）
    settings: Option<SettingsState>,
    /// 音量控制（PipeWire / wpctl 后台线程）
    audio: AudioControl,
    /// 音量滑块面板是否展开（鼠标点击右上角音量按钮打开）
    volume_open: bool,
    /// 状态栏音量按钮本帧的屏幕矩形（用于定位面板和判断点击面板外）
    volume_pill_rect: Option<Rect>,
    /// 底部提示条本帧的屏幕矩形（点击提示条按钮时不当作“点击空白处”）
    hint_bar_rect: Option<Rect>,

    /// 本帧底部提示条上被鼠标点击产生的导航动作，等面板渲染完后统一分发
    hint_actions: Vec<NavAction>,

    /// 诊断开关：设置环境变量 KIDBOX_DEBUG_FPS 时每秒向日志输出重绘帧率
    debug_fps: bool,
    fps_frames: u32,
    fps_last: Instant,
}

impl KidBoxApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        config: Config,
        repo: Arc<AppRepository>,
        supervisor: Arc<Supervisor>,
    ) -> Self {
        // 后台状态变化唤醒 egui：即使窗口已隐藏、没有主动 request_repaint，
        // 也能把 UI 线程叫醒去执行 logic() 恢复窗口。
        let wake_ctx = cc.egui_ctx.clone();
        supervisor.set_wake_callback(move || {
            wake_ctx.request_repaint();
        });

        let state_rx = supervisor.subscribe_state();
        let state = supervisor.state();
        let ip = crate::server::detect_local_ip();

        let mut app = Self {
            input: InputHub::new(Arc::clone(&supervisor), cc.egui_ctx.clone()),
            repo,
            supervisor,
            state_rx,
            state,
            apps: Vec::new(),
            selected: 0,
            grid_cols: 4,
            covers: CoverBook::new(),
            pending_delete: None,
            stop_requested: false,
            window_hidden: false,
            ip,
            last_apps_scan: Instant::now(),
            last_ip_refresh: Instant::now(),
            home_focus: HomeFocus::Grid,
            settings: None,
            audio: AudioControl::new(Some(cc.egui_ctx.clone())),
            volume_open: false,
            volume_pill_rect: None,
            hint_bar_rect: None,
            hint_actions: Vec::new(),
            debug_fps: std::env::var_os("KIDBOX_DEBUG_FPS").is_some(),
            fps_frames: 0,
            fps_last: Instant::now(),
            config,
        };
        app.reload_apps();
        app
    }

    fn reload_apps(&mut self) {
        match self.repo.list_apps() {
            Ok(list) => {
                self.apps = list;
                if self.selected >= self.apps.len() {
                    self.selected = self.apps.len().saturating_sub(1);
                }
                self.covers.prune(&self.apps);
                let repo = Arc::clone(&self.repo);
                for app in &self.apps {
                    self.covers.request(&repo, app);
                }
                // 没有任何应用时，唯一可聚焦的是右上角「设置」入口
                // （若焦点已经在音量按钮上则保持不动，避免每 2 秒重扫时被抢走）
                if self.apps.is_empty() && self.home_focus == HomeFocus::Grid {
                    self.home_focus = HomeFocus::Settings;
                }
            }
            Err(e) => eprintln!("[ui] 扫描应用列表失败: {e:#}"),
        }
        self.last_apps_scan = Instant::now();
    }

    /// 读取后台状态变化并同步窗口可见性；返回状态是否发生变化。
    fn sync_state(&mut self, ctx: &egui::Context) {
        let mut changed = false;
        if self.state_rx.has_changed().unwrap_or(false) {
            let new_state = self.state_rx.borrow_and_update().clone();
            if new_state != self.state {
                // 离开运行态回桌面时清掉运行期间积压的手柄事件，防止旧按键被回放成导航
                let leaving_running = matches!(self.state, RuntimeState::Running { .. })
                    && !matches!(new_state, RuntimeState::Running { .. });
                self.state = new_state;
                changed = true;
                if leaving_running {
                    self.input.reset();
                }
            }
        }

        // 子应用 Running：隐藏主窗口并停止主动重绘（零开销）
        let should_hide = matches!(self.state, RuntimeState::Running { .. });
        self.apply_window_visibility(ctx, should_hide);

        if changed {
            match &self.state {
                RuntimeState::Idle => {
                    self.stop_requested = false;
                    self.reload_apps();
                }
                RuntimeState::Crashed { .. } => {
                    self.stop_requested = false;
                }
                RuntimeState::Running { .. } => {
                    self.pending_delete = None;
                }
            }
            // 设置页/音量面板只属于空闲桌面：应用启动/崩溃时关闭（释放 WiFi 服务）
            if !matches!(self.state, RuntimeState::Idle) {
                self.settings = None;
                self.volume_open = false;
            }
            ctx.request_repaint();
        } else if matches!(self.state, RuntimeState::Idle)
            && self.last_apps_scan.elapsed() >= APPS_RESCAN_INTERVAL
        {
            // 空闲态低频刷新（不阻塞运行态，也不在运行态扫描磁盘）
            self.reload_apps();
        }

        if matches!(self.state, RuntimeState::Idle) {
            // 仅空闲桌面需要刷新状态栏时钟；Running 时绝不主动要求重绘。
            // 手柄事件由输入后台线程直接 request_repaint 唤醒，无需高频轮询。
            ctx.request_repaint_after(Duration::from_secs(1));

            // 定期向后台要一次最新音量（和其他音频客户端/系统改动保持同步）
            self.audio.tick();

            // 定期刷新局域网 IP（WiFi 连接切换后状态栏/空状态能跟上）
            if self.last_ip_refresh.elapsed() >= Duration::from_secs(3) {
                self.last_ip_refresh = Instant::now();
                let new_ip = crate::server::detect_local_ip();
                if new_ip != self.ip {
                    self.ip = new_ip;
                    ctx.request_repaint();
                }
            }
        }
    }

    /// 打开设置页（创建 WiFi 服务并开始扫描）。
    fn open_settings(&mut self, ctx: &egui::Context) {
        if self.settings.is_some() {
            return;
        }
        self.pending_delete = None;
        self.volume_open = false;
        self.settings = Some(SettingsState::new(ctx));
    }

    /// 关闭设置页回到 Home，回到右上角设置按钮焦点并刷新 IP。
    fn close_settings(&mut self) {
        self.settings = None;
        self.volume_open = false;
        self.home_focus = HomeFocus::Settings;
        self.last_ip_refresh = Instant::now();
        self.ip = crate::server::detect_local_ip();
    }

    fn apply_window_visibility(&mut self, ctx: &egui::Context, hide: bool) {
        if self.window_hidden == hide {
            return;
        }
        self.window_hidden = hide;
        if hide {
            ctx.send_viewport_cmd(ViewportCommand::Visible(false));
        } else {
            // 立即恢复可见、置顶并聚焦
            ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(ViewportCommand::Focus);
        }
    }

    fn launch_selected(&mut self) {
        if let Some(app) = self.apps.get(self.selected) {
            let id = app.id.clone();
            self.supervisor.trigger_start_app(&id);
        }
    }

    fn open_delete_confirm(&mut self) {
        if let Some(app) = self.apps.get(self.selected) {
            self.pending_delete = Some(DeleteConfirm {
                app_id: app.id.clone(),
                app_name: app.name.clone(),
                confirm_selected: false,
            });
        }
    }

    fn dismiss_crash(&mut self) {
        if self.stop_requested {
            return;
        }
        self.stop_requested = true;
        self.supervisor.trigger_stop_current();
    }

    fn execute_delete_confirmed(&mut self) {
        let Some(pending) = self.pending_delete.take() else {
            return;
        };
        if !pending.confirm_selected {
            return;
        }
        match self.repo.remove_app(&pending.app_id) {
            Ok(()) => {
                eprintln!("[ui] 已删除应用: {}", pending.app_id);
                self.reload_apps();
            }
            Err(e) => eprintln!("[ui] 删除应用失败 {}: {e:#}", pending.app_id),
        }
    }

    /// 分发底部提示条按钮的鼠标点击：
    /// - WiFi 密码弹窗输入模式：Confirm 视为提交密码、Back 视为取消；
    /// - 卸载确认弹窗打开时：底部 Home 提示条不响应鼠标，避免误触弹窗背后的操作；
    /// - 其余情况与手柄/键盘的导航事件走同一套 `handle_actions`。
    fn apply_hint_actions(&mut self, ctx: &egui::Context, actions: Vec<NavAction>) {
        let in_password = self
            .settings
            .as_ref()
            .map(|s| s.password_input_active())
            .unwrap_or(false);
        if in_password {
            let mut kbd = settings::KbdInput::default();
            let mut pad = Vec::new();
            for a in actions {
                match a {
                    NavAction::Confirm => kbd.submit = true,
                    NavAction::Back => kbd.cancel = true,
                    other => pad.push(other),
                }
            }
            if let Some(st) = self.settings.as_mut() {
                let _ = st.handle_password_input(&pad, &kbd);
            }
            return;
        }
        if self.settings.is_none() && self.pending_delete.is_some() {
            return;
        }
        self.handle_actions(ctx, &actions);
    }

    fn handle_actions(&mut self, ctx: &egui::Context, actions: &[NavAction]) {
        if actions.is_empty() {
            return;
        }

        // 1) 崩溃弹窗：任意确认/返回关闭
        if matches!(self.state, RuntimeState::Crashed { .. }) {
            if actions
                .iter()
                .any(|a| matches!(a, NavAction::Confirm | NavAction::Back))
            {
                self.dismiss_crash();
            }
            return;
        }

        // 2) 卸载二次确认弹窗
        if self.pending_delete.is_some() {
            for a in actions {
                match a {
                    NavAction::Left | NavAction::Right | NavAction::Up | NavAction::Down => {
                        if let Some(p) = self.pending_delete.as_mut() {
                            p.confirm_selected = !p.confirm_selected;
                        }
                    }
                    NavAction::Confirm => {
                        self.execute_delete_confirmed();
                        break;
                    }
                    NavAction::Back => {
                        self.pending_delete = None;
                        break;
                    }
                    NavAction::Delete => {}
                }
            }
            return;
        }

        // 3) 设置页导航（WiFi / 蓝牙 / 系统信息 / 弹窗）
        if self.settings.is_some() {
            let outcome = self
                .settings
                .as_mut()
                .map(|st| st.handle_actions(actions))
                .unwrap_or(SettingsAction::None);
            if outcome == SettingsAction::Close {
                self.close_settings();
            }
            return;
        }

        // 4) 音量面板展开时：上下调音量、A 静音、B 关闭面板
        if self.volume_open {
            for a in actions {
                match a {
                    NavAction::Up => self.audio.adjust(VOLUME_STEP),
                    NavAction::Down => self.audio.adjust(-VOLUME_STEP),
                    NavAction::Confirm => self.audio.toggle_mute(),
                    NavAction::Back => {
                        self.volume_open = false;
                        break;
                    }
                    _ => {}
                }
            }
            return;
        }

        // 5) Home 导航：音量按钮 / 右上角设置按钮 / 作品卡片网格
        let has_apps = !self.apps.is_empty();
        if !has_apps && self.home_focus == HomeFocus::Grid {
            self.home_focus = HomeFocus::Settings;
        }
        let len = self.apps.len();
        let cols = self.grid_cols.max(1);
        for a in actions {
            match self.home_focus {
                HomeFocus::Volume => match a {
                    // 上下键直接调节音量，并让喇叭向下展开音量条与百分比；右键去设置
                    NavAction::Up => {
                        self.volume_open = true;
                        self.audio.adjust(VOLUME_STEP);
                    }
                    NavAction::Down => {
                        self.volume_open = true;
                        self.audio.adjust(-VOLUME_STEP);
                    }
                    NavAction::Confirm => self.volume_open = true,
                    NavAction::Right => {
                        self.volume_open = false;
                        self.home_focus = HomeFocus::Settings;
                    }
                    NavAction::Back => {
                        self.home_focus = if has_apps {
                            HomeFocus::Grid
                        } else {
                            HomeFocus::Settings
                        };
                    }
                    NavAction::Left | NavAction::Delete => {}
                },
                HomeFocus::Settings => match a {
                    // 设置按钮左边是音量按钮
                    NavAction::Left => self.home_focus = HomeFocus::Volume,
                    // 离开设置按钮回到作品网格（空桌面时回到音量按钮）
                    NavAction::Down | NavAction::Right | NavAction::Back => {
                        self.home_focus = if has_apps {
                            HomeFocus::Grid
                        } else {
                            HomeFocus::Volume
                        };
                    }
                    NavAction::Confirm => {
                        self.open_settings(ctx);
                        break;
                    }
                    NavAction::Up | NavAction::Delete => {}
                },
                HomeFocus::Grid => match a {
                    NavAction::Up => {
                        if self.selected < cols {
                            // 第一行再往上：把焦点移到右上角设置入口
                            self.home_focus = HomeFocus::Settings;
                        } else {
                            self.selected -= cols;
                        }
                    }
                    NavAction::Down => {
                        let next = self.selected + cols;
                        if next < len {
                            self.selected = next;
                        }
                    }
                    NavAction::Left => {
                        if self.selected > 0 {
                            self.selected -= 1;
                        }
                    }
                    NavAction::Right => {
                        if self.selected + 1 < len {
                            self.selected += 1;
                        }
                    }
                    NavAction::Confirm => {
                        self.launch_selected();
                        break;
                    }
                    NavAction::Back => {}
                    NavAction::Delete => {
                        self.open_delete_confirm();
                        break;
                    }
                },
            }
        }
    }
}

// ============================================================================
// eframe::App
// ============================================================================

impl eframe::App for KidBoxApp {
    /// 窗口隐藏时 eframe 只调用 `logic()`：负责状态同步与恢复窗口显示。
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.sync_state(ctx);
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        // 可见帧同样做一次同步（也许 logic 尚未看到的工作）
        self.sync_state(&ctx);
        if self.audio.poll() {
            ctx.request_repaint();
        }
        if matches!(self.state, RuntimeState::Running { .. }) {
            // 隐藏指令已发出，本帧不再绘制
            return;
        }
        if self.covers.poll(&ctx) {
            ctx.request_repaint();
        }

        // 设置页：先处理 WiFi 后台事件（worker 事件也会 request_repaint 唤醒界面）
        if let Some(st) = self.settings.as_mut() {
            st.poll(&ctx);
        }

        // 输入分发：密码弹窗模式下物理键盘以文本方式流入，手柄单独轮询；
        // 其余情况走统一的导航事件（键盘 + 手柄）。
        let password_mode = self
            .settings
            .as_ref()
            .map(|s| s.password_input_active())
            .unwrap_or(false);
        if password_mode {
            let pad = self.input.poll_gamepad();
            let kbd = settings::poll_password_keyboard(&ctx);
            if let Some(st) = self.settings.as_mut() {
                let _ = st.handle_password_input(&pad, &kbd);
            }
        } else {
            let actions = self.input.poll(&ctx);
            self.handle_actions(&ctx, &actions);
        }

        // 背景底色（覆盖整个 viewport）
        ui.painter().rect_filled(ui.max_rect(), 0.0, theme::BG_CREAM);

        // 顶部状态栏
        egui::Panel::top("kb-status-bar")
            .frame(theme::bar_frame(theme::BAR_BG))
            .show(ui, |ui| self.render_status_bar(ui));

        // 底部操作提示条（Idle 下：有应用 / 焦点在音量或设置按钮 / 音量面板或设置页展开）
        let show_hints = matches!(self.state, RuntimeState::Idle)
            && (self.settings.is_some()
                || self.volume_open
                || self.home_focus == HomeFocus::Volume
                || self.home_focus == HomeFocus::Settings
                || !self.apps.is_empty());
        let mut hint_bar_rect: Option<Rect> = None;
        if show_hints {
            let hint_panel = egui::Panel::bottom("kb-hint-bar")
                .frame(theme::bar_frame(Color32::from_rgb(0xFF, 0xEE, 0xD4)))
                .show(ui, |ui| self.render_hint_bar(ui));
            hint_bar_rect = Some(hint_panel.response.rect);
            if !self.hint_actions.is_empty() {
                let clicks = std::mem::take(&mut self.hint_actions);
                self.apply_hint_actions(&ctx, clicks);
            }
        }
        self.hint_bar_rect = hint_bar_rect;

        // 主区域
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(theme::BG_CREAM)
                    .inner_margin(Margin::symmetric(24, 16)),
            )
            .show(ui, |ui| {
                if let Some(st) = self.settings.as_mut() {
                    st.render(ui);
                } else if self.apps.is_empty() {
                    self.render_empty_state(ui);
                } else {
                    self.render_grid(ui);
                }
            });

        // 音量滑块面板（浮在右上角音量按钮下方；设置页/弹窗/非空闲态不显示）
        if self.volume_open
            && self.settings.is_none()
            && matches!(self.state, RuntimeState::Idle)
            && self.pending_delete.is_none()
        {
            self.render_volume_panel(&ctx);
        } else {
            self.volume_open = false;
        }

        // 弹窗：先画全屏暗化遮罩（在面板之上、Window 层之下），再显示 Window
        let crash_active = matches!(self.state, RuntimeState::Crashed { .. });
        if crash_active || self.pending_delete.is_some() {
            ui.painter().rect_filled(
                ui.max_rect(),
                CornerRadius::ZERO,
                Color32::from_rgba_premultiplied(0x1E, 0x16, 0x10, 130),
            );
            if crash_active {
                self.render_crash_modal(&ctx);
            } else if self.pending_delete.is_some() {
                self.render_delete_modal(&ctx);
            }
        } else if self
            .settings
            .as_ref()
            .map(|s| s.modal_active())
            .unwrap_or(false)
        {
            // 设置页弹窗（密码键盘 / 连接中）
            ui.painter().rect_filled(
                ui.max_rect(),
                CornerRadius::ZERO,
                Color32::from_rgba_premultiplied(0x1E, 0x16, 0x10, 130),
            );
            if let Some(st) = self.settings.as_mut() {
                st.render_overlays(&ctx);
            }
        }

        // 可选帧率诊断（默认关闭；KIDBOX_DEBUG_FPS=1 时每秒打印一次）
        if self.debug_fps {
            self.fps_frames += 1;
            let elapsed = self.fps_last.elapsed();
            if elapsed >= Duration::from_secs(1) {
                eprintln!(
                    "[fps] {:.1} frames/s",
                    self.fps_frames as f64 / elapsed.as_secs_f64()
                );
                self.fps_frames = 0;
                self.fps_last = Instant::now();
            }
        }
    }
}

// ============================================================================
// 顶部状态栏 / 底部提示条
// ============================================================================

impl KidBoxApp {
    fn render_status_bar(&mut self, ui: &mut Ui) {
        let count = self.input.gamepad_count();
        let device_name = self.config.device_name.clone();
        let now = Local::now().format("%H:%M").to_string();
        let settings_active = self.settings.is_some() || self.home_focus == HomeFocus::Settings;
        let show_volume = self.settings.is_none();
        let vol_state = self.audio.state().clone();
        let vol_focused = self.home_focus == HomeFocus::Volume;
        let vol_open = self.volume_open;
        let mut open_settings_clicked = false;
        let mut volume_clicked = false;
        let mut volume_rect: Option<Rect> = None;

        ui.horizontal(|ui| {
            // Logo：圆角橙色方块 + 白色 K
            let (logo_rect, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
            let p = ui.painter().clone();
            p.rect_filled(logo_rect, CornerRadius::same(13), theme::FOCUS_ORANGE);
            p.rect_filled(
                Rect::from_min_size(logo_rect.min + vec2(6.0, 6.0), vec2(12.0, 12.0)),
                CornerRadius::same(6),
                Color32::from_rgb(0xFF, 0xD2, 0x4D),
            );
            p.text(
                logo_rect.center(),
                Align2::CENTER_CENTER,
                "K",
                FontId::proportional(26.0),
                Color32::WHITE,
            );
            ui.add_space(6.0);
            ui.label(
                RichText::new("KidBox")
                    .size(32.0)
                    .strong()
                    .color(theme::INK),
            );
            ui.label(
                RichText::new(format!("· {device_name}"))
                    .size(20.0)
                    .color(theme::INK_SOFT),
            );

            // 右侧：设置入口（最右上角）/ 音量按钮 / 时间 / 手柄数量
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if settings_button(ui, settings_active) {
                    open_settings_clicked = true;
                }
                ui.add_space(8.0);

                // 音量喇叭按钮（设置按钮左侧）：默认只显示喇叭图标，点击向下展开
                if show_volume {
                    let (clicked, rect) = volume_button(ui, &vol_state, vol_focused, vol_open);
                    if clicked {
                        volume_clicked = true;
                    }
                    volume_rect = Some(rect);
                    ui.add_space(10.0);
                }

                ui.label(
                    RichText::new(now)
                        .size(28.0)
                        .strong()
                        .color(theme::INK),
                );
                ui.add_space(10.0);

                // 手柄数量图标
                let (pad_rect, _) = ui.allocate_exact_size(vec2(42.0, 26.0), Sense::hover());
                let pad_color = if count > 0 {
                    Color32::from_rgb(0x8E, 0x6B, 0xE8)
                } else {
                    Color32::from_rgb(0xD8, 0xC4, 0xA8)
                };
                paint_gamepad_icon(&ui.painter().clone(), pad_rect, pad_color);
                ui.label(
                    RichText::new(format!("×{count}"))
                        .size(22.0)
                        .strong()
                        .color(if count > 0 { theme::INK } else { theme::INK_SOFT }),
                );
            });
        });

        self.volume_pill_rect = volume_rect;
        if open_settings_clicked && self.settings.is_none() {
            let ctx = ui.ctx().clone();
            self.open_settings(&ctx);
        }
        if volume_clicked && self.settings.is_none() {
            // 鼠标点击音量按钮：切换滑块面板展开状态，并把焦点移到音量按钮
            self.volume_open = !self.volume_open;
            self.home_focus = HomeFocus::Volume;
        }
    }

    fn render_hint_bar(&mut self, ui: &mut Ui) {
        let mut clicks: Vec<NavAction> = Vec::new();
        // 卸载确认弹窗打开时，底部的 Home 提示条只是背景，不响应鼠标
        let clickable = self.settings.is_some() || self.pending_delete.is_none();

        ui.horizontal_centered(|ui| {
            // 设置页：根据 WiFi / 蓝牙 / 系统信息分类与弹窗状态切换提示
            if let Some(st) = &self.settings {
                if st.tab() == SettingsTab::System {
                    ui.label(
                        RichText::new("设置 · 系统信息")
                            .size(19.0)
                            .strong()
                            .color(theme::INK),
                    );
                    ui.add_space(14.0);
                    hint_pill(ui, "左右键 切换分类", theme::INK_SOFT);
                    ui.add_space(10.0);
                    if hint_button(ui, "[B / Esc] 返回桌面", theme::INK_SOFT) && clickable {
                        clicks.push(NavAction::Back);
                    }
                } else if st.tab() == SettingsTab::Bluetooth {
                    if st.bt_confirm_active() {
                        ui.label(
                            RichText::new("忘记蓝牙设备")
                                .size(19.0)
                                .strong()
                                .color(theme::INK),
                        );
                        ui.add_space(14.0);
                        hint_pill(ui, "[左右键] 选择", theme::INK_SOFT);
                        ui.add_space(10.0);
                        if hint_button(ui, "[A / Enter] 确定", theme::SUCCESS_GREEN)
                            && clickable
                        {
                            clicks.push(NavAction::Confirm);
                        }
                        ui.add_space(10.0);
                        if hint_button(ui, "[B / Esc] 取消", theme::DANGER_RED) && clickable {
                            clicks.push(NavAction::Back);
                        }
                    } else if st.bt_busy_active() {
                        hint_pill(ui, "正在处理蓝牙设备，请稍等一下…", theme::FOCUS_CYAN);
                    } else {
                        ui.label(
                            RichText::new("设置 · 蓝牙")
                                .size(19.0)
                                .strong()
                                .color(theme::INK),
                        );
                        ui.add_space(14.0);
                        if hint_button(ui, "[A / Enter] 配对 / 连接", theme::SUCCESS_GREEN)
                            && clickable
                        {
                            clicks.push(NavAction::Confirm);
                        }
                        ui.add_space(10.0);
                        if hint_button(ui, "[X / Del] 忘记", theme::DANGER_RED) && clickable {
                            clicks.push(NavAction::Delete);
                        }
                        ui.add_space(10.0);
                        if hint_button(ui, "[B / Esc] 返回桌面", theme::INK_SOFT) && clickable {
                            clicks.push(NavAction::Back);
                        }
                    }
                } else if st.password_input_active() {
                    ui.label(
                        RichText::new("输入 WiFi 密码")
                            .size(19.0)
                            .strong()
                            .color(theme::INK),
                    );
                    ui.add_space(14.0);
                    hint_pill(ui, "键盘可直接打字", theme::INK_SOFT);
                    ui.add_space(10.0);
                    if hint_button(ui, "[A / Enter] 输入", theme::SUCCESS_GREEN) && clickable {
                        clicks.push(NavAction::Confirm);
                    }
                    ui.add_space(10.0);
                    if hint_button(ui, "[B / Esc] 取消", theme::DANGER_RED) && clickable {
                        clicks.push(NavAction::Back);
                    }
                } else if st.modal_active() {
                    hint_pill(ui, "正在连接 WiFi，请稍等一下…", theme::FOCUS_CYAN);
                } else {
                    ui.label(
                        RichText::new("设置 · WiFi")
                            .size(19.0)
                            .strong()
                            .color(theme::INK),
                    );
                    ui.add_space(14.0);
                    if hint_button(ui, "[A / Enter] 选择", theme::SUCCESS_GREEN) && clickable {
                        clicks.push(NavAction::Confirm);
                    }
                    if st.connected_wifi() {
                        ui.add_space(10.0);
                        if hint_button(ui, "[X / Delete] 断开 WiFi", theme::DANGER_RED)
                            && clickable
                        {
                            clicks.push(NavAction::Delete);
                        }
                    }
                    ui.add_space(10.0);
                    hint_pill(ui, "左右键 切换 · 方向键选择", theme::INK_SOFT);
                    ui.add_space(10.0);
                    if hint_button(ui, "[B / Esc] 返回桌面", theme::INK_SOFT) && clickable {
                        clicks.push(NavAction::Back);
                    }
                }
                return;
            }

            // Home 且焦点在音量喇叭（或音量面板展开）
            if self.volume_open || self.home_focus == HomeFocus::Volume {
                let avail = self.audio.available();
                let muted = self.audio.muted();
                let pct = self.audio.state().percent();
                let title = if !avail {
                    "音量：无音频输出".to_string()
                } else if muted {
                    format!("音量：已静音（{pct}%）")
                } else {
                    format!("音量：{pct}%")
                };
                ui.label(
                    RichText::new(title)
                        .size(19.0)
                        .strong()
                        .color(if muted { theme::DANGER_RED } else { theme::INK }),
                );
                ui.add_space(14.0);
                if self.volume_open {
                    hint_pill(ui, "↑ ↓ 或拖动滑块调节", theme::INK_SOFT);
                } else if avail {
                    hint_pill(ui, "↑ ↓ 调节 · → 设置", theme::INK_SOFT);
                } else {
                    hint_pill(ui, "未连接音频设备 · → 设置", theme::INK_SOFT);
                }
                ui.add_space(10.0);
                let mut need_gap = false;
                if self.volume_open {
                    // 无输出设备时不显示无意义的静音按钮
                    if avail {
                        let mute_label = if muted {
                            "[A / Enter] 取消静音"
                        } else {
                            "[A / Enter] 静音"
                        };
                        if hint_button(ui, mute_label, theme::SUCCESS_GREEN) && clickable {
                            clicks.push(NavAction::Confirm);
                        }
                        need_gap = true;
                    }
                } else if hint_button(ui, "[A / Enter] 展开", theme::SUCCESS_GREEN) && clickable {
                    clicks.push(NavAction::Confirm);
                    need_gap = true;
                }
                if need_gap {
                    ui.add_space(10.0);
                }
                let back_label = if self.volume_open {
                    "[B / Esc] 关闭"
                } else {
                    "[B / Esc] 返回"
                };
                if hint_button(ui, back_label, theme::INK_SOFT) && clickable {
                    clicks.push(NavAction::Back);
                }
                return;
            }

            // Home 且焦点在右上角设置按钮
            if self.home_focus == HomeFocus::Settings {
                ui.label(
                    RichText::new("已选中：设置")
                        .size(19.0)
                        .strong()
                        .color(theme::INK),
                );
                ui.add_space(14.0);
                if hint_button(ui, "[A / Enter] 打开设置", theme::SUCCESS_GREEN) && clickable {
                    clicks.push(NavAction::Confirm);
                }
                ui.add_space(10.0);
                if self.apps.is_empty() {
                    hint_pill(ui, "← 音量 · 连接 WiFi 后即可推送作品", theme::INK_SOFT);
                } else {
                    hint_pill(ui, "← 音量 · 方向键 回到作品", theme::INK_SOFT);
                }
                return;
            }

            // Home 作品网格
            if let Some(app) = self.apps.get(self.selected) {
                ui.label(
                    RichText::new(format!("已选中：{}", truncate_chars(&app.name, 12)))
                        .size(19.0)
                        .strong()
                        .color(theme::INK),
                );
                ui.add_space(14.0);
            }
            if hint_button(ui, "[A / Enter] 启动", theme::SUCCESS_GREEN) && clickable {
                clicks.push(NavAction::Confirm);
            }
            ui.add_space(10.0);
            if hint_button(ui, "[X / Delete] 删除", theme::DANGER_RED) && clickable {
                clicks.push(NavAction::Delete);
            }
            ui.add_space(10.0);
            hint_pill(ui, "方向键 选择 · ↑ 设置", theme::INK_SOFT);
        });

        self.hint_actions.extend(clicks);
    }

    /// 音量垂直面板：从右上角喇叭按钮向下展开，上方百分比、中间竖向音量条、
    /// 底部静音按钮；支持鼠标点击/拖动滑块，点击面板和喇叭以外的区域自动收起。
    fn render_volume_panel(&mut self, ctx: &egui::Context) {
        let Some(pill) = self.volume_pill_rect else {
            self.volume_open = false;
            return;
        };
        let avail = self.audio.available();
        let volume = self.audio.volume();
        let muted = self.audio.muted();
        let pct = self.audio.state().percent();

        let panel_w = 116.0;
        let screen = ctx.content_rect();
        let panel_x = (pill.center().x - panel_w * 0.5)
            .clamp(12.0, (screen.right() - panel_w - 12.0).max(12.0));
        // 紧贴喇叭按钮下方向下展开
        let panel_pos = pos2(panel_x, pill.bottom() + 8.0);

        let mut set_vol: Option<f32> = None;
        let mut toggle_mute = false;

        let area = egui::Area::new(egui::Id::unique("kb-volume-panel"))
            .order(egui::Order::Foreground)
            .fixed_pos(panel_pos)
            .show(ctx, |ui| {
                Frame::new()
                    .fill(theme::CARD_CREAM)
                    .corner_radius(CornerRadius::same(24))
                    .stroke(Stroke::new(3.0, theme::FOCUS_ORANGE))
                    .shadow(egui::Shadow {
                        offset: [0, 8],
                        blur: 24,
                        spread: 0,
                        color: Color32::from_rgba_premultiplied(0x20, 0x16, 0x10, 80),
                    })
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        let inner_w = panel_w - 28.0;
                        ui.set_width(inner_w);

                        // 顶部：百分比（静音时变红）
                        ui.vertical_centered(|ui| {
                            let (text, color) = if !avail {
                                ("—".to_string(), theme::INK_SOFT)
                            } else if muted {
                                (format!("{pct}%"), theme::DANGER_RED)
                            } else {
                                (format!("{pct}%"), theme::FOCUS_ORANGE)
                            };
                            ui.label(RichText::new(text).size(25.0).strong().color(color));
                        });
                        ui.add_space(4.0);

                        // 竖向音量条（点击/拖动设置音量；从下往上填充）
                        let (rect, resp) =
                            ui.allocate_exact_size(vec2(inner_w, 188.0), Sense::click_and_drag());
                        let p = ui.painter().clone();
                        if avail {
                            let track =
                                Rect::from_center_size(rect.center(), vec2(26.0, rect.height() - 26.0));
                            p.rect_filled(
                                track,
                                CornerRadius::same(13),
                                Color32::from_rgb(0xFF, 0xE3, 0xBF),
                            );
                            let t = volume.clamp(0.0, 1.0);
                            if t > 0.0 {
                                let fill_h = (track.height() * t).max(20.0);
                                let fill = Rect::from_min_max(
                                    pos2(track.left(), track.bottom() - fill_h),
                                    track.max,
                                );
                                p.rect_filled(
                                    fill,
                                    CornerRadius::same(13),
                                    if muted {
                                        Color32::from_rgb(0xD8, 0xC4, 0xA8)
                                    } else {
                                        theme::FOCUS_ORANGE
                                    },
                                );
                            }
                            let knob = pos2(
                                track.center().x,
                                track.bottom() - track.height() * t,
                            );
                            p.circle_filled(
                                knob + vec2(0.0, 1.5),
                                13.5,
                                Color32::from_rgba_premultiplied(0x3B, 0x2A, 0x20, 45),
                            );
                            p.circle_filled(knob, 12.0, Color32::WHITE);
                            p.circle_stroke(
                                knob,
                                12.0,
                                Stroke::new(
                                    3.0,
                                    if muted {
                                        theme::INK_SOFT
                                    } else {
                                        theme::FOCUS_ORANGE
                                    },
                                ),
                            );
                            if resp.hovered() || resp.dragged() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if resp.clicked() || resp.dragged() {
                                if let Some(px) = resp.interact_pointer_pos() {
                                    let nt = ((track.bottom() - px.y) / track.height())
                                        .clamp(0.0, 1.0);
                                    set_vol = Some(nt);
                                }
                            }
                        } else {
                            // 无输出设备：中性竖条 + 提示，避免看起来像可拖动
                            let notice =
                                Rect::from_center_size(rect.center(), vec2(inner_w, rect.height()));
                            p.rect_filled(
                                notice,
                                CornerRadius::same(14),
                                Color32::from_rgb(0xF4, 0xE6, 0xD1),
                            );
                            let cx = notice.center().x;
                            let cy = notice.center().y;
                            p.text(
                                pos2(cx, cy - 13.0),
                                Align2::CENTER_CENTER,
                                "未连接",
                                FontId::proportional(15.5),
                                theme::INK_SOFT,
                            );
                            p.text(
                                pos2(cx, cy + 13.0),
                                Align2::CENTER_CENTER,
                                "音频设备",
                                FontId::proportional(15.5),
                                theme::INK_SOFT,
                            );
                        }
                        ui.add_space(10.0);

                        // 底部：静音切换（无输出时给提示文字）
                        ui.vertical_centered(|ui| {
                            if avail {
                                if mute_toggle_button(ui, muted, true, inner_w) {
                                    toggle_mute = true;
                                }
                            } else {
                                ui.add_space(7.0);
                                ui.label(
                                    RichText::new("请先连接音箱")
                                        .size(14.5)
                                        .color(theme::INK_SOFT),
                                );
                                ui.add_space(7.0);
                            }
                        });
                    });
            });

        if let Some(v) = set_vol {
            self.audio.set_volume(v);
        }
        if toggle_mute {
            self.audio.toggle_mute();
        }

        // 点击面板与喇叭按钮以外的空白区域：收起面板。
        // 底部提示条上的按钮不在此列（交给按钮动作处理：静音保持展开、关闭/返回关闭面板）。
        // 同时看按下（any_pressed）与完整点击（any_click）：帧率低、按下与松开落在同一帧
        // 或某一帧只收到 release 时也能可靠关闭。
        let panel_rect = area.response.rect;
        let hint_rect = self.hint_bar_rect;
        let clicked_outside = ctx.input(|i| {
            let Some(pos) = i.pointer.interact_pos() else {
                return false;
            };
            let on_hint_bar = hint_rect.is_some_and(|r| r.contains(pos));
            let outside = !panel_rect.contains(pos) && !pill.contains(pos) && !on_hint_bar;
            outside && (i.pointer.any_pressed() || i.pointer.any_click())
        });
        if clicked_outside {
            self.volume_open = false;
        }
    }
}

// ============================================================================
// 空状态 / 网格渲染
// ============================================================================

impl KidBoxApp {
    fn render_empty_state(&mut self, ui: &mut Ui) {
        ui.vertical_centered(|ui| {
            ui.add_space(26.0);
            // 友好插画：橙色小机器人屏幕
            let (art_rect, _) = ui.allocate_exact_size(vec2(220.0, 150.0), Sense::hover());
            paint_empty_robot(&ui.painter().clone(), art_rect);

            ui.add_space(12.0);
            ui.label(
                RichText::new("还没有作品哦")
                    .size(40.0)
                    .strong()
                    .color(theme::INK),
            );
            ui.add_space(8.0);
            ui.label(
                RichText::new("在电脑端运行 boxctl push 发送你的第一个作品吧！")
                    .size(26.0)
                    .color(Color32::from_rgb(0x2E, 0x9B, 0x8E)),
            );
            ui.add_space(24.0);

            Frame::new()
                .fill(theme::CARD_CREAM)
                .corner_radius(CornerRadius::same(18))
                .inner_margin(Margin::same(20))
                .stroke(Stroke::new(2.0, Color32::from_rgb(0xF0, 0xCF, 0x9E)))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "本机 IP：{}:{}",
                            self.ip, self.config.port
                        ))
                        .size(22.0)
                        .monospace()
                        .strong()
                        .color(theme::INK),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "mDNS 名称：_kidbox._tcp.local.（设备名 {}）",
                            self.config.device_name
                        ))
                        .size(19.0)
                        .color(theme::INK_SOFT),
                    );
                });

            ui.add_space(16.0);
            ui.label(
                RichText::new("提示：显示器 / 手柄连好后，桌面会自动出现你推送的作品卡片")
                    .size(17.0)
                    .color(theme::INK_SOFT),
            );
        });
    }

    fn render_grid(&mut self, ui: &mut Ui) {
        let modal_open = self.pending_delete.is_some()
            || matches!(self.state, RuntimeState::Crashed { .. });
        let grid_focused = self.home_focus == HomeFocus::Grid && self.settings.is_none();

        let avail_w = ui.available_width().max(CARD_W);
        let cols = (((avail_w + CARD_GAP) / (CARD_W + CARD_GAP)).floor() as usize).clamp(1, 6);
        self.grid_cols = cols;
        if self.selected >= self.apps.len() {
            self.selected = self.apps.len().saturating_sub(1);
        }

        let rows = self.apps.len().div_ceil(cols);
        let grid_w = cols as f32 * CARD_W + cols.saturating_sub(1) as f32 * CARD_GAP;
        // 顶部/底部多留 16px：选中卡片会放大 6% 且外圈橙色描边向外扩约 4px，避免被滚动区域裁掉
        let total_h =
            rows as f32 * CARD_H + rows.saturating_sub(1) as f32 * CARD_GAP + 32.0;

        enum CardAct {
            Select(usize),
            Launch(usize),
        }
        let mut acts: Vec<CardAct> = Vec::new();
        let selected = self.selected;

        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let (area, _) = ui.allocate_exact_size(vec2(avail_w, total_h), Sense::hover());
                let start_x = area.left() + ((area.width() - grid_w) * 0.5).max(0.0);
                let start_y = area.top() + 16.0;
                let painter = ui.painter().clone();

                for (i, app) in self.apps.iter().enumerate() {
                    let col = i % cols;
                    let row = i / cols;
                    let base_rect = Rect::from_min_size(
                        pos2(
                            start_x + col as f32 * (CARD_W + CARD_GAP),
                            start_y + row as f32 * (CARD_H + CARD_GAP),
                        ),
                        vec2(CARD_W, CARD_H),
                    );
                    let is_sel = grid_focused && i == selected;
                    // 选中卡片放大 6%
                    let draw_rect = if is_sel {
                        Rect::from_center_size(base_rect.center(), base_rect.size() * 1.06)
                    } else {
                        base_rect
                    };

                    let resp = if modal_open {
                        None
                    } else {
                        Some(ui.interact(
                            base_rect,
                            ui.make_persistent_id(("kb-card", app.id.as_str())),
                            Sense::click(),
                        ))
                    };

                    // 阴影
                    painter.rect_filled(
                        draw_rect.translate(vec2(0.0, 7.0)).expand(1.0),
                        CornerRadius::same(CARD_RADIUS + 2),
                        Color32::from_rgba_premultiplied(0x3B, 0x2A, 0x20, 42),
                    );
                    // 卡片底
                    painter.rect_filled(
                        draw_rect,
                        CornerRadius::same(CARD_RADIUS),
                        if is_sel {
                            Color32::from_rgb(0xFF, 0xFF, 0xFB)
                        } else {
                            theme::CARD_CREAM
                        },
                    );
                    let cover_pad = 12.0 * (draw_rect.width() / CARD_W);
                    let cover_w = draw_rect.width() - cover_pad * 2.0;
                    let cover_h = draw_rect.width() * COVER_RATIO;
                    let cover_rect = Rect::from_min_size(
                        draw_rect.min + vec2(cover_pad, cover_pad),
                        vec2(cover_w, cover_h),
                    );

                    // 封面
                    let mut drew_texture = false;
                    if let Some(CoverSlot::Ready(tex)) = self.covers.get(app) {
                        let img = egui::Image::new(egui::load::SizedTexture::new(
                            tex.id(),
                            cover_rect.size(),
                        ))
                        .fit_to_exact_size(cover_rect.size())
                        .corner_radius(CornerRadius::same(14));
                        ui.put(cover_rect, img);
                        drew_texture = true;
                    }
                    if !drew_texture {
                        // 无封面 / 加载中 / 失败：基于应用名哈希的彩色图标卡
                        paint_placeholder_cover(&painter, cover_rect, app);
                    }

                    // 应用名
                    let scale = draw_rect.width() / CARD_W;
                    let text_x = draw_rect.left() + 16.0 * scale;
                    let name_y = cover_rect.bottom() + 12.0 * scale;
                    painter.text(
                        pos2(text_x, name_y),
                        Align2::LEFT_TOP,
                        truncate_chars(&app.name, 10),
                        FontId::proportional(24.0 * scale.min(1.06)),
                        theme::INK,
                    );

                    // 作者
                    let author = if app.author.trim().is_empty() {
                        "佚名".to_string()
                    } else {
                        truncate_chars(app.author.trim(), 8)
                    };
                    painter.text(
                        pos2(text_x, name_y + 34.0 * scale),
                        Align2::LEFT_TOP,
                        format!("by {author}"),
                        FontId::proportional(15.5),
                        theme::INK_SOFT,
                    );

                    // runtime 徽标（右下角胶囊）
                    let badge_text = runtime_label(app.runtime);
                    let badge_w = 22.0 + badge_text.len() as f32 * 8.2;
                    let badge_h = 24.0;
                    let badge_rect = Rect::from_min_size(
                        pos2(
                            draw_rect.right() - 14.0 - badge_w,
                            draw_rect.bottom() - 14.0 - badge_h,
                        ),
                        vec2(badge_w, badge_h),
                    );
                    painter.rect_filled(
                        badge_rect,
                        CornerRadius::same(12),
                        theme::runtime_color(app.runtime),
                    );
                    painter.text(
                        badge_rect.center(),
                        Align2::CENTER_CENTER,
                        badge_text,
                        FontId::proportional(14.0),
                        Color32::WHITE,
                    );

                    // 选中描边：亮青内圈（无外圈橙色高亮边框）；未选中为柔和边框
                    if is_sel {
                        painter.rect_stroke(
                            draw_rect,
                            CornerRadius::same(CARD_RADIUS),
                            theme::focus_stroke(),
                            StrokeKind::Inside,
                        );
                    } else {
                        painter.rect_stroke(
                            draw_rect,
                            CornerRadius::same(CARD_RADIUS),
                            Stroke::new(2.0, Color32::from_rgb(0xF1, 0xD9, 0xB8)),
                            StrokeKind::Inside,
                        );
                    }

                    if let Some(resp) = resp {
                        if resp.double_clicked() {
                            acts.push(CardAct::Launch(i));
                        } else if resp.clicked() {
                            acts.push(CardAct::Select(i));
                        }
                    }
                }
            });

        for act in acts {
            match act {
                CardAct::Select(i) => {
                    if i < self.apps.len() {
                        self.selected = i;
                        self.home_focus = HomeFocus::Grid;
                    }
                }
                CardAct::Launch(i) => {
                    if i < self.apps.len() {
                        self.selected = i;
                        self.home_focus = HomeFocus::Grid;
                        self.launch_selected();
                    }
                }
            }
        }
    }
}

// ============================================================================
// 弹窗
// ============================================================================

impl KidBoxApp {
    fn render_crash_modal(&mut self, ctx: &egui::Context) {
        let RuntimeState::Crashed {
            app_id,
            exit_code,
            tail_logs,
        } = &self.state
        else {
            return;
        };
        let app_name = self
            .apps
            .iter()
            .find(|a| &a.id == app_id)
            .map(|a| a.name.clone())
            .unwrap_or_else(|| app_id.clone());
        let exit_code = *exit_code;
        // 只展示最后 20 行（tail_logs 里是最多 50 行）
        let start = tail_logs.len().saturating_sub(20);
        let lines: Vec<String> = tail_logs[start..].to_vec();

        let mut want_dismiss = false;
        egui::Window::new("kb-crash-modal")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
            .frame(theme::modal_frame())
            .show(ctx, |ui| {
                ui.set_width(620.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "程序休息啦（退出码 {}）",
                            exit_code
                                .map(|c| c.to_string())
                                .unwrap_or_else(|| "未知".to_string())
                        ))
                        .size(32.0)
                        .strong()
                        .color(theme::INK),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!("「{app_name}」遇到了一点小问题，别担心～"))
                            .size(21.0)
                            .color(theme::INK_SOFT),
                    );
                });
                ui.add_space(14.0);

                Frame::new()
                    .fill(theme::LOG_BG)
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_width(588.0);
                        ScrollArea::vertical()
                            .max_height(250.0)
                            .auto_shrink([false, false])
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                if lines.is_empty() {
                                    ui.label(
                                        RichText::new("（没有输出日志）")
                                            .monospace()
                                            .size(15.0)
                                            .color(theme::LOG_FG),
                                    );
                                } else {
                                    for line in &lines {
                                        ui.label(
                                            RichText::new(line)
                                                .monospace()
                                                .size(15.0)
                                                .color(theme::LOG_FG),
                                        );
                                    }
                                }
                            });
                    });

                ui.add_space(12.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("按 A / Enter 或 B / Esc 返回 KidBox 桌面")
                            .size(18.0)
                            .color(theme::INK_SOFT),
                    );
                    ui.add_space(8.0);
                    if pill_button(
                        ui,
                        "回到桌面",
                        true,
                        theme::FOCUS_CYAN,
                        vec2(260.0, 58.0),
                    ) {
                        want_dismiss = true;
                    }
                });
            });

        if want_dismiss {
            self.dismiss_crash();
        }
    }

    fn render_delete_modal(&mut self, ctx: &egui::Context) {
        let Some(pending) = self.pending_delete.clone() else {
            return;
        };
        let confirm_selected = pending.confirm_selected;
        let app_name = pending.app_name.clone();

        enum Choice {
            Cancel,
            Confirm,
        }
        let mut choice: Option<Choice> = None;

        egui::Window::new("kb-delete-modal")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
            .frame(theme::modal_frame())
            .show(ctx, |ui| {
                ui.set_width(560.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("要删除这个作品吗？")
                            .size(32.0)
                            .strong()
                            .color(theme::INK),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!("「{app_name}」会从 KidBox 里移除哦"))
                            .size(21.0)
                            .color(theme::INK_SOFT),
                    );
                    ui.add_space(22.0);

                    ui.horizontal(|ui| {
                        // 用固定宽度居中两个按钮
                        ui.add_space(16.0);
                        if pill_button(
                            ui,
                            "取消",
                            !confirm_selected,
                            theme::SUCCESS_GREEN,
                            vec2(235.0, 62.0),
                        ) {
                            choice = Some(Choice::Cancel);
                        }
                        ui.add_space(28.0);
                        if pill_button(
                            ui,
                            "确认删除",
                            confirm_selected,
                            theme::DANGER_RED,
                            vec2(235.0, 62.0),
                        ) {
                            choice = Some(Choice::Confirm);
                        }
                    });
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("← → 选择    A / Enter 确认    B / Esc 取消")
                            .size(17.0)
                            .color(theme::INK_SOFT),
                    );
                });
            });

        match choice {
            Some(Choice::Cancel) => self.pending_delete = None,
            Some(Choice::Confirm) => {
                if let Some(p) = self.pending_delete.as_mut() {
                    p.confirm_selected = true;
                }
                self.execute_delete_confirmed();
            }
            None => {}
        }
    }
}

// ============================================================================
// 绘制辅助
// ============================================================================

fn runtime_label(runtime: RuntimeKind) -> &'static str {
    match runtime {
        RuntimeKind::Native => "Native",
        RuntimeKind::Python => "Python",
        RuntimeKind::Lua => "Lua",
    }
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

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| -> u8 { (x as f32 * (1.0 - t) + y as f32 * t).round() as u8 };
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

fn hint_pill(ui: &mut Ui, text: &str, color: Color32) {
    hint_pill_impl(ui, text, color, false);
}

/// 可点击的底部提示胶囊按钮，返回本帧是否被点击。
fn hint_button(ui: &mut Ui, text: &str, color: Color32) -> bool {
    hint_pill_impl(ui, text, color, true)
}

fn hint_pill_impl(ui: &mut Ui, text: &str, color: Color32, clickable: bool) -> bool {
    let font = FontId::proportional(18.0);
    let ink = mix(color, theme::INK, 0.35);
    let galley = ui.painter().layout_no_wrap(text.to_string(), font, ink);
    let size = vec2(galley.size().x + 24.0, galley.size().y + 10.0);
    let sense = if clickable {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = clickable && resp.hovered();
    let pressed = clickable && resp.is_pointer_button_down_on();
    let p = ui.painter().clone();
    let fill = mix(
        color,
        Color32::WHITE,
        if pressed {
            0.58
        } else if hovered {
            0.70
        } else {
            0.82
        },
    );
    let stroke = if hovered {
        Stroke::new(2.0, mix(color, theme::INK, 0.15))
    } else {
        Stroke::new(1.5, mix(color, Color32::WHITE, 0.45))
    };
    p.rect_filled(rect, CornerRadius::same(11), fill);
    p.rect_stroke(rect, CornerRadius::same(11), stroke, StrokeKind::Inside);
    p.galley(
        pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        ink,
    );
    if clickable {
        if hovered {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        resp.clicked()
    } else {
        false
    }
}

/// 大号胶囊按钮（弹窗内使用）；`selected` 时带青色+橙色焦点描边。
fn pill_button(ui: &mut Ui, label: &str, selected: bool, base: Color32, size: Vec2) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter().clone();
    let fill = if selected {
        base
    } else if resp.hovered() {
        mix(base, Color32::WHITE, 0.25)
    } else {
        mix(base, theme::CARD_CREAM, 0.5)
    };
    p.rect_filled(rect, CornerRadius::same(18), fill);
    if selected {
        p.rect_stroke(
            rect,
            CornerRadius::same(18),
            theme::focus_stroke(),
            StrokeKind::Inside,
        );
    } else if resp.hovered() {
        p.rect_stroke(
            rect,
            CornerRadius::same(18),
            Stroke::new(3.0, theme::FOCUS_CYAN),
            StrokeKind::Inside,
        );
    } else {
        p.rect_stroke(
            rect,
            CornerRadius::same(18),
            Stroke::new(2.5, mix(base, Color32::WHITE, 0.35)),
            StrokeKind::Inside,
        );
    }
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(24.0),
        Color32::WHITE,
    );
    resp.clicked()
}

/// 无封面时的占位彩色图标卡（基于应用名哈希选色 + 名字首字符）。
fn paint_placeholder_cover(p: &Painter, rect: Rect, app: &AppInfo) {
    let color = theme::color_from_name(&app.name);
    p.rect_filled(rect, CornerRadius::same(14), color);
    // 装饰圆
    p.circle_filled(
        pos2(rect.right() - 24.0, rect.top() + 26.0),
        42.0,
        Color32::from_white_alpha(34),
    );
    p.circle_filled(
        pos2(rect.left() + 22.0, rect.bottom() - 14.0),
        30.0,
        Color32::from_black_alpha(16),
    );
    // 名字首字符
    let glyph: String = app
        .name
        .chars()
        .find(|c| !c.is_whitespace())
        .map(|c| c.to_uppercase().collect())
        .unwrap_or_else(|| "?".to_string());
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        glyph,
        FontId::proportional(64.0),
        Color32::from_white_alpha(245),
    );
    // 小星星点缀
    p.circle_filled(
        pos2(rect.left() + 30.0, rect.top() + 28.0),
        5.0,
        Color32::from_white_alpha(180),
    );
    p.circle_filled(
        pos2(rect.right() - 46.0, rect.bottom() - 24.0),
        4.0,
        Color32::from_white_alpha(160),
    );
}

/// 状态栏音量喇叭按钮：默认只显示一个喇叭图标（静音红叉），点击/聚焦后向下展开
/// 竖向音量条与百分比；返回 (是否被点击, 按钮矩形)。
fn volume_button(ui: &mut Ui, state: &AudioState, focused: bool, open: bool) -> (bool, Rect) {
    let (rect, resp) = ui.allocate_exact_size(vec2(46.0, 46.0), Sense::click());
    let p = ui.painter().clone();
    let active = focused || open;
    let fill = if active {
        theme::FOCUS_CYAN
    } else if resp.hovered() {
        Color32::from_rgb(0xFF, 0xF2, 0xD8)
    } else {
        Color32::from_rgb(0xFF, 0xF9, 0xEE)
    };
    p.rect_filled(rect, CornerRadius::same(14), fill);
    if active {
        p.rect_stroke(
            rect,
            CornerRadius::same(14),
            theme::focus_stroke(),
            StrokeKind::Inside,
        );
    } else {
        p.rect_stroke(
            rect,
            CornerRadius::same(14),
            Stroke::new(2.0, Color32::from_rgb(0xF0, 0xC4, 0x8A)),
            StrokeKind::Inside,
        );
    }

    let icon_color = if active {
        Color32::WHITE
    } else if state.available {
        theme::INK
    } else {
        Color32::from_rgb(0xC9, 0xB4, 0x9B)
    };
    let cross_color = if active {
        Color32::WHITE
    } else {
        theme::DANGER_RED
    };
    // 喇叭图形左侧伸得更远一点，整体右移 1px 视觉居中
    paint_speaker_icon(
        &p,
        pos2(rect.center().x + 1.0, rect.center().y),
        11.5,
        icon_color,
        state.muted,
        cross_color,
    );

    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    (resp.clicked(), rect)
}

/// 音量面板底部的静音切换按钮（铺满面板内宽，available=false 时置灰不可点）。
fn mute_toggle_button(ui: &mut Ui, muted: bool, enabled: bool, width: f32) -> bool {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 36.0), sense);
    let p = ui.painter().clone();
    let base = if muted {
        theme::DANGER_RED
    } else {
        theme::SUCCESS_GREEN
    };
    let fill = if !enabled {
        Color32::from_rgb(0xF1, 0xE3, 0xCE)
    } else if resp.hovered() {
        mix(base, Color32::WHITE, 0.70)
    } else {
        mix(base, Color32::WHITE, 0.82)
    };
    let ink = if !enabled {
        theme::INK_SOFT
    } else {
        mix(base, theme::INK, 0.35)
    };
    let stroke = if !enabled {
        Stroke::new(1.5, Color32::from_rgb(0xE6, 0xD3, 0xB6))
    } else if resp.hovered() {
        Stroke::new(2.0, mix(base, theme::INK, 0.15))
    } else {
        Stroke::new(1.5, mix(base, Color32::WHITE, 0.45))
    };
    p.rect_filled(rect, CornerRadius::same(11), fill);
    p.rect_stroke(rect, CornerRadius::same(11), stroke, StrokeKind::Inside);
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        if muted { "取消静音" } else { "静音" },
        FontId::proportional(14.5),
        ink,
    );
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    enabled && resp.clicked()
}

/// 简化喇叭图标：小方箱 + 锥体 + 两道声波；静音时改为红叉。
fn paint_speaker_icon(
    p: &Painter,
    center: egui::Pos2,
    size: f32,
    color: Color32,
    muted: bool,
    cross_color: Color32,
) {
    let (x, y) = (center.x, center.y);
    p.rect_filled(
        Rect::from_min_size(
            pos2(x - size * 0.95, y - size * 0.28),
            vec2(size * 0.5, size * 0.56),
        ),
        CornerRadius::same(2),
        color,
    );
    let cone = vec![
        pos2(x - size * 0.55, y - size * 0.30),
        pos2(x + size * 0.05, y - size * 0.82),
        pos2(x + size * 0.05, y + size * 0.82),
        pos2(x - size * 0.55, y + size * 0.30),
    ];
    p.add(egui::Shape::convex_polygon(cone, color, Stroke::NONE));

    if muted {
        let c = pos2(x + size * 0.62, y);
        let d = size * 0.34;
        let stroke = Stroke::new(2.4, cross_color);
        p.line_segment([pos2(c.x - d, c.y - d), pos2(c.x + d, c.y + d)], stroke);
        p.line_segment([pos2(c.x + d, c.y - d), pos2(c.x - d, c.y + d)], stroke);
    } else {
        for r_scale in [0.55_f32, 0.95] {
            let radius = size * r_scale;
            let cx = x + size * 0.12;
            let n = 10;
            let mut pts = Vec::with_capacity(n + 1);
            for k in 0..=n {
                let a = -0.85 + 1.7 * k as f32 / n as f32;
                pts.push(pos2(cx + radius * a.cos(), y + radius * a.sin()));
            }
            p.add(egui::Shape::line(pts, Stroke::new(2.2, color)));
        }
    }
}

/// 右上角「设置」胶囊按钮（齿轮图标 + 文字），激活/聚焦时带青橙双描边。
fn settings_button(ui: &mut Ui, active: bool) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(122.0, 46.0), Sense::click());
    let p = ui.painter().clone();
    let fill = if active {
        theme::FOCUS_CYAN
    } else if resp.hovered() {
        Color32::from_rgb(0xFF, 0xF2, 0xD8)
    } else {
        Color32::from_rgb(0xFF, 0xF9, 0xEE)
    };
    p.rect_filled(rect, CornerRadius::same(14), fill);
    if active {
        p.rect_stroke(
            rect,
            CornerRadius::same(14),
            theme::focus_stroke(),
            StrokeKind::Inside,
        );
    } else {
        p.rect_stroke(
            rect,
            CornerRadius::same(14),
            Stroke::new(2.0, Color32::from_rgb(0xF0, 0xC4, 0x8A)),
            StrokeKind::Inside,
        );
    }
    let fg = if active { Color32::WHITE } else { theme::INK };
    paint_gear_icon(
        &p,
        pos2(rect.left() + 25.0, rect.center().y),
        11.0,
        fg,
        fill,
    );
    p.text(
        pos2(rect.left() + 47.0, rect.center().y),
        Align2::LEFT_CENTER,
        "设置",
        FontId::proportional(21.0),
        fg,
    );
    resp.clicked()
}

/// 简化的齿轮图标：8 个齿点 + 圆环 + 中心孔。
fn paint_gear_icon(p: &Painter, center: egui::Pos2, radius: f32, color: Color32, hole: Color32) {
    for i in 0..8 {
        let a = i as f32 * std::f32::consts::FRAC_PI_4;
        let (s, c) = a.sin_cos();
        p.circle_filled(
            pos2(center.x + c * radius * 0.92, center.y + s * radius * 0.92),
            radius * 0.27,
            color,
        );
    }
    p.circle_filled(center, radius * 0.74, color);
    p.circle_filled(center, radius * 0.32, hole);
}

/// 状态栏手柄图标（纯 Painter 绘制）。
fn paint_gamepad_icon(p: &Painter, rect: Rect, fill: Color32) {
    p.rect_filled(rect, CornerRadius::same(8), fill);
    let cy = rect.center().y;
    // 十字键
    let cx = rect.left() + rect.width() * 0.30;
    let arm = rect.height() * 0.24;
    let th = rect.height() * 0.10;
    p.rect_filled(
        Rect::from_center_size(pos2(cx, cy), vec2(arm * 2.0, th)),
        CornerRadius::same(2),
        Color32::WHITE,
    );
    p.rect_filled(
        Rect::from_center_size(pos2(cx, cy), vec2(th, arm * 2.0)),
        CornerRadius::same(2),
        Color32::WHITE,
    );
    // 两个按键
    let r = rect.height() * 0.13;
    p.circle_filled(
        pos2(rect.left() + rect.width() * 0.68, cy - rect.height() * 0.16),
        r,
        Color32::from_rgb(0xFF, 0xD2, 0x4D),
    );
    p.circle_filled(
        pos2(rect.left() + rect.width() * 0.80, cy + rect.height() * 0.16),
        r,
        Color32::from_rgb(0xFF, 0x7A, 0x7A),
    );
}

/// 空状态插画：友好的彩色小盒子机器人。
fn paint_empty_robot(p: &Painter, rect: Rect) {
    let c = rect.center();
    // 天线
    let top = pos2(c.x, rect.top() + 8.0);
    p.line_segment([top, pos2(c.x, rect.top() + 26.0)], Stroke::new(5.0, theme::INK));
    p.circle_filled(top, 9.0, theme::FOCUS_CYAN);
    // 身体/屏幕
    let body = Rect::from_center_size(
        pos2(c.x, c.y + 12.0),
        vec2(rect.width() * 0.72, rect.height() * 0.62),
    );
    p.rect_filled(body, CornerRadius::same(26), theme::FOCUS_ORANGE);
    p.rect_stroke(
        body,
        CornerRadius::same(26),
        Stroke::new(4.0, theme::INK),
        StrokeKind::Inside,
    );
    // 脸屏
    let face = body.shrink2(vec2(20.0, 18.0));
    p.rect_filled(face, CornerRadius::same(16), Color32::from_rgb(0xFF, 0xFB, 0xF0));
    // 眼睛
    let eye_r = 9.0;
    let eye_y = face.center().y - 8.0;
    let eye_dx = face.width() * 0.20;
    for dx in [-eye_dx, eye_dx] {
        p.circle_filled(pos2(face.center().x + dx, eye_y), eye_r, theme::INK);
        p.circle_filled(
            pos2(face.center().x + dx + 3.0, eye_y - 3.0),
            eye_r * 0.32,
            Color32::WHITE,
        );
    }
    // 笑嘴（两段线）
    let mouth_y = face.center().y + 16.0;
    let half = face.width() * 0.16;
    p.line_segment(
        [
            pos2(face.center().x - half, mouth_y),
            pos2(face.center().x, mouth_y + 9.0),
        ],
        Stroke::new(4.0, theme::INK),
    );
    p.line_segment(
        [
            pos2(face.center().x, mouth_y + 9.0),
            pos2(face.center().x + half, mouth_y),
        ],
        Stroke::new(4.0, theme::INK),
    );
    // 腮红
    for dx in [-face.width() * 0.32, face.width() * 0.32] {
        p.circle_filled(
            pos2(face.center().x + dx, face.center().y + 4.0),
            7.0,
            Color32::from_rgba_premultiplied(0xFF, 0x9E, 0xB5, 130),
        );
    }
    // 底部小底座
    p.rect_filled(
        Rect::from_center_size(pos2(c.x, body.bottom() + 8.0), vec2(body.width() * 0.55, 12.0)),
        CornerRadius::same(6),
        theme::INK_SOFT,
    );
}
