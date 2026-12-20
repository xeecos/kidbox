//! KidBox 儿童友好型视觉主题。
//!
//! 彻底替换 egui 默认的深灰工程师风：
//! - 温暖奶白/浅米色底 + 高饱和卡片主题色 + 深棕文字
//! - 大圆角（CornerRadius 16 / 卡片 22）、大字号易读排版
//! - 青色 + 橙色双重焦点描边
//! - 字体：`--font <file>` 或 `<data_dir>/font.ttf` 存在时挂载到
//!   Proportional/Monospace 家族最高优先级；不存在/损坏时打印日志并回退内置默认字体。

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Shadow, Stroke,
    TextStyle, Visuals,
};
use std::path::Path;
use std::sync::Arc;

/// 页面/窗口背景：柔和奶白。
pub const BG_CREAM: Color32 = Color32::from_rgb(0xFF, 0xF5, 0xE6);
/// 状态栏背景：浅杏色。
pub const BAR_BG: Color32 = Color32::from_rgb(0xFF, 0xE7, 0xC2);
/// 卡片背景：暖白。
pub const CARD_CREAM: Color32 = Color32::from_rgb(0xFF, 0xFC, 0xF4);
/// 主要文字：深棕（比纯黑更柔和）。
pub const INK: Color32 = Color32::from_rgb(0x3B, 0x2A, 0x20);
/// 次要文字：暖灰棕。
pub const INK_SOFT: Color32 = Color32::from_rgb(0x8A, 0x6F, 0x5C);
/// 焦点强调：亮青。
pub const FOCUS_CYAN: Color32 = Color32::from_rgb(0x00, 0xB8, 0xD4);
/// 焦点强调：暖橙。
pub const FOCUS_ORANGE: Color32 = Color32::from_rgb(0xFF, 0x8A, 0x3D);
/// 危险/删除：番茄红。
pub const DANGER_RED: Color32 = Color32::from_rgb(0xE8, 0x55, 0x3D);
/// 成功/确认：薄荷绿。
pub const SUCCESS_GREEN: Color32 = Color32::from_rgb(0x2E, 0xB8, 0x7A);
/// 日志弹窗背景：温暖深咖（保留对比度）。
pub const LOG_BG: Color32 = Color32::from_rgb(0x2D, 0x24, 0x1E);
/// 日志文字：暖白绿。
pub const LOG_FG: Color32 = Color32::from_rgb(0xE9, 0xF2, 0xDD);

/// 全局大圆角半径（卡片/面板/按钮的基准）。
pub const RADIUS: u8 = 16;

/// 卡片主题色（高饱和、彼此区分明显）。
pub const CARD_PALETTE: [Color32; 8] = [
    Color32::from_rgb(0xFF, 0x7A, 0x59), // 珊瑚橙
    Color32::from_rgb(0x2E, 0xC4, 0xB6), // 松石绿
    Color32::from_rgb(0x4D, 0xA6, 0xFF), // 天空蓝
    Color32::from_rgb(0xFF, 0xC2, 0x4D), // 向日葵黄
    Color32::from_rgb(0x9B, 0x7E, 0xFF), // 葡萄紫
    Color32::from_rgb(0x6F, 0xD8, 0x7A), // 薄荷绿
    Color32::from_rgb(0xFF, 0x9E, 0xB5), // 樱花粉
    Color32::from_rgb(0x5B, 0x8D, 0xEF), // 靛蓝
];

/// 自定义中文字体在 `FontDefinitions` 中的注册名。
pub const CUSTOM_FONT_NAME: &str = "kidbox_cjk";

/// 根据应用名哈希稳定地挑选主题色（同一应用每次启动颜色一致）。
pub fn color_from_name(name: &str) -> Color32 {
    // FNV-1a 32-bit
    let mut hash: u32 = 0x811c_9dc5;
    for b in name.as_bytes() {
        hash ^= *b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    CARD_PALETTE[(hash as usize) % CARD_PALETTE.len()]
}

/// runtime 徽标颜色。
pub fn runtime_color(runtime: crate::apps::RuntimeKind) -> Color32 {
    match runtime {
        crate::apps::RuntimeKind::Native => Color32::from_rgb(0xFF, 0x8A, 0x3D),
        crate::apps::RuntimeKind::Python => Color32::from_rgb(0x3A, 0x8E, 0xDE),
        crate::apps::RuntimeKind::Lua => Color32::from_rgb(0x8E, 0x6B, 0xE8),
    }
}

/// 把字体候选路径加载并应用为最高优先级字体。
///
/// 候选路径由 `main` 计算：`--font` 指定值优先，否则 `<data_dir>/font.ttf`。
/// - 候选为 `None` / 文件不存在 / 读取失败 / 空文件 / 扩展名不是 ttf/otf：
///   优雅回退到 egui 内置默认字体，并打印清晰日志（绝不 panic）。
pub fn install_fonts(ctx: &egui::Context, font_path: Option<&Path>) {
    let Some(path) = font_path else {
        eprintln!(
            "[theme] 未找到中文字体（--font 或 <data_dir>/font.ttf 均不存在），使用 egui 内置默认字体（中文可能显示为方块，可放入字体后重启）"
        );
        return;
    };

    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("ttf") || e.eq_ignore_ascii_case("otf"))
        .unwrap_or(false);
    if !ext_ok {
        eprintln!(
            "[theme] 字体文件扩展名不是 .ttf/.otf（{}），回退到 egui 内置默认字体",
            path.display()
        );
        return;
    }

    match std::fs::read(path) {
        Ok(bytes) if bytes.is_empty() => {
            eprintln!(
                "[theme] 字体文件为空（{}），回退到 egui 内置默认字体",
                path.display()
            );
        }
        Ok(bytes) => {
            let mut fonts = FontDefinitions::default();
            fonts.font_data.insert(
                CUSTOM_FONT_NAME.to_string(),
                Arc::new(FontData::from_owned(bytes)),
            );
            // 最高优先级插入 Proportional 与 Monospace，两者互为兜底（中文应用名/报错日志均可渲染）
            for family in [FontFamily::Proportional, FontFamily::Monospace] {
                let list = fonts.families.entry(family).or_default();
                list.insert(0, CUSTOM_FONT_NAME.to_string());
            }
            ctx.set_fonts(fonts);
            eprintln!(
                "[theme] 已加载自定义中文字体（Proportional/Monospace 最高优先级）: {}",
                path.display()
            );
        }
        Err(e) => {
            eprintln!(
                "[theme] 读取字体失败（{e}），路径: {}；回退到 egui 内置默认字体",
                path.display()
            );
        }
    }
}

/// 应用 KidBox 主题：字号、间距、圆角、配色与焦点描边。
pub fn install(ctx: &egui::Context, font_path: Option<&Path>) {
    install_fonts(ctx, font_path);

    // 固定浅色主题（不随系统深色模式翻转）
    ctx.set_theme(egui::ThemePreference::Light);

    let mut style = (*ctx.global_style()).clone();

    // ---- 排版：大字号、圆润、适合儿童远看 ----
    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(34.0, FontFamily::Proportional),
    );
    style
        .text_styles
        .insert(TextStyle::Body, FontId::new(22.0, FontFamily::Proportional));
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(24.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(16.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(18.0, FontFamily::Monospace),
    );

    // ---- 间距 ----
    style.spacing.item_spacing = egui::vec2(14.0, 12.0);
    style.spacing.button_padding = egui::vec2(20.0, 12.0);
    style.spacing.window_margin = egui::Margin::same(24);
    style.spacing.interact_size = egui::vec2(48.0, 48.0);
    style.spacing.menu_margin = egui::Margin::same(12);
    style.animation_time = 0.12;

    // ---- 视觉 ----
    let mut visuals = Visuals::light();
    visuals.dark_mode = false;
    visuals.override_text_color = Some(INK);
    visuals.panel_fill = BG_CREAM;
    visuals.window_fill = CARD_CREAM;
    visuals.extreme_bg_color = Color32::from_rgb(0xFF, 0xFF, 0xFA);
    visuals.faint_bg_color = Color32::from_rgb(0xFF, 0xEE, 0xD6);
    visuals.window_corner_radius = CornerRadius::same(24);
    visuals.menu_corner_radius = CornerRadius::same(RADIUS);
    visuals.window_stroke = Stroke::new(4.0, FOCUS_ORANGE);
    visuals.window_shadow = Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: Color32::from_rgba_premultiplied(0x3B, 0x2A, 0x20, 56),
    };
    visuals.hyperlink_color = Color32::from_rgb(0x1B, 0x7F, 0xD8);
    visuals.warn_fg_color = Color32::from_rgb(0xD9, 0x7A, 0x00);
    visuals.error_fg_color = DANGER_RED;
    visuals.selection.bg_fill = FOCUS_CYAN;
    visuals.selection.stroke = Stroke::new(2.0, Color32::WHITE);

    // 控件默认圆角
    let base_radius = CornerRadius::same(RADIUS);
    visuals.widgets.noninteractive.bg_fill = CARD_CREAM;
    visuals.widgets.noninteractive.weak_bg_fill = CARD_CREAM;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.5, Color32::from_rgb(0xF2, 0xD3, 0xA7));
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(2.0, INK);
    visuals.widgets.noninteractive.corner_radius = base_radius;

    visuals.widgets.inactive.bg_fill = Color32::from_rgb(0xFF, 0xE3, 0xBF);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(0xFF, 0xE3, 0xBF);
    visuals.widgets.inactive.bg_stroke = Stroke::new(2.0, Color32::from_rgb(0xF0, 0xC4, 0x8A));
    visuals.widgets.inactive.fg_stroke = Stroke::new(2.0, INK);
    visuals.widgets.inactive.corner_radius = base_radius;

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0xFF, 0xD4, 0xA0);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(0xFF, 0xD4, 0xA0);
    visuals.widgets.hovered.bg_stroke = Stroke::new(3.0, FOCUS_CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(2.0, INK);
    visuals.widgets.hovered.corner_radius = base_radius;
    visuals.widgets.hovered.expansion = 2.0;

    visuals.widgets.active.bg_fill = Color32::from_rgb(0xFF, 0xC7, 0x7A);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(0xFF, 0xC7, 0x7A);
    visuals.widgets.active.bg_stroke = Stroke::new(4.0, FOCUS_CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(2.5, INK);
    visuals.widgets.active.corner_radius = base_radius;
    visuals.widgets.active.expansion = 2.0;

    visuals.widgets.open.bg_fill = Color32::from_rgb(0xFF, 0xE9, 0xCC);
    visuals.widgets.open.weak_bg_fill = Color32::from_rgb(0xFF, 0xE9, 0xCC);
    visuals.widgets.open.bg_stroke = Stroke::new(2.5, FOCUS_CYAN);
    visuals.widgets.open.fg_stroke = Stroke::new(2.0, INK);
    visuals.widgets.open.corner_radius = base_radius;

    style.visuals = visuals;
    ctx.set_global_style(style);
}

/// 焦点/选中描边：仅保留内圈亮青（不再绘制外圈橙色高亮边框）。
pub fn focus_stroke() -> Stroke {
    Stroke::new(5.0, FOCUS_CYAN)
}

/// 弹窗卡片 Frame。
pub fn modal_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD_CREAM)
        .corner_radius(CornerRadius::same(24))
        .inner_margin(egui::Margin::same(28))
        .stroke(Stroke::new(4.0, FOCUS_ORANGE))
        .shadow(Shadow {
            offset: [0, 10],
            blur: 28,
            spread: 0,
            color: Color32::from_rgba_premultiplied(0x20, 0x16, 0x10, 96),
        })
}

/// 状态栏/提示条的 Frame。
pub fn bar_frame(fill: Color32) -> egui::Frame {
    egui::Frame::new()
        .fill(fill)
        .inner_margin(egui::Margin::symmetric(24, 10))
}
