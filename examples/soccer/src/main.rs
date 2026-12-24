//! KidBox 实况足球 3D（WE2002 风格原生 11v11）。
//!
//! 命令行：
//!   soccer [--font <字体.ttf>] [--stats]
//!   soccer --headless <帧数> [--demo] [--shot <输出.ppm>]

mod audio;
mod hud;
mod input;
mod league_ui;
mod neural;
mod record;
mod renderer;
pub(crate) use football_core::{math, replay, sim, teams};
#[cfg(test)]
pub(crate) use football_core::ai;

use audio::{AudioOut, Sfx};
use eframe::egui;
use eframe::egui_glow::CallbackFn;
use football_core::league::{LeagueState, RealGoalEvent};
use football_core::league_data::LEAGUES;
use hud::{CupState, ScreenState};
use input::{FrameInput, InputHub};
use neural::NeuralHub;
use record::{RecordOptions, Recorder, DEFAULT_RECORD_FPS, DEFAULT_RECORD_MAX_WIDTH, RECORD_JPEG_QUALITY};
use renderer::{RenderSnapshot, SoccerGl};
use football_core::scenario::{apply_scenario, ScenarioKind};
use sim::{Difficulty, MatchConfig, MatchPhase, MatchSim, TimeOfDay, FIXED_DT, PITCH_HALF_X, PITCH_HALF_Z};
use std::ffi::OsStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use teams::TEAMS;

/// 主界面无操作超过该秒数后自动进入 CPU vs CPU 自动比赛模式。
const TITLE_IDLE_AUTO_SECS: f32 = 30.0;

/// 自动比赛倍速档位（L1/Q 减速，R1/E 加速；默认 4×）。
const AUTO_SPEED_STEPS: [u32; 6] = [1, 2, 4, 8, 16, 32];
const DEFAULT_AUTO_SPEED_IDX: usize = 2;

#[inline]
fn cycle_auto_speed_idx(idx: usize, delta: i32) -> usize {
    let n = AUTO_SPEED_STEPS.len() as i32;
    (idx as i32 + delta).rem_euclid(n) as usize
}

/// 默认联赛存档目录：`$KIDBOX_SOCCER_DATA_DIR` → `$HOME/kidbox_data/soccer` → `./kidbox_data/soccer`。
fn default_league_save_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("KIDBOX_SOCCER_DATA_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join("kidbox_data").join("soccer");
        }
    }
    PathBuf::from("kidbox_data").join("soccer")
}

/// 默认 3 个联赛存档槽：`league_save.txt`（槽 1，兼容旧单档）、`league_save_2.txt`、`league_save_3.txt`。
fn default_league_save_paths() -> Vec<PathBuf> {
    let dir = default_league_save_dir();
    vec![
        dir.join("league_save.txt"),
        dir.join("league_save_2.txt"),
        dir.join("league_save_3.txt"),
    ]
}

/// 联赛键解析：`pl` 英超(0) / `ll` 西甲(1) / `sa` 意甲(2) / `bl` 德甲(3) / `l1` 法甲(4)，也支持数字 `0..4`。
fn league_index_from_key(key: &str) -> Option<usize> {
    match key.trim().to_ascii_lowercase().as_str() {
        "pl" | "epl" | "0" => Some(0),
        "ll" | "laliga" | "1" => Some(1),
        "sa" | "seriea" | "2" => Some(2),
        "bl" | "bundesliga" | "3" => Some(3),
        "l1" | "ligue1" | "4" => Some(4),
        _ => None,
    }
}

#[derive(Default)]
struct Cli {
    font: Option<PathBuf>,
    headless: Option<u32>,
    demo: bool,
    /// 自动比赛（CPU vs CPU）：图形界面直接开赛；与 --headless 搭配做整场系统验证
    auto_play: bool,
    /// 本地录像输出路径（MJPEG AVI）；给出即启动时开始录制
    record: Option<PathBuf>,
    record_fps: Option<u32>,
    record_width: Option<u32>,
    /// 录满指定秒数后自动停止录像并退出（自动化测试/演示短片）
    record_seconds: Option<f32>,
    /// 自动比赛首次终场统计停留数秒后退出（拍完整场，不自动开下一场）
    quit_after_match: bool,
    /// 覆盖自动比赛/友谊赛的半场时长参数（分钟，真实时间；最低按 30s/半场）
    match_mins: Option<f32>,
    /// 指定首场比赛的模拟随机种子（可复现自动比赛/录像；后续场次仍按 LCG 递推）
    seed: Option<u32>,
    /// 覆盖 AI 难度（beginner / amateur / professional / top）
    difficulty: Option<Difficulty>,
    /// 桌面窗口内尺寸 `宽x高`（默认 1280x720；低配机器录制时可调小以提帧率）
    window: Option<(u32, u32)>,
    /// 确定性录像回放路径（`.kbrep`）
    replay: Option<PathBuf>,
    /// 主队神经策略权重（`.kbm`）：`--auto` / `--headless` 下接管主队外场
    ai_model: Option<PathBuf>,
    /// 客队神经策略权重（`.kbm`，任意模式下接管客队外场，可与人类主队对战）
    ai_model_away: Option<PathBuf>,
    /// 小场/课程场景（1v0/2v1/2v2/3v3/5v5/11v11；默认常规 11v11）
    scenario: Option<ScenarioKind>,
    /// 强制回退经典规则脚本 AI（禁用默认内嵌神经 AI）
    ai_scripted: bool,
    /// 关闭局间端侧自学习
    no_self_learn: bool,
    /// 在 `--headless --auto` 下也启用局间同步自学习（用于验证进化链路）
    self_learn: bool,
    /// 覆盖进化权重 `evolved.kbm` 落盘/加载路径
    evolved_path: Option<PathBuf>,
    /// M4.2: 玩家操控主队时由神经策略接管无光标队友并响应微操指令/战术滑块
    ai_teammates: bool,
    /// M4.3: 指定内嵌权重包配置（`auto` 按球队流派×难度切换，或直接指定 profile ID）
    ai_roster: Option<String>,
    /// M4.4: 关闭局内后台 CMA-ES 自适应战术演化
    no_cmaes: bool,
    /// M4.4: 在 `--headless` 下也启用同步 CMA-ES 局内自适应验证
    cmaes: bool,
    /// 自动比赛默认倍速（1 / 2 / 4 / 8 / 16 / 32；未指定时非录像模式默认 4×）
    auto_speed: Option<u32>,
    /// 联赛模式演示/冒烟：直接进入指定联赛（pl/ll/sa/bl/l1 或 0..4）
    league: Option<String>,
    /// 联赛模式演示：默认高亮的俱乐部下标（联赛内，默认 0）
    league_club: Option<usize>,
    /// 联赛模式演示：直达界面 select / clubs / hub（默认 hub）
    league_screen: Option<String>,
    /// 联赛模式演示：进入联赛中心前先用固定种子快进模拟 N 轮
    league_sim: Option<u32>,
    /// 联赛存档路径覆盖（默认用户数据目录/league_save.txt；用于测试或多存档隔离）
    league_save: Option<PathBuf>,
    shot: Option<PathBuf>,
    stats: bool,
}

fn parse_cli() -> Result<Cli, String> {
    parse_cli_args(std::env::args().skip(1))
}

/// 解析命令行参数（独立成可注入迭代器的函数，便于单元测试 `--seed`/`--difficulty` 等解析）。
fn parse_cli_args<I: IntoIterator<Item = String>>(args: I) -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--font" => cli.font = Some(PathBuf::from(args.next().ok_or("--font 需要路径")?)),
            "--headless" => {
                let n: u32 = args
                    .next()
                    .ok_or("--headless 需要帧数")?
                    .parse()
                    .map_err(|_| "--headless 帧数无效")?;
                cli.headless = Some(n);
            }
            "--demo" => cli.demo = true,
            "--auto" | "--autoplay" => cli.auto_play = true,
            "--record" => cli.record = Some(PathBuf::from(args.next().ok_or("--record 需要输出路径（.avi）")?)),
            "--record-fps" => {
                let v: u32 = args
                    .next()
                    .ok_or("--record-fps 需要帧率（1-60）")?
                    .parse()
                    .map_err(|_| "--record-fps 帧率无效")?;
                if v == 0 || v > 60 {
                    return Err(format!("--record-fps 需在 1-60 之间: {v}"));
                }
                cli.record_fps = Some(v);
            }
            "--record-width" => {
                let v: u32 = args
                    .next()
                    .ok_or("--record-width 需要像素宽度（>=160，0=原生分辨率）")?
                    .parse()
                    .map_err(|_| "--record-width 宽度无效")?;
                if v != 0 && v < 160 {
                    return Err(format!("--record-width 过小（>=160 或 0）: {v}"));
                }
                cli.record_width = Some(v);
            }
            "--record-seconds" => {
                let v: f32 = args
                    .next()
                    .ok_or("--record-seconds 需要秒数")?
                    .parse()
                    .map_err(|_| "--record-seconds 秒数无效")?;
                if !(v.is_finite() && v > 0.0) {
                    return Err(format!("--record-seconds 需为正数: {v}"));
                }
                cli.record_seconds = Some(v);
            }
            "--quit-after-match" => cli.quit_after_match = true,
            "--match-mins" => {
                let v: f32 = args
                    .next()
                    .ok_or("--match-mins 需要分钟数")?
                    .parse()
                    .map_err(|_| "--match-mins 分钟数无效")?;
                if !(v.is_finite() && v > 0.0) {
                    return Err(format!("--match-mins 需为正数: {v}"));
                }
                cli.match_mins = Some(v);
            }
            "--seed" => {
                let v: u32 = args
                    .next()
                    .ok_or("--seed 需要整数种子")?
                    .parse()
                    .map_err(|_| "--seed 种子无效（需 0–4294967295 整数）")?;
                cli.seed = Some(v);
            }
            "--difficulty" => {
                let raw = args.next().ok_or("--difficulty 需要难度名（beginner/amateur/professional/top）")?;
                cli.difficulty = Some(match raw.to_ascii_lowercase().as_str() {
                    "beginner" | "b" => Difficulty::Beginner,
                    "amateur" | "a" => Difficulty::Amateur,
                    "professional" | "pro" | "p" => Difficulty::Professional,
                    "top" | "topplayer" | "t" => Difficulty::TopPlayer,
                    other => return Err(format!("未知难度: {other}（可选 beginner/amateur/professional/top）")),
                });
            }
            "--window" => {
                let raw = args.next().ok_or("--window 需要 宽x高（如 960x540）")?;
                let (w, h) = raw
                    .split_once(['x', 'X'])
                    .ok_or_else(|| format!("--window 格式应为 宽x高: {raw}"))?;
                let w: u32 = w.parse().map_err(|_| format!("--window 宽度无效: {raw}"))?;
                let h: u32 = h.parse().map_err(|_| format!("--window 高度无效: {raw}"))?;
                if !(320..=4096).contains(&w) || !(180..=4096).contains(&h) {
                    return Err(format!("--window 尺寸超出范围（320x180 ~ 4096x4096）: {raw}"));
                }
                cli.window = Some((w, h));
            }
            "--stats" => cli.stats = true,
            "--replay" => {
                cli.replay = Some(PathBuf::from(
                    args.next().ok_or("--replay 需要 .kbrep 录像文件路径")?,
                ));
            }
            "--ai-model" => {
                cli.ai_model = Some(PathBuf::from(
                    args.next().ok_or("--ai-model 需要 .kbm 权重文件路径")?,
                ));
            }
            "--ai-model-away" => {
                cli.ai_model_away = Some(PathBuf::from(
                    args.next().ok_or("--ai-model-away 需要 .kbm 权重文件路径")?,
                ));
            }
            "--scenario" => {
                let raw = args.next().ok_or("--scenario 需要场景名（1v0/2v1/2v2/3v3/5v5/11v11）")?;
                let kind = ScenarioKind::from_name(&raw).ok_or_else(|| {
                    format!("未知场景 '{raw}'（可选：1v0/2v1/2v2/3v3/5v5/11v11）")
                })?;
                cli.scenario = Some(kind);
            }
            "--ai-scripted" | "--no-neural" => cli.ai_scripted = true,
            "--ai-teammates" => cli.ai_teammates = true,
            "--ai-roster" => {
                cli.ai_roster = Some(
                    args.next()
                        .ok_or("--ai-roster 需要配置 ID（auto / beginner_rookie / amateur_balanced / pro_balanced / pro_high_press / pro_possession_cmd / top_counter）")?,
                );
            }
            "--no-self-learn" => cli.no_self_learn = true,
            "--self-learn" => cli.self_learn = true,
            "--no-cmaes" => cli.no_cmaes = true,
            "--cmaes" => cli.cmaes = true,
            "--evolved-path" => {
                cli.evolved_path = Some(PathBuf::from(
                    args.next().ok_or("--evolved-path 需要 .kbm 文件路径")?,
                ));
            }
            "--auto-speed" => {
                let raw = args.next().ok_or("--auto-speed 需要倍速值（1/2/4/8/16/32）")?;
                let v: u32 = raw
                    .parse()
                    .map_err(|_| format!("--auto-speed 倍速无效: {raw}（可选 1/2/4/8/16/32）"))?;
                if !AUTO_SPEED_STEPS.contains(&v) {
                    return Err(format!("--auto-speed 仅支持 1/2/4/8/16/32，收到 {v}"));
                }
                cli.auto_speed = Some(v);
            }
            "--league" => {
                let raw = args.next().ok_or("--league 需要联赛键（pl/ll/sa/bl/l1 或 0..4）")?;
                if league_index_from_key(&raw).is_none() {
                    return Err(format!("未知联赛 '{raw}'（可选 pl/ll/sa/bl/l1 或 0..4）"));
                }
                cli.league = Some(raw);
            }
            "--league-club" => {
                let v: usize = args
                    .next()
                    .ok_or("--league-club 需要俱乐部下标（0..19）")?
                    .parse()
                    .map_err(|_| "--league-club 下标无效")?;
                if v >= 20 {
                    return Err(format!("--league-club 需在 0..19: {v}"));
                }
                cli.league_club = Some(v);
            }
            "--league-screen" => {
                let raw = args.next().ok_or("--league-screen 需要界面名（select/clubs/hub/stats/team/slots）")?;
                match raw.as_str() {
                    "select" | "clubs" | "hub" | "stats" | "team" | "slots" => cli.league_screen = Some(raw),
                    other => return Err(format!("未知界面 '{other}'（可选 select/clubs/hub/stats/team/slots）")),
                }
            }
            "--league-sim" => {
                let v: u32 = args
                    .next()
                    .ok_or("--league-sim 需要轮数（0..38）")?
                    .parse()
                    .map_err(|_| "--league-sim 轮数无效")?;
                if v > 38 {
                    return Err(format!("--league-sim 需在 0..38: {v}"));
                }
                cli.league_sim = Some(v);
            }
            "--league-save" => {
                let raw = args.next().ok_or("--league-save 需要存档文件路径")?;
                if raw.trim().is_empty() {
                    return Err("--league-save 路径不能为空".to_string());
                }
                cli.league_save = Some(PathBuf::from(raw));
            }
            "--shot" => cli.shot = Some(PathBuf::from(args.next().ok_or("--shot 需要路径")?)),
            "-h" | "--help" => {
                println!(
                    "KidBox 实况足球 3D\n用法:\n  soccer [--font <字体>] [--stats] [--auto] [--match-mins <分钟>] [--seed <整数>]\n         [--record <输出.avi>] [--record-fps <1-60>] [--record-width <像素|0>] [--record-seconds <秒>] [--quit-after-match]\n  soccer --headless <帧数> [--demo|--auto] [--match-mins <分钟>] [--seed <整数>] [--shot <输出.ppm>]
         [--ai-model <主队.kbm>] [--ai-model-away <客队.kbm>] [--scenario <1v0|2v1|2v2|3v3|5v5|11v11>]\n\n说明:\n  --auto              CPU vs CPU 自动比赛（CPU 双方 AI，半场/加时自动推进，点球双方 AI 主罚）\n  --seed <n>          指定首场比赛的模拟随机种子（复现同一场比赛/录像；后续场次按 LCG 递推）\n  --difficulty <d>    覆盖 AI 难度：beginner / amateur / professional / top（默认 amateur）\n  --window <WxH>      桌面窗口内尺寸（默认 1280x720；录屏低配机可调小提帧率）\n  --record <path>     本地录像（MJPEG AVI，含 3D 画面与 HUD；F9 可随时开始/停止）\n  --replay <path>     回放 .kbrep 确定性录像（可与 --headless 或 --record/--quit-after-match 同用）
  --ai-model <path>   主队纯 Rust 神经策略权重（.kbm；在 --auto/--headless 下接管主队外场，门将仍走规则 AI）
  --ai-model-away <p> 客队神经策略权重（.kbm；任意模式下接管客队外场，可供玩家操控主队对抗）
  --ai-teammates      玩家操控主队时由神经策略接管无光标队友（响应 1/2/3/4 或 L2+△×□○ 指令）
  --ai-roster <id>    M4.3 内嵌 6 套权重包（auto 或指定 profile ID）
  --scenario <name>   小场场景（1v0/2v1/2v2/3v3/5v5/11v11；自动比赛/headless 下可用于验证 3v3 模型）
  --ai-scripted       禁用默认内嵌神经 AI，回退经典规则 AI
  --no-self-learn     关闭局间端侧自学习
  --self-learn        在 --headless --auto 下启用局间同步自学习（验证进化落盘）
  --evolved-path <p>  指定 evolved.kbm 读写路径
  --auto-speed <n>    自动比赛初始倍速：1/2/4/8/16/32（默认 4；比赛中 L1/R1 实时切换）\n  --league <key>      联赛模式直达：pl/ll/sa/bl/l1 或 0..4（默认进入联赛中心；可配合 --league-club <0..19>）\n  --league-screen <s> 联赛模式直达界面：select / clubs / hub / stats / team / slots（slots 不需要 --league）\n  --league-sim <n>    联赛中心进入前先用固定种子快进模拟 n 轮（0..38，用于预览中后期/赛季结束画面）\n  --league-save <p>   覆盖联赛存档路径（单存档槽模式；默认 3 槽：league_save.txt / league_save_2.txt / league_save_3.txt，位于 $KIDBOX_SOCCER_DATA_DIR 或 $HOME/kidbox_data/soccer/）\n  --headless          无窗口模拟验证（不可与 --record 同用）"
                );
                std::process::exit(0);
            }
            other => return Err(format!("未知参数: {other}")),
        }
    }
    Ok(cli)
}

fn install_fonts(ctx: &egui::Context, cli_font: Option<&Path>) {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = cli_font {
        candidates.push(p.to_path_buf());
    }
    if let Ok(p) = std::env::var("KIDBOX_SOCCER_FONT") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push(PathBuf::from("/home/indream/kidbox_data/font.ttf"));
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(home).join("kidbox_data/font.ttf"));
    }
    candidates.push(PathBuf::from("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"));
    candidates.push(PathBuf::from("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"));
    candidates.push(PathBuf::from("C:/Windows/Fonts/msyh.ttc"));
    candidates.push(PathBuf::from("C:/Windows/Fonts/simhei.ttf"));

    for path in candidates {
        let ext_ok = path
            .extension()
            .and_then(OsStr::to_str)
            .map(|e| matches!(e.to_ascii_lowercase().as_str(), "ttf" | "otf" | "ttc"))
            .unwrap_or(false);
        if !ext_ok || !path.is_file() {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert("cjk".to_string(), Arc::new(egui::FontData::from_owned(bytes)));
        for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(fam).or_default().insert(0, "cjk".to_string());
        }
        ctx.set_fonts(fonts);
        eprintln!("[soccer] 已加载中文字体: {}", path.display());
        return;
    }
    eprintln!("[soccer] 未找到中文字体，将使用默认字体");
}

struct SoccerApp {
    gl: Option<Arc<SoccerGl>>,
    gl_error: Option<String>,
    input: InputHub,
    audio: AudioOut,
    sim: MatchSim,
    screen: ScreenState,
    cursor: usize,
    setup_cfg: MatchConfig,
    cup: Option<CupState>,
    in_cup_match: bool,
    /// 联赛模式：当前联赛状态（None = 未进入联赛模式）
    league: Option<LeagueState>,
    /// 当前比赛是否为联赛模式比赛（终场回写联赛积分榜）
    in_league_match: bool,
    /// 联赛选择界面当前高亮的联赛下标（进入俱乐部选择后沿用）
    league_pick: usize,
    /// 联赛中心操作菜单高亮项
    league_cursor: usize,
    /// 联赛中心提示文本（上轮结果 / 模拟结果）
    league_toast: Option<String>,
    /// 球队管理界面光标行（0=阵型 1=风格 2..=12 首发 13..=19 替补）
    league_manage_cursor: usize,
    /// 球队管理界面已选中待交换的名单下标
    league_manage_pick: Option<u8>,
    /// 联赛存档槽文件路径（默认 3 个；`--league-save` 覆盖时为单槽）
    league_save_paths: Vec<PathBuf>,
    /// 各存档槽最近一次读取/写入的联赛状态（None = 空槽或损坏存档）
    league_slots: Vec<Option<LeagueState>>,
    /// 当前选中的存档槽（读写、新建联赛都落到该槽）
    league_slot: usize,
    /// 存档槽删除的二次确认状态（Some(slot) 表示该槽已按过一次 □）
    slot_delete_armed: Option<usize>,
    penalty_mode: bool,
    accum: f32,
    show_stats: bool,
    fps_started: Instant,
    fps_frames: u32,
    fps: f32,
    seed: u32,
    /// 是否处于 CPU vs CPU 自动比赛模式（终场后自动开下一场）
    auto_mode: bool,
    auto_restart_timer: f32,
    /// 用户是否显式指定/调整过难度（未指定时自动比赛默认使用 `Professional` 多流派）
    user_set_difficulty: bool,
    /// 已启动的自动比赛场次（用于跨 16 支球队轮换）
    auto_match_count: usize,
    /// 当前自动比赛倍速档位索引（对应 `AUTO_SPEED_STEPS`）
    auto_speed_idx: usize,
    /// 终场已停留的真实秒数（先展示活体庆祝/离场画面，再浮现统计卡）
    fulltime_elapsed: f32,
    /// 主界面连续无操作时长（秒）：达到 `TITLE_IDLE_AUTO_SECS` 自动进入自动比赛
    title_idle_secs: f32,
    /// 当前录像会话（None = 未在录）
    recorder: Option<Recorder>,
    /// F9 手动录像时的默认帧率 / 最大宽度
    rec_fps: u32,
    rec_max_width: u32,
    /// `--record-seconds`：到点自动停止录像并退出
    record_deadline: Option<Instant>,
    /// 停止录像后下一帧关闭窗口（等 AVI 索引写完）
    exit_after_record: bool,
    /// `--quit-after-match`：自动比赛首次终场统计停留数秒后退出
    quit_after_match: bool,
    /// `--seed`：首场比赛使用的指定种子（用后清空，后续场次按 LCG 递推）
    first_seed: Option<u32>,
    /// 当前确定性 `.kbrep` 回放器（None = 正常实时比赛）
    replay_player: Option<replay::ReplayPlayer>,
    /// 可选神经策略控制器（M2.4：`--ai-model` / `--ai-model-away`）
    neural: Option<NeuralHub>,
    /// 可选小场场景（`--scenario`）
    scenario: Option<ScenarioKind>,
}

/// 启动选项（由 CLI 归一化而来）。
struct RunOptions {
    show_stats: bool,
    auto_start: bool,
    record: Option<RecordOptions>,
    record_seconds: Option<f32>,
    quit_after_match: bool,
    match_mins: Option<f32>,
    seed: Option<u32>,
    difficulty: Option<Difficulty>,
    replay: Option<PathBuf>,
    neural: Option<NeuralHub>,
    scenario: Option<ScenarioKind>,
    auto_speed: Option<u32>,
    league: Option<String>,
    league_club: Option<usize>,
    league_screen: Option<String>,
    league_sim: Option<u32>,
    league_save: Option<PathBuf>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            show_stats: false,
            auto_start: false,
            record: None,
            record_seconds: None,
            quit_after_match: false,
            match_mins: None,
            seed: None,
            difficulty: None,
            replay: None,
            neural: None,
            scenario: None,
            auto_speed: None,
            league: None,
            league_club: None,
            league_screen: None,
            league_sim: None,
            league_save: None,
        }
    }
}

impl SoccerApp {
    fn new(cc: &eframe::CreationContext<'_>, run: RunOptions) -> Self {
        let mut gl = None;
        let mut gl_error = None;
        match cc.gl.as_ref() {
            Some(ctx) => match SoccerGl::new(ctx) {
                Ok(g) => gl = Some(Arc::new(g)),
                Err(e) => {
                    eprintln!("[soccer] GL 初始化失败: {e}");
                    gl_error = Some(e);
                }
            },
            None => gl_error = Some("当前后端没有可用的 OpenGL 上下文".to_string()),
        }
        let mut demo_cfg = MatchConfig::default();
        demo_cfg.home_team = 0;
        demo_cfg.away_team = 1;
        demo_cfg.ai_home = true;
        demo_cfg.time_of_day = TimeOfDay::Night;
        let mut neural = run.neural;
        if let Some(h) = &mut neural {
            h.configure_match(&mut demo_cfg, true);
            h.set_match_learning(false);
            h.reset();
        }
        let mut sim = MatchSim::new(demo_cfg, 200206);
        sim.title_demo = true;
        let mut setup_cfg = MatchConfig::default();
        if let Some(m) = run.match_mins {
            setup_cfg.match_mins_real = m;
        }
        if let Some(d) = run.difficulty {
            setup_cfg.difficulty = d;
        }
        let rec_features = run
            .record
            .as_ref()
            .map(|r| (r.fps, r.max_width))
            .unwrap_or((DEFAULT_RECORD_FPS, DEFAULT_RECORD_MAX_WIDTH));
        let auto_speed_idx = if let Some(spd) = run.auto_speed {
            AUTO_SPEED_STEPS
                .iter()
                .position(|&s| s == spd)
                .unwrap_or(DEFAULT_AUTO_SPEED_IDX)
        } else if run.record.is_some() || run.record_seconds.is_some() {
            0
        } else {
            DEFAULT_AUTO_SPEED_IDX
        };
        let save_paths = run.league_save.clone().map(|p| vec![p]).unwrap_or_else(default_league_save_paths);
        let slot_count = save_paths.len();
        let mut app = Self {
            gl,
            gl_error,
            input: InputHub::new(),
            audio: AudioOut::new(),
            sim,
            screen: ScreenState::Title,
            cursor: 0,
            setup_cfg,
            cup: None,
            in_cup_match: false,
            league: None,
            in_league_match: false,
            league_pick: 0,
            league_cursor: 0,
            league_toast: None,
            league_manage_cursor: 0,
            league_manage_pick: None,
            league_save_paths: save_paths,
            league_slots: vec![None; slot_count],
            league_slot: 0,
            slot_delete_armed: None,
            penalty_mode: false,
            accum: 0.0,
            show_stats: run.show_stats,
            fps_started: Instant::now(),
            fps_frames: 0,
            fps: 60.0,
            seed: 20020630,
            auto_mode: false,
            auto_restart_timer: 0.0,
            user_set_difficulty: run.difficulty.is_some(),
            auto_match_count: 0,
            auto_speed_idx,
            fulltime_elapsed: 0.0,
            title_idle_secs: 0.0,
            recorder: None,
            rec_fps: rec_features.0,
            rec_max_width: rec_features.1,
            record_deadline: None,
            exit_after_record: false,
            quit_after_match: run.quit_after_match,
            first_seed: run.seed,
            replay_player: None,
            neural: neural.take(),
            scenario: run.scenario,
        };
        // 联赛模式演示/冒烟入口：直接定位到联赛选择 / 俱乐部选择 / 联赛中心
        if let Some(raw) = &run.league {
            if let Some(li) = league_index_from_key(raw) {
                app.league_pick = li;
                let max_club = LEAGUES[li].club_count - 1;
                let club = run.league_club.unwrap_or(0).min(max_club);
                match run.league_screen.as_deref().unwrap_or("hub") {
                    "select" => {
                        app.screen = ScreenState::LeagueSelect;
                        app.cursor = li;
                    }
                    "clubs" => {
                        app.screen = ScreenState::LeagueClubSelect;
                        app.cursor = club;
                    }
                    screen_name => {
                        app.league = Some(LeagueState::new(li, club));
                        if let Some(n) = run.league_sim {
                            if let Some(st) = &mut app.league {
                                let mut seed = 20261223u32;
                                let mut done = 0u32;
                                for _ in 0..n {
                                    if st.is_finished() {
                                        break;
                                    }
                                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                                    if st.simulate_round(seed) > 0 {
                                        done += 1;
                                    }
                                }
                                app.league_toast = Some(if st.is_finished() {
                                    let champ = st.champion.unwrap_or(0);
                                    let ct = st.club_def(champ);
                                    format!("演示快进：模拟 {} 轮至赛季结束，冠军 {} {}（{} 分）", done, ct.code, ct.name_zh, st.table[champ].points)
                                } else {
                                    format!("演示快进：已模拟 {} 轮，当前第 {} 轮", done, st.round)
                                });
                            }
                        } else {
                            app.league_toast = Some(format!(
                                "已接手 {} · 从第 {} 轮开始 2026-27 赛季",
                                LEAGUES[li].name_zh, LEAGUES[li].first_round
                            ));
                        }
                        app.screen = match screen_name {
                            "stats" => ScreenState::LeagueStats,
                            "team" => ScreenState::LeagueTeam,
                            _ => ScreenState::LeagueHub,
                        };
                        app.cursor = 0;
                        app.league_cursor = 0;
                        app.league_manage_cursor = 0;
                        app.league_manage_pick = None;
                    }
                }
            }
        }
        // 单独预览存档槽界面（不需要 --league）：读取真实存档槽
        if run.league_screen.as_deref() == Some("slots") && run.league.is_none() {
            app.refresh_league_slots();
            app.cursor = app.league_slots.iter().position(|s| s.is_some()).unwrap_or(0);
            app.screen = ScreenState::LeagueSlots;
        }
        // 先启动录像再开自动比赛/回放，保证开场哨也在视频里
        if let Some(opts) = run.record {
            app.start_recording(opts, run.record_seconds);
        } else if let Some(secs) = run.record_seconds {
            // 只给了 --record-seconds 没给 --record：按默认路径自动录（方便一键拍短片）
            let mut opts = RecordOptions::new(record::default_record_path());
            opts.fps = app.rec_fps;
            opts.max_width = app.rec_max_width;
            app.start_recording(opts, Some(secs));
        }
        if let Some(path) = run.replay {
            match replay::ReplayData::load(&path) {
                Ok(data) => {
                    let (rsim, rp) = replay::ReplayPlayer::new(data, false);
                    app.sim = rsim;
                    app.sim.title_demo = false;
                    app.sim
                        .push_banner("REPLAY", "确定性录像回放", [120, 220, 255], 2.0);
                    app.replay_player = Some(rp);
                    app.screen = ScreenState::InMatch;
                    app.auto_mode = false;
                    app.auto_restart_timer = 0.0;
                }
                Err(e) => {
                    eprintln!("[soccer] 加载 .kbrep 录像失败 ({}): {e}", path.display());
                }
            }
        } else if run.auto_start {
            app.launch_auto_match();
        }
        app
    }

    /// 开始本地录像（MJPEG AVI）。`seconds` 给出时到点自动停录并退出。
    fn start_recording(&mut self, opts: RecordOptions, seconds: Option<f32>) {
        let shown = opts.path.display().to_string();
        let (fps, width) = (opts.fps, opts.max_width);
        match Recorder::start(opts) {
            Ok(rec) => {
                let width_note = if width == 0 {
                    "原生分辨率".to_string()
                } else {
                    format!("最大宽 {width}px")
                };
                eprintln!("[soccer] 开始录像 → {shown}（{fps} fps，{width_note}）");
                self.recorder = Some(rec);
                self.record_deadline = seconds.map(|s| Instant::now() + Duration::from_secs_f32(s.max(0.1)));
                self.exit_after_record = false;
            }
            Err(e) => {
                eprintln!("[soccer] 录像启动失败: {e}");
                self.record_deadline = None;
            }
        }
    }

    /// 停止录像并等待编码线程写完 AVI 索引（幂等）。
    fn stop_recording(&mut self) {
        self.record_deadline = None;
        if let Some(mut rec) = self.recorder.take() {
            if let Some(sum) = rec.stop() {
                eprintln!("[soccer] 录像已保存: {}", sum.human());
            }
        }
    }

    fn toggle_recording(&mut self) {
        if self.recorder.is_some() {
            self.stop_recording();
        } else {
            let mut opts = RecordOptions::new(record::default_record_path());
            opts.fps = self.rec_fps;
            opts.max_width = self.rec_max_width;
            self.start_recording(opts, None);
        }
    }

    /// 启动一场 CPU vs CPU 自动比赛（首场沿用设置球队，后续跨 16 队轮换；未显式改难度时默认职业级多流派）。
    fn launch_auto_match(&mut self) {
        let mut cfg = self.setup_cfg;
        if !self.user_set_difficulty {
            cfg.difficulty = Difficulty::Professional;
        }
        if self.auto_match_count > 0 {
            let n = self.auto_match_count;
            cfg.home_team = (n * 3 + 1) % TEAMS.len();
            cfg.away_team = (n * 5 + 2) % TEAMS.len();
            if cfg.home_team == cfg.away_team {
                cfg.away_team = (cfg.away_team + 1) % TEAMS.len();
            }
            cfg.home_formation = TEAMS[cfg.home_team].default_formation;
            cfg.away_formation = TEAMS[cfg.away_team].default_formation;
        }
        self.auto_match_count = self.auto_match_count.wrapping_add(1);
        self.launch_auto_with(cfg);
    }

    #[inline]
    fn current_auto_speed(&self) -> u32 {
        if self.auto_mode {
            AUTO_SPEED_STEPS[self.auto_speed_idx]
        } else {
            1
        }
    }

    fn launch_auto_with(&mut self, mut cfg: MatchConfig) {
        cfg.ai_home = true;
        cfg.auto_play = true;
        cfg.practice_mode = false;
        cfg.penalty_shootout_only = false;
        cfg.skip_replays = AUTO_SPEED_STEPS[self.auto_speed_idx] >= 4;
        if let Some(h) = &mut self.neural {
            h.configure_match(&mut cfg, true);
            h.set_match_learning(true);
            h.reset();
        }
        let seed = match self.first_seed.take() {
            Some(s) => s,
            None => self.next_seed(),
        };
        self.sim = MatchSim::new(cfg, seed);
        apply_client_scenario(&mut self.sim, self.scenario);
        self.sim.title_demo = false;
        self.screen = ScreenState::InMatch;
        self.cursor = 0;
        self.in_cup_match = false;
        self.in_league_match = false;
        self.auto_mode = true;
        self.auto_restart_timer = 0.0;
        self.fulltime_elapsed = 0.0;
        self.title_idle_secs = 0.0;
        self.audio.play(Sfx::WhistleShort);
    }

    fn next_seed(&mut self) -> u32 {
        self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
        self.seed
    }

    fn start_title_demo(&mut self) {
        if let Some(h) = &mut self.neural {
            h.trigger_match_learning(&self.sim);
        }
        let mut cfg = MatchConfig::default();
        cfg.home_team = 0;
        cfg.away_team = 1;
        cfg.ai_home = true;
        if let Some(h) = &mut self.neural {
            h.configure_match(&mut cfg, true);
            h.set_match_learning(false);
            h.reset();
        }
        let seed = self.next_seed();
        self.sim = MatchSim::new(cfg, seed);
        self.sim.title_demo = true;
        self.screen = ScreenState::Title;
        self.cursor = 0;
        self.in_cup_match = false;
        self.in_league_match = false;
        self.league = None;
        self.league_toast = None;
        self.league_cursor = 0;
        self.league_manage_cursor = 0;
        self.league_manage_pick = None;
        self.auto_mode = false;
        self.auto_restart_timer = 0.0;
        self.fulltime_elapsed = 0.0;
        self.title_idle_secs = 0.0;
        self.replay_player = None;
    }

    fn launch_match(&mut self, mut cfg: MatchConfig) {
        if cfg.auto_play {
            self.launch_auto_with(cfg);
            return;
        }
        cfg.ai_home = false;
        cfg.practice_mode = false;
        self.in_cup_match = false;
        self.in_league_match = false;
        if let Some(h) = &mut self.neural {
            h.configure_match(&mut cfg, false);
            h.set_match_learning(true);
            h.reset();
        }
        let seed = self.next_seed();
        self.sim = MatchSim::new(cfg, seed);
        apply_client_scenario(&mut self.sim, self.scenario);
        self.sim.title_demo = false;
        self.screen = ScreenState::InMatch;
        self.cursor = 0;
        self.auto_mode = false;
        self.auto_restart_timer = 0.0;
        self.audio.play(Sfx::WhistleShort);
    }

    fn launch_practice(&mut self) {
        let mut cfg = self.setup_cfg;
        cfg.ai_home = false;
        cfg.practice_mode = true;
        cfg.penalty_shootout_only = false;
        cfg.offside_enabled = false;
        let seed = self.next_seed();
        self.sim = MatchSim::new(cfg, seed);
        self.sim.title_demo = false;
        self.in_cup_match = false;
        self.in_league_match = false;
        self.screen = ScreenState::InMatch;
        self.cursor = 0;
        self.auto_mode = false;
        self.auto_restart_timer = 0.0;
        self.audio.play(Sfx::MenuConfirm);
    }

    /// 从磁盘重新读取全部存档槽；损坏/版本不符的槽位按空槽处理（仅打印日志），不覆盖磁盘文件。
    fn refresh_league_slots(&mut self) {
        for i in 0..self.league_save_paths.len() {
            let path = self.league_save_paths[i].clone();
            self.league_slots[i] = if path.is_file() {
                match LeagueState::load_from_path(&path) {
                    Ok(st) => Some(st),
                    Err(e) => {
                        eprintln!("[soccer] 联赛存档槽 {} 无效，已忽略 ({}): {e}", i + 1, path.display());
                        None
                    }
                }
            } else {
                None
            };
        }
    }

    /// 将当前联赛状态自动写入当前存档槽并同步内存槽位；失败只记录日志并返回 false。
    fn persist_league_save(&mut self) -> bool {
        let Some(st) = self.league.clone() else { return false };
        if self.league_save_paths.is_empty() {
            return false;
        }
        let slot = self.league_slot.min(self.league_save_paths.len() - 1);
        let path = &self.league_save_paths[slot];
        match st.save_to_path(path) {
            Ok(()) => {
                if slot < self.league_slots.len() {
                    self.league_slots[slot] = Some(st);
                }
                true
            }
            Err(e) => {
                eprintln!("[soccer] 联赛存档写入失败 ({}): {e}", path.display());
                false
            }
        }
    }

    /// 联赛模式：结束当前赛季并开启下一赛季（同级别联赛、积分清零、生成新的双循环赛程）。
    fn start_next_league_season(&mut self) {
        let next = match &self.league {
            Some(st) => st.next_season(),
            None => None,
        };
        let Some(next) = next else { return };
        let label = next.season_label();
        let club_name = next.club_def(next.player_club).name_zh.to_string();
        let rounds = next.def().total_rounds;
        self.league = Some(next);
        self.league_cursor = 0;
        let mut toast = format!(
            "{} 赛季开始 · {} · {} 队双循环 {} 轮（积分/射手榜清零）",
            label,
            club_name,
            self.league.as_ref().map(|s| s.club_count()).unwrap_or(0),
            rounds
        );
        if self.persist_league_save() {
            toast.push_str(" · 已自动保存");
        }
        self.league_toast = Some(toast);
        self.audio.play(Sfx::WhistleShort);
    }

    /// 联赛模式：进入球队管理界面（阵型 / 首发 / 替补 / 技战术风格）。
    fn open_league_team_manage(&mut self) {
        self.league_manage_cursor = 0;
        self.league_manage_pick = None;
        self.league_toast = None;
        self.screen = ScreenState::LeagueTeam;
    }

    /// 联赛模式：开始玩家本轮的真实比赛。
    /// 玩家始终作为模拟主队（`cfg.home_team`）操控；录入结果时 `LeagueState::record_player_result` 会按真实主客场自动换算。
    fn start_league_round_match(&mut self) {
        let (setup, away_style, away_formation, home_team, away_team, def) = {
            let Some(st) = &self.league else { return; };
            let Some((opp, _is_home)) = st.player_next_opponent() else { return; };
            (
                st.setup.clone(),
                football_core::team_manage::TeamStyle::from_seed(
                    football_core::league::club_seed(st.league, opp).style,
                ),
                st.club_def(opp).default_formation,
                st.player_team_id(),
                st.club_team_id(opp),
                st.club_def(st.player_club),
            )
        };
        let mut cfg = self.setup_cfg;
        cfg.home_team = home_team;
        cfg.away_team = away_team;
        // 球队管理：玩家阵型 + 首发 11 人覆盖（客队沿用俱乐部默认阵型/名单）
        cfg.home_formation = setup.formation;
        cfg.away_formation = away_formation;
        cfg.home_lineup = Some(setup.starter_templates(def));
        cfg.away_lineup = None;
        // 联赛允许平局：关闭加时与点球
        cfg.extra_time_enabled = false;
        cfg.penalties_enabled = false;
        cfg.penalty_shootout_only = false;
        cfg.practice_mode = false;
        cfg.auto_play = false;
        self.league_toast = None;
        self.launch_match(cfg);
        // 赛前战术：玩家按球队管理风格预设心态/四滑块，客队按其现实流派预设
        let (ment, sliders) = setup.style.tactics();
        self.sim.apply_pre_match_tactics(0, ment, sliders);
        let (m2, s2) = away_style.tactics();
        self.sim.apply_pre_match_tactics(1, m2, s2);
        self.in_league_match = true;
    }

    /// 联赛模式：CPU 完整模拟当前轮次（含玩家球队），更新积分榜并推进到下一轮。
    fn simulate_league_round(&mut self) {
        let seed = self.next_seed();
        let Some(st) = &mut self.league else { return; };
        let round = st.round;
        let simulated = st.simulate_round(seed);
        if simulated == 0 {
            return;
        }
        let finished = st.is_finished();
        let summary = if finished {
            let champ = st.champion.unwrap_or(st.player_club);
            let ct = st.club_def(champ);
            let mut txt = format!("第 {} 轮已模拟 · 赛季结束，冠军：{} {}（{} 分）", round, ct.code, ct.name_zh, st.table[champ].points);
            let (boot, playmaker) = st.season_awards();
            if let Some(b) = boot {
                txt.push_str(&format!(" · 金靴 {}（{}球）", b.name, b.goals));
            }
            if let Some(a) = playmaker {
                txt.push_str(&format!(" · 助攻王 {}（{}助）", a.name, a.assists));
            }
            txt
        } else {
            format!(
                "第 {} 轮已全部模拟（{} 场），积分榜已更新 · 下一轮：第 {} 轮",
                round,
                st.def().club_count / 2,
                st.round
            )
        };
        let mut summary = summary;
        if self.persist_league_save() {
            summary.push_str(" · 已自动保存");
        }
        self.league_toast = Some(summary);
        self.league_cursor = 0;
        self.audio.play(Sfx::WhistleShort);
    }

    /// 联赛模式：玩家实踢比赛终场，录入比分 + 模拟同轮其余比赛，回到联赛中心。
    fn settle_league_match(&mut self) {
        let pg = self.sim.score[0].min(9) as u8;
        let og = self.sim.score[1].min(9) as u8;
        let home_name = format!("{} {}", self.sim.home_def().code, self.sim.home_def().name_zh);
        let away_name = format!("{} {}", self.sim.away_def().code, self.sim.away_def().name_zh);
        let seed = self.next_seed();
        self.in_league_match = false;
        let Some(st) = &mut self.league else {
            self.screen = ScreenState::Title;
            return;
        };
        let round = st.round;
        // 把 MatchSim 的真实进球事件（含对手进球、乌龙球标记）交给联赛引擎记入射手榜/助攻榜
        let goal_events: Vec<RealGoalEvent> = self
            .sim
            .goals
            .iter()
            .map(|g| RealGoalEvent {
                team: g.team as u8,
                scorer_name: g.scorer_name,
                scorer_num: g.scorer_num,
                own_goal: g.is_own_goal,
            })
            .collect();
        let ok = st.record_player_result_with_events(pg, og, &goal_events, seed);
        let finished = st.is_finished();
        if ok {
            eprintln!(
                "[soccer] 联赛 {} 第 {} 轮结算: {} {} - {} {} · 下一轮 {} · 玩家当前第 {} 名",
                st.def().name_zh,
                round,
                home_name,
                pg,
                og,
                away_name,
                st.round,
                st.player_rank()
            );
        }
        self.league_toast = Some(if ok {
            if finished {
                let champ = st.champion.unwrap_or(st.player_club);
                let ct = st.club_def(champ);
                let mut txt = format!(
                    "第 {} 轮：{} {} - {} {} · 赛季结束，冠军：{} {}（{} 分）",
                    round, home_name, pg, og, away_name, ct.code, ct.name_zh, st.table[champ].points
                );
                let (boot, playmaker) = st.season_awards();
                if let Some(b) = boot {
                    txt.push_str(&format!(" · 金靴 {}（{}球）", b.name, b.goals));
                }
                if let Some(a) = playmaker {
                    txt.push_str(&format!(" · 助攻王 {}（{}助）", a.name, a.assists));
                }
                txt
            } else {
                format!(
                    "第 {} 轮：{} {} - {} {} · 同轮其余比赛已模拟，积分榜已更新",
                    round, home_name, pg, og, away_name
                )
            }
        } else {
            "本轮无你的比赛".to_string()
        });
        if ok {
            let mut t = self.league_toast.take().unwrap_or_default();
            if self.persist_league_save() {
                t.push_str(" · 已自动保存");
            }
            self.league_toast = Some(t);
        }
        self.league_cursor = 0;
        self.screen = ScreenState::LeagueHub;
    }

    fn handle_menus(&mut self, inp: &FrameInput, ctx: &egui::Context) {
        let (dx, dy) = inp.menu_dir;
        let confirm = inp.pass.pressed || inp.start.pressed;
        let back = inp.long_pass.pressed;

        match self.screen {
            ScreenState::Title => {
                if dy != 0 {
                    self.cursor = (self.cursor as i32 + dy as i32).rem_euclid(8) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if confirm {
                    self.audio.play(Sfx::MenuConfirm);
                    match self.cursor {
                        0 => {
                            self.penalty_mode = false;
                            self.setup_cfg.penalty_shootout_only = false;
                            self.screen = ScreenState::ExhibitionSetup;
                            self.cursor = 0;
                        }
                        1 => {
                            // 联赛模式：先进入存档槽界面（读取已有联赛 / 在空槽开启新联赛）
                            self.league = None;
                            self.in_league_match = false;
                            self.league_cursor = 0;
                            self.slot_delete_armed = None;
                            self.refresh_league_slots();
                            self.cursor = self.league_slots.iter().position(|s| s.is_some()).unwrap_or(0);
                            self.league_toast = None;
                            self.screen = ScreenState::LeagueSlots;
                        }
                        2 => {
                            self.screen = ScreenState::CupSelect;
                            self.cursor = 11; // 默认高亮中国队
                        }
                        3 => {
                            self.penalty_mode = true;
                            self.setup_cfg.penalty_shootout_only = true;
                            self.screen = ScreenState::PenaltySetup;
                            self.cursor = 0;
                        }
                        4 => self.launch_auto_match(),
                        5 => self.launch_practice(),
                        6 => self.screen = ScreenState::ControlsHelp,
                        _ => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                    }
                }
                if inp.exit {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
            ScreenState::ExhibitionSetup | ScreenState::PenaltySetup => {
                let row_count = if self.penalty_mode { 5 } else { 9 };
                if dy != 0 {
                    self.cursor = (self.cursor as i32 + dy as i32).rem_euclid(row_count as i32) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if dx != 0 {
                    self.audio.play(Sfx::MenuMove);
                    if self.penalty_mode {
                        match self.cursor {
                            0 => {
                                self.setup_cfg.home_team = (self.setup_cfg.home_team as i32 + dx as i32).rem_euclid(TEAMS.len() as i32) as usize;
                                self.setup_cfg.home_formation = TEAMS[self.setup_cfg.home_team].default_formation;
                            }
                            1 => {
                                self.setup_cfg.away_team = (self.setup_cfg.away_team as i32 + dx as i32).rem_euclid(TEAMS.len() as i32) as usize;
                                self.setup_cfg.away_formation = TEAMS[self.setup_cfg.away_team].default_formation;
                            }
                            2 => {
                                self.setup_cfg.difficulty = self.setup_cfg.difficulty.next();
                                self.user_set_difficulty = true;
                            }
                            3 => self.setup_cfg.time_of_day = self.setup_cfg.time_of_day.next(),
                            _ => {}
                        }
                    } else {
                        match self.cursor {
                            0 => {
                                self.setup_cfg.home_team = (self.setup_cfg.home_team as i32 + dx as i32).rem_euclid(TEAMS.len() as i32) as usize;
                                self.setup_cfg.home_formation = TEAMS[self.setup_cfg.home_team].default_formation;
                            }
                            1 => {
                                self.setup_cfg.away_team = (self.setup_cfg.away_team as i32 + dx as i32).rem_euclid(TEAMS.len() as i32) as usize;
                                self.setup_cfg.away_formation = TEAMS[self.setup_cfg.away_team].default_formation;
                            }
                            2 => self.setup_cfg.home_formation = self.setup_cfg.home_formation.next(),
                            3 => {
                                self.setup_cfg.pass_mode = if dx > 0 {
                                    self.setup_cfg.pass_mode.next()
                                } else {
                                    self.setup_cfg.pass_mode.prev()
                                };
                            }
                            4 => {
                                self.setup_cfg.difficulty = self.setup_cfg.difficulty.next();
                                self.user_set_difficulty = true;
                            }
                            5 => {
                                let opts = [3.0f32, 4.0, 6.0, 10.0];
                                let cur = opts.iter().position(|&v| (v - self.setup_cfg.match_mins_real).abs() < 0.1).unwrap_or(1);
                                let next = (cur as i32 + dx as i32).rem_euclid(opts.len() as i32) as usize;
                                self.setup_cfg.match_mins_real = opts[next];
                            }
                            6 => self.setup_cfg.time_of_day = self.setup_cfg.time_of_day.next(),
                            7 => self.setup_cfg.offside_enabled = !self.setup_cfg.offside_enabled,
                            _ => {}
                        }
                    }
                }
                if confirm {
                    self.audio.play(Sfx::MenuConfirm);
                    self.in_cup_match = false;
                    self.launch_match(self.setup_cfg);
                }
                if back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.screen = ScreenState::Title;
                    self.cursor = 0;
                }
            }
            ScreenState::CupSelect => {
                let n = TEAMS.len() as i32;
                if dx != 0 {
                    self.cursor = (self.cursor as i32 + dx as i32).rem_euclid(n) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if dy != 0 {
                    self.cursor = (self.cursor as i32 + dy as i32 * 4).rem_euclid(n) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if confirm {
                    self.audio.play(Sfx::MenuConfirm);
                    let seed = self.next_seed();
                    self.cup = Some(CupState::new(self.cursor, seed));
                    self.screen = ScreenState::CupBracket;
                }
                if back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.screen = ScreenState::Title;
                    self.cursor = 1;
                }
            }
            ScreenState::CupBracket => {
                if confirm {
                    if let Some(cup) = &self.cup {
                        if let Some(opp) = cup.next_player_opponent() {
                            let mut cfg = self.setup_cfg;
                            cfg.home_team = cup.player_team;
                            cfg.away_team = opp;
                            cfg.home_formation = TEAMS[cfg.home_team].default_formation;
                            cfg.away_formation = TEAMS[cfg.away_team].default_formation;
                            cfg.extra_time_enabled = true;
                            cfg.penalties_enabled = true;
                            cfg.penalty_shootout_only = false;
                            self.in_cup_match = true;
                            self.audio.play(Sfx::MenuConfirm);
                            self.launch_match(cfg);
                        } else {
                            self.cup = None;
                            self.screen = ScreenState::Title;
                        }
                    }
                }
                if back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.cup = None;
                    self.screen = ScreenState::Title;
                }
            }
            ScreenState::LeagueSlots => {
                let n = self.league_slots.len().max(1) as i32;
                if dy != 0 {
                    self.cursor = (self.cursor as i32 + dy as i32).rem_euclid(n) as usize;
                    self.slot_delete_armed = None;
                    self.audio.play(Sfx::MenuMove);
                }
                if inp.shoot.pressed {
                    // □：删除当前选中槽位的存档（需在同一槽位连续按两次确认）
                    let slot = self.cursor.min(self.league_slots.len().saturating_sub(1));
                    if self.league_slots.get(slot).map(|s| s.is_some()).unwrap_or(false) {
                        if self.slot_delete_armed == Some(slot) {
                            let path = self.league_save_paths[slot].clone();
                            match std::fs::remove_file(&path) {
                                Ok(()) => {
                                    self.league_slots[slot] = None;
                                    self.slot_delete_armed = None;
                                    self.audio.play(Sfx::MenuBack);
                                    self.league_toast = Some(format!(
                                        "已删除存档槽 {}（{}）",
                                        slot + 1,
                                        path.file_name().and_then(|s| s.to_str()).unwrap_or("")
                                    ));
                                }
                                Err(e) => {
                                    self.slot_delete_armed = None;
                                    self.league_toast = Some(format!("删除存档槽 {} 失败：{e}", slot + 1));
                                }
                            }
                        } else {
                            self.slot_delete_armed = Some(slot);
                            self.audio.play(Sfx::MenuMove);
                            self.league_toast = Some(format!("再次按 □ 确认删除存档槽 {}（不可撤销）", slot + 1));
                        }
                    }
                }
                if confirm {
                    let slot = self.cursor.min(self.league_slots.len().saturating_sub(1));
                    self.slot_delete_armed = None;
                    self.league_slot = slot;
                    if let Some(st) = self.league_slots.get(slot).cloned().flatten() {
                        self.audio.play(Sfx::MenuConfirm);
                        self.league_pick = st.league;
                        let state_txt = if st.is_finished() {
                            format!("{} 赛季已结束", st.season_label())
                        } else {
                            format!("{} · 第 {} 轮", st.season_label(), st.round)
                        };
                        self.league_toast = Some(format!(
                            "已读取存档槽 {}：{} · {} · {}",
                            slot + 1,
                            st.def().name_zh,
                            st.club_def(st.player_club).name_zh,
                            state_txt
                        ));
                        self.league_cursor = 0;
                        self.league = Some(st);
                        self.screen = ScreenState::LeagueHub;
                        self.cursor = 0;
                    } else {
                        // 空槽：进入联赛选择，新建的联赛会保存到该槽
                        self.audio.play(Sfx::MenuConfirm);
                        self.league_toast = None;
                        self.screen = ScreenState::LeagueSelect;
                        self.cursor = 0;
                    }
                }
                if back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.league_toast = None;
                    self.screen = ScreenState::Title;
                    self.cursor = 1;
                }
            }
            ScreenState::LeagueSelect => {
                let n = LEAGUES.len() as i32;
                if dx != 0 || dy != 0 {
                    let delta = if dx != 0 { dx as i32 } else { dy as i32 };
                    self.cursor = (self.cursor as i32 + delta).rem_euclid(n) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if confirm {
                    self.audio.play(Sfx::MenuConfirm);
                    self.league_pick = self.cursor;
                    self.screen = ScreenState::LeagueClubSelect;
                    self.cursor = 0;
                }
                if back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.screen = ScreenState::LeagueSlots;
                    self.cursor = self.league_slot;
                    self.league_toast = None;
                }
            }
            ScreenState::LeagueClubSelect => {
                let li = self.league_pick.min(LEAGUES.len() - 1);
                let n = LEAGUES[li].club_count as i32;
                let cols = 4i32;
                if dx != 0 {
                    self.cursor = (self.cursor as i32 + dx as i32).rem_euclid(n) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if dy != 0 {
                    // 4 列网格上下移动：按列循环，末行不满时跳到同列上一个有效行
                    let nn = n as usize;
                    let rows = (nn + cols as usize - 1) / cols as usize;
                    let col = self.cursor % cols as usize;
                    let mut row = self.cursor / cols as usize;
                    for _ in 0..rows {
                        row = (row as i32 + dy as i32).rem_euclid(rows as i32) as usize;
                        let idx = row * cols as usize + col;
                        if idx < nn {
                            self.cursor = idx;
                            break;
                        }
                    }
                    self.audio.play(Sfx::MenuMove);
                }
                if confirm {
                    self.audio.play(Sfx::MenuConfirm);
                    let seed = self.next_seed();
                    let _ = seed;
                    self.league = Some(LeagueState::new(li, self.cursor));
                    self.league_cursor = 0;
                    let mut toast = format!("已接手 {} · 从第 {} 轮开始 2026-27 赛季", LEAGUES[li].name_zh, LEAGUES[li].first_round);
                    if self.persist_league_save() {
                        toast.push_str(&format!(" · 已自动保存至存档槽 {}", self.league_slot + 1));
                    }
                    self.league_toast = Some(toast);
                    self.screen = ScreenState::LeagueHub;
                    self.cursor = 0;
                }
                if back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.screen = ScreenState::LeagueSelect;
                    self.cursor = li;
                }
            }
            ScreenState::LeagueHub => {
                // 进行中 5 项：[开始本轮比赛, 模拟本轮, 球队管理, 数据榜, 返回主菜单]
                // 赛季结束 4 项：[查看数据榜/赛季奖项, 开启下一赛季, 球队管理, 返回主菜单]
                let menu_len = self.league.as_ref().map(|st| if st.is_finished() { 4 } else { 5 }).unwrap_or(4);
                if dy != 0 {
                    self.league_cursor = (self.league_cursor as i32 + dy as i32).rem_euclid(menu_len as i32) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if confirm {
                    let finished = self.league.as_ref().map(|st| st.is_finished()).unwrap_or(true);
                    let idx = self.league_cursor;
                    if finished {
                        match idx {
                            0 => {
                                self.audio.play(Sfx::MenuConfirm);
                                self.screen = ScreenState::LeagueStats;
                            }
                            1 => {
                                self.audio.play(Sfx::MenuConfirm);
                                self.start_next_league_season();
                            }
                            2 => {
                                self.audio.play(Sfx::MenuConfirm);
                                self.open_league_team_manage();
                            }
                            _ => {
                                self.audio.play(Sfx::MenuBack);
                                self.start_title_demo();
                                self.cursor = 1;
                            }
                        }
                    } else {
                        match idx {
                            0 => {
                                let has_fixture = self.league.as_ref().and_then(|st| st.player_next_opponent()).is_some();
                                if has_fixture {
                                    self.audio.play(Sfx::MenuConfirm);
                                    self.start_league_round_match();
                                } else {
                                    self.audio.play(Sfx::MenuConfirm);
                                    self.simulate_league_round();
                                }
                            }
                            1 => {
                                self.audio.play(Sfx::MenuConfirm);
                                self.simulate_league_round();
                            }
                            2 => {
                                self.audio.play(Sfx::MenuConfirm);
                                self.open_league_team_manage();
                            }
                            3 => {
                                self.audio.play(Sfx::MenuConfirm);
                                self.screen = ScreenState::LeagueStats;
                            }
                            _ => {
                                self.audio.play(Sfx::MenuBack);
                                self.start_title_demo();
                                self.cursor = 1;
                            }
                        }
                    }
                }
                if back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.start_title_demo();
                    self.cursor = 1;
                }
            }
            ScreenState::LeagueStats => {
                if confirm || back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    let finished = self.league.as_ref().map(|st| st.is_finished()).unwrap_or(false);
                    self.league_cursor = if finished { 0 } else { 3 };
                    self.screen = ScreenState::LeagueHub;
                }
            }
            ScreenState::LeagueTeam => {
                let rows = league_ui::TEAM_ROWS as i32;
                if dy != 0 {
                    self.league_manage_cursor =
                        (self.league_manage_cursor as i32 + dy as i32).rem_euclid(rows) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if dx != 0 {
                    let dir = dx;
                    let cur = self.league_manage_cursor;
                    let mut changed = false;
                    if let Some(st) = self.league.as_mut() {
                        let def = st.club_def(st.player_club);
                        match cur {
                            0 => {
                                let f = if dir > 0 { st.setup.formation.next() } else { st.setup.formation.prev() };
                                st.setup.set_formation(def, f);
                                changed = true;
                            }
                            1 => {
                                st.setup.style = if dir > 0 { st.setup.style.next() } else { st.setup.style.prev() };
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                    if changed {
                        self.audio.play(Sfx::MenuMove);
                        self.league_manage_pick = None;
                        self.persist_league_save();
                    }
                }
                if confirm {
                    let cur = self.league_manage_cursor;
                    let mut sfx = None;
                    let mut save = false;
                    match cur {
                        0 => {
                            if let Some(st) = self.league.as_mut() {
                                let def = st.club_def(st.player_club);
                                let f = st.setup.formation.next();
                                st.setup.set_formation(def, f);
                                sfx = Some(Sfx::MenuMove);
                                save = true;
                            }
                            self.league_manage_pick = None;
                        }
                        1 => {
                            if let Some(st) = self.league.as_mut() {
                                st.setup.style = st.setup.style.next();
                                sfx = Some(Sfx::MenuMove);
                                save = true;
                            }
                            self.league_manage_pick = None;
                        }
                        _ => {
                            if let Some(st) = self.league.as_mut() {
                                if let Some(target) = league_ui::team_row_squad_idx(st, cur) {
                                    if let Some(p) = self.league_manage_pick {
                                        if p == target {
                                            self.league_manage_pick = None;
                                            sfx = Some(Sfx::MenuBack);
                                        } else if st.setup.swap_indices(p, target) {
                                            self.league_manage_pick = None;
                                            sfx = Some(Sfx::MenuConfirm);
                                            save = true;
                                        } else {
                                            self.league_manage_pick = None;
                                            sfx = Some(Sfx::MenuBack);
                                        }
                                    } else {
                                        self.league_manage_pick = Some(target);
                                        sfx = Some(Sfx::MenuMove);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(snd) = sfx {
                        self.audio.play(snd);
                    }
                    if save {
                        self.persist_league_save();
                    }
                }
                if back || inp.exit {
                    if self.league_manage_pick.is_some() {
                        self.league_manage_pick = None;
                        self.audio.play(Sfx::MenuBack);
                    } else {
                        self.audio.play(Sfx::MenuBack);
                        let finished = self.league.as_ref().map(|st| st.is_finished()).unwrap_or(false);
                        if let Some(st) = &self.league {
                            let def = st.club_def(st.player_club);
                            let (atk, dfs) = st.setup.effective_ratings(def);
                            self.league_toast = Some(format!(
                                "球队管理已保存：阵型 {} · {} · 首发战力 攻 {:.0} / 防 {:.0}",
                                st.setup.formation.label(),
                                st.setup.style.label_zh(),
                                atk,
                                dfs
                            ));
                        }
                        self.league_cursor = 2;
                        let _ = finished;
                        self.screen = ScreenState::LeagueHub;
                    }
                }
            }
            ScreenState::ControlsHelp => {
                if confirm || back || inp.exit {
                    self.audio.play(Sfx::MenuBack);
                    self.screen = ScreenState::Title;
                }
            }
            ScreenState::PauseOverlay => {
                let is_practice = self.sim.cfg.practice_mode;
                let row_count = if is_practice { 6 } else { 12 };
                if dy != 0 {
                    self.cursor = (self.cursor as i32 + dy as i32).rem_euclid(row_count) as usize;
                    self.audio.play(Sfx::MenuMove);
                }
                if !is_practice && dx != 0 && (4..=7).contains(&self.cursor) {
                    self.sim.cmd_state.sliders[0].adjust_clamped(self.cursor - 4, dx);
                    self.audio.play(Sfx::MenuMove);
                }
                if confirm {
                    self.audio.play(Sfx::MenuConfirm);
                    if is_practice {
                        match self.cursor {
                            0 => self.screen = ScreenState::InMatch,
                            1 => {
                                let nd = self.sim.practice_drill.next();
                                self.sim.setup_practice_drill(nd);
                            }
                            2 => {
                                let np = self.sim.cfg.pass_mode.next();
                                self.sim.cfg.pass_mode = np;
                                self.setup_cfg.pass_mode = np;
                            }
                            3 => {
                                self.sim.setup_practice_drill(self.sim.practice_drill);
                                self.screen = ScreenState::InMatch;
                            }
                            4 => self.sim.camera.mode = self.sim.camera.mode.next(),
                            _ => self.start_title_demo(),
                        }
                    } else {
                        match self.cursor {
                            0 => self.screen = ScreenState::InMatch,
                            1 => {
                                let np = self.sim.cfg.pass_mode.next();
                                self.sim.cfg.pass_mode = np;
                                self.setup_cfg.pass_mode = np;
                            }
                            2 => {
                                let nf = self.sim.cfg.home_formation.next();
                                self.sim.apply_formation(0, nf);
                            }
                            3 => {
                                self.sim.home_mentality = self.sim.home_mentality.cycle();
                                self.sim.cmd_state.sliders[0] =
                                    football_core::command::TacticalSliders::from_mentality(
                                        self.sim.home_mentality,
                                    );
                            }
                            4..=7 => {
                                self.sim.cmd_state.sliders[0].cycle_step(self.cursor - 4, 1);
                            }
                            8 => self.sim.camera.mode = self.sim.camera.mode.next(),
                            9 => self.screen = ScreenState::MatchStatsOverlay,
                            10 => self.launch_match(self.sim.cfg),
                            _ => self.start_title_demo(),
                        }
                    }
                }
                if back || inp.exit {
                    self.screen = ScreenState::InMatch;
                }
            }
            ScreenState::MatchStatsOverlay => {
                if confirm || back || inp.exit {
                    self.screen = if self.sim.phase == MatchPhase::FullTime {
                        if self.in_cup_match {
                            ScreenState::CupBracket
                        } else {
                            ScreenState::Title
                        }
                    } else {
                        ScreenState::PauseOverlay
                    };
                    if self.sim.phase == MatchPhase::FullTime && !self.in_cup_match {
                        self.start_title_demo();
                    }
                }
            }
            ScreenState::InMatch => {}
        }
    }
}

/// 主界面空闲计时：`activity` 为真（任意按键/方向）立即清零；否则累计 `dt`，
/// 达到 `TITLE_IDLE_AUTO_SECS` 时返回触发信号并把计时归零（避免连续触发）。
fn tick_title_idle(idle_secs: f32, activity: bool, dt: f32) -> (f32, bool) {
    if activity {
        (0.0, false)
    } else {
        let t = idle_secs + dt.max(0.0);
        if t >= TITLE_IDLE_AUTO_SECS {
            (0.0, true)
        } else {
            (t, false)
        }
    }
}

impl eframe::App for SoccerApp {
    /// 窗口关闭 / `--record-seconds` 到点 / `--quit-after-match` 退出时都要收尾录像（写 AVI 索引）。
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_recording();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let raw_dt = ctx.input(|i| i.stable_dt.clamp(0.001, 0.05));
        self.fps_frames += 1;
        let el = self.fps_started.elapsed().as_secs_f32();
        if el >= 0.8 {
            self.fps = self.fps_frames as f32 / el;
            self.fps_frames = 0;
            self.fps_started = Instant::now();
        }

        let inp = self.input.poll(&ctx, raw_dt);
        if inp.toggle_stats {
            self.show_stats = !self.show_stats;
        }
        // F9：开始/停止本地录像
        if inp.toggle_record {
            self.toggle_recording();
        }
        // --record-seconds 到点：停录收尾后关闭窗口
        if let Some(dl) = self.record_deadline {
            if Instant::now() >= dl {
                self.stop_recording();
                self.exit_after_record = true;
            }
        }

        if self.screen == ScreenState::InMatch {
            if inp.exit {
                self.start_title_demo();
            } else if self.replay_player.is_some() {
                if inp.select.pressed {
                    self.sim.camera.mode = self.sim.camera.mode.next();
                }
                self.accum = (self.accum + raw_dt).min(0.06);
                while self.accum >= FIXED_DT {
                    if let Some(rp) = &mut self.replay_player {
                        rp.step_frame(&mut self.sim);
                    }
                    self.accum -= FIXED_DT;
                }
                for sfx in self.sim.take_sfx() {
                    self.audio.play(sfx);
                }
                self.audio.set_excitement(self.sim.crowd_excitement);

                let finished = self
                    .replay_player
                    .as_ref()
                    .map(|rp| rp.is_finished())
                    .unwrap_or(true)
                    || self.sim.phase == MatchPhase::FullTime;
                if finished {
                    self.auto_restart_timer += raw_dt;
                    if self.quit_after_match && self.auto_restart_timer >= 2.0 {
                        self.stop_recording();
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                } else {
                    self.auto_restart_timer = 0.0;
                }
            } else if inp.start.pressed && !matches!(self.sim.phase, MatchPhase::Replay | MatchPhase::GoalScored | MatchPhase::HalfTime | MatchPhase::FullTime) {
                self.screen = ScreenState::PauseOverlay;
                self.cursor = 0;
                self.audio.play(Sfx::MenuConfirm);
            } else {
                if self.auto_mode {
                    let delta = if inp.sprint.pressed {
                        1
                    } else if inp.switch.pressed {
                        -1
                    } else {
                        0
                    };
                    if delta != 0 {
                        self.auto_speed_idx = cycle_auto_speed_idx(self.auto_speed_idx, delta);
                        let spd = AUTO_SPEED_STEPS[self.auto_speed_idx];
                        self.sim.cfg.skip_replays = spd >= 4;
                        self.audio.play(Sfx::MenuMove);
                        let sub = if spd >= 4 {
                            format!("当前速度: {spd}×（跳过回放 · L1 减速 / R1 加速）")
                        } else {
                            format!("当前速度: {spd}×（L1 减速 / R1 加速）")
                        };
                        self.sim
                            .push_banner("自动比赛倍速", sub, [255, 224, 108], 1.3);
                    }
                }
                let sim_speed = self.current_auto_speed();
                let max_steps: usize = match sim_speed {
                    1 => 4,
                    2 => 4,
                    4 => 8,
                    8 => 14,
                    16 => 28,
                    _ => 60,
                };
                let step_budget = match sim_speed {
                    1 => Duration::from_millis(22),
                    2..=4 => Duration::from_millis(14),
                    8 => Duration::from_millis(22),
                    16 => Duration::from_millis(32),
                    _ => Duration::from_millis(48),
                };
                self.accum =
                    (self.accum + raw_dt * sim_speed as f32).min(FIXED_DT * max_steps as f32 + 0.002);
                let mut step_inp = inp;
                let mut steps = 0usize;
                let step_t0 = Instant::now();
                while self.accum >= FIXED_DT && steps < max_steps {
                    let use_neural = self
                        .neural
                        .as_ref()
                        .map(|h| h.controls(&self.sim))
                        .unwrap_or(false);
                    if use_neural {
                        if let Some(h) = &mut self.neural {
                            let sim = &mut self.sim;
                            sim.step_with_hook(FIXED_DT, &step_inp, |s, dt| h.on_frame(s, dt));
                        }
                    } else {
                        self.sim.step(FIXED_DT, &step_inp);
                    }
                    if steps == 0 {
                        step_inp.select.pressed = false;
                        step_inp.pass.pressed = false;
                        step_inp.start.pressed = false;
                    }
                    steps += 1;
                    self.accum -= FIXED_DT;
                    if steps >= 1 && step_t0.elapsed() >= step_budget {
                        if sim_speed == 1 {
                            self.accum = self.accum.min(FIXED_DT * 2.0);
                        } else {
                            self.accum = 0.0;
                        }
                        break;
                    }
                }
                if steps >= max_steps {
                    self.accum = 0.0;
                }
                let mut last_sfx: Option<Sfx> = None;
                for sfx in self.sim.take_sfx() {
                    if sim_speed >= 8
                        && !matches!(
                            sfx,
                            Sfx::CrowdCheer
                                | Sfx::WhistleLong
                                | Sfx::WhistleDouble
                                | Sfx::PostHit
                                | Sfx::NetSwish
                        )
                    {
                        continue;
                    }
                    if sim_speed >= 2 && last_sfx == Some(sfx) {
                        continue;
                    }
                    self.audio.play(sfx);
                    last_sfx = Some(sfx);
                }
                self.audio.set_excitement(self.sim.crowd_excitement);

                // 先回收可能已完成的后台进化结果，再按中场/终场阶段触发新一轮学习
                if let Some((label, out)) = self.neural.as_mut().and_then(|h| h.poll_learning_result()) {
                    let sub = format!(
                        "{label} 升至第 {} 代（累计 {} 场 · 漂移 {:.3}）",
                        out.generation, out.matches_learned, out.max_drift
                    );
                    self.sim.push_banner("AI 自学习进化完成", sub, [120, 245, 175], 3.2);
                }

                // 中场阶段进化（不额外计入完赛场次）与终场正式进化（均零阻塞后台运行）
                if self.sim.phase == MatchPhase::HalfTime {
                    if let Some(h) = &mut self.neural {
                        h.trigger_halftime_learning(&self.sim);
                    }
                } else if self.sim.phase == MatchPhase::FullTime {
                    if let Some(h) = &mut self.neural {
                        h.trigger_match_learning(&self.sim);
                    }
                }

                // 自动比赛（CPU vs CPU）：终场按倍速缩短等待并尽量等后台进化完成后开下一场；
                // --quit-after-match 时改为统计停留 4 秒后退出，专供录完整场视频。
                if self.auto_mode && self.sim.phase == MatchPhase::FullTime {
                    self.auto_restart_timer += raw_dt;
                    if self.quit_after_match {
                        if self.auto_restart_timer >= 4.0 {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    } else {
                        let restart_wait = (8.0 / sim_speed as f32).max(0.6);
                        let learning_busy = self
                            .neural
                            .as_ref()
                            .map(|h| h.is_learning_busy())
                            .unwrap_or(false);
                        if (inp.pass.pressed || inp.start.pressed)
                            || (self.auto_restart_timer >= restart_wait && !learning_busy)
                            || self.auto_restart_timer >= 15.0
                        {
                            self.launch_auto_match();
                        }
                    }
                } else {
                    self.auto_restart_timer = 0.0;
                }

                if self.sim.phase == MatchPhase::FullTime {
                    self.fulltime_elapsed += raw_dt;
                } else {
                    self.fulltime_elapsed = 0.0;
                }

                // 终场结算（先留出活体画面再弹统计卡；第一次按 ×/Start 立即显出统计卡，第二次继续）
                if !self.auto_mode
                    && self.sim.phase == MatchPhase::FullTime
                    && (inp.pass.pressed || inp.start.pressed)
                {
                    if self.fulltime_elapsed < 2.6 {
                        self.fulltime_elapsed = 3.0;
                    } else if self.in_league_match {
                        self.settle_league_match();
                    } else if self.in_cup_match {
                        let hs = self.sim.score[0];
                        let as_ = self.sim.score[1];
                        let won = self.sim.winner.map(|w| w == 0).unwrap_or(hs >= as_);
                        let seed = self.next_seed();
                        if let Some(cup) = &mut self.cup {
                            cup.record_player_result(hs, as_, won, seed);
                        }
                        self.in_cup_match = false;
                        self.screen = ScreenState::CupBracket;
                    } else {
                        self.screen = ScreenState::MatchStatsOverlay;
                    }
                }
            }
        } else {
            // 主菜单背景运行实时 AI vs AI 演示赛
            if self.screen == ScreenState::Title {
                self.accum = (self.accum + raw_dt).min(0.05);
                let empty = FrameInput::default();
                while self.accum >= FIXED_DT {
                    let use_neural = self
                        .neural
                        .as_ref()
                        .map(|h| h.controls(&self.sim))
                        .unwrap_or(false);
                    if use_neural {
                        if let Some(h) = &mut self.neural {
                            let sim = &mut self.sim;
                            sim.step_with_hook(FIXED_DT, &empty, |s, dt| h.on_frame(s, dt));
                        }
                    } else {
                        self.sim.step(FIXED_DT, &empty);
                    }
                    self.accum -= FIXED_DT;
                }
                let _ = self.sim.take_sfx();
                self.audio.set_excitement(0.12);

                // 主界面空闲 30 秒无任何操作：自动进入 CPU vs CPU 自动比赛模式。
                // 任何方向/按键操作都会把计时清零；其余界面不累计计时。
                let (idle, enter_auto) = tick_title_idle(self.title_idle_secs, inp.any_activity(), raw_dt);
                self.title_idle_secs = idle;
                if enter_auto {
                    self.title_idle_secs = 0.0;
                    self.launch_auto_match();
                }
            } else {
                self.title_idle_secs = 0.0;
            }
            self.handle_menus(&inp, &ctx);
        }

        // 连续 60Hz 刷新
        ctx.request_repaint();

        let full = ui.max_rect();
        let aspect = (full.width() / full.height().max(1.0)).max(0.1);
        let vp = self.sim.view_proj(aspect);

        if let Some(gl_state) = &self.gl {
            let snap = Arc::new(RenderSnapshot::from_sim(&self.sim, aspect));
            let state = Arc::clone(gl_state);
            let cb = CallbackFn::new(move |info, painter| {
                state.paint(painter.gl(), &info, &snap);
            });
            ui.painter().add(egui::PaintCallback {
                rect: full,
                callback: Arc::new(cb),
            });
        } else {
            ui.painter().rect_filled(full, egui::CornerRadius::ZERO, egui::Color32::from_rgb(16, 48, 24));
            if let Some(err) = &self.gl_error {
                ui.painter().text(
                    full.center(),
                    egui::Align2::CENTER_CENTER,
                    format!("OpenGL 初始化失败: {err}"),
                    egui::FontId::proportional(24.0),
                    egui::Color32::from_rgb(255, 190, 140),
                );
            }
        }

        // 非阻塞轮询后台自学习线程结果，就绪即热替换并提示用户
        if let Some((label, out)) = self.neural.as_mut().and_then(|h| h.poll_learning_result()) {
            let sub = format!(
                "{label} 升至第 {} 代（累计 {} 场 · 漂移 {:.3}）",
                out.generation, out.matches_learned, out.max_drift
            );
            self.sim.push_banner("AI 自学习进化完成", sub, [120, 245, 175], 3.2);
        }
        let ai_badge = self.neural.as_ref().map(|h| h.status_badge());

        // 覆盖对应屏幕的 UI
        match self.screen {
            ScreenState::Title => hud::draw_title_screen(
                ui,
                full,
                self.cursor,
                (TITLE_IDLE_AUTO_SECS - self.title_idle_secs).max(0.0),
                ai_badge.as_deref(),
            ),
            ScreenState::ExhibitionSetup => hud::draw_exhibition_setup(
                ui,
                full,
                self.cursor,
                self.setup_cfg.home_team,
                self.setup_cfg.away_team,
                self.setup_cfg.difficulty.label_zh(),
                self.setup_cfg.match_mins_real,
                self.setup_cfg.time_of_day.label_zh(),
                self.setup_cfg.home_formation.label(),
                self.setup_cfg.pass_mode.label_zh(),
                self.setup_cfg.offside_enabled,
                false,
            ),
            ScreenState::PenaltySetup => hud::draw_exhibition_setup(
                ui,
                full,
                self.cursor,
                self.setup_cfg.home_team,
                self.setup_cfg.away_team,
                self.setup_cfg.difficulty.label_zh(),
                self.setup_cfg.match_mins_real,
                self.setup_cfg.time_of_day.label_zh(),
                self.setup_cfg.home_formation.label(),
                self.setup_cfg.pass_mode.label_zh(),
                self.setup_cfg.offside_enabled,
                true,
            ),
            ScreenState::CupSelect => hud::draw_cup_select(ui, full, self.cursor),
            ScreenState::CupBracket => {
                if let Some(cup) = &self.cup {
                    hud::draw_cup_bracket(ui, full, cup);
                }
            }
            ScreenState::LeagueSlots => {
                league_ui::draw_league_slots(
                    ui,
                    full,
                    self.cursor,
                    &self.league_slots,
                    self.league_toast.as_deref(),
                    self.slot_delete_armed,
                );
            }
            ScreenState::LeagueSelect => league_ui::draw_league_select(ui, full, self.cursor),
            ScreenState::LeagueClubSelect => league_ui::draw_league_club_select(ui, full, self.league_pick.min(LEAGUES.len() - 1), self.cursor),
            ScreenState::LeagueHub => {
                if let Some(st) = &self.league {
                    league_ui::draw_league_hub(ui, full, st, self.league_cursor, self.league_toast.as_deref());
                }
            }
            ScreenState::LeagueStats => {
                if let Some(st) = &self.league {
                    league_ui::draw_league_stats(ui, full, st);
                }
            }
            ScreenState::LeagueTeam => {
                if let Some(st) = &self.league {
                    league_ui::draw_league_team(ui, full, st, self.league_manage_cursor, self.league_manage_pick);
                }
            }
            ScreenState::ControlsHelp => hud::draw_controls_help(ui, full),
            ScreenState::InMatch => {
                hud::draw_match_hud(
                    ui,
                    full,
                    &self.sim,
                    vp,
                    self.show_stats,
                    self.fps,
                    ai_badge.as_deref(),
                    self.current_auto_speed(),
                );
                if self.sim.phase == MatchPhase::FullTime {
                    let stats_delay = if self.auto_mode {
                        (2.4 / self.current_auto_speed() as f32).max(0.5)
                    } else {
                        2.6
                    };
                    if self.fulltime_elapsed >= stats_delay {
                        let hint = if self.auto_mode && self.quit_after_match {
                            "自动比赛 · 录像结束，即将退出"
                        } else if self.auto_mode {
                            "自动比赛 · 下一场即将开始（× / Start 立即开始）"
                        } else {
                            "× / Start 继续"
                        };
                        hud::draw_match_stats(ui, full, &self.sim, "全场结束 FULL TIME", hint);
                    }
                }
            }
            ScreenState::PauseOverlay => {
                hud::draw_match_hud(
                    ui,
                    full,
                    &self.sim,
                    vp,
                    self.show_stats,
                    self.fps,
                    ai_badge.as_deref(),
                    self.current_auto_speed(),
                );
                hud::draw_pause_overlay(ui, full, self.cursor, &self.sim);
            }
            ScreenState::MatchStatsOverlay => {
                hud::draw_match_stats(ui, full, &self.sim, "技术统计 MATCH STATS", "× / ○ / Enter 返回");
            }
        }

        // 录像：先画右上角 REC 角标（会被录进画面），再在帧末请求整窗截图送给编码线程
        if let Some(rec) = &self.recorder {
            let elapsed = rec.elapsed().as_secs_f32();
            let frames = rec.requested_frames();
            hud::draw_rec_indicator(ui, full, elapsed, frames, self.show_stats);
        }
        if let Some(rec) = &mut self.recorder {
            rec.poll(&ctx);
        }
        if self.exit_after_record {
            self.exit_after_record = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

/// 将客户端小场场景应用于新建的 `MatchSim`（`apply_scenario` 会重置比分/统计并直接进入 Playing 态）。
fn apply_client_scenario(sim: &mut MatchSim, scenario: Option<ScenarioKind>) {
    if let Some(kind) = scenario {
        if kind != ScenarioKind::Full11v11 {
            apply_scenario(sim, kind);
        }
    }
}

fn run_headless(cli: &Cli, frames: u32, mut neural: Option<NeuralHub>) -> Result<(), String> {
    if let Some(path) = &cli.replay {
        let data = replay::ReplayData::load(path)
            .map_err(|e| format!("加载 .kbrep 失败 ({}): {e}", path.display()))?;
        let (mut sim, mut rp) = replay::ReplayPlayer::new(data, false);
        let t0 = Instant::now();
        let mut played_frames = 0u32;
        loop {
            if (frames > 0 && played_frames >= frames)
                || rp.is_finished()
                || sim.phase == MatchPhase::FullTime
            {
                break;
            }
            let more = rp.step_frame(&mut sim);
            played_frames += 1;
            if !sim.ball.pos.is_finite() || !sim.ball.vel.is_finite() {
                return Err("回放球物理出现 NaN/Inf".to_string());
            }
            for p in &sim.players {
                if !p.pos.is_finite() || !p.vel.is_finite() {
                    return Err(format!("回放球员 {} 位置/速度出现 NaN/Inf", p.name));
                }
            }
            if !more {
                break;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let checksum = replay::sim_state_checksum(&sim);
        let (done_steps, total_steps) = rp.progress();
        println!(
            "[soccer] replay {} 完成: {played_frames} 帧 ({done_steps}/{total_steps} 决策步, {ms:.1} ms) | 比分 {}-{} | 射门 {}-{} | 传球 {}-{} | 球 ({:.3},{:.3},{:.3}) | checksum={checksum:016x}",
            path.display(),
            sim.score[0],
            sim.score[1],
            sim.stats[0].shots,
            sim.stats[1].shots,
            sim.stats[0].passes,
            sim.stats[1].passes,
            sim.ball.pos.x,
            sim.ball.pos.y,
            sim.ball.pos.z,
        );
        return Ok(());
    }
    let mut cfg = MatchConfig::default();
    let neural_home = neural.as_ref().map(|h| h.has_home()).unwrap_or(false);
    cfg.ai_home = cli.demo || cli.auto_play || neural_home;
    cfg.auto_play = cli.auto_play;
    cfg.difficulty = cli.difficulty.unwrap_or(Difficulty::Professional);
    if let Some(m) = cli.match_mins {
        cfg.match_mins_real = m;
    }
    if let Some(h) = &mut neural {
        h.configure_match(&mut cfg, true);
    }
    let mut seed = cli.seed.unwrap_or(20020630);
    if let Some(h) = &mut neural {
        h.reset();
    }
    let mut sim = MatchSim::new(cfg, seed);
    apply_client_scenario(&mut sim, cli.scenario);
    let empty = FrameInput::default();
    let t0 = Instant::now();
    let mut done_frames = 0u32;
    let mut played = 0u32;
    let mut total_goals = 0u32;
    let mut total_shots = 0u32;
    let team_count = crate::teams::TEAMS.len();
    for _ in 0..frames {
        if let Some(h) = &mut neural {
            if h.controls(&sim) {
                sim.step_with_hook(FIXED_DT, &empty, |s, dt| h.on_frame(s, dt));
            } else {
                sim.step(FIXED_DT, &empty);
            }
        } else {
            sim.step(FIXED_DT, &empty);
        }
        done_frames += 1;
        if cli.cmaes && done_frames == 900 {
            if let Some(h) = &mut neural {
                if let Some(rep) = h.trigger_cmaes_sync_if_ready(&mut sim) {
                    println!(
                        "[soccer] CMA-ES 局内自适应: gen={} tag={} fit={:.3}->{:.3} ({:.1} ms) def_line={:+.2}m compact={:+.2}m width={:+.2} flank_z={:+.2}m press_r={:+.2}m",
                        rep.generation,
                        rep.tag_zh,
                        rep.base_fitness,
                        rep.best_fitness,
                        rep.elapsed_ms,
                        rep.params.def_line_offset_m,
                        rep.params.compactness_offset_m,
                        rep.params.width_bias,
                        rep.params.flank_shift_z,
                        rep.params.press_radius_offset_m,
                    );
                }
            }
        }
        if !sim.ball.pos.is_finite() || !sim.ball.vel.is_finite() {
            return Err("球物理出现 NaN/Inf".to_string());
        }
        for p in &sim.players {
            if !p.pos.is_finite() || !p.vel.is_finite() {
                return Err(format!("球员 {} 位置/速度出现 NaN/Inf", p.name));
            }
        }
        // 自动比赛验证：中场阶段进化 + 终场结算并自动开下一场（换对手、换种子、重载对应进化权重）
        if cli.auto_play && cli.self_learn && sim.phase == MatchPhase::HalfTime {
            if let Some(h) = &mut neural {
                for (pid, out) in h.trigger_halftime_learning_sync(&sim) {
                    println!(
                        "[soccer] 中场自学习进化({pid}): 第 {} 代 | 累计 {} 场 / {} 步 | n={} r={:+.4} ent={:.3} drift={:.4} ({:.1} ms)",
                        out.generation,
                        out.matches_learned,
                        out.total_steps,
                        out.transitions_used,
                        out.mean_reward,
                        out.avg_entropy,
                        out.max_drift,
                        out.elapsed_ms
                    );
                }
            }
        }
        if cli.auto_play && sim.phase == MatchPhase::FullTime {
            played += 1;
            total_goals += sim.score[0] + sim.score[1];
            total_shots += sim.stats[0].shots + sim.stats[1].shots;
            let (hp, ap) = sim.possession_pct();
            println!(
                "[soccer] 自动比赛 #{played} 完场（累计 {done_frames} 帧）: {} {}-{} {} | 射门 {}-{}（射正 {}-{}）| 传球 {}-{} | 铲球 {}-{} | 犯规 {}-{} | 角球 {}-{} | 越位 {}-{} | 黄牌 {}-{} | 控球 {hp}%/{ap}% | 胜者 {:?}",
                sim.home_def().name_zh,
                sim.score[0],
                sim.score[1],
                sim.away_def().name_zh,
                sim.stats[0].shots,
                sim.stats[1].shots,
                sim.stats[0].shots_on_target,
                sim.stats[1].shots_on_target,
                sim.stats[0].passes,
                sim.stats[1].passes,
                sim.stats[0].tackles,
                sim.stats[1].tackles,
                sim.stats[0].fouls,
                sim.stats[1].fouls,
                sim.stats[0].corners,
                sim.stats[1].corners,
                sim.stats[0].offsides,
                sim.stats[1].offsides,
                sim.stats[0].yellow_cards,
                sim.stats[1].yellow_cards,
                sim.winner,
            );
            if let Some(h) = &mut neural {
                if let Some(out) = h.trigger_match_learning_sync(&sim) {
                    println!(
                        "[soccer] 自学习进化: 第 {} 代 | 累计 {} 场 / {} 步 | n={} r={:+.4} ent={:.3} drift={:.4} ({:.1} ms)",
                        out.generation,
                        out.matches_learned,
                        out.total_steps,
                        out.transitions_used,
                        out.mean_reward,
                        out.avg_entropy,
                        out.max_drift,
                        out.elapsed_ms
                    );
                }
            }
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_903_223);
            cfg.home_team = (played as usize * 3 + 1) % team_count;
            cfg.away_team = (played as usize * 5 + 2) % team_count;
            if cfg.home_team == cfg.away_team {
                cfg.away_team = (cfg.away_team + 1) % team_count;
            }
            cfg.home_formation = crate::teams::TEAMS[cfg.home_team].default_formation;
            cfg.away_formation = crate::teams::TEAMS[cfg.away_team].default_formation;
            if let Some(h) = &mut neural {
                h.configure_match(&mut cfg, true);
                h.reset();
            }
            sim = MatchSim::new(cfg, seed);
            apply_client_scenario(&mut sim, cli.scenario);
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[soccer] headless {frames} 帧完成 ({ms:.1} ms, {:.0} fps) | 比分 {}-{} | 射门 {}-{} | 传球 {}-{} | 时钟 {}",
        frames as f64 / (ms / 1000.0).max(1e-6),
        sim.score[0],
        sim.score[1],
        sim.stats[0].shots,
        sim.stats[1].shots,
        sim.stats[0].passes,
        sim.stats[1].passes,
        sim.formatted_clock()
    );
    if let Some(h) = &neural {
        println!("[soccer] 纯 Rust 神经推理统计: {}", h.summary());
    }
    if cli.auto_play {
        let (hp, ap) = sim.possession_pct();
        println!(
            "[soccer] 自动比赛进行中: {} vs {} @ {:?} 半场 {} | 控球 {hp}%/{ap}% | 射正 {}-{} | 传球 {}-{} | 铲球 {}-{} | 犯规 {}-{} | 角球 {}-{} | 越位 {}-{} | 黄牌 {}-{}",
            sim.home_def().name_zh,
            sim.away_def().name_zh,
            sim.phase,
            sim.half,
            sim.stats[0].shots_on_target,
            sim.stats[1].shots_on_target,
            sim.stats[0].passes_completed,
            sim.stats[1].passes_completed,
            sim.stats[0].tackles,
            sim.stats[1].tackles,
            sim.stats[0].fouls,
            sim.stats[1].fouls,
            sim.stats[0].corners,
            sim.stats[1].corners,
            sim.stats[0].offsides,
            sim.stats[1].offsides,
            sim.stats[0].yellow_cards,
            sim.stats[1].yellow_cards,
        );
        if played > 0 {
            println!(
                "[soccer] 自动比赛汇总: {played} 场完场，共 {total_goals} 球，场均 {:.1} 球 / {:.1} 次射门",
                total_goals as f64 / played as f64,
                total_shots as f64 / played as f64
            );
        }
        println!(
            "[soccer] 球体物理: {}",
            if sim.cfg.legacy_ball_physics { "legacy" } else { "v2（阻力危机 + 子步 + 无旋扰动）" }
        );
    }

    if let Some(shot_path) = &cli.shot {
        write_tactical_ppm(shot_path, &sim).map_err(|e| format!("写出 PPM 失败: {e}"))?;
        println!("[soccer] 已写出战术俯视图: {}", shot_path.display());
    }
    Ok(())
}

fn write_tactical_ppm(path: &Path, sim: &MatchSim) -> std::io::Result<()> {
    let w = 640usize;
    let h = 420usize;
    let mut buf = vec![0u8; w * h * 3];
    for y in 0..h {
        let wz = (y as f32 / h as f32 * 2.0 - 1.0) * (PITCH_HALF_Z + 3.0);
        for x in 0..w {
            let wx = (x as f32 / w as f32 * 2.0 - 1.0) * (PITCH_HALF_X + 4.0);
            let stripe = (((wx + 60.0) / 5.25).floor() as i32) % 2 == 0;
            let mut c = if stripe { [28u8, 122, 42] } else { [22u8, 102, 34] };
            if ((wx.abs() - PITCH_HALF_X).abs() < 0.35 && wz.abs() < PITCH_HALF_Z + 0.35)
                || ((wz.abs() - PITCH_HALF_Z).abs() < 0.35 && wx.abs() < PITCH_HALF_X + 0.35)
                || (wx.abs() < 0.3 && wz.abs() < PITCH_HALF_Z)
            {
                c = [240, 245, 240];
            }
            let i = (y * w + x) * 3;
            buf[i..i + 3].copy_from_slice(&c);
        }
    }
    let paint_dot = |b: &mut [u8], wx: f32, wz: f32, rad: i32, col: [u8; 3]| {
        let cx = (((wx / (PITCH_HALF_X + 4.0)) * 0.5 + 0.5) * w as f32) as i32;
        let cy = (((wz / (PITCH_HALF_Z + 3.0)) * 0.5 + 0.5) * h as f32) as i32;
        for dy in -rad..=rad {
            for dx in -rad..=rad {
                if dx * dx + dy * dy <= rad * rad {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px >= 0 && py >= 0 && px < w as i32 && py < h as i32 {
                        let idx = (py as usize * w + px as usize) * 3;
                        b[idx..idx + 3].copy_from_slice(&col);
                    }
                }
            }
        }
    };
    for p in &sim.players {
        let col = if p.team == 0 { [248, 212, 32] } else { [36, 98, 232] };
        paint_dot(&mut buf, p.pos.x, p.pos.z, 5, col);
    }
    paint_dot(&mut buf, sim.ball.pos.x, sim.ball.pos.z, 4, [255, 255, 255]);
    let mut f = std::fs::File::create(path)?;
    write!(f, "P6\n{w} {h}\n255\n")?;
    f.write_all(&buf)?;
    Ok(())
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[soccer] {e}");
            std::process::exit(2);
        }
    };
    let is_headless = cli.headless.is_some();
    let self_learn = if is_headless {
        cli.self_learn && !cli.no_self_learn
    } else {
        !cli.no_self_learn
    };
    let mut neural = match NeuralHub::load_with_roster(
        cli.ai_model.as_deref(),
        cli.ai_model_away.as_deref(),
        cli.ai_roster.as_deref(),
        cli.ai_scripted
            || (is_headless
                && cli.ai_model.is_none()
                && cli.ai_model_away.is_none()
                && cli.ai_roster.is_none()
                && !cli.self_learn),
        self_learn,
        cli.evolved_path.clone(),
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("[soccer] {e}");
            std::process::exit(2);
        }
    };
    if cli.ai_teammates {
        if let Some(h) = &mut neural {
            h.set_human_teammates(true);
        }
    }
    if let Some(h) = &mut neural {
        let enable_cmaes = if is_headless {
            cli.cmaes && !cli.no_cmaes
        } else {
            !cli.no_cmaes
        };
        h.set_cmaes_enabled(enable_cmaes);
    }
    if let Some(frames) = cli.headless {
        if cli.record.is_some() {
            eprintln!("[soccer] --record 需要图形界面渲染，不能与 --headless 同用");
            std::process::exit(2);
        }
        if let Err(e) = run_headless(&cli, frames, neural) {
            eprintln!("[soccer] headless 错误: {e}");
            std::process::exit(1);
        }
        return;
    }

    let on_tv = cfg!(target_arch = "aarch64")
        || std::env::var("WAYLAND_DISPLAY")
            .map(|v| v.contains("wayland-kb"))
            .unwrap_or(false)
        || std::env::var("KIDBOX_GLES2").is_ok();

    let viewport = if on_tv {
        egui::ViewportBuilder::default()
            .with_title("实况足球 3D")
            .with_decorations(false)
            .with_fullscreen(true)
    } else {
        let (win_w, win_h) = cli.window.unwrap_or((1280, 720));
        egui::ViewportBuilder::default()
            .with_title("实况足球 3D — KidBox")
            .with_inner_size([win_w as f32, win_h as f32])
    };

    let glow_options = eframe::egui_glow::GlowConfiguration {
        shader_version: if on_tv {
            Some(eframe::egui_glow::ShaderVersion::Es100)
        } else {
            None
        },
        ..Default::default()
    };

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        depth_buffer: 24,
        dithering: false,
        glow_options,
        ..Default::default()
    };

    let font_cli = cli.font.clone();
    let record_opts = cli.record.as_ref().map(|p| RecordOptions {
        path: p.clone(),
        fps: cli.record_fps.unwrap_or(DEFAULT_RECORD_FPS),
        max_width: cli.record_width.unwrap_or(DEFAULT_RECORD_MAX_WIDTH),
        quality: RECORD_JPEG_QUALITY,
    });
    let run = RunOptions {
        show_stats: cli.stats,
        auto_start: cli.auto_play,
        record: record_opts,
        record_seconds: cli.record_seconds,
        quit_after_match: cli.quit_after_match,
        match_mins: cli.match_mins,
        seed: cli.seed,
        difficulty: cli.difficulty,
        replay: cli.replay.clone(),
        neural,
        scenario: cli.scenario,
        auto_speed: cli.auto_speed,
        league: cli.league.clone(),
        league_club: cli.league_club,
        league_screen: cli.league_screen.clone(),
        league_sim: cli.league_sim,
        league_save: cli.league_save.clone(),
    };
    if let Err(e) = eframe::run_native(
        "实况足球 3D",
        options,
        Box::new(move |cc| {
            install_fonts(&cc.egui_ctx, font_cli.as_deref());
            Ok(Box::new(SoccerApp::new(cc, run)))
        }),
    ) {
        eprintln!("[soccer] 启动失败: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::sim::{compute_offside_mask, PlayerAction, BALL_RADIUS, GOAL_HEIGHT, PITCH_HALF_X};
    use crate::teams::resolve_away_kit;

    #[test]
    fn ball_gravity_bounce_and_magnus_spin() {
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 42);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(0.0, 4.0, 0.0);
        sim.ball.vel = Vec3::new(22.0, 2.0, 0.0);
        sim.ball.spin = Vec3::new(0.0, 10.0, 0.0);
        for _ in 0..80 {
            sim.step_ball_physics(FIXED_DT, true);
        }
        assert!(sim.ball.pos.z.abs() > 0.5, "马格努斯香蕉球必须产生明显横向弧线偏移, z={}", sim.ball.pos.z);
        assert!(sim.ball.pos.y >= BALL_RADIUS, "足球不能穿透草皮, y={}", sim.ball.pos.y);
    }

    #[test]
    fn goal_line_and_post_collision_work() {
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 7);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(PITCH_HALF_X - 1.0, 1.1, 0.0);
        sim.ball.vel = Vec3::new(18.0, 0.0, 0.0);
        for _ in 0..20 {
            sim.step_ball_physics(FIXED_DT, false);
            if sim.phase == MatchPhase::GoalScored {
                break;
            }
        }
        assert_eq!(sim.score[0], 1, "足球穿过球门线应判定主队进球");
        assert!(sim.ball.pos.y < GOAL_HEIGHT);
    }

    #[test]
    fn teams_integrity_and_kit_clash_resolution() {
        assert_eq!(TEAMS.len(), 16);
        for t in &TEAMS {
            assert_eq!(t.players.len(), 11);
        }
        // 法国主场蓝与意大利主场蓝相近时应切换客场白衣
        let fra = &TEAMS[1];
        let ita = &TEAMS[3];
        let resolved = resolve_away_kit(fra, ita);
        assert!(resolved.primary[0] > 0.8 && resolved.primary[1] > 0.8, "撞色时应切换客队白色球衣");
    }

    #[test]
    fn offside_detection_respects_halfway_and_defender() {
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 99);
        // 把主队 10 号放到对方半场且越过所有后卫（仅剩门将）
        sim.players[10].pos = Vec3::new(45.0, 0.0, 0.0);
        sim.players[9].pos = Vec3::new(10.0, 0.0, 0.0);
        let mask = compute_offside_mask(&sim.players, 0, 9, 10.0, 1.0);
        assert_ne!(mask & (1u32 << 10), 0, "越过倒数第二名防守球员应判越位");

        // 己方半场不越位
        sim.players[10].pos = Vec3::new(-5.0, 0.0, 0.0);
        let mask_own = compute_offside_mask(&sim.players, 0, 9, -10.0, 1.0);
        assert_eq!(mask_own & (1u32 << 10), 0, "己方半场不应判越位");
    }

    #[test]
    fn set_piece_and_halftime_swap_sides() {
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 12);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = None;
        sim.ball.last_touch_team = 1;
        sim.ball.pos = Vec3::new(5.0, 0.5, 35.0);
        sim.step_ball_physics(FIXED_DT, false);
        assert_eq!(sim.phase, MatchPhase::ThrowIn, "边线出界应触发界外球");
        assert_eq!(sim.set_piece_team, 0);

        let before = sim.home_attack_dir;
        sim.half = 1;
        sim.match_clock_secs = 48.0 * 60.0;
        sim.phase = MatchPhase::HalfTime;
        let mut inp = FrameInput::default();
        inp.pass.pressed = true;
        sim.step(FIXED_DT, &inp);
        assert_eq!(sim.half, 2);
        assert_eq!(sim.home_attack_dir, -before, "下半场应交换攻防半场");
    }

    #[test]
    fn cup_bracket_progresses_to_champion() {
        let mut cup = CupState::new(11, 1234); // 中国队
        assert_eq!(cup.round, 0);
        cup.record_player_result(2, 1, true, 101);
        assert_eq!(cup.round, 1);
        cup.record_player_result(1, 0, true, 102);
        assert_eq!(cup.round, 2);
        cup.record_player_result(3, 2, true, 103);
        assert_eq!(cup.round, 3);
        assert_eq!(cup.champion, Some(11));
    }

    #[test]
    fn full_600_frame_ai_simulation_is_stable() {
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        let mut sim = MatchSim::new(cfg, 2002);
        let empty = FrameInput::default();
        for _ in 0..600 {
            sim.step(FIXED_DT, &empty);
            assert!(sim.ball.pos.is_finite());
            for p in &sim.players {
                assert!(p.pos.is_finite());
                assert!(p.pos.x.abs() <= PITCH_HALF_X + 5.0);
                assert!(p.pos.z.abs() <= PITCH_HALF_Z + 5.0);
            }
        }
    }

    #[test]
    fn shot_and_long_pass_power_are_punchy() {
        use crate::math::Vec2;
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 101);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(PITCH_HALF_X - 25.0, BALL_RADIUS, 0.0);
        sim.players[10].pos = Vec3::new(PITCH_HALF_X - 25.6, 0.0, 0.0);
        sim.perform_shot(10, Vec2::new(1.0, 0.0), 0.72, false, false, false);
        let mut crossed_at = None;
        for f in 1..=90 {
            sim.step_ball_physics(FIXED_DT, true);
            if sim.ball.pos.x >= PITCH_HALF_X {
                crossed_at = Some(f as f32 * FIXED_DT);
                break;
            }
        }
        assert!(
            crossed_at.map(|t| t < 1.1).unwrap_or(false),
            "25m 蓄力射门应在 1.1s 内到达门线，实际: {crossed_at:?}, ball_x={}",
            sim.ball.pos.x
        );

        let mut sim2 = MatchSim::new(cfg, 102);
        sim2.phase = MatchPhase::Playing;
        sim2.ball.owner = Some(10);
        sim2.ball.pos = Vec3::new(-20.0, BALL_RADIUS, 0.0);
        sim2.players[10].pos = Vec3::new(-20.5, 0.0, 0.0);
        sim2.players[10].facing = 0.0;
        sim2.cfg.pass_mode = crate::sim::PassMode::Manual;
        sim2.perform_long_pass(10, Vec2::new(1.0, 0.0), 0.75, true);
        for _ in 0..180 {
            sim2.step_ball_physics(FIXED_DT, true);
        }
        let travel = sim2.ball.pos.x - (-20.0);
        assert!(travel > 30.0, "蓄力长传飞行+滚动距离应 > 30m，实际: {travel:.1}m");
    }

    #[test]
    fn semi_auto_and_manual_pass_modes_behave_properly() {
        use crate::math::Vec2;
        use crate::sim::PassMode;
        let mut cfg = MatchConfig::default();
        cfg.pass_mode = PassMode::SemiAuto;
        let mut sim = MatchSim::new(cfg, 202);
        sim.phase = MatchPhase::Playing;
        sim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.ball.pos = Vec3::new(0.5, BALL_RADIUS, 0.0);
        sim.ball.owner = Some(10);

        // 在正前方摆一名近距队友(12m)和一名远距队友(32m)，并把其余队友移出前向锥体
        for slot in 0..10 {
            sim.players[slot].pos = Vec3::new(-30.0, 0.0, (slot as f32 - 5.0) * 5.0);
        }
        sim.players[8].pos = Vec3::new(12.0, 0.0, 1.5);
        sim.players[9].pos = Vec3::new(32.0, 0.0, 1.5);

        let near_tgt = sim.find_pass_target_with_mode(10, Vec2::new(1.0, 0.0), 0.15, false, false, PassMode::SemiAuto);
        let far_tgt = sim.find_pass_target_with_mode(10, Vec2::new(1.0, 0.0), 0.85, false, false, PassMode::SemiAuto);
        assert_eq!(near_tgt, Some(8), "半自动轻点短传应选中近距队友");
        assert_eq!(far_tgt, Some(9), "半自动重蓄力短传应选中远距队友");

        // 半自动下摇杆对着边线（+Z 方向锥内无队友）：仍传给最近队友（12m 的 8 号），
        // 不把球直接传出边线；实际出球方向也应指向该队友而不是 +Z。
        let sideline_tgt = sim.find_pass_target_with_mode(10, Vec2::new(0.0, 1.0), 0.5, false, false, PassMode::SemiAuto);
        assert_eq!(sideline_tgt, Some(8), "半自动方向对着边线时仍应传给最近队友");
        sim.cfg.pass_mode = PassMode::SemiAuto;
        sim.players[10].pass = 1.0;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(0.5, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.perform_pass(10, Vec2::new(0.0, 1.0), 0.5, false, false);
        let vdir = Vec3::new(sim.ball.vel.x, 0.0, sim.ball.vel.z).normalize_or(Vec3::X);
        let to_mate = sim.players[8].pos.sub(Vec3::new(0.5, 0.0, 0.0)).normalize_or(Vec3::X);
        assert!(
            vdir.dot(to_mate) > 0.985,
            "对着边线按短传时半自动出球方向应指向最近队友 8 号: dir={vdir:?} to_mate={to_mate:?} vel={:?}",
            sim.ball.vel
        );
        assert!(sim.ball.vel.z < sim.ball.vel.x * 0.35, "球不应飞向边线: {:?}", sim.ball.vel);
        assert_eq!(sim.pass_receiver, Some(8), "半自动兜底接球人应为最近队友 8 号");

        // 手动模式永远返回 None 并严格按输入方向出球
        assert_eq!(sim.find_pass_target_with_mode(10, Vec2::new(1.0, 0.0), 0.5, false, false, PassMode::Manual), None);
        sim.cfg.pass_mode = PassMode::Manual;
        sim.players[10].pass = 1.0;
        sim.perform_pass(10, Vec2::new(0.0, 1.0), 0.5, false, false);
        assert!(sim.ball.vel.z > 20.0 && sim.ball.vel.x.abs() < 4.0, "手动模式应严格沿输入方向传球: {:?}", sim.ball.vel);
    }

    #[test]
    fn articulated_skeleton_stays_within_u16_budget() {
        let cfg = MatchConfig::default();
        let sim = MatchSim::new(cfg, 303);
        let snap = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        let verts = snap.players_verts.len();
        assert!(verts > 5_000 && verts < 16_000, "16 段骨骼合批顶点数应在合理范围且远小于 u16 上限，实际: {verts}");
        for v in &snap.players_verts {
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite() && v.pos[2].is_finite());
        }
    }

    #[test]
    fn pass_receiver_automatically_runs_to_intercept_pass() {
        use crate::math::Vec2;
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 404);
        sim.phase = MatchPhase::Playing;
        // 清空周围防守干扰，让 10 号向空当直塞给 9 号
        for i in 11..22 {
            sim.players[i].pos = Vec3::new(-40.0, 0.0, (i as f32 - 16.0) * 4.0);
        }
        sim.players[10].pos = Vec3::new(-5.0, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.players[9].pos = Vec3::new(10.0, 0.0, 1.5);
        sim.ball.pos = Vec3::new(-4.5, BALL_RADIUS, 0.0);
        sim.ball.owner = Some(10);
        sim.active_home = 10;

        sim.perform_pass(10, Vec2::new(1.0, 0.05), 0.45, true, false);
        assert_eq!(sim.pass_receiver, Some(9), "直塞后应自动指定 9 号为接球人");
        assert_eq!(sim.active_home, 9, "主队光标应平滑切换至接球人 9 号");

        let start_pos = sim.players[9].pos;
        let mut max_disp = 0.0f32;
        let empty = FrameInput::default();
        let mut caught = false;
        for _ in 0..150 {
            sim.step(FIXED_DT, &empty);
            max_disp = max_disp.max(sim.players[9].pos.dist_xz(start_pos));
            if sim.ball.owner == Some(9) {
                caught = true;
                break;
            }
        }
        assert!(max_disp > 1.5, "接球人应在无摇杆输入下自动前插/跑位，实际位移: {max_disp:.2}m");
        assert!(caught, "接球人 9 号应自动跑位成功接到直塞球");
    }

    #[test]
    fn lofted_long_pass_receiver_runs_to_landing_spot() {
        use crate::math::Vec2;
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 405);
        sim.phase = MatchPhase::Playing;
        for i in 11..22 {
            sim.players[i].pos = Vec3::new(-42.0, 0.0, (i as f32 - 16.0) * 4.0);
        }
        for i in 1..9 {
            sim.players[i].pos = Vec3::new(-32.0, 0.0, (i as f32 - 5.0) * 5.0);
        }
        sim.players[10].pos = Vec3::new(-22.0, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.players[9].pos = Vec3::new(6.0, 0.0, 2.0);
        sim.ball.pos = Vec3::new(-21.5, BALL_RADIUS, 0.0);
        sim.ball.owner = Some(10);
        sim.active_home = 10;

        sim.perform_long_pass(10, Vec2::new(1.0, 0.0), 0.55, true);
        let rc = sim.pass_receiver.expect("高球长传应指定接球人");
        assert_eq!(rc, 9);
        let start_pos = sim.players[rc].pos;
        let empty = FrameInput::default();
        for _ in 0..45 {
            sim.step(FIXED_DT, &empty);
        }
        let disp = sim.players[rc].pos.dist_xz(start_pos);
        assert!(disp > 1.5, "高球长传接球人应自动跑向落点，位移: {disp:.2}m");
    }

    #[test]
    fn super_cancel_overrides_auto_receive_run() {
        use crate::math::Vec2;
        let mut cfg = MatchConfig::default();
        cfg.ai_home = false;
        let mut sim = MatchSim::new(cfg, 406);
        sim.phase = MatchPhase::Playing;
        // 移开其余球员，确保测试聚焦于 9 号的 Super Cancel 响应（避免 10 号抢触球导致光标切换）
        for s in 1..11 {
            if s != 9 {
                sim.players[s].pos = Vec3::new(-28.0, 0.0, (s as f32 - 5.0) * 4.0);
            }
            sim.players[11 + s].pos = Vec3::new(40.0, 0.0, (s as f32 - 5.0) * 4.0);
        }
        sim.players[9].pos = Vec3::new(10.0, 0.0, 0.0);
        sim.players[9].facing = 0.0;
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::new(22.0, 0.0, 0.0);
        sim.ball.owner = None;
        sim.ball.pass_team = Some(0);
        sim.pass_receiver = Some(9);
        sim.active_home = 9;

        let mut cancel_inp = FrameInput::default();
        cancel_inp.move_vec = Vec2::new(0.0, 1.0); // 手动向 +Z 拉离球路
        cancel_inp.sprint.held = true;
        cancel_inp.finesse.held = true; // R1 + R2 Super Cancel
        for _ in 0..15 {
            sim.step(FIXED_DT, &cancel_inp);
        }
        // 在 Super Cancel 下球员不被吸向球路 (z=0)，而是明显向 +Z 偏移
        assert!(
            sim.players[9].pos.z > 0.35,
            "按住 R1+R2 (Super Cancel) 应取消自动接球跑位并按手动方向移动, z={}",
            sim.players[9].pos.z
        );
    }

    #[test]
    fn goalkeeper_is_fully_autonomous() {
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 501);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = Some(0);
        sim.ball.pos = sim.players[0].pos;
        sim.active_home = 5;

        let mut held_through = FrameInput::default();
        held_through.through.held = true;
        // 即使主队门将持球或按住 △，光标也绝不切换到 0，并在 1.6s 内自动出球
        let mut distributed = false;
        for f in 0..100 {
            sim.step(FIXED_DT, &held_through);
            assert_ne!(sim.active_home, 0, "守门员绝不应被设为玩家操控光标 (f={f})");
            if sim.ball.owner != Some(0) {
                distributed = true;
                break;
            }
        }
        assert!(
            distributed,
            "主队守门员持球后应全自动分球/大脚开出 (phase={:?}, timer={:.2}, owner={:?}, role={:?})",
            sim.phase,
            sim.gk_hold_timer,
            sim.ball.owner,
            sim.players[0].role
        );

        // 球门球也全自动开出，光标停在场内球员
        sim.start_goal_kick(0);
        assert_ne!(sim.active_home, 0, "球门球阶段玩家光标应留在场内球员");
        let empty = FrameInput::default();
        for _ in 0..90 {
            sim.step(FIXED_DT, &empty);
            assert_ne!(sim.active_home, 0);
        }
        assert_eq!(sim.phase, MatchPhase::Playing, "球门球应在无人工输入下自动开出");

        // 防守时按住 △ 不应劫持主队门将
        sim.ball.owner = Some(21);
        sim.ball.pos = Vec3::new(10.0, BALL_RADIUS, 0.0);
        sim.players[0].pos = Vec3::new(-PITCH_HALF_X + 2.0, 0.0, 0.0);
        sim.active_home = 5;
        for _ in 0..20 {
            sim.step(FIXED_DT, &held_through);
        }
        assert!(
            sim.players[0].pos.x < -PITCH_HALF_X + 6.0,
            "防守按住 △ 不应强行拉出主队守门员, gk_x={}",
            sim.players[0].pos.x
        );
    }

    #[test]
    fn through_ball_rendezvous_is_reliably_caught() {
        use crate::math::Vec2;
        let scenarios: [(&str, Vec3, Vec3, Vec2, f32, bool); 4] = [
            ("12m_ground", Vec3::new(-8.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 1.0), Vec2::new(1.0, 0.0), 0.35, false),
            ("22m_ground", Vec3::new(-16.0, 0.0, -4.0), Vec3::new(6.0, 0.0, -2.0), Vec2::new(1.0, 0.05), 0.55, false),
            ("diagonal_ground", Vec3::new(-12.0, 0.0, -10.0), Vec3::new(6.0, 0.0, -2.0), Vec2::new(0.88, 0.45), 0.50, false),
            ("lofted_chip", Vec3::new(-16.0, 0.0, 0.0), Vec3::new(6.0, 0.0, 2.0), Vec2::new(1.0, 0.08), 0.50, true),
        ];

        for (label, passer_pos, recv_pos, aim, pwr, lofted) in scenarios {
            let mut cfg = MatchConfig::default();
            cfg.offside_enabled = false;
            let mut sim = MatchSim::new(cfg, 600);
            sim.phase = MatchPhase::Playing;
            // 清空对手与无关队友以验证纯直塞-跑位-停球同步
            for i in 11..22 {
                sim.players[i].pos = Vec3::new(-44.0, 0.0, (i as f32 - 16.0) * 4.0);
            }
            for i in 1..9 {
                sim.players[i].pos = Vec3::new(-36.0, 0.0, (i as f32 - 5.0) * 5.0);
            }
            sim.players[10].pos = passer_pos;
            sim.players[10].pass = 0.95;
            sim.players[9].pos = recv_pos;
            sim.players[9].vel = Vec3::new(4.0, 0.0, 0.0);
            sim.ball.pos = passer_pos.add(Vec3::new(0.5, BALL_RADIUS, 0.0));
            sim.ball.owner = Some(10);
            sim.active_home = 10;

            sim.perform_pass(10, aim, pwr, true, lofted);
            assert_eq!(sim.pass_receiver, Some(9), "{label}: 应锁定 9 号为接球人");

            let empty = FrameInput::default();
            let mut caught = false;
            for _ in 0..160 {
                sim.step(FIXED_DT, &empty);
                if sim.ball.owner == Some(9) {
                    caught = true;
                    break;
                }
            }
            assert!(
                caught,
                "{label}: 接球人 9 号未能接到直塞球! ball={:?} recv={:?} phase={:?}",
                sim.ball.pos, sim.players[9].pos, sim.phase
            );
        }
    }

    #[test]
    fn goalkeeper_catches_and_holds_ball_in_hands() {
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 701);
        sim.phase = MatchPhase::Playing;
        sim.players[0].pos = Vec3::new(-PITCH_HALF_X + 2.0, 0.0, 0.0);
        sim.players[0].gk = 0.99;
        sim.players[0].kick_cd = 0.0;
        sim.ball.owner = None;
        sim.ball.was_shot = true;
        sim.ball.shot_team = 1;
        sim.ball.pos = Vec3::new(-PITCH_HALF_X + 2.5, 1.1, 0.0);
        sim.ball.vel = Vec3::new(-24.0, 0.0, 0.0);

        // 1) 门将应扑抱住射门并将球举在胸前双手高度 (y > 0.95)
        let empty = FrameInput::default();
        let mut held = false;
        for _ in 0..10 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner == Some(0) && sim.players[0].action == crate::sim::PlayerAction::GkHolding {
                held = true;
            }
        }
        assert!(held, "守门员应将射门抱入怀中进入 GkHolding");
        assert!(
            sim.ball.pos.y > 0.95,
            "抱球期间足球应举在胸前双手处而非贴地滚动, ball_y={:.2}",
            sim.ball.pos.y
        );

        // 2) 门将抱球受保护，对手贴身抢断不能抢走
        sim.players[21].pos = sim.players[0].pos.add(Vec3::new(0.8, 0.0, 0.0));
        sim.attempt_standing_tackle(21);
        assert_eq!(sim.ball.owner, Some(0), "守门员抱球时对方不应能抢断");

        // 3) 单刀突入禁区贴近门将时，门将可扑抱夺回球权
        let mut sim2 = MatchSim::new(cfg, 702);
        sim2.phase = MatchPhase::Playing;
        sim2.players[0].pos = Vec3::new(-PITCH_HALF_X + 5.0, 0.0, 0.0);
        sim2.players[0].gk = 0.99;
        sim2.players[0].kick_cd = 0.0;
        sim2.players[21].pos = Vec3::new(-PITCH_HALF_X + 5.6, 0.0, 0.0);
        sim2.players[21].has_ball = true;
        sim2.ball.owner = Some(21);
        sim2.ball.pos = Vec3::new(-PITCH_HALF_X + 5.4, BALL_RADIUS, 0.0);
        let mut smothered = false;
        for _ in 0..30 {
            sim2.step(FIXED_DT, &empty);
            if sim2.ball.owner == Some(0)
                && matches!(
                    sim2.players[0].action,
                    crate::sim::PlayerAction::GkPickup | crate::sim::PlayerAction::GkHolding
                )
            {
                smothered = true;
                break;
            }
        }
        assert!(smothered, "单刀突入禁区近身时门将应能出击抱下皮球");
    }

    #[test]
    fn defenders_hold_realistic_line_and_do_not_hug_goalline() {
        use crate::ai::compute_defensive_line_u;

        let line_mid = compute_defensive_line_u(0.0, false, 0.0, 12.0);
        assert!(
            line_mid >= -24.0,
            "中场防守时防线应保持在中圈与禁区前沿之间 (>= -24m)，实际: {line_mid:.1}m"
        );
        let line_own_third = compute_defensive_line_u(-25.0, false, 0.0, -20.0);
        assert!(
            line_own_third >= -37.0,
            "己方三区防守时防线不应贴底线 (>= -37m)，实际: {line_own_third:.1}m"
        );
        let line_atk = compute_defensive_line_u(30.0, true, 0.0, 20.0);
        assert!(
            line_atk >= -5.0,
            "前场控球进攻时防线应前压至中线附近 (>= -5m)，实际: {line_atk:.1}m"
        );

        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        let mut sim = MatchSim::new(cfg, 801);
        sim.phase = MatchPhase::Playing;
        // 客队在中圈控球，其余客队球员在中场附近，主队后卫从 -35m 起步
        sim.players[21].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[21].has_ball = true;
        sim.ball.owner = Some(21);
        sim.ball.pos = Vec3::new(-0.5, BALL_RADIUS, 0.0);
        for s in 1..10 {
            sim.players[11 + s].pos = Vec3::new(14.0, 0.0, (s as f32 - 5.0) * 5.0);
        }
        for s in 1..=4 {
            sim.players[s].pos = Vec3::new(-35.0, 0.0, (s as f32 - 2.5) * 10.0);
        }
        let empty = FrameInput::default();
        for _ in 0..90 {
            sim.players[21].pos = Vec3::new(0.0, 0.0, 0.0);
            sim.players[21].vel = Vec3::ZERO;
            sim.ball.owner = Some(21);
            sim.ball.pos = Vec3::new(-0.5, BALL_RADIUS, 0.0);
            sim.step(FIXED_DT, &empty);
        }
        let mut sum_x = 0.0f32;
        for s in 1..=4 {
            sum_x += sim.players[s].pos.x;
        }
        let avg_x = sum_x / 4.0;
        assert!(
            avg_x > -36.0,
            "中场持球时主队四名后卫平均站位应远离底线 (> -36.0m)，实际: {avg_x:.2}m"
        );
    }

    #[test]
    fn defenders_actively_press_and_contest_dribbler() {
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        let mut sim = MatchSim::new(cfg, 802);
        sim.phase = MatchPhase::Playing;
        // 客队前锋在 -18m 带球进攻主队 -52.5m 球门，主队后卫在 -30m 门侧站位
        sim.players[21].pos = Vec3::new(-18.0, 0.0, 0.0);
        sim.players[21].has_ball = true;
        sim.ball.owner = Some(21);
        sim.ball.pos = Vec3::new(-18.5, BALL_RADIUS, 0.0);
        for s in 1..10 {
            sim.players[11 + s].pos = Vec3::new(15.0, 0.0, (s as f32 - 5.0) * 5.0);
        }
        for s in 5..11 {
            sim.players[s].pos = Vec3::new(20.0, 0.0, (s as f32 - 7.5) * 6.0);
        }
        for s in 1..=4 {
            sim.players[s].pos = Vec3::new(-30.0, 0.0, (s as f32 - 2.5) * 6.0);
        }

        let empty = FrameInput::default();
        let mut min_dist = f32::MAX;
        let mut contested = false;
        for _ in 0..180 {
            sim.step(FIXED_DT, &empty);
            let carrier_pos = sim.ball.pos;
            for s in 1..=4 {
                let d = sim.players[s].pos.dist_xz(carrier_pos);
                if d < min_dist {
                    min_dist = d;
                }
            }
            if sim.ball.owner != Some(21) || sim.stats[0].tackles > 0 {
                contested = true;
                break;
            }
        }
        assert!(
            min_dist < 1.8 || contested,
            "后卫应对持球突进的对手主动上抢贴防或抢断，最小距离: {min_dist:.2}m, contested={contested}"
        );
    }

    #[test]
    fn ai_utility_carrier_picks_open_teammate_over_blocked_lane() {
        use crate::ai::evaluate_best_pass_target;
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 803);
        sim.phase = MatchPhase::Playing;

        // 把其余队友和对手移到后场远端，避免干扰双目标对比
        for s in 1..11 {
            sim.players[s].pos = Vec3::new(-40.0, 0.0, (s as f32 - 5.0) * 4.0);
            sim.players[11 + s].pos = Vec3::new(-42.0, 0.0, (s as f32 - 5.0) * 4.0);
        }
        // 持球者 10 号在原点
        sim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(0.4, BALL_RADIUS, 0.0);

        // 队友 A (8 号) 传球线路被封堵且被贴身盯防
        sim.players[8].pos = Vec3::new(14.0, 0.0, -6.0);
        sim.players[12].pos = Vec3::new(7.0, 0.0, -3.0);
        sim.players[13].pos = Vec3::new(14.5, 0.0, -6.0);
        // 放置一名靠后的客队中卫，确保两名前锋 8 号与 9 号均处于合法不越位位置
        sim.players[14].pos = Vec3::new(28.0, 0.0, 0.0);

        // 队友 B (9 号) 处于空当且传球走廊畅通
        sim.players[9].pos = Vec3::new(14.0, 0.0, 8.0);

        let res = evaluate_best_pass_target(&sim, 10);
        assert_eq!(
            res.map(|(m, _, _)| m),
            Some(9),
            "效用函数应优先选择线路畅通且无人盯防的 9 号，而非被封堵的 8 号，实际: {res:?}"
        );
    }

    #[test]
    fn game_pace_is_measured_and_not_arcade_fast() {
        let cfg = MatchConfig::default();
        let sim = MatchSim::new(cfg, 901);
        for s in 0..11 {
            let p = &sim.players[s];
            let jog = p.move_speed_cap(false, false);
            let sprint = p.move_speed_cap(true, false);
            let dribble = p.move_speed_cap(false, true);
            assert!(
                (5.0..=6.6).contains(&jog),
                "球员 {} 常态跑速应在 [5.0, 6.6] m/s 范围内，实际: {jog:.2}",
                p.name
            );
            assert!(
                (6.2..=8.2).contains(&sprint),
                "球员 {} 冲刺跑速应在 [6.2, 8.2] m/s 范围内，实际: {sprint:.2}",
                p.name
            );
            assert!(
                dribble < jog,
                "球员 {} 带球速度应慢于无球跑动: dribble={dribble:.2}, jog={jog:.2}",
                p.name
            );
        }
    }

    #[test]
    fn goalkeeper_has_expressive_limb_animations() {
        use crate::sim::PlayerAction;

        let max_vert_diff = |a: &RenderSnapshot, b: &RenderSnapshot| -> f32 {
            assert_eq!(a.players_verts.len(), b.players_verts.len());
            let mut m = 0.0f32;
            for (va, vb) in a.players_verts.iter().zip(b.players_verts.iter()) {
                let d = ((va.pos[0] - vb.pos[0]).powi(2)
                    + (va.pos[1] - vb.pos[1]).powi(2)
                    + (va.pos[2] - vb.pos[2]).powi(2))
                .sqrt();
                if d > m {
                    m = d;
                }
            }
            m
        };

        let isolate_gk = |gk_idx: usize| -> MatchSim {
            let cfg = MatchConfig::default();
            let mut sim = MatchSim::new(cfg, 902);
            for i in 0..22 {
                sim.players[i].red_card = i != gk_idx;
            }
            // 把裁判移出视野，并归位门将
            sim.ref_pos = Vec3::new(0.0, 0.0, 0.0);
            sim.players[gk_idx].pos = Vec3::new(0.0, 0.0, 0.0);
            sim.players[gk_idx].facing = if gk_idx == 0 { 0.0 } else { std::f32::consts::PI };
            sim
        };

        // 1) GkHolding 抱球走动迈步动画
        let mut sim = isolate_gk(0);
        sim.players[0].action = PlayerAction::GkHolding;
        sim.players[0].action_timer = 0.0;
        sim.players[0].anim_speed = 2.0;
        sim.players[0].anim_phase = 0.2;
        let hold_a = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        sim.players[0].anim_phase = 1.8;
        let hold_b = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        assert!(
            max_vert_diff(&hold_a, &hold_b) > 0.08,
            "门将抱球走动时肢体应产生明显迈步动画"
        );

        // 2) 待机警觉重心微跳 & 侧滑步动画
        sim.players[0].action = PlayerAction::Normal;
        sim.players[0].anim_speed = 0.0;
        sim.players[0].vel = Vec3::ZERO;
        sim.players[0].anim_phase = 0.0;
        let idle_a = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        sim.players[0].anim_phase = 1.6;
        let idle_b = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        assert!(
            max_vert_diff(&idle_a, &idle_b) > 0.03,
            "门将待机时应有弹性重心起伏与双手准备动作"
        );
        sim.players[0].vel = Vec3::new(0.0, 0.0, 3.6);
        sim.players[0].anim_speed = 3.6;
        sim.players[0].anim_phase = 0.3;
        let shuf_a = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        sim.players[0].anim_phase = 1.9;
        let shuf_b = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        assert!(
            max_vert_diff(&shuf_a, &shuf_b) > 0.12,
            "门将侧滑步横移时应有明显肢体与屈膝步态"
        );

        // 3) GkDiving 三段扑救 + 主客队扑救方向均指向 +Z（修复客队反向扑救 bug）
        for &gk_idx in &[0usize, 11usize] {
            let mut s = isolate_gk(gk_idx);
            s.players[gk_idx].action = PlayerAction::GkDiving;
            s.players[gk_idx].dive_dir = 1.0;
            s.players[gk_idx].action_timer = 0.62;
            let d1 = RenderSnapshot::from_sim(&s, 16.0 / 9.0);
            s.players[gk_idx].action_timer = 0.34;
            let d2 = RenderSnapshot::from_sim(&s, 16.0 / 9.0);
            s.players[gk_idx].action_timer = 0.08;
            let d3 = RenderSnapshot::from_sim(&s, 16.0 / 9.0);
            assert!(
                max_vert_diff(&d1, &d2) > 0.15 && max_vert_diff(&d2, &d3) > 0.15,
                "门将 {gk_idx} 扑救应有起跳→滞空→落地三段动态变化"
            );
            // 仅看非裁判的门将顶点（前 ~640 顶点内位于原点附近，用 z 偏移符号判断）
            let mut g_sim = isolate_gk(gk_idx);
            g_sim.players[gk_idx].pos = Vec3::new(0.0, 0.0, 0.0);
            g_sim.ref_pos = Vec3::new(-40.0, 0.0, -30.0);
            g_sim.players[gk_idx].action = PlayerAction::GkDiving;
            g_sim.players[gk_idx].dive_dir = 1.0;
            g_sim.players[gk_idx].action_timer = 0.34;
            let dive_snap = RenderSnapshot::from_sim(&g_sim, 16.0 / 9.0);
            let mut sum_z = 0.0f32;
            let mut max_z = -1e9f32;
            let mut cnt = 0usize;
            for v in &dive_snap.players_verts {
                if v.pos[0].abs() < 4.0 && v.pos[1] > 0.2 {
                    sum_z += v.pos[2];
                    if v.pos[2] > max_z {
                        max_z = v.pos[2];
                    }
                    cnt += 1;
                }
            }
            let mean_z = sum_z / cnt.max(1) as f32;
            assert!(
                mean_z > 0.15 && max_z > 0.90,
                "门将 {gk_idx} (facing={:.2}) dive_dir=+1.0 应朝 +Z 飞身舒展扑救，实际 mean_z={mean_z:.3}, max_z={max_z:.3}",
                g_sim.players[gk_idx].facing
            );
        }

        // 4) GkThrowing 手抛球蓄力→甩臂动作差异
        let mut ts = isolate_gk(0);
        ts.ref_pos = Vec3::new(-40.0, 0.0, -30.0);
        ts.players[0].action = PlayerAction::GkThrowing;
        ts.players[0].action_timer = 0.42;
        let th_start = RenderSnapshot::from_sim(&ts, 16.0 / 9.0);
        ts.players[0].action_timer = 0.08;
        let th_rel = RenderSnapshot::from_sim(&ts, 16.0 / 9.0);
        assert!(
            max_vert_diff(&th_start, &th_rel) > 0.25,
            "门将手抛球蓄力与出手动作应有明显甩臂差异"
        );
    }

    #[test]
    fn ball_contact_respects_realistic_physical_dimensions() {
        use crate::sim::PlayerAction;

        let isolate_one = |idx: usize, pos: Vec3, facing: f32| -> MatchSim {
            let cfg = MatchConfig::default();
            let mut sim = MatchSim::new(cfg, 950);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].red_card = i != idx;
            }
            sim.players[idx].pos = pos;
            sim.players[idx].facing = facing;
            sim.players[idx].vel = Vec3::ZERO;
            sim.players[idx].kick_cd = 0.0;
            sim.players[idx].action = PlayerAction::Normal;
            sim.ball.owner = None;
            sim.ball.pass_team = None;
            sim.ball.was_shot = false;
            sim
        };

        // 1) 侧方、身后与头顶高空飞过的球不得被“磁力吸住”
        for (label, bpos) in [
            ("side_0.85m", Vec3::new(0.0, BALL_RADIUS, 0.85)),
            ("behind_1.0m", Vec3::new(-1.0, BALL_RADIUS, 0.0)),
            ("overhead_2.10m", Vec3::new(0.0, 2.10, 0.0)),
        ] {
            let mut sim = isolate_one(10, Vec3::new(0.0, 0.0, 0.0), 0.0);
            sim.ball.pos = bpos;
            sim.ball.vel = Vec3::ZERO;
            sim.resolve_ball_interactions(FIXED_DT, bpos);
            assert_eq!(sim.ball.owner, None, "{label}: 球离身体过远不应被吸附控球");
        }

        // 2) 滚至脚前的球应自然停球控球
        let mut sim_ok = isolate_one(10, Vec3::new(0.0, 0.0, 0.0), 0.0);
        let front_ball = Vec3::new(0.45, BALL_RADIUS, 0.10);
        sim_ok.ball.pos = front_ball;
        sim_ok.ball.vel = Vec3::new(-3.0, 0.0, 0.0);
        sim_ok.resolve_ball_interactions(FIXED_DT, Vec3::new(0.55, BALL_RADIUS, 0.10));
        assert_eq!(sim_ok.ball.owner, Some(10), "脚前贴近的慢速球应正常停球");

        // 3) 32 m/s 爆射扫掠穿过后卫腿部：CCD 不穿透且物理折射反弹而非粘脚
        let mut sim_ccd = isolate_one(2, Vec3::new(0.0, 0.0, 0.0), 0.0);
        let prev_bp = Vec3::new(1.2, 0.35, 0.10);
        let cur_bp = Vec3::new(-1.2, 0.35, 0.10);
        sim_ccd.ball.pos = cur_bp;
        sim_ccd.ball.vel = Vec3::new(-32.0, 0.0, 0.0);
        sim_ccd.ball.was_shot = true;
        sim_ccd.ball.shot_team = 1;
        sim_ccd.ball.last_touch_team = 1;
        sim_ccd.resolve_ball_interactions(FIXED_DT, prev_bp);
        assert_eq!(sim_ccd.ball.owner, None, "高速爆射封堵应产生反弹而非直接粘脚控球");
        assert!(
            sim_ccd.ball.vel.x > -2.0 && sim_ccd.ball.vel.len() < 15.0,
            "高速爆射被身体封堵后应减速并改变方向, vel={:?}",
            sim_ccd.ball.vel
        );

        // 4) 身后 1.25m 且球距 1.8m 的抢断不得隔空断球
        let mut sim_tkl = MatchSim::new(MatchConfig::default(), 951);
        sim_tkl.phase = MatchPhase::Playing;
        sim_tkl.players[21].pos = Vec3::new(0.0, 0.0, 0.0);
        sim_tkl.players[21].has_ball = true;
        sim_tkl.ball.owner = Some(21);
        sim_tkl.ball.pos = Vec3::new(0.55, BALL_RADIUS, 0.0);
        sim_tkl.players[2].pos = Vec3::new(-1.25, 0.0, 0.0);
        sim_tkl.players[2].kick_cd = 0.0;
        sim_tkl.players[2].defense = 1.0;
        sim_tkl.attempt_standing_tackle(2);
        assert_eq!(sim_tkl.ball.owner, Some(21), "距离球 1.8m 远时站立抢断不应隔空断球");

        // 5) 门将飞身扑救按方向胶囊体判定：扑救侧可扑到，脚后反侧不穿模ghost-save
        let mut sim_gk_hit = isolate_one(0, Vec3::new(0.0, 0.0, 0.0), 0.0);
        sim_gk_hit.players[0].action = PlayerAction::GkDiving;
        sim_gk_hit.players[0].dive_dir = 1.0;
        sim_gk_hit.players[0].gk = 0.99;
        let dive_side_ball = Vec3::new(0.0, 0.65, 1.15);
        sim_gk_hit.ball.pos = dive_side_ball;
        sim_gk_hit.ball.vel = Vec3::new(-18.0, 0.0, 0.0);
        sim_gk_hit.ball.was_shot = true;
        sim_gk_hit.ball.shot_team = 1;
        sim_gk_hit.resolve_ball_interactions(FIXED_DT, Vec3::new(0.6, 0.65, 1.15));
        assert!(
            sim_gk_hit.ball.owner == Some(0) || !sim_gk_hit.ball.was_shot,
            "扑救侧手臂伸展处的射门应被门将扑出或抱住"
        );

        let mut sim_gk_miss = isolate_one(0, Vec3::new(0.0, 0.0, 0.0), 0.0);
        sim_gk_miss.players[0].action = PlayerAction::GkDiving;
        sim_gk_miss.players[0].dive_dir = 1.0;
        let back_side_ball = Vec3::new(0.0, 0.65, -1.05);
        sim_gk_miss.ball.pos = back_side_ball;
        sim_gk_miss.ball.vel = Vec3::new(-18.0, 0.0, 0.0);
        sim_gk_miss.ball.was_shot = true;
        sim_gk_miss.ball.shot_team = 1;
        sim_gk_miss.resolve_ball_interactions(FIXED_DT, Vec3::new(0.6, 0.65, -1.05));
        assert!(
            sim_gk_miss.ball.owner.is_none() && sim_gk_miss.ball.was_shot,
            "门将扑向 +Z 时不应隔空扑到脚后 -Z 处的射门"
        );
    }

    #[test]
    fn player_locomotion_has_realistic_accel_decel_and_inertia() {
        use crate::sim::PlayerAction;

        let make_runner = || {
            let mut sim = MatchSim::new(MatchConfig::default(), 980);
            let p = &mut sim.players[10];
            p.pos = Vec3::ZERO;
            p.vel = Vec3::ZERO;
            p.facing = 0.0;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.action = PlayerAction::Normal;
            p.action_timer = 0.0;
            sim
        };

        // 1) 起步渐进加速 + 前倾发力姿态
        let mut s1 = make_runner();
        let top = s1.players[10].move_speed_cap(true, false);
        for _ in 0..6 {
            s1.players[10].steer_with_inertia(Vec3::X, top, FIXED_DT, None);
        }
        let spd_6 = s1.players[10].vel.xz_len();
        assert!(
            spd_6 < top * 0.55 && s1.players[10].lean_pitch < -0.05,
            "起步 0.10s 不应瞬间达满速且应前倾发力: spd_6={spd_6:.2}, top={top:.2}, lean_pitch={:.3}",
            s1.players[10].lean_pitch
        );
        for _ in 0..44 {
            s1.players[10].steer_with_inertia(Vec3::X, top, FIXED_DT, None);
        }
        let spd_50 = s1.players[10].vel.xz_len();
        assert!(
            spd_50 > top * 0.85,
            "持续冲刺 0.83s 应平滑加速至接近满速: spd_50={spd_50:.2}, top={top:.2}"
        );

        // 2) 松杆急停惯性滑步 + 后仰制动姿态
        let mut s2 = make_runner();
        s2.players[10].vel = Vec3::new(7.0, 0.0, 0.0);
        for _ in 0..6 {
            s2.players[10].steer_with_inertia(Vec3::ZERO, 0.0, FIXED_DT, None);
        }
        assert!(
            s2.players[10].vel.xz_len() > 4.5 && s2.players[10].lean_pitch > 0.05,
            "急停 0.10s 应保留前冲惯性且身体后仰制动: spd={:.2}, lean_pitch={:.3}",
            s2.players[10].vel.xz_len(),
            s2.players[10].lean_pitch
        );
        for _ in 0..39 {
            s2.players[10].steer_with_inertia(Vec3::ZERO, 0.0, FIXED_DT, None);
        }
        assert!(
            s2.players[10].vel.xz_len() < 0.2,
            "松杆制动 0.75s 内应平滑停稳: spd={:.2}",
            s2.players[10].vel.xz_len()
        );

        // 3) 180° 锐角折返先滑步制动再反向加速
        let mut s3 = make_runner();
        s3.players[10].vel = Vec3::new(7.0, 0.0, 0.0);
        for _ in 0..6 {
            s3.players[10].steer_with_inertia(Vec3::new(-1.0, 0.0, 0.0), 7.0, FIXED_DT, None);
        }
        assert!(
            s3.players[10].vel.x > 2.5,
            "180° 折返 0.10s 仍应保留正向制动惯性: vel_x={:.2}",
            s3.players[10].vel.x
        );
        for _ in 0..49 {
            s3.players[10].steer_with_inertia(Vec3::new(-1.0, 0.0, 0.0), 7.0, FIXED_DT, None);
        }
        assert!(
            s3.players[10].vel.x < -2.0,
            "180° 折返 0.92s 内应完成减速并反向加速: vel_x={:.2}",
            s3.players[10].vel.x
        );

        // 4) 高速转弯弧线 + 向心侧倾压弯
        let mut s4 = make_runner();
        s4.players[10].vel = Vec3::new(7.0, 0.0, 0.0);
        for _ in 0..6 {
            s4.players[10].steer_with_inertia(Vec3::Z, 7.0, FIXED_DT, None);
        }
        assert!(
            s4.players[10].vel.x > 4.0
                && s4.players[10].vel.z > 0.8
                && s4.players[10].lean_roll > 0.08,
            "高速转向 0.10s 应呈弧线切弯且产生向心侧倾: vel={:?}, lean_roll={:.3}",
            s4.players[10].vel,
            s4.players[10].lean_roll
        );

        // 5) 踢球随摆撑地惯性减速
        let mut s5 = make_runner();
        s5.players[10].vel = Vec3::new(5.5, 0.0, 0.0);
        s5.players[10].action = PlayerAction::Kicking;
        s5.players[10].action_timer = 0.30;
        for _ in 0..15 {
            s5.step_players(FIXED_DT);
        }
        let k_spd = s5.players[10].vel.xz_len();
        assert!(
            k_spd > 1.5 && k_spd < 4.5,
            "踢球随摆期间应自然撑地减速而非定格或无摩擦滑行: k_spd={k_spd:.2}"
        );
    }

    #[test]
    fn shot_has_windup_charge_and_matching_animation() {
        use crate::math::Vec2;
        use crate::sim::PlayerAction;

        let max_vert_diff = |a: &RenderSnapshot, b: &RenderSnapshot| -> f32 {
            assert_eq!(a.players_verts.len(), b.players_verts.len());
            let mut m = 0.0f32;
            for (va, vb) in a.players_verts.iter().zip(b.players_verts.iter()) {
                let d = ((va.pos[0] - vb.pos[0]).powi(2)
                    + (va.pos[1] - vb.pos[1]).powi(2)
                    + (va.pos[2] - vb.pos[2]).powi(2))
                .sqrt();
                if d > m {
                    m = d;
                }
            }
            m
        };

        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        let mut sim = MatchSim::new(cfg, 990);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].red_card = i != 10;
        }
        sim.ref_pos = Vec3::new(-40.0, 0.0, -30.0);
        sim.players[10].pos = Vec3::new(PITCH_HALF_X - 22.0, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.players[10].vel = Vec3::ZERO;
        sim.players[10].has_ball = true;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(PITCH_HALF_X - 21.5, BALL_RADIUS, 0.0);

        // 1) 发起射门不会瞬间出球，而是先进入 ShotWindup 蓄力引腿阶段
        sim.begin_shot_windup(10, Vec2::new(1.0, 0.0), 0.70, false, false, false);
        assert_eq!(sim.ball.owner, Some(10), "射门蓄力首帧球应仍在脚下");
        assert_eq!(sim.players[10].action, PlayerAction::ShotWindup);
        assert!(sim.pending_shot.is_some());

        // 2) 蓄力早期 vs 后摆拉弓顶点 vs 击球高随摆三阶段 3D 动作差异明显
        sim.players[10].shot_windup_frac = 0.20;
        let p_early = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        sim.players[10].shot_windup_frac = 0.75;
        let p_peak = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        sim.players[10].action = PlayerAction::Kicking;
        sim.players[10].action_timer = 0.20;
        let p_follow = RenderSnapshot::from_sim(&sim, 16.0 / 9.0);
        assert!(
            max_vert_diff(&p_early, &p_peak) > 0.25 && max_vert_diff(&p_peak, &p_follow) > 0.25,
            "射门动作在蓄力早期→后摆拉弓→高随摆间应有显著 3D 肢体差异"
        );

        // 恢复蓄力状态并推进帧循环，确认到点后正常完成射门
        sim.players[10].action = PlayerAction::ShotWindup;
        sim.players[10].shot_windup_frac = 0.10;
        let empty = FrameInput::default();
        let mut fired = false;
        for _ in 0..35 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner.is_none() && sim.stats[0].shots == 1 {
                fired = true;
                break;
            }
        }
        assert!(fired, "蓄力引腿完成后应自动击球射门");
        assert!(sim.ball.vel.x > 20.0, "蓄力射门球速应有力, vx={:.1}", sim.ball.vel.x);
        assert_eq!(sim.players[10].action, PlayerAction::Kicking);

        // 3) 物理打断测试：引腿期间球被抢走则立即取消待发猛射
        let mut sim2 = MatchSim::new(cfg, 991);
        sim2.phase = MatchPhase::Playing;
        sim2.players[10].pos = Vec3::new(20.0, 0.0, 0.0);
        sim2.players[10].has_ball = true;
        sim2.ball.owner = Some(10);
        sim2.begin_shot_windup(10, Vec2::new(1.0, 0.0), 0.75, false, false, false);
        assert!(sim2.pending_shot.is_some());
        // 模拟后卫断走皮球
        sim2.players[10].has_ball = false;
        sim2.ball.owner = Some(12);
        sim2.players[12].has_ball = true;
        sim2.step(FIXED_DT, &empty);
        assert!(sim2.pending_shot.is_none(), "蓄力期间失球应立即打断射门");
        assert_eq!(sim2.stats[0].shots, 0, "被打断的射门不得继续幽灵出球");
    }

    #[test]
    fn first_touch_trap_dribble_rhythm_and_human_reaction() {
        use crate::sim::PlayerAction;

        let max_vert_diff = |a: &RenderSnapshot, b: &RenderSnapshot| -> f32 {
            assert_eq!(a.players_verts.len(), b.players_verts.len());
            let mut m = 0.0f32;
            for (va, vb) in a.players_verts.iter().zip(b.players_verts.iter()) {
                let d = ((va.pos[0] - vb.pos[0]).powi(2)
                    + (va.pos[1] - vb.pos[1]).powi(2)
                    + (va.pos[2] - vb.pos[2]).powi(2))
                .sqrt();
                if d > m {
                    m = d;
                }
            }
            m
        };

        // 1) 高空传球胸部停球缓冲 + 真实落体 + 明显 3D 停球动作
        let mut s1 = MatchSim::new(MatchConfig::default(), 995);
        s1.phase = MatchPhase::Playing;
        for i in 0..22 {
            s1.players[i].red_card = i != 10;
        }
        s1.ref_pos = Vec3::new(-40.0, 0.0, -30.0);
        s1.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
        s1.players[10].facing = 0.0;
        s1.players[10].vel = Vec3::ZERO;
        s1.players[10].kick_cd = 0.0;
        let idle_snap = RenderSnapshot::from_sim(&s1, 16.0 / 9.0);

        s1.ball.owner = None;
        s1.ball.pass_team = Some(0);
        s1.ball.pos = Vec3::new(0.35, 1.25, 0.0);
        s1.ball.vel = Vec3::new(-13.0, 0.0, 0.0);
        s1.resolve_ball_interactions(FIXED_DT, Vec3::new(0.60, 1.25, 0.0));
        assert_eq!(s1.ball.owner, Some(10));
        assert_eq!(s1.players[10].action, PlayerAction::Trapping);
        assert!(s1.players[10].trap_high, "高空球应触发胸部停球标志");
        assert!(s1.players[10].action_timer >= 0.18 && s1.players[10].kick_cd >= 0.16);
        let trap_snap = RenderSnapshot::from_sim(&s1, 16.0 / 9.0);
        assert!(
            max_vert_diff(&idle_snap, &trap_snap) > 0.18,
            "胸部停球动作应与站立待机有明显 3D 差异"
        );
        s1.step_ball_physics(FIXED_DT, false);
        assert!(
            s1.ball.pos.y > BALL_RADIUS + 0.5,
            "高空停球不应瞬间贴地，应按重力缓冲回落, y={:.2}",
            s1.ball.pos.y
        );

        // 2) 节奏性步间触球盘带（球在步间滚出再被追上轻推，而非磁铁焊死）
        let mut s2 = MatchSim::new(MatchConfig::default(), 996);
        s2.phase = MatchPhase::Playing;
        s2.players[10].pos = Vec3::new(-10.0, 0.0, 0.0);
        s2.players[10].facing = 0.0;
        s2.players[10].vel = Vec3::new(5.6, 0.0, 0.0);
        s2.players[10].has_ball = true;
        s2.players[10].action = PlayerAction::Normal;
        s2.players[10].dribble_touch_cd = 0.0;
        s2.ball.owner = Some(10);
        s2.ball.pos = Vec3::new(-9.5, BALL_RADIUS, 0.0);
        s2.ball.vel = Vec3::new(5.6, 0.0, 0.0);
        let mut min_d = f32::MAX;
        let mut max_d = 0.0f32;
        for _ in 0..60 {
            s2.players[10].vel = Vec3::new(5.6, 0.0, 0.0);
            s2.step_players(FIXED_DT);
            s2.step_ball_physics(FIXED_DT, true);
            let d = s2.players[10].pos.dist_xz(s2.ball.pos);
            if d < min_d {
                min_d = d;
            }
            if d > max_d {
                max_d = d;
            }
        }
        assert!(
            max_d > 0.72 && (max_d - min_d) > 0.22,
            "带球应呈一推一跟的节奏性触球过程而非焊死固定偏移: min_d={min_d:.2}, max_d={max_d:.2}"
        );

        // 3) 空当持球 AI 应先停稳带球推进再出球，而非一脚乒乓出球
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        let mut s3 = MatchSim::new(cfg, 997);
        s3.phase = MatchPhase::Playing;
        for i in 0..11 {
            s3.players[i].pos = Vec3::new(-38.0, 0.0, (i as f32 - 5.0) * 5.0);
        }
        for s in 1..10 {
            s3.players[11 + s].pos = Vec3::new(22.0, 0.0, (s as f32 - 5.0) * 5.0);
        }
        s3.players[21].pos = Vec3::new(0.0, 0.0, 0.0);
        s3.players[21].facing = std::f32::consts::PI;
        s3.players[21].has_ball = true;
        s3.players[21].possession_time = 0.0;
        s3.ball.owner = Some(21);
        s3.ball.pos = Vec3::new(-0.5, BALL_RADIUS, 0.0);
        let empty = FrameInput::default();
        for _ in 0..20 {
            s3.step(FIXED_DT, &empty);
        }
        assert_eq!(
            s3.ball.owner,
            Some(21),
            "空当控球 AI 前 0.33s 应继续带球推进而非瞬间乒乓出球"
        );

        // 4) 无球防守球员存在错峰视觉反应延迟，球位突变后不会第 1 帧瞬间锁死新目标
        let mut s4 = MatchSim::new(cfg, 998);
        s4.phase = MatchPhase::Playing;
        s4.players[21].pos = Vec3::new(-20.0, 0.0, 0.0);
        s4.ball.owner = Some(21);
        s4.ball.pos = Vec3::new(-20.5, BALL_RADIUS, 0.0);
        let initial_cache = Vec3::new(-25.0, 0.0, 0.0);
        s4.players[3].ai_cached_target = initial_cache;
        s4.players[3].ai_react_timer = 0.22;
        s4.players[3].pos = Vec3::new(-26.0, 0.0, 4.0);
        // 球突然转移到另一侧远端
        s4.players[21].pos = Vec3::new(30.0, 0.0, 20.0);
        s4.ball.pos = Vec3::new(29.5, BALL_RADIUS, 20.0);
        s4.step(FIXED_DT, &empty);
        assert!(
            s4.players[3].ai_cached_target.dist_xz(initial_cache) < 0.01,
            "无球球员在反应延迟计时器未到期时不应第 1 帧瞬间切换目标"
        );
        for _ in 0..18 {
            s4.step(FIXED_DT, &empty);
        }
        assert!(
            s4.players[3].ai_cached_target.dist_xz(initial_cache) > 1.0,
            "经过 ~0.30s 反应延迟后无球球员应更新目标至新球区"
        );
    }

    #[test]
    fn ai_final_third_prefers_forward_attack_over_backpass() {
        use crate::ai::evaluate_best_pass_target;

        // 1) 前场进攻：宁可传给前方半受压前锋 9 号，也不回传给完全空位但远在身后的中卫 2 号
        let cfg = MatchConfig::default();
        let mut s1 = MatchSim::new(cfg, 999);
        s1.phase = MatchPhase::Playing;
        for s in 1..11 {
            s1.players[s].pos = Vec3::new(-40.0, 0.0, (s as f32 - 5.0) * 4.0);
            s1.players[11 + s].pos = Vec3::new(-38.0, 0.0, (s as f32 - 5.0) * 4.0);
        }
        s1.players[10].pos = Vec3::new(30.0, 0.0, 6.0);
        s1.ball.owner = Some(10);
        s1.ball.pos = Vec3::new(30.5, BALL_RADIUS, 6.0);
        s1.players[2].pos = Vec3::new(2.0, 0.0, 4.0); // 身后空位中卫
        s1.players[9].pos = Vec3::new(38.0, 0.0, -4.0); // 前场进攻队友
        s1.players[12].pos = Vec3::new(39.5, 0.0, -7.2); // 轻微贴防 recv_space ~3.5m
        s1.players[13].pos = Vec3::new(43.0, 0.0, 0.0); // 拖后中卫确保 9 号不越位

        let res1 = evaluate_best_pass_target(&s1, 10);
        assert_eq!(
            res1.map(|(m, _, _)| m),
            Some(9),
            "前场应优先向前找 9 号进攻而非回传给 2 号中卫，实际: {res1:?}"
        );

        // 2) 下底倒三角回敲禁区点球点 > 回传给中场后卫
        let mut s2 = MatchSim::new(cfg, 1000);
        s2.phase = MatchPhase::Playing;
        for s in 1..11 {
            s2.players[s].pos = Vec3::new(-38.0, 0.0, (s as f32 - 5.0) * 4.0);
            s2.players[11 + s].pos = Vec3::new(-36.0, 0.0, (s as f32 - 5.0) * 4.0);
        }
        s2.players[8].pos = Vec3::new(44.0, 0.0, 16.0); // 底线边锋
        s2.ball.owner = Some(8);
        s2.ball.pos = Vec3::new(44.0, BALL_RADIUS, 15.5);
        s2.players[9].pos = Vec3::new(39.0, 0.0, 1.0); // 点球点包抄中锋
        s2.players[2].pos = Vec3::new(10.0, 0.0, 12.0); // 远端身后中卫
        s2.players[12].pos = Vec3::new(43.0, 0.0, -3.0);

        let res2 = evaluate_best_pass_target(&s2, 8);
        assert_eq!(
            res2.map(|(m, _, _)| m),
            Some(9),
            "底线边锋应优先倒三角回敲点球点 9 号而非长距离回传中卫 2 号，实际: {res2:?}"
        );

        // 3) 客队 AI 前场无压迫持球且所有队友都在身后时，拒绝无意义回传并继续向球门推进或起脚射门
        let mut s3 = MatchSim::new(cfg, 1001);
        s3.phase = MatchPhase::Playing;
        for s in 1..11 {
            s3.players[s].pos = Vec3::new(-42.0, 0.0, (s as f32 - 5.0) * 5.0);
        }
        for s in 1..10 {
            s3.players[11 + s].pos = Vec3::new(-2.0, 0.0, (s as f32 - 5.0) * 4.5);
        }
        s3.players[21].pos = Vec3::new(-26.0, 0.0, 6.0); // 客队向 -X 进攻
        s3.players[21].facing = std::f32::consts::PI;
        s3.players[21].has_ball = true;
        s3.players[21].possession_time = 1.2;
        s3.ball.owner = Some(21);
        s3.ball.pos = Vec3::new(-26.5, BALL_RADIUS, 6.0);
        let empty = FrameInput::default();
        for _ in 0..90 {
            s3.step(FIXED_DT, &empty);
        }
        let attacked = s3.stats[1].shots > 0
            || s3.pending_shot.is_some()
            || s3.players[21].pos.x < -30.0;
        assert!(
            attacked,
            "前场空当不应盲目回传，而应推进或起脚射门: x={:.2}, shots={}, owner={:?}",
            s3.players[21].pos.x,
            s3.stats[1].shots,
            s3.ball.owner
        );
    }

    #[test]
    fn throw_in_tactical_ai_gathers_and_moves_players_near_spot() {
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        let mut sim = MatchSim::new(cfg, 1002);
        sim.phase = MatchPhase::Playing;

        // 模拟球被解围出 +PITCH_HALF_Z 边线：所有外场球员散布在远端弱侧 (-18..-26m)
        for s in 1..11 {
            sim.players[s].pos = Vec3::new(-22.0 + s as f32 * 5.0, 0.0, -18.0 - (s % 3) as f32 * 4.0);
            sim.players[11 + s].pos = Vec3::new(-20.0 + s as f32 * 5.0, 0.0, -20.0 - (s % 3) as f32 * 3.0);
        }

        sim.start_throw_in(1, 14.0, PITCH_HALF_Z);
        sim.phase_timer = 1.6;
        let throw_pos = sim.set_piece_pos;
        let taker = sim.set_piece_taker;
        let init_pos: Vec<Vec3> = sim.players.iter().map(|p| p.pos).collect();

        // 推进 45 帧 (0.75s) 界外球跑位准备阶段
        let empty = FrameInput::default();
        for _ in 0..45 {
            sim.step(FIXED_DT, &empty);
        }

        assert_eq!(sim.phase, MatchPhase::ThrowIn, "0.75s 后应仍处于界外球准备阶段");
        assert!(
            sim.players[taker].pos.dist_xz(init_pos[taker]) < 0.05,
            "掷球手应稳站边线发球点"
        );
        assert_eq!(
            sim.players[taker].action,
            crate::sim::PlayerAction::ThrowInHold,
            "掷球手等待期间应保持双手举球过顶姿态"
        );

        let mut moved_mates = 0usize;
        for s in 1..11 {
            let i = 11 + s;
            if i == taker {
                continue;
            }
            let disp = sim.players[i].pos.dist_xz(init_pos[i]);
            let d_spot = sim.players[i].pos.dist_xz(throw_pos);
            if disp > 1.2 && d_spot < 18.0 {
                moved_mates += 1;
            }
        }
        assert!(
            moved_mates >= 3,
            "至少应有 3 名发球方队友积极跑动并靠近界外球点 (moved_mates={moved_mates})"
        );

        let mut moved_defs = 0usize;
        for s in 1..11 {
            let disp = sim.players[s].pos.dist_xz(init_pos[s]);
            let d_spot = sim.players[s].pos.dist_xz(throw_pos);
            if disp > 1.0 && d_spot < 20.0 {
                moved_defs += 1;
            }
        }
        assert!(
            moved_defs >= 3,
            "至少应有 3 名防守方球员积极移动并在发球点附近紧逼盯防 (moved_defs={moved_defs})"
        );

        for s in 0..11 {
            let d_spot = sim.players[s].pos.dist_xz(throw_pos);
            assert!(
                d_spot >= 2.0,
                "防守球员 {s} 违反 FIFA 第 15 条 2m 退距规则: dist={d_spot:.2}"
            );
        }

        // 继续推进直到 AI 完成掷球进入比赛
        let mut played = false;
        for _ in 0..120 {
            sim.step(FIXED_DT, &empty);
            if sim.phase == MatchPhase::Playing {
                played = true;
                break;
            }
        }
        assert!(played, "AI 界外球应在超时前正常掷出进入 Playing");
        assert!(
            sim.ball.vel.z < -1.0 && sim.ball.vel.xz_len() > 8.0,
            "界外球应向场内有效掷出: vel={:?}",
            sim.ball.vel
        );
        assert_eq!(sim.ball.offside_mask, 0, "界外球不应产生越位标记 (offside_mask == 0)");
        let rc = sim.pass_receiver.expect("AI 界外球应锁定附近的接球队友");
        assert!(
            rc / 11 == 1 && rc != taker,
            "接球目标应为本方非发球手队友: rc={rc}, taker={taker}"
        );
        assert!(
            sim.players[rc].pos.dist_xz(throw_pos) < 24.0,
            "接球目标应位于发球点 24m 范围内: dist={:.2}",
            sim.players[rc].pos.dist_xz(throw_pos)
        );
    }

    #[test]
    fn dribble_engine_has_no_floating_teleports_or_rubber_band() {
        let mut sim = MatchSim::new(MatchConfig::default(), 1003);
        sim.phase = MatchPhase::Playing;
        sim.players[10].pos = Vec3::new(-10.0, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.players[10].vel = Vec3::new(5.6, 0.0, 0.0);
        sim.players[10].has_ball = true;
        sim.players[10].action = crate::sim::PlayerAction::Normal;
        sim.players[10].dribble_touch_cd = 0.0;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(-9.5, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::new(5.6, 0.0, 0.0);

        // 1) 直线带球 60 帧：离散踢出 ~1.0..1.4m 后自由滚动再追上踢下一脚
        let mut min_d = f32::MAX;
        let mut max_d = 0.0f32;
        let mut kick_triggers = 0usize;
        let mut prev_kt = 0.0f32;
        for _ in 0..60 {
            let prev_bp = sim.ball.pos;
            sim.players[10].vel = Vec3::new(5.6, 0.0, 0.0);
            sim.players[10].facing = 0.0;
            sim.step_players(FIXED_DT);
            sim.step_ball_physics(FIXED_DT, true);
            if sim.players[10].dribble_kick_timer > prev_kt {
                kick_triggers += 1;
            }
            prev_kt = sim.players[10].dribble_kick_timer;
            let jump = sim.ball.pos.dist_xz(prev_bp);
            let max_step = sim.ball.vel.xz_len() * FIXED_DT + 0.10;
            assert!(
                jump <= max_step,
                "直线带球出现异常瞬移跳变: jump={jump:.3}m, max_step={max_step:.3}m"
            );
            let d = sim.players[10].pos.dist_xz(sim.ball.pos);
            if d < min_d {
                min_d = d;
            }
            if d > max_d {
                max_d = d;
            }
        }
        assert!(
            min_d >= 0.34 && max_d > 0.90 && max_d <= 1.48 && (max_d - min_d) > 0.30,
            "带球应呈离散踢出再追上的节奏而非贴死脚踝: min_d={min_d:.2}, max_d={max_d:.2}"
        );
        assert!(kick_triggers >= 1, "直线带球应至少触发 1 次离散脚踢动画: kicks={kick_triggers}");

        // 2) 突然 90° 急转变向 35 帧：无瞬移、一脚扣向新方向并稳稳跟随
        for _ in 0..35 {
            let prev_bp = sim.ball.pos;
            let prev_v = sim.ball.vel;
            sim.players[10].vel = Vec3::new(0.0, 0.0, 5.2);
            sim.players[10].facing = std::f32::consts::FRAC_PI_2;
            sim.step_players(FIXED_DT);
            sim.step_ball_physics(FIXED_DT, true);
            let jump = sim.ball.pos.dist_xz(prev_bp);
            let max_step = prev_v.xz_len().max(sim.ball.vel.xz_len()) * FIXED_DT + 0.12;
            assert!(
                jump <= max_step,
                "急转变向出现异常球体瞬移: jump={jump:.3}m, max_step={max_step:.3}m"
            );
        }
        assert_eq!(sim.ball.owner, Some(10), "90° 急转变向不应丢球");
        assert!(
            sim.players[10].pos.dist_xz(sim.ball.pos) < 1.35,
            "90° 急转变向后球应在可控踢球范围内: d={:.2}m",
            sim.players[10].pos.dist_xz(sim.ball.pos)
        );

        // 3) 急停静止且球在身前 1.0m 滚动：球应继续自然前滚，绝不能被磁吸拉回球员脚下
        sim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[10].vel = Vec3::ZERO;
        sim.players[10].facing = 0.0;
        sim.players[10].has_ball = true;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(1.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::new(2.0, 0.0, 0.0);
        for _ in 0..10 {
            sim.step_ball_physics(FIXED_DT, true);
        }
        assert!(
            sim.ball.pos.x > 1.0 && sim.ball.vel.x >= 0.0,
            "急停时前方滚动的球不应被磁吸拉回脚下: x={:.2}, vx={:.2}",
            sim.ball.pos.x,
            sim.ball.vel.x
        );

        // 4) 练习模式连续蛇形绕桩：离散脚踢推进变向、不丢球、不瞬移
        let mut pcfg = MatchConfig::default();
        pcfg.practice_mode = true;
        let mut psim = MatchSim::new(pcfg, 1006);
        let mut slalom_max_d = 0.0f32;
        let mut slalom_kicks = 0usize;
        let mut s_prev_kt = 0.0f32;
        for f in 0..168 {
            let sy = if (f / 28) % 2 == 0 { 0.55 } else { -0.55 };
            let mut inp = FrameInput::default();
            inp.move_vec = crate::math::Vec2::new(0.85, sy);
            let prev_bp = psim.ball.pos;
            let prev_v = psim.ball.vel;
            psim.step(FIXED_DT, &inp);
            assert_eq!(psim.ball.owner, Some(10), "绕桩变向第 {f} 帧意外丢球");
            if psim.players[10].dribble_kick_timer > s_prev_kt {
                slalom_kicks += 1;
            }
            s_prev_kt = psim.players[10].dribble_kick_timer;
            let jump = psim.ball.pos.dist_xz(prev_bp);
            let max_step = prev_v.xz_len().max(psim.ball.vel.xz_len()) * FIXED_DT + 0.12;
            assert!(
                jump <= max_step,
                "绕桩变向第 {f} 帧球体异常跳变: jump={jump:.3}m, max_step={max_step:.3}m"
            );
            let d = psim.players[10].pos.dist_xz(psim.ball.pos);
            if d > slalom_max_d {
                slalom_max_d = d;
            }
        }
        assert!(
            slalom_max_d > 0.75 && slalom_max_d < 1.55,
            "连续蛇形绕桩期间球应被脚踢出又稳稳控住 (0.75..1.55m): max_d={slalom_max_d:.2}m"
        );
        assert!(
            slalom_kicks >= 3,
            "连续蛇形绕桩应触发多次离散扣球动作: slalom_kicks={slalom_kicks}"
        );
        assert!(
            psim.players[10].pos.x > -4.0,
            "连续蛇形绕桩应顺畅向前推进: x={:.2}",
            psim.players[10].pos.x
        );

        // 5) 全速冲刺 180° 急停折返 + 90° 侧切：全程紧跟不丢球、无瞬移
        let mut hcfg = MatchConfig::default();
        hcfg.practice_mode = true;
        let mut hsim = MatchSim::new(hcfg, 1007);
        let mut peak_x = hsim.players[10].pos.x;
        let mut hairpin_max_d = 0.0f32;
        for f in 0..135 {
            let mut inp = FrameInput::default();
            inp.sprint.held = true;
            inp.move_vec = if f < 45 {
                crate::math::Vec2::new(1.0, 0.0)
            } else if f < 90 {
                crate::math::Vec2::new(-1.0, 0.0)
            } else {
                crate::math::Vec2::new(0.0, 1.0)
            };
            let prev_bp = hsim.ball.pos;
            let prev_v = hsim.ball.vel;
            hsim.step(FIXED_DT, &inp);
            assert_eq!(hsim.ball.owner, Some(10), "全速 180°/90° 急转第 {f} 帧意外丢球");
            let jump = hsim.ball.pos.dist_xz(prev_bp);
            let max_step = prev_v.xz_len().max(hsim.ball.vel.xz_len()) * FIXED_DT + 0.14;
            assert!(
                jump <= max_step,
                "全速急转第 {f} 帧球体异常跳变: jump={jump:.3}m, max_step={max_step:.3}m"
            );
            let d = hsim.players[10].pos.dist_xz(hsim.ball.pos);
            if d > hairpin_max_d {
                hairpin_max_d = d;
            }
            if f < 90 && hsim.players[10].pos.x > peak_x {
                peak_x = hsim.players[10].pos.x;
            }
            if f == 89 {
                assert!(
                    hsim.ball.pos.x < peak_x - 0.9,
                    "180° 折返后球应随人明显反方向回带: peak_x={peak_x:.2}, ball_x={:.2}",
                    hsim.ball.pos.x
                );
            }
        }
        assert!(
            hairpin_max_d < 1.75,
            "全速 180°/90° 急转期间球应全程可控 (< 1.75m): max_d={hairpin_max_d:.2}m"
        );
        assert!(
            hsim.ball.pos.z > 1.5,
            "90° 侧切后球应随人明显横向切出: ball_z={:.2}",
            hsim.ball.pos.z
        );

        // 6) 变向转直向 & 侧向平行球回正约束：球必须收敛至身前中轴线，绝不长期与人平行
        let mut tcfg = MatchConfig::default();
        tcfg.practice_mode = true;
        let mut tsim = MatchSim::new(tcfg, 1008);
        let mut settled_max_lat = 0.0f32;
        for f in 0..80 {
            let mut inp = FrameInput::default();
            inp.move_vec = if f < 30 {
                crate::math::Vec2::new(0.0, 1.0)
            } else {
                crate::math::Vec2::new(1.0, 0.0)
            };
            let prev_bp = tsim.ball.pos;
            let prev_v = tsim.ball.vel;
            tsim.step(FIXED_DT, &inp);
            assert_eq!(tsim.ball.owner, Some(10), "变向转直向第 {f} 帧意外丢球");
            let jump = tsim.ball.pos.dist_xz(prev_bp);
            let max_step = prev_v.xz_len().max(tsim.ball.vel.xz_len()) * FIXED_DT + 0.14;
            assert!(
                jump <= max_step,
                "变向转直向第 {f} 帧球体异常跳变: jump={jump:.3}m, max_step={max_step:.3}m"
            );
            if f >= 60 {
                let lat = (tsim.ball.pos.z - tsim.players[10].pos.z).abs();
                if lat > settled_max_lat {
                    settled_max_lat = lat;
                }
            }
        }
        let final_ahead = tsim.ball.pos.x - tsim.players[10].pos.x;
        assert!(
            final_ahead > 0.35,
            "变向转直向后球应位于身前而非胯侧: final_ahead={final_ahead:.2}m"
        );
        assert!(
            settled_max_lat < 0.38,
            "变向转直向后球应收敛至中轴线而非平行滚偏: settled_max_lat={settled_max_lat:.2}m"
        );

        // 强制制造侧向平行 0.75m 滚动球，直向奔跑 35 帧后应自然切回身前中轴
        let mut rcfg = MatchConfig::default();
        rcfg.practice_mode = true;
        let mut rsim = MatchSim::new(rcfg, 1009);
        rsim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
        rsim.players[10].vel = Vec3::new(5.2, 0.0, 0.0);
        rsim.players[10].facing = 0.0;
        rsim.players[10].dribble_touch_cd = 0.0;
        rsim.players[10].has_ball = true;
        rsim.ball.owner = Some(10);
        rsim.ball.pos = Vec3::new(0.40, BALL_RADIUS, 0.75);
        rsim.ball.vel = Vec3::new(5.2, 0.0, 0.0);
        for _ in 0..35 {
            let mut inp = FrameInput::default();
            inp.move_vec = crate::math::Vec2::new(1.0, 0.0);
            rsim.step(FIXED_DT, &inp);
        }
        assert_eq!(rsim.ball.owner, Some(10), "平行球回正过程中不应丢球");
        let rec_lat = (rsim.ball.pos.z - rsim.players[10].pos.z).abs();
        let rec_ahead = rsim.ball.pos.x - rsim.players[10].pos.x;
        assert!(
            rec_lat < 0.30 && rec_ahead > 0.35,
            "强制平行球应被收拢回身前中轴线: rec_lat={rec_lat:.2}m, rec_ahead={rec_ahead:.2}m"
        );
    }

    #[test]
    fn practice_mode_supports_all_five_drills_and_auto_reset() {
        use crate::sim::PracticeDrill;

        let mut cfg = MatchConfig::default();
        cfg.practice_mode = true;
        let mut sim = MatchSim::new(cfg, 1004);

        let active_home = |s: &MatchSim| s.players[0..11].iter().filter(|p| !p.red_card).count();
        let active_away = |s: &MatchSim| s.players[11..22].iter().filter(|p| !p.red_card).count();

        // 1) 默认带球练习：1 主队外场 + 1 客队门将 + 6 标志桶
        assert_eq!(sim.practice_drill, PracticeDrill::Dribble);
        assert_eq!(active_home(&sim), 1);
        assert_eq!(active_away(&sim), 1);
        assert_eq!(sim.practice_cones.len(), 6);
        assert_eq!(sim.ball.owner, Some(10));

        // 2) 短传练习：4 主队 + 1 客队门将 + 1 客队抢球者
        sim.setup_practice_drill(PracticeDrill::ShortPass);
        assert_eq!(active_home(&sim), 4);
        assert_eq!(active_away(&sim), 2);
        assert!(!sim.players[crate::sim::PRACTICE_CHASER_IDX].red_card);
        sim.perform_pass(10, crate::math::Vec2::new(1.0, 0.0), 0.45, false, false);
        assert_eq!(sim.practice_short_passes, 1);

        // 3) 直传练习：3 主队 + 1 客队门将
        sim.setup_practice_drill(PracticeDrill::ThroughBall);
        assert_eq!(active_home(&sim), 3);
        assert_eq!(active_away(&sim), 1);
        sim.perform_pass(10, crate::math::Vec2::new(1.0, -0.3), 0.55, true, false);
        assert_eq!(sim.practice_through_passes, 1);

        // 4) 长传练习：3 主队 + 1 客队门将
        sim.setup_practice_drill(PracticeDrill::LongPass);
        assert_eq!(active_home(&sim), 3);
        assert_eq!(active_away(&sim), 1);
        sim.perform_long_pass(10, crate::math::Vec2::new(0.8, 0.6), 0.72, true);
        assert_eq!(sim.practice_long_passes, 1);

        // 5) 射门练习：1 主队 + 1 客队门将，射门计数与进球自动重置（不进入 GoalScored/Replay）
        sim.setup_practice_drill(PracticeDrill::Shooting);
        assert_eq!(active_home(&sim), 1);
        assert_eq!(active_away(&sim), 1);
        sim.perform_shot(10, crate::math::Vec2::new(1.0, 0.5), 0.65, false, false, false);
        assert_eq!(sim.practice_shots, 1);

        sim.setup_practice_drill(PracticeDrill::Shooting);
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(PITCH_HALF_X - 0.8, 1.0, 2.2);
        sim.ball.vel = Vec3::new(18.0, 0.0, 0.0);
        let empty = FrameInput::default();
        for _ in 0..10 {
            sim.step(FIXED_DT, &empty);
        }
        assert_eq!(sim.practice_goals, 1, "练习模式破门应累计进球计数");
        assert_eq!(sim.phase, MatchPhase::Playing, "练习模式破门不应进入 GoalScored/Replay");
        assert!(sim.practice_reset_timer > 0.0, "破门后应启动自动重置计时");
        for _ in 0..100 {
            sim.step(FIXED_DT, &empty);
        }
        assert_eq!(sim.ball.owner, Some(10), "自动重置后应将球交回 10 号");

        // 6) 出界自动重置，不触发界外球
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(5.0, BALL_RADIUS, PITCH_HALF_Z + 0.9);
        sim.ball.vel = Vec3::new(0.0, 0.0, 5.0);
        sim.step(FIXED_DT, &empty);
        assert_eq!(sim.phase, MatchPhase::Playing, "练习模式出界不应进入界外球状态");
        assert!(sim.practice_reset_timer > 0.0, "练习模式出界应触发自动重置");
    }

    #[test]
    fn goalkeeper_crouches_to_pick_up_ground_ball() {
        use crate::renderer::RenderSnapshot;
        use crate::sim::PlayerAction;

        let gk_x = -PITCH_HALF_X + 5.0;
        let max_y = |snap: &RenderSnapshot| -> f32 {
            snap.players_verts
                .iter()
                .filter(|v| (v.pos[0] - gk_x).abs() < 2.5 && v.pos[2].abs() < 2.5)
                .map(|v| v.pos[1])
                .fold(0.0f32, f32::max)
        };

        let mut sim = MatchSim::new(MatchConfig::default(), 1005);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].active = i == 0;
            sim.players[i].red_card = i != 0;
        }
        sim.ref_pos = Vec3::new(-40.0, 0.0, -30.0);
        sim.players[0].pos = Vec3::new(-PITCH_HALF_X + 5.0, 0.0, 0.0);
        sim.players[0].facing = 0.0;
        sim.players[0].vel = Vec3::ZERO;
        sim.players[0].kick_cd = 0.0;
        let stand_top_y = max_y(&RenderSnapshot::from_sim(&sim, 16.0 / 9.0));

        // 地滚球滚向门将
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(-PITCH_HALF_X + 5.6, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::new(-8.0, 0.0, 0.0);
        let empty = FrameInput::default();
        for _ in 0..6 {
            sim.step(FIXED_DT, &empty);
        }
        assert_eq!(sim.ball.owner, Some(0), "门将应抱下滚向自己的地滚球");
        assert_eq!(
            sim.players[0].action,
            PlayerAction::GkPickup,
            "接低平/地滚球应先进入 GkPickup 下蹲兜球阶段"
        );
        assert!(
            sim.ball.pos.y < 0.50,
            "蹲地捡球初期足球应仍贴近草皮，不能瞬间升到胸前: y={:.2}",
            sim.ball.pos.y
        );
        let crouch_top_y = max_y(&RenderSnapshot::from_sim(&sim, 16.0 / 9.0));
        assert!(
            stand_top_y - crouch_top_y > 0.32,
            "蹲地捡球时门将头顶高度应明显下降: stand={stand_top_y:.2}, crouch={crouch_top_y:.2}"
        );

        // 再推进 0.60s 完成起身抱球
        for _ in 0..36 {
            sim.step(FIXED_DT, &empty);
        }
        assert_eq!(
            sim.players[0].action,
            PlayerAction::GkHolding,
            "下蹲捡球完成后门将应平滑起身转入 GkHolding"
        );
        assert!(
            sim.ball.pos.y > 1.00,
            "起身抱球后足球应举在胸前高度: y={:.2}",
            sim.ball.pos.y
        );
    }

    #[test]
    fn sequential_two_action_queue_executes_in_order_and_cancels_on_turnover() {
        use crate::math::Vec2;
        use crate::sim::{ChargeKind, PlayerAction};

        // 1) 连续 2 次「方向 + 动作」预输入：短传(dir1) -> 射门(dir2) 按顺序依次执行
        let mut cfg = MatchConfig::default();
        cfg.ai_home = false;
        let mut sim = MatchSim::new(cfg, 1010);
        sim.phase = MatchPhase::Playing;
        for s in 1..11 {
            sim.players[s].pos = Vec3::new(-32.0, 0.0, (s as f32 - 5.0) * 4.0);
        }
        for s in 1..11 {
            sim.players[11 + s].pos = Vec3::new(-30.0, 0.0, (s as f32 - 5.0) * 4.0);
        }
        sim.players[11].pos = Vec3::new(PITCH_HALF_X - 2.0, 0.0, 0.0);
        // 放置一名远离传球线的拖后客队中卫，确保 9 号接球不越位
        sim.players[14].pos = Vec3::new(34.0, 0.0, -12.0);
        sim.players[10].pos = Vec3::new(14.0, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.players[10].has_ball = true;
        sim.players[10].action = PlayerAction::Trapping;
        sim.players[10].action_timer = 0.24;
        sim.players[10].kick_cd = 0.20;
        sim.players[9].pos = Vec3::new(24.0, 0.0, 4.0);
        sim.active_home = 10;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(14.4, BALL_RADIUS, 0.0);
        sim.ball.last_touch_team = 0;

        // 输入 1: dir1 + 短传 pressed -> released
        let mut p1 = FrameInput::default();
        p1.move_vec = Vec2::new(1.0, 0.4);
        p1.pass.pressed = true;
        p1.pass.held = true;
        sim.step(FIXED_DT, &p1);
        let mut r1 = FrameInput::default();
        r1.move_vec = Vec2::new(1.0, 0.4);
        r1.pass.released = true;
        sim.step(FIXED_DT, &r1);
        assert_eq!(sim.action_queue.len(), 1, "停球阶段第 1 条短传应入队");
        assert_eq!(sim.action_queue[0].kind, ChargeKind::Pass);

        // 2 帧后（仍在停球缓冲）输入 2: dir2 + 射门 pressed -> released
        let empty = FrameInput::default();
        sim.step(FIXED_DT, &empty);
        let mut p2 = FrameInput::default();
        p2.move_vec = Vec2::new(1.0, -0.3);
        p2.shoot.pressed = true;
        p2.shoot.held = true;
        sim.step(FIXED_DT, &p2);
        let mut r2 = FrameInput::default();
        r2.move_vec = Vec2::new(1.0, -0.3);
        r2.shoot.released = true;
        sim.step(FIXED_DT, &r2);
        assert_eq!(sim.action_queue.len(), 2, "停球阶段第 2 条射门应依次入队");
        assert_eq!(sim.action_queue[0].kind, ChargeKind::Pass);
        assert_eq!(sim.action_queue[1].kind, ChargeKind::Shoot);

        let mut pass_first = false;
        let mut shot_second = false;
        for _ in 0..160 {
            sim.step(FIXED_DT, &empty);
            if !pass_first && sim.stats[0].passes >= 1 {
                pass_first = true;
                assert!(
                    sim.stats[0].shots == 0 && sim.pending_shot.is_none(),
                    "第 1 条短传应先于第 2 条射门执行"
                );
            }
            if pass_first && (sim.stats[0].shots >= 1 || sim.pending_shot.is_some()) {
                shot_second = true;
                break;
            }
        }
        assert!(pass_first, "预输入的第 1 条短传应在时机合适时执行");
        assert!(shot_second, "队友接球后预输入的第 2 条射门应自动依次执行");
        assert!(sim.action_queue.is_empty(), "执行完 2 条指令后队列应为空");

        // 2) 踩单车假动作期间预输入短传，等待动作完成后自动执行
        let mut fsim = MatchSim::new(cfg, 1011);
        fsim.phase = MatchPhase::Playing;
        for s in 1..11 {
            fsim.players[s].pos = Vec3::new(-32.0, 0.0, (s as f32 - 5.0) * 4.0);
            fsim.players[11 + s].pos = Vec3::new(-30.0, 0.0, (s as f32 - 5.0) * 4.0);
        }
        fsim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
        fsim.players[10].has_ball = true;
        fsim.players[10].action = PlayerAction::Normal;
        fsim.players[10].action_timer = 0.0;
        fsim.players[9].pos = Vec3::new(12.0, 0.0, 0.0);
        fsim.active_home = 10;
        fsim.ball.owner = Some(10);
        fsim.ball.pos = Vec3::new(0.5, BALL_RADIUS, 0.0);
        let mut feint_in = FrameInput::default();
        feint_in.finesse.pressed = true;
        fsim.step(FIXED_DT, &feint_in);
        assert_eq!(fsim.players[10].action, PlayerAction::Feint);
        fsim.step(FIXED_DT, &p1);
        fsim.step(FIXED_DT, &r1);
        assert_eq!(fsim.stats[0].passes, 0, "假动作进行中不应立即打断执行短传");
        assert_eq!(fsim.action_queue.len(), 1);
        for _ in 0..30 {
            fsim.step(FIXED_DT, &empty);
            if fsim.stats[0].passes >= 1 {
                break;
            }
        }
        assert_eq!(fsim.stats[0].passes, 1, "假动作结束后预输入短传应自动执行");

        // 3) 丢球 / Super Cancel 自动清空预输入队列
        let mut csim = MatchSim::new(cfg, 1012);
        csim.phase = MatchPhase::Playing;
        csim.players[10].pos = Vec3::new(10.0, 0.0, 0.0);
        csim.players[10].has_ball = true;
        csim.players[10].action = PlayerAction::Trapping;
        csim.players[10].action_timer = 0.25;
        csim.active_home = 10;
        csim.ball.owner = Some(10);
        csim.ball.pos = csim.players[10].pos.add(Vec3::new(0.4, BALL_RADIUS, 0.0));
        csim.ball.last_touch_team = 0;
        csim.step(FIXED_DT, &p2);
        csim.step(FIXED_DT, &r2);
        assert_eq!(csim.action_queue.len(), 1);
        csim.players[10].has_ball = false;
        csim.ball.owner = Some(21);
        csim.step(FIXED_DT, &empty);
        assert!(csim.action_queue.is_empty(), "被对方抢断后预输入队列应自动清空");

        csim.players[21].has_ball = false;
        csim.ball.owner = Some(10);
        csim.ball.pos = csim.players[10].pos.add(Vec3::new(0.4, BALL_RADIUS, 0.0));
        csim.ball.last_touch_team = 0;
        csim.players[10].has_ball = true;
        csim.players[10].action = PlayerAction::Trapping;
        csim.players[10].action_timer = 0.25;
        csim.active_home = 10;
        csim.step(FIXED_DT, &p1);
        csim.step(FIXED_DT, &r1);
        assert_eq!(csim.action_queue.len(), 1);
        let mut sc = FrameInput::default();
        sc.sprint.held = true;
        sc.finesse.held = true;
        csim.step(FIXED_DT, &sc);
        assert!(csim.action_queue.is_empty(), "按住 Super Cancel (R1+R2) 应清空预输入队列");
    }

    #[test]
    fn goalkeeper_dive_catch_lands_and_rises_smoothly_without_snapping_upright() {
        use crate::renderer::RenderSnapshot;
        use crate::sim::PlayerAction;

        let gk_max_y = |snap: &RenderSnapshot, gk_pos: Vec3| -> f32 {
            snap.players_verts
                .iter()
                .filter(|v| (v.pos[0] - gk_pos.x).abs() < 2.5 && (v.pos[2] - gk_pos.z).abs() < 2.5)
                .map(|v| v.pos[1])
                .fold(0.0f32, f32::max)
        };
        let empty = FrameInput::default();

        // 1) 主客队门将飞身扑住射门：先落地侧躺抱球缓冲，再滚膝起身过渡到 GkHolding
        for &(gk_idx, opp_idx, gk_x, facing, shot_dx, shot_vx) in &[
            (0usize, 21usize, -PITCH_HALF_X + 2.0, 0.0f32, 0.16f32, -12.0f32),
            (11usize, 10usize, PITCH_HALF_X - 2.0, std::f32::consts::PI, -0.16f32, 12.0f32),
        ] {
            let mut sim = MatchSim::new(MatchConfig::default(), 1020 + gk_idx as u32);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].red_card = i != gk_idx && i != opp_idx;
            }
            sim.ref_pos = Vec3::new(0.0, 0.0, -30.0);
            sim.players[opp_idx].pos = Vec3::new(gk_x + shot_dx * 40.0, 0.0, 0.0);
            sim.players[gk_idx].pos = Vec3::new(gk_x, 0.25, 0.0);
            sim.players[gk_idx].facing = facing;
            sim.players[gk_idx].gk = 0.99;
            sim.players[gk_idx].kick_cd = 0.0;
            sim.players[gk_idx].action = PlayerAction::GkDiving;
            sim.players[gk_idx].action_timer = 0.42;
            sim.players[gk_idx].dive_dir = 1.0;
            sim.players[gk_idx].vel = Vec3::new(0.0, 0.4, 5.0);

            sim.ball.owner = None;
            sim.ball.was_shot = true;
            sim.ball.shot_team = 1 - sim.players[gk_idx].team;
            sim.ball.pos = Vec3::new(gk_x + shot_dx, 0.90, 0.75);
            sim.ball.vel = Vec3::new(shot_vx, 0.0, 0.0);

            let mut caught_in_recover = false;
            let mut catch_y = 0.0f32;
            for _ in 0..10 {
                sim.step(FIXED_DT, &empty);
                if sim.ball.owner == Some(gk_idx) {
                    caught_in_recover = sim.players[gk_idx].action == PlayerAction::GkDiveRecover;
                    catch_y = sim.players[gk_idx].pos.y;
                    break;
                }
            }
            assert!(
                caught_in_recover,
                "门将 {gk_idx} 扑住射门应进入 GkDiveRecover，而非直接变为 {:?}",
                sim.players[gk_idx].action
            );
            assert!(
                catch_y > 0.05,
                "门将 {gk_idx} 扑住瞬间应保留腾空高度由重力落地，不能瞬移贴地: pos.y={catch_y:.3}"
            );

            let low_top_y = gk_max_y(&RenderSnapshot::from_sim(&sim, 16.0 / 9.0), sim.players[gk_idx].pos);
            assert!(
                low_top_y < 1.15,
                "门将 {gk_idx} 扑住后初期应保持侧卧缓冲低姿，不能瞬间变直立: max_y={low_top_y:.2}"
            );

            // 扑救倒地缓冲期间同样受规则保护，对手不能抢走球
            sim.players[opp_idx].pos = sim.players[gk_idx].pos.add(Vec3::new(shot_dx * 4.0, 0.0, 0.0));
            sim.attempt_standing_tackle(opp_idx);
            assert_eq!(sim.ball.owner, Some(gk_idx), "门将 {gk_idx} 扑救缓冲期间不应被抢断");
            sim.players[opp_idx].pos = Vec3::new(gk_x + shot_dx * 40.0, 0.0, 0.0);

            // 推进 ~0.30s：落地至草皮，仍侧卧低姿护球
            for _ in 0..18 {
                sim.step(FIXED_DT, &empty);
            }
            assert_eq!(sim.players[gk_idx].pos.y, 0.0, "门将 {gk_idx} 应已平滑落回草皮");
            assert_eq!(
                sim.players[gk_idx].action,
                PlayerAction::GkDiveRecover,
                "门将 {gk_idx} 落地初期应仍处于 GkDiveRecover"
            );
            let ground_low_y = gk_max_y(&RenderSnapshot::from_sim(&sim, 16.0 / 9.0), sim.players[gk_idx].pos);
            assert!(
                ground_low_y < 0.95,
                "门将 {gk_idx} 落地侧卧护球阶段高度应低于 0.95m: ground_low_y={ground_low_y:.2}"
            );
            assert!(
                sim.ball.pos.y < 0.70,
                "门将 {gk_idx} 落地侧卧护球阶段足球应紧贴草皮低处: ball_y={:.2}",
                sim.ball.pos.y
            );

            // 再推进 ~0.37s（总计 ~0.67s）：处于滚膝/半蹲起身过渡姿态
            for _ in 0..22 {
                sim.step(FIXED_DT, &empty);
            }
            assert_eq!(
                sim.players[gk_idx].action,
                PlayerAction::GkDiveRecover,
                "门将 {gk_idx} 滚膝起身阶段应仍处于 GkDiveRecover"
            );
            let mid_top_y = gk_max_y(&RenderSnapshot::from_sim(&sim, 16.0 / 9.0), sim.players[gk_idx].pos);
            assert!(
                mid_top_y > ground_low_y + 0.15 && mid_top_y < 1.65,
                "门将 {gk_idx} 起身中段应高于侧卧且低于直立: ground_low={ground_low_y:.2}, mid={mid_top_y:.2}"
            );

            // 再推进 ~0.43s（总计 ~1.10s）：完成起身进入直立 GkHolding，球举至胸前
            for _ in 0..26 {
                sim.step(FIXED_DT, &empty);
            }
            assert_eq!(
                sim.players[gk_idx].action,
                PlayerAction::GkHolding,
                "门将 {gk_idx} 扑救起身完成后应进入 GkHolding"
            );
            let stand_top_y = gk_max_y(&RenderSnapshot::from_sim(&sim, 16.0 / 9.0), sim.players[gk_idx].pos);
            assert!(
                stand_top_y > 1.70,
                "门将 {gk_idx} 转入 GkHolding 后应恢复直立身高: stand={stand_top_y:.2}"
            );
            assert!(
                sim.ball.pos.y > 1.05,
                "门将 {gk_idx} 起身抱球后球应位于胸前: ball_y={:.2}",
                sim.ball.pos.y
            );
        }

        // 2) 未抱住球的扑救（扑空/脱手）结束时也应平滑过渡起身，不瞬间变直立
        let mut msim = MatchSim::new(MatchConfig::default(), 1029);
        msim.phase = MatchPhase::Playing;
        for i in 0..22 {
            msim.players[i].red_card = i != 0;
        }
        msim.ref_pos = Vec3::new(0.0, 0.0, -30.0);
        msim.players[0].pos = Vec3::new(-PITCH_HALF_X + 2.0, 0.0, 0.0);
        msim.players[0].facing = 0.0;
        msim.players[0].action = PlayerAction::GkDiving;
        msim.players[0].action_timer = 0.02;
        msim.players[0].dive_dir = 1.0;
        msim.players[0].vel = Vec3::new(0.0, 0.0, 3.0);
        msim.ball.owner = None;
        msim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        msim.ball.vel = Vec3::ZERO;

        for _ in 0..3 {
            msim.step(FIXED_DT, &empty);
        }
        assert_eq!(
            msim.players[0].action,
            PlayerAction::GkDiveRecover,
            "扑空结束时应先进入 GkDiveRecover 起身过渡"
        );
        let miss_low_y = gk_max_y(&RenderSnapshot::from_sim(&msim, 16.0 / 9.0), msim.players[0].pos);
        assert!(
            miss_low_y < 1.25,
            "扑空起身初期仍应保持低姿缓冲: max_y={miss_low_y:.2}"
        );
        for _ in 0..45 {
            msim.step(FIXED_DT, &empty);
        }
        assert_eq!(msim.players[0].action, PlayerAction::Normal, "扑空起身完成后应恢复 Normal");
    }

    #[test]
    fn running_pass_and_shot_preserve_player_inertia() {
        use crate::math::Vec2;
        use crate::sim::PlayerAction;

        let setup_runner = |seed: u32, ai_home: bool, pos: Vec3, vel_x: f32| -> MatchSim {
            let mut cfg = MatchConfig::default();
            cfg.ai_home = ai_home;
            let mut sim = MatchSim::new(cfg, seed);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].red_card = i != 10 && i != 9;
            }
            sim.ref_pos = Vec3::new(0.0, 0.0, -30.0);
            sim.players[10].pos = pos;
            sim.players[10].vel = Vec3::new(vel_x, 0.0, 0.0);
            sim.players[10].facing = 0.0;
            sim.players[10].has_ball = true;
            sim.players[10].action = PlayerAction::Normal;
            sim.players[10].action_timer = 0.0;
            sim.players[10].kick_cd = 0.0;
            sim.players[9].pos = pos.add(Vec3::new(16.0, 0.0, 2.0));
            sim.active_home = 10;
            sim.ball.owner = Some(10);
            sim.ball.pos = pos.add(Vec3::new(0.55, BALL_RADIUS, 0.0));
            sim.ball.vel = Vec3::new(vel_x, 0.0, 0.0);
            sim.ball.last_touch_team = 0;
            sim
        };

        // 1) 跑动短传保持前冲惯性
        let mut s_pass = setup_runner(1040, true, Vec3::new(0.0, 0.0, 0.0), 6.5);
        s_pass.perform_pass(10, Vec2::new(1.0, 0.0), 0.4, false, false);
        assert_eq!(s_pass.players[10].action, PlayerAction::Kicking);
        for _ in 0..15 {
            s_pass.step_players(FIXED_DT);
        }
        assert!(
            s_pass.players[10].vel.x > 4.6 && s_pass.players[10].pos.x > 1.25,
            "跑动短传 0.25s 内不应停步: vel_x={:.2}, pos_x={:.2}",
            s_pass.players[10].vel.x,
            s_pass.players[10].pos.x
        );

        // 2) 跑动长传保持前冲惯性
        let mut s_long = setup_runner(1041, true, Vec3::new(-10.0, 0.0, 0.0), 6.5);
        let start_x = s_long.players[10].pos.x;
        s_long.perform_long_pass(10, Vec2::new(1.0, 0.0), 0.65, true);
        assert_eq!(s_long.players[10].action, PlayerAction::Kicking);
        for _ in 0..18 {
            s_long.step_players(FIXED_DT);
        }
        assert!(
            s_long.players[10].vel.x > 4.4 && s_long.players[10].pos.x - start_x > 1.45,
            "跑动长传 0.30s 内不应停步: vel_x={:.2}, dx={:.2}",
            s_long.players[10].vel.x,
            s_long.players[10].pos.x - start_x
        );

        // 3) 跑动射门：蓄力 → 引腿 → 随摆全程保持跑速且球不甩在身后
        let mut s_shot = setup_runner(1042, false, Vec3::new(PITCH_HALF_X - 24.0, 0.0, 0.0), 6.8);
        let mut hold = FrameInput::default();
        hold.move_vec = Vec2::new(1.0, 0.0);
        hold.sprint.held = true;
        hold.shoot.pressed = true;
        hold.shoot.held = true;
        s_shot.step(FIXED_DT, &hold);
        hold.shoot.pressed = false;
        for _ in 0..9 {
            s_shot.step(FIXED_DT, &hold);
        }
        let mut rel = FrameInput::default();
        rel.move_vec = Vec2::new(1.0, 0.0);
        rel.sprint.held = true;
        rel.shoot.released = true;
        s_shot.step(FIXED_DT, &rel);
        let rel_vx = s_shot.players[10].vel.x;
        assert!(
            rel_vx > 5.2,
            "冲刺蓄力松开射门时应保持高速跑动: rel_vx={rel_vx:.2}"
        );

        let mut run = FrameInput::default();
        run.move_vec = Vec2::new(1.0, 0.0);
        run.sprint.held = true;
        let mut last_windup_vx = rel_vx;
        let mut last_ball_lead = s_shot.ball.pos.x - s_shot.players[10].pos.x;
        let mut fired = false;
        for _ in 0..30 {
            let prev_vx = s_shot.players[10].vel.x;
            let prev_lead = s_shot.ball.pos.x - s_shot.players[10].pos.x;
            s_shot.step(FIXED_DT, &run);
            if s_shot.stats[0].shots == 1 {
                last_windup_vx = prev_vx;
                last_ball_lead = prev_lead;
                fired = true;
                break;
            }
        }
        assert!(fired, "跑动蓄力完成后应顺利击球射门");
        assert!(
            last_windup_vx > 4.2,
            "射门引腿击球前仍应保持明显跑动惯性: vx={last_windup_vx:.2}"
        );
        assert!(
            last_ball_lead > 0.15,
            "跑动射门引腿期间球应保持在身体前方，不能被甩在身后: lead={last_ball_lead:.2}"
        );
        assert!(
            s_shot.ball.vel.x > 20.0,
            "跑动射门出球速度应有力: ball_vx={:.1}",
            s_shot.ball.vel.x
        );
        for _ in 0..12 {
            s_shot.step(FIXED_DT, &run);
        }
        assert!(
            s_shot.players[10].vel.x > 3.6,
            "射门随摆 0.20s 后仍应保留跑动惯性: vel_x={:.2}",
            s_shot.players[10].vel.x
        );
    }

    #[test]
    fn pre_touch_action_executes_immediately_upon_reaching_ball() {
        use crate::math::Vec2;
        use crate::sim::{ChargeKind, PlayerAction};

        let make_sim = |seed: u32| -> MatchSim {
            let mut cfg = MatchConfig::default();
            cfg.ai_home = false;
            let mut sim = MatchSim::new(cfg, seed);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].red_card = i != 10 && i != 9 && i != 14;
            }
            sim.ref_pos = Vec3::new(0.0, 0.0, -30.0);
            sim.players[14].pos = Vec3::new(40.0, 0.0, -14.0);
            sim.players[9].pos = Vec3::new(34.0, 0.0, 6.0);
            sim.players[10].pos = Vec3::new(26.0, 0.0, 0.0);
            sim.players[10].vel = Vec3::new(5.5, 0.0, 0.0);
            sim.players[10].facing = 0.0;
            sim.players[10].has_ball = false;
            sim.players[10].action = PlayerAction::Normal;
            sim.players[10].action_timer = 0.0;
            sim.players[10].kick_cd = 0.0;
            sim.active_home = 10;
            sim.ball.owner = None;
            sim
        };

        let press_and_release = |sim: &mut MatchSim, kind: ChargeKind, dir: Vec2| {
            let mut p = FrameInput::default();
            p.move_vec = dir;
            p.sprint.held = true;
            let mut r = FrameInput::default();
            r.move_vec = dir;
            r.sprint.held = true;
            match kind {
                ChargeKind::Shoot => {
                    p.shoot.pressed = true;
                    p.shoot.held = true;
                    r.shoot.released = true;
                }
                ChargeKind::Pass => {
                    p.pass.pressed = true;
                    p.pass.held = true;
                    r.pass.released = true;
                }
                ChargeKind::LongPass => {
                    p.long_pass.pressed = true;
                    p.long_pass.held = true;
                    r.long_pass.released = true;
                }
                _ => {}
            }
            sim.step(FIXED_DT, &p);
            sim.step(FIXED_DT, &r);
        };
        let empty = FrameInput::default();

        // 1) 门前折射反弹球（last_touch_team=1, d=2.4m）：提前按射门，靠近后立即凌空/迎球怒射，不停球
        let mut s1 = make_sim(1050);
        s1.ball.pos = Vec3::new(28.4, BALL_RADIUS, 0.0);
        s1.ball.vel = Vec3::ZERO;
        s1.ball.last_touch_team = 1;
        press_and_release(&mut s1, ChargeKind::Shoot, Vec2::new(1.0, 0.0));
        assert_eq!(s1.stats[0].shots, 0, "距球 2.4m 时不应提前空挥射门");
        assert_eq!(s1.action_queue.len(), 1, "反弹球追抢期间预输入射门应保持在队列中");
        assert!(s1.action_queue[0].pre_touch);

        let mut shot_d = 0.0f32;
        let mut fired = false;
        let mut saw_trap = false;
        for _ in 0..45 {
            let prev_d = s1.players[10].pos.dist_xz(s1.ball.pos);
            s1.step(FIXED_DT, &empty);
            if s1.players[10].action == PlayerAction::Trapping {
                saw_trap = true;
            }
            if s1.stats[0].shots == 1 {
                shot_d = prev_d;
                fired = true;
                break;
            }
        }
        assert!(fired, "靠近反弹球合适位置后应立即执行预输入射门");
        assert!(shot_d <= 1.05, "射门应在到达触球范围内才触发: shot_d={shot_d:.2}");
        assert!(!saw_trap, "预输入射门应零停球直接迎球射出");
        assert!(s1.ball.vel.x > 20.0, "预输入射门出球速度应有力: vx={:.1}", s1.ball.vel.x);

        // 2) 队友来球（16m/s, d=3.2m）：提前按短传，球到脚下立即一脚出球不停球
        let mut s2 = make_sim(1051);
        s2.ball.pos = Vec3::new(29.2, BALL_RADIUS, 0.0);
        s2.ball.vel = Vec3::new(-16.0, 0.0, 0.0);
        s2.ball.last_touch_team = 0;
        s2.ball.pass_team = Some(0);
        s2.ball.last_touch_player = Some(9);
        s2.pass_receiver = Some(10);
        press_and_release(&mut s2, ChargeKind::Pass, Vec2::new(1.0, 0.4));
        assert_eq!(s2.stats[0].passes, 0, "球距 3.2m 时不应提前出球");
        assert_eq!(s2.action_queue.len(), 1);
        assert!(s2.action_queue[0].pre_touch);

        let mut passed = false;
        let mut saw_trap2 = false;
        for _ in 0..30 {
            s2.step(FIXED_DT, &empty);
            if s2.players[10].action == PlayerAction::Trapping {
                saw_trap2 = true;
            }
            if s2.stats[0].passes == 1 {
                passed = true;
                break;
            }
        }
        assert!(passed, "来球到达脚下后应立即执行预输入一脚短传");
        assert!(!saw_trap2, "预输入一脚短传不应进入 Trapping 停球延迟");

        // 3) 自由球（d=2.0m）提前按 ○ 长传：不得误触发滑铲，靠近球后立即长传
        let mut s3 = make_sim(1052);
        s3.ball.pos = Vec3::new(28.0, BALL_RADIUS, 0.0);
        s3.ball.vel = Vec3::ZERO;
        s3.ball.last_touch_team = 0;
        press_and_release(&mut s3, ChargeKind::LongPass, Vec2::new(1.0, 0.3));
        assert_ne!(
            s3.players[10].action,
            PlayerAction::Sliding,
            "追抢自由球时按 ○ 应预输入长传，不应误触发滑铲"
        );
        assert_eq!(s3.action_queue.len(), 1);
        let mut long_passed = false;
        for _ in 0..40 {
            s3.step(FIXED_DT, &empty);
            if s3.stats[0].passes == 1 {
                long_passed = true;
                break;
            }
        }
        assert!(long_passed, "靠近自由球后应立即执行预输入长传");

        // 4) 大步趟球带球中球在脚前 1.55m：提前按短传不隔空踢球，追近至 <=1.08m 后立即传出
        let mut s4 = make_sim(1053);
        s4.players[10].has_ball = true;
        s4.players[10].dribble_touch_cd = 0.5;
        s4.players[10].knock_on_timer = 0.5;
        s4.ball.owner = Some(10);
        s4.ball.pos = Vec3::new(27.55, BALL_RADIUS, 0.0);
        s4.ball.vel = Vec3::new(2.0, 0.0, 0.0);
        s4.ball.last_touch_team = 0;
        press_and_release(&mut s4, ChargeKind::Pass, Vec2::new(1.0, 0.4));
        assert_eq!(s4.stats[0].passes, 0, "球在脚前 1.55m 时不应隔空触发短传");
        assert_eq!(s4.action_queue.len(), 1);
        assert!(s4.action_queue[0].pre_touch);

        let mut run_fwd = FrameInput::default();
        run_fwd.move_vec = Vec2::new(1.0, 0.0);
        run_fwd.sprint.held = true;
        let mut knock_pass_d = 0.0f32;
        let mut knock_passed = false;
        for _ in 0..30 {
            let prev_d = s4.players[10].pos.dist_xz(s4.ball.pos);
            s4.step(FIXED_DT, &run_fwd);
            if s4.stats[0].passes == 1 {
                knock_pass_d = prev_d;
                knock_passed = true;
                break;
            }
        }
        assert!(knock_passed, "追上大步趟球后应立即执行预输入短传");
        assert!(knock_pass_d <= 1.15, "传球应在追近至合法触球距离后触发: d={knock_pass_d:.2}");
    }

    fn setup_isolated_loose_ball(seed: u32) -> (MatchSim, FrameInput) {
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        cfg.ai_home = false;
        let mut sim = MatchSim::new(cfg, seed);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(-34.0, 0.0, -25.0 + (i as f32) * 2.0);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
            sim.players[i].kick_cd = 0.0;
            sim.players[i].has_ball = false;
        }
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.ball.owner = None;
        sim.ball.pass_team = None;
        sim.ball.was_shot = false;
        sim.ball.last_touch_team = 0; // 我方射门被扑出/中柱弹回后的松球
        sim.ball.last_touch_player = Some(10);
        sim.pass_receiver = None;
        sim.pass_target_hint = None;
        sim.action_queue.clear();
        sim.cursor_lock_timer = 0.0;
        (sim, FrameInput::default())
    }

    #[test]
    fn loose_ball_near_cursor_is_picked_up_without_input() {
        let (mut sim, empty) = setup_isolated_loose_ball(901);
        // 球无主停在 9 号脚边 0.85m（背对球），玩家不推摇杆
        sim.players[9].pos = Vec3::new(0.85, 0.0, 0.0);
        sim.players[9].facing = 0.0;
        sim.active_home = 9;

        let mut picked = false;
        for _ in 0..60 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner == Some(9) {
                picked = true;
                break;
            }
        }
        assert!(
            picked,
            "球无主且就在光标球员 0.85m 处时应半自动转身上前重新盘球，实际 owner={:?} dist={:.2}",
            sim.ball.owner,
            sim.players[9].pos.dist_xz(sim.ball.pos)
        );
    }

    #[test]
    fn loose_ball_cursor_snaps_to_nearest_teammate_and_chases() {
        let (mut sim, empty) = setup_isolated_loose_ball(902);
        // 当前光标 7 号距球 13m；9 号才是离球最近的本方球员（4m）
        sim.players[7].pos = Vec3::new(-13.0, 0.0, 0.0);
        sim.players[9].pos = Vec3::new(4.0, 0.0, 0.0);
        sim.players[9].facing = std::f32::consts::PI;
        sim.active_home = 7;

        for _ in 0..5 {
            sim.step(FIXED_DT, &empty);
        }
        assert_eq!(sim.active_home, 9, "无主球时光标应自动切到离球最近的本方球员 9 号");

        let mut picked = false;
        for _ in 0..240 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner == Some(9) {
                picked = true;
                break;
            }
        }
        assert!(picked, "最近的 9 号应半自动跑到 4m 外重新控球，实际 owner={:?}", sim.ball.owner);
    }

    #[test]
    fn ai_teammate_chases_loose_ball_when_cursor_is_locked_elsewhere() {
        let (mut sim, empty) = setup_isolated_loose_ball(903);
        // 手动切人冷却期内光标固定在远处的 10 号，最近的 9 号是 AI 队友（距球 1.6m）
        sim.players[10].pos = Vec3::new(-15.0, 0.0, 5.0);
        sim.players[9].pos = Vec3::new(1.6, 0.0, 0.0);
        sim.players[9].facing = std::f32::consts::PI;
        sim.active_home = 10;
        sim.cursor_lock_timer = 0.8;

        let mut picked = false;
        for _ in 0..24 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner == Some(9) {
                picked = true;
                break;
            }
        }
        assert!(picked, "光标被锁在远处时，最近的 AI 队友也应半自动上前拿松球，实际 owner={:?}", sim.ball.owner);
    }


    fn isolated_ground_pass(seed: u32) -> (MatchSim, FrameInput) {
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        cfg.ai_home = false;
        let mut sim = MatchSim::new(cfg, seed);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(-34.0, 0.0, -25.0 + (i as f32) * 2.0);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
            sim.players[i].kick_cd = 0.0;
            sim.players[i].has_ball = false;
        }
        sim.players[9].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[9].facing = std::f32::consts::PI;
        sim.active_home = 9;
        sim.ball.owner = None;
        sim.ball.pass_team = Some(0);
        sim.ball.was_shot = false;
        sim.pass_receiver = Some(9);
        sim.ball.last_touch_team = 0;
        sim.pass_target_hint = None;
        sim.cursor_lock_timer = 0.0;
        (sim, FrameInput::default())
    }

    #[test]
    fn ground_pass_first_touch_settles_at_feet_without_bounce() {
        // 13~16 m/s 地滚球传到原地/迎球跑动的接球人脚下：第一脚触球应把球卸在脚前，
        // 不再像撞墙一样弹开 1~2m 后脱离控制。
        let (mut sim, empty) = isolated_ground_pass(911);
        sim.ball.pos = Vec3::new(-9.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::new(16.0, 0.0, 0.0);

        let mut touched = false;
        let mut lost = false;
        let mut max_d = 0.0f32;
        for _ in 0..150 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner == Some(9) {
                touched = true;
                let d = sim.players[9].pos.dist_xz(sim.ball.pos);
                max_d = max_d.max(d);
            } else if touched {
                lost = true;
            }
        }
        assert!(touched, "接球人应接到这脚地滚球");
        assert!(!lost, "停球缓冲期间不应脱脚丢球");
        let final_d = sim.players[9].pos.dist_xz(sim.ball.pos);
        assert!(
            max_d <= 1.0,
            "第一脚触球后球不应弹开超过 1m: max_d={max_d:.2}m"
        );
        assert!(
            final_d >= 0.35 && final_d <= 0.95 && sim.ball.vel.xz_len() < 0.05,
            "停球后球应稳停在脚前可控范围: d={final_d:.2}m, v={:.2}",
            sim.ball.vel.xz_len()
        );
    }

    #[test]
    fn running_reception_keeps_ball_in_dribble_range() {
        // 按着方向迎球跑动接球：停球缓冲后球随重心一起收住，继续带球时球留在
        // 可控盘带走廊内（不会被触球瞬间的冲量弹到 1.5m 开外）。
        let (mut sim, _) = isolated_ground_pass(912);
        sim.players[9].facing = 0.0;
        sim.ball.pos = Vec3::new(9.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::new(-16.0, 0.0, 0.0);
        let mut inp = FrameInput::default();
        inp.move_vec = crate::math::Vec2::new(1.0, 0.0);

        let mut touched = false;
        let mut lost = false;
        let mut max_d = 0.0f32;
        for _ in 0..180 {
            sim.step(FIXED_DT, &inp);
            if sim.ball.owner == Some(9) {
                touched = true;
                max_d = max_d.max(sim.players[9].pos.dist_xz(sim.ball.pos));
            } else if touched {
                lost = true;
            }
        }
        assert!(touched, "跑动迎球应接到传球");
        assert!(!lost, "跑动接球后持续带球不应丢球权");
        assert!(
            max_d <= 1.6,
            "跑动接球后球应保持在可控带球范围: max_d={max_d:.2}m"
        );
        assert!(
            sim.players[9].pos.x > 5.0,
            "接球后应能继续向前带球推进: x={:.2}",
            sim.players[9].pos.x
        );
    }


    #[test]
    fn short_pass_power_soft_near_and_strong_far() {
        use crate::math::Vec2;
        use crate::sim::BALL_RADIUS;
        let make = |seed: u32| -> MatchSim {
            let mut cfg = MatchConfig::default();
            cfg.ai_home = false;
            cfg.offside_enabled = false;
            let mut sim = MatchSim::new(cfg, seed);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].pos = Vec3::new(-30.0, 0.0, -20.0 + (i as f32) * 2.0);
                sim.players[i].vel = Vec3::ZERO;
                sim.players[i].action = PlayerAction::Normal;
                sim.players[i].action_timer = 0.0;
                sim.players[i].kick_cd = 0.0;
            }
            sim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
            sim.players[10].facing = 0.0;
            sim.players[10].has_ball = true;
            sim.players[8].pos = Vec3::new(6.5, 0.0, 0.0); // 近距 6m
            sim.players[9].pos = Vec3::new(30.0, 0.0, 0.0); // 远距 ~29.5m
            sim.active_home = 10;
            sim.ball.owner = Some(10);
            sim.ball.pos = Vec3::new(0.5, BALL_RADIUS, 0.0);
            sim.ball.vel = Vec3::ZERO;
            sim.ball.last_touch_team = 0;
            sim
        };
        let roll_until = |sim: &mut MatchSim, d: f32| -> f32 {
            let start = sim.ball.pos;
            let mut spd = sim.ball.vel.xz_len();
            for _ in 0..300 {
                sim.step_ball_physics(FIXED_DT, true);
                spd = sim.ball.vel.xz_len();
                if sim.ball.pos.dist_xz(start) >= d {
                    break;
                }
            }
            spd
        };

        // 轻点蓄力（0.12）自动选近距 6m 队友：出球柔和，到脚仍有可控球速
        let mut near = make(921);
        near.perform_pass(10, Vec2::new(1.0, 0.0), 0.12, false, false);
        assert_eq!(near.pass_receiver, Some(8), "轻点短传应锁定近距队友 8 号");
        let near_v0 = near.ball.vel.xz_len();
        let near_arrive = roll_until(&mut near, 5.4);
        assert!(
            (7.5..15.5).contains(&near_v0),
            "近距离短传出速应柔和（不再动辄 17+ m/s）: v0={near_v0:.1}"
        );
        assert!(
            (4.0..9.5).contains(&near_arrive),
            "近距离短传到脚速度应适中可控: v={near_arrive:.1}"
        );

        // 重蓄力（0.85）自动选远距 30m 队友：初速足够大，能带速度送到脚下
        let mut far = make(922);
        far.perform_pass(10, Vec2::new(1.0, 0.0), 0.85, false, false);
        assert_eq!(far.pass_receiver, Some(9), "重蓄力短传应锁定远距队友 9 号");
        let far_v0 = far.ball.vel.xz_len();
        let far_arrive = roll_until(&mut far, 28.8);
        assert!(
            far_v0 > 32.0,
            "远距离短传初速应明显加强（旧上限 26 m/s 会中途滚停）: v0={far_v0:.1}"
        );
        assert!(
            far_arrive >= 5.0 && far.ball.pos.dist_xz(Vec3::new(30.0, 0.0, 0.0)) < 3.0,
            "远距离短传应带速度到达队友附近: v={far_arrive:.1}, pos={:?}",
            far.ball.pos
        );
        assert!(
            far_v0 > near_v0 + 12.0,
            "短传力度应随距离显著增强: near_v0={near_v0:.1}, far_v0={far_v0:.1}"
        );
    }


    #[test]
    fn turn_after_reception_brings_ball_to_new_front_quickly() {
        // 接球后立即转身加速：停球缓冲应提前收脚并一脚把球拨到新方向身前，
        // 不能在转身启动阶段长时间把球拖在身后/体侧。
        let (mut sim, _) = isolated_ground_pass(931);
        sim.ball.pos = Vec3::new(-9.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::new(16.0, 0.0, 0.0);

        let mut inp = FrameInput::default();
        let mut touched_at: Option<i32> = None;
        let mut input_start: Option<i32> = None;
        let mut front_at: Option<i32> = None;
        let mut lost = false;
        let mut behind_at_input = false;
        let mut max_d = 0.0f32;
        for f in 0..130 {
            if let Some(t0) = touched_at {
                if f >= t0 + 5 && input_start.is_none() {
                    input_start = Some(f);
                    behind_at_input = sim.ball.pos.x - sim.players[9].pos.x < 0.0;
                    inp.move_vec = crate::math::Vec2::new(1.0, 0.0);
                }
            }
            sim.step(FIXED_DT, &inp);
            if touched_at.is_none() && sim.ball.owner == Some(9) {
                touched_at = Some(f);
            }
            if touched_at.is_some() {
                if sim.ball.owner != Some(9) {
                    lost = true;
                }
                max_d = max_d.max(sim.players[9].pos.dist_xz(sim.ball.pos));
                if input_start.is_some()
                    && front_at.is_none()
                    && sim.ball.pos.x - sim.players[9].pos.x > 0.05
                {
                    front_at = Some(f);
                }
            }
        }
        assert!(touched_at.is_some(), "接球人应接到传球");
        assert!(behind_at_input, "转身输入时球应位于身体后方（测试前提）");
        assert!(!lost, "接球后转身带球不应丢球权");
        let lag_frames = front_at.expect("转身后球应回到身体前方") - input_start.unwrap();
        assert!(
            lag_frames <= 14,
            "接球后转身：球应在 ~0.25s 内从身后回到身前，实际用了 {lag_frames} 帧"
        );
        assert!(max_d <= 1.6, "转身带球期间球应保持在可控范围: max_d={max_d:.2}m");
        let final_ahead = sim.ball.pos.x - sim.players[9].pos.x;
        assert!(
            final_ahead >= 0.35,
            "转身加速后球应稳定在身前带球走廊: ahead={final_ahead:.2}m"
        );
    }

    #[test]
    fn short_pass_practice_has_pressing_defender() {
        use crate::sim::{PracticeDrill, PRACTICE_CHASER_IDX};
        let mut cfg = MatchConfig::default();
        cfg.practice_mode = true;
        let mut sim = MatchSim::new(cfg, 1060);
        sim.setup_practice_drill(PracticeDrill::ShortPass);
        assert!(!sim.players[PRACTICE_CHASER_IDX].red_card, "短传练习应有客队抢球者");
        assert_eq!(sim.ball.owner, Some(10));

        // 玩家持球不动：抢球者应主动逼近并抢断得手
        let empty = FrameInput::default();
        let start_d = sim.players[PRACTICE_CHASER_IDX].pos.dist_xz(sim.ball.pos);
        let mut stolen = false;
        for _ in 0..480 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner == Some(PRACTICE_CHASER_IDX) {
                stolen = true;
                break;
            }
        }
        assert!(
            stolen,
            "持球不传时抢球者应上前抢断得手: owner={:?} dist={:.2}",
            sim.ball.owner,
            sim.players[PRACTICE_CHASER_IDX].pos.dist_xz(sim.ball.pos)
        );
        let d_to_spot = sim.players[PRACTICE_CHASER_IDX].pos.dist_xz(Vec3::new(-2.0, 0.0, 0.0));
        assert!(
            d_to_spot < start_d,
            "抢球者应主动离开初始位置前压逼抢: d={d_to_spot:.2}, start={start_d:.2}"
        );

        // 被抢后按住 × 自动逼抢应能把球反抢回来
        let mut press = FrameInput::default();
        press.pass.held = true;
        let mut regained = false;
        for _ in 0..600 {
            sim.step(FIXED_DT, &press);
            if sim.ball.owner.map(|o| o / 11 == 0).unwrap_or(false) {
                regained = true;
                break;
            }
        }
        assert!(
            regained,
            "按住 × 自动逼抢应能从抢球者脚下反抢回球权: owner={:?}, active_home={}",
            sim.ball.owner, sim.active_home
        );
    }


    #[test]
    fn camera_keeps_near_touchline_visible_when_play_moves_near_it() {
        use crate::math::world_to_screen;
        use crate::sim::CameraMode;
        const W: f32 = 1600.0;
        const H: f32 = 900.0;
        let aspect = W / H;
        let mut sim = MatchSim::new(MatchConfig::default(), 1201);
        sim.phase = MatchPhase::Playing;
        sim.title_demo = false;

        for mode in [CameraMode::WeWide, CameraMode::Normal, CameraMode::Broadcast] {
            sim.camera.mode = mode;
            sim.camera.eye = Vec3::new(0.0, 20.0, 40.0);
            sim.camera.target = Vec3::ZERO;

            // 球在近侧边线 (z=+34)：近边线必须入镜并位于画面下半部，球也不能被裁掉
            sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 34.0);
            sim.ball.vel = Vec3::ZERO;
            for _ in 0..300 {
                sim.update_camera(FIXED_DT);
            }
            let vp = sim.view_proj(aspect);
            let line = world_to_screen(vp, Vec3::new(0.0, 0.0, 34.0), W, H);
            let (_, ly, _) =
                line.unwrap_or_else(|| panic!("{mode:?}: 球在近边线时近侧边线应进入视野"));
            assert!(
                (0.0..H).contains(&ly),
                "{mode:?}: 近边线应在画面内 y={ly:.1}"
            );
            assert!(
                ly > H * 0.45,
                "{mode:?}: 近边线应位于画面下半部 y={ly:.1}"
            );
            let ball = world_to_screen(vp, sim.ball.pos, W, H)
                .unwrap_or_else(|| panic!("{mode:?}: 边线附近的球不应被裁出画面"));
            assert!(
                (H * 0.08..H * 0.9).contains(&ball.1),
                "{mode:?}: 边线附近球应在画面安全区内 y={:.1}",
                ball.1
            );

            // 纵向全场扫一遍：球始终在画面安全区；球进近侧较深位置后近边线持续可见
            for fz in [-34.0f32, -20.0, -8.0, 0.0, 12.0, 22.0, 28.0, 34.0] {
                sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, fz);
                sim.ball.vel = Vec3::ZERO;
                for _ in 0..300 {
                    sim.update_camera(FIXED_DT);
                }
                let vp = sim.view_proj(aspect);
                let b = world_to_screen(vp, sim.ball.pos, W, H)
                    .unwrap_or_else(|| panic!("{mode:?} fz={fz}: 球不应跑出画面"));
                assert!(
                    b.1 > 60.0 && b.1 < H - 60.0,
                    "{mode:?} fz={fz}: 球应保持在画面安全区, y={:.1}",
                    b.1
                );
                if fz >= 28.0 {
                    let n = world_to_screen(vp, Vec3::new(0.0, 0.0, 34.0), W, H);
                    assert!(
                        n.is_some_and(|(_, sy, _)| (0.0..=H).contains(&sy)),
                        "{mode:?} fz={fz}: 球在近侧时近边线应入镜, line={n:?}"
                    );
                }
            }

            // 最宽视角：球进近侧 1/3（z>=20）时近边线就应入镜
            if mode == CameraMode::WeWide {
                sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 20.0);
                sim.ball.vel = Vec3::ZERO;
                for _ in 0..300 {
                    sim.update_camera(FIXED_DT);
                }
                let vp = sim.view_proj(aspect);
                let n = world_to_screen(vp, Vec3::new(0.0, 0.0, 34.0), W, H);
                assert!(
                    n.is_some_and(|(_, sy, _)| (0.0..=H).contains(&sy)),
                    "WeWide 在球 fz=20 时近边线应入镜, line={n:?}"
                );
            }
        }
    }


    #[test]
    fn turn_after_long_pass_reception_brings_ball_to_front_quickly() {
        // 长传（高球/低平）接球后立刻转身加速：高球卸到腰下后应提前收脚进入盘带并
        // 把球拨到新方向身前，不能在转身启动阶段长时间把球拖在身后。
        for (name, bp, bv) in [
            ("高球长传", Vec3::new(-14.0, 3.2, 0.0), Vec3::new(18.0, -3.2, 0.0)),
            ("低平长传", Vec3::new(-18.0, 0.5, 0.0), Vec3::new(22.0, 1.0, 0.0)),
        ] {
            let (mut sim, _) = isolated_ground_pass(941);
            sim.ball.pos = bp;
            sim.ball.vel = bv;
            let mut inp = FrameInput::default();
            let mut touched_at: Option<i32> = None;
            let mut input_start: Option<i32> = None;
            let mut front_at: Option<i32> = None;
            let mut lost = false;
            let mut max_d = 0.0f32;
            for f in 0..150 {
                if let Some(t0) = touched_at {
                    if f >= t0 + 5 && input_start.is_none() {
                        input_start = Some(f);
                        inp.move_vec = crate::math::Vec2::new(1.0, 0.0);
                    }
                }
                sim.step(FIXED_DT, &inp);
                if touched_at.is_none() && sim.ball.owner == Some(9) {
                    touched_at = Some(f);
                }
                if touched_at.is_some() {
                    if sim.ball.owner != Some(9) {
                        lost = true;
                    }
                    max_d = max_d.max(sim.players[9].pos.dist_xz(sim.ball.pos));
                    if input_start.is_some()
                        && front_at.is_none()
                        && sim.ball.pos.x - sim.players[9].pos.x > 0.05
                    {
                        front_at = Some(f);
                    }
                }
            }
            assert!(touched_at.is_some(), "{name}: 应接到长传");
            assert!(!lost, "{name}: 转身带球不应丢球权");
            let lag = front_at.unwrap_or_else(|| panic!("{name}: 转身后球应回到身体前方"))
                - input_start.unwrap();
            assert!(
                lag <= 20,
                "{name}: 接球转身后球应在 ~0.3s 内回到身前，实际 {lag} 帧"
            );
            assert!(
                max_d <= 1.7,
                "{name}: 转身带球期间球应在可控范围: max_d={max_d:.2}"
            );
            let ahead = sim.ball.pos.x - sim.players[9].pos.x;
            assert!(
                ahead >= 0.35,
                "{name}: 末态球应稳在身前带球走廊: ahead={ahead:.2}"
            );
        }
    }

    #[test]
    fn lofted_long_pass_arc_height_and_landing_range() {
        use crate::math::Vec2;
        use crate::sim::PassMode;
        for p in [0.2f32, 0.5, 0.85, 1.0] {
            let mut cfg = MatchConfig::default();
            cfg.pass_mode = PassMode::Manual;
            let mut sim = MatchSim::new(cfg, 1301 + (p * 100.0) as u32);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].red_card = i != 10;
                sim.players[i].vel = Vec3::ZERO;
            }
            sim.players[10].pos = Vec3::new(-20.5, 0.0, 0.0);
            sim.players[10].facing = 0.0;
            sim.ball.owner = Some(10);
            sim.ball.pos = Vec3::new(-20.0, BALL_RADIUS, 0.0);
            sim.ball.vel = Vec3::ZERO;
            sim.perform_long_pass(10, Vec2::new(1.0, 0.0), p, true);
            let start_x = sim.ball.pos.x;
            let mut apex = 0.0f32;
            let mut land_x = None;
            for _ in 0..240 {
                let prev_vy = sim.ball.vel.y;
                sim.step_ball_physics(FIXED_DT, true);
                apex = apex.max(sim.ball.pos.y);
                // 高速子步下落地发生在帧内子步里（帧末球已被反弹离地），
                // 因此用"法向速度由负转正"识别首次触地。
                if land_x.is_none() && prev_vy < -1.0 && sim.ball.vel.y > 0.0 {
                    land_x = Some(sim.ball.pos.x);
                }
            }
            // 真实长传仰角约 32°~37°：18m≈3.3m、36m≈7.7m、49m≈11.8m、54m≈14m
            let min_apex = 2.8 + p * 9.0;
            assert!(
                apex >= min_apex,
                "高球长传弧线应随距离明显抬高: p={p:.2} apex={apex:.2}m (< {min_apex:.2}m)"
            );
            if p >= 0.85 {
                assert!(
                    apex >= 10.5,
                    "远距离长传弧顶应达到真实高球高度(>=10.5m): p={p:.2} apex={apex:.2}m"
                );
            }
            let target = 18.0 + 36.0 * p;
            let lx = land_x.expect("高球长传应有落地时刻");
            let landed = lx - start_x;
            assert!(
                (landed - target).abs() <= 3.0,
                "高球长传落点应≈蓄力预期距离: p={p:.2} land={landed:.1}m target={target:.1}m"
            );
        }
    }

    #[test]
    fn through_pass_power_scales_with_range_and_leads_ahead() {
        use crate::math::Vec2;
        let mut table = Vec::new();
        for (d_recv, p) in [(4.0f32, 0.15f32), (14.0, 0.45), (30.0, 0.85)] {
            let mut cfg = MatchConfig::default();
            cfg.offside_enabled = false;
            cfg.ai_home = false;
            let mut sim = MatchSim::new(cfg, 1320 + d_recv as u32);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].red_card = i != 9 && i != 10;
                sim.players[i].vel = Vec3::ZERO;
                sim.players[i].action = PlayerAction::Normal;
                sim.players[i].action_timer = 0.0;
                sim.players[i].kick_cd = 0.0;
            }
            sim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
            sim.players[10].facing = 0.0;
            sim.players[9].pos = Vec3::new(d_recv, 0.0, 0.0);
            sim.players[9].vel = Vec3::new(4.0, 0.0, 0.0);
            sim.active_home = 10;
            sim.ball.owner = Some(10);
            sim.ball.pos = Vec3::new(0.5, BALL_RADIUS, 0.0);
            sim.ball.vel = Vec3::ZERO;
            sim.ball.last_touch_team = 0;
            sim.perform_pass(10, Vec2::new(1.0, 0.0), p, true, false);
            assert_eq!(sim.pass_receiver, Some(9), "直传应锁定前方 9 号");
            let v0 = sim.ball.vel.xz_len();
            // 侵略性提前量：3.2 + 13p，并按接球人前插速度(4m/s)多送 1.2m
            let lead_dist = 3.2 + p * 13.0 + 4.0 * 0.30;
            let lead_x = d_recv + lead_dist;
            let mut hit = None;
            for f in 0..300 {
                let prev_x = sim.ball.pos.x;
                sim.step_ball_physics(FIXED_DT, true);
                if hit.is_none() && prev_x < lead_x && sim.ball.pos.x >= lead_x {
                    hit = Some(sim.ball.vel.xz_len());
                }
                let _ = f;
            }
            let v_lead = hit.unwrap_or_else(|| {
                panic!(
                    "d={d_recv} p={p}: 直传应滚到接球人身前提前点 {lead_x:.1}，实际停在 {:.1}",
                    sim.ball.pos.x
                )
            });
            assert!(
                sim.ball.pos.x > lead_x + 0.5,
                "d={d_recv} p={p}: 直传应传到进攻方向身前并越过提前点: stop={:.1} lead={lead_x:.1}",
                sim.ball.pos.x
            );
            assert!(
                (4.5..=11.5).contains(&v_lead),
                "d={d_recv} p={p}: 直塞到提前点仍应带速度(4.5~11.5 m/s): v={v_lead:.1}"
            );
            table.push((d_recv, p, v0, v_lead));
        }
        let near_v0 = table[0].2;
        let far_v0 = table[2].2;
        assert!(
            near_v0 < 18.0,
            "近距离直传不应爆射: near_v0={near_v0:.1} m/s"
        );
        assert!(
            far_v0 > 40.0 && far_v0 > near_v0 * 2.0,
            "远距离直传应显著加力（旧上限 27.5）：near={near_v0:.1}, far={far_v0:.1}"
        );
    }

    #[test]
    fn lofted_long_pass_high_arc_stays_in_frame_on_all_views() {
        use crate::math::{world_to_screen, Vec2};
        use crate::sim::{CameraMode, PassMode};
        const W: f32 = 1600.0;
        const H: f32 = 900.0;
        let aspect = W / H;
        let mut seed = 1450u32;
        for mode in [CameraMode::WeWide, CameraMode::Normal, CameraMode::Broadcast] {
            for p in [0.5f32, 0.85, 1.0] {
                seed += 1;
                let mut cfg = MatchConfig::default();
                cfg.pass_mode = PassMode::Manual;
                cfg.ai_home = false;
                cfg.offside_enabled = false;
                let mut sim = MatchSim::new(cfg, seed);
                sim.phase = MatchPhase::Playing;
                sim.title_demo = false;
                sim.camera.mode = mode;
                for i in 0..22 {
                    sim.players[i].red_card = i != 10;
                    sim.players[i].vel = Vec3::ZERO;
                }
                sim.players[10].pos = Vec3::new(-20.5, 0.0, 0.0);
                sim.players[10].facing = 0.0;
                sim.ball.owner = Some(10);
                sim.ball.pos = Vec3::new(-20.0, BALL_RADIUS, 0.0);
                sim.ball.vel = Vec3::ZERO;
                // 让相机先稳定在出球点
                for _ in 0..360 {
                    sim.update_camera(FIXED_DT);
                }
                sim.perform_long_pass(10, Vec2::new(1.0, 0.0), p, true);
                let mut apex = 0.0f32;
                let mut min_y = f32::MAX;
                let mut max_y = f32::MIN;
                let mut was_air = false;
                for _ in 0..260 {
                    sim.step_ball_physics(FIXED_DT, true);
                    sim.update_camera(FIXED_DT);
                    apex = apex.max(sim.ball.pos.y);
                    if sim.ball.pos.y > BALL_RADIUS + 0.02 {
                        was_air = true;
                    } else if was_air {
                        break; // 已落地，只检查滞空阶段
                    }
                    let vp = sim.view_proj(aspect);
                    let y = world_to_screen(vp, sim.ball.pos, W, H)
                        .unwrap_or_else(|| {
                            panic!("{mode:?} p={p}: 高弧线长传飞行中球不应飞出画面")
                        })
                        .1;
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
                assert!(
                    apex >= 2.8 + 9.0 * p,
                    "{mode:?} p={p}: 弧顶高度不足 apex={apex:.2}m"
                );
                assert!(
                    min_y >= 15.0 && max_y <= H - 15.0,
                    "{mode:?} p={p}: 高弧线长传全程球应留在画面内: y=[{min_y:.0},{max_y:.0}] (apex={apex:.2}m)"
                );
            }
        }
    }

    #[test]
    fn wide_camera_shows_broader_pitch_with_smaller_players() {
        use crate::math::world_to_screen;
        use crate::sim::CameraMode;
        const W: f32 = 1600.0;
        const H: f32 = 900.0;
        let mut sim = MatchSim::new(MatchConfig::default(), 1210);
        sim.phase = MatchPhase::Playing;
        sim.title_demo = false;
        sim.camera.mode = CameraMode::WeWide;
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        for _ in 0..360 {
            sim.update_camera(FIXED_DT);
        }
        let vp = sim.view_proj(W / H);
        // 中场时横向至少完整看到 [-30, +30]m（旧视角仅 ~±27m），球场更开阔
        for x in [-30.0f32, 30.0] {
            let (sx, sy, _) = world_to_screen(vp, Vec3::new(x, 0.0, 0.0), W, H)
                .unwrap_or_else(|| panic!("x={x}: 中场应能看到横向 ±30m 的草皮"));
            assert!(
                sx > 0.0 && sx < W && sy > 0.0 && sy < H,
                "x={x}: 应在画面内 sx={sx:.0} sy={sy:.0}"
            );
        }
        // 球员投影高度明显小于旧广角（旧版 ~55px），画面不再拥挤
        let feet = world_to_screen(vp, Vec3::new(0.0, 0.0, 0.0), W, H).unwrap();
        let head = world_to_screen(vp, Vec3::new(0.0, 1.84, 0.0), W, H).unwrap();
        let h_px = (feet.1 - head.1).abs();
        assert!(
            (28.0..48.0).contains(&h_px),
            "广角下球员投影身高应约 40px（旧版约 55px），实际 {h_px:.1}px"
        );
    }

    fn auto_press_tackle_setup(seed: u32, defense: f32, opp_dribble: f32, dist: f32) -> MatchSim {
        use crate::sim::PracticeDrill;
        let mut cfg = MatchConfig::default();
        cfg.practice_mode = true;
        cfg.offside_enabled = false;
        cfg.ai_home = false;
        let mut sim = MatchSim::new(cfg, seed);
        sim.phase = MatchPhase::Playing;
        sim.practice_drill = PracticeDrill::Dribble;
        for i in 0..22 {
            sim.players[i].red_card = !(i == 4 || i == 21);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
            sim.players[i].kick_cd = 0.0;
            sim.players[i].has_ball = false;
        }
        // 客队 21 号（客队前锋）原地持球，主队 4 号为当前操控球员
        sim.players[21].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[21].facing = 0.0;
        sim.players[21].has_ball = true;
        sim.players[21].dribble = opp_dribble;
        sim.players[4].pos = Vec3::new(dist, 0.0, 0.0);
        sim.players[4].facing = std::f32::consts::PI;
        sim.players[4].defense = defense;
        sim.active_home = 4;
        sim.ball.owner = Some(21);
        sim.ball.pos = Vec3::new(0.45, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.ball.pass_team = None;
        sim.ball.last_touch_team = 1;
        sim.ball.last_touch_player = Some(21);
        sim
    }

    #[test]
    fn auto_press_steals_while_steering_manually() {
        // 按住 × 自动抢断 + 手动推摇杆追防（旧逻辑只在无摇杆输入时才会自动伸脚）：
        // 贴近持球人后应按防守水平自动出脚断球。
        let mut sim = auto_press_tackle_setup(1501, 0.85, 0.80, 2.4);
        let mut inp = FrameInput::default();
        inp.move_vec = crate::math::Vec2::new(-1.0, 0.0);
        inp.pass.held = true;
        let mut stolen = None;
        for f in 0..120 {
            sim.step(FIXED_DT, &inp);
            if sim.ball.owner == Some(4) {
                stolen = Some(f);
                break;
            }
        }
        let f = stolen.unwrap_or_else(|| {
            panic!(
                "按住 × 边追边防贴近持球人时应自动抢断: owner={:?}, d_ball={:.2}, d_owner={:.2}, active={}, p4={:?}, p10={:?}, ball={:?}, act4={:?}, phase={:?}",
                sim.ball.owner,
                sim.players[4].pos.dist_xz(sim.ball.pos),
                sim.players[4].pos.dist_xz(sim.players[10].pos),
                sim.active_home,
                sim.players[4].pos,
                sim.players[21].pos,
                sim.ball.pos,
                sim.players[4].action,
                sim.phase
            )
        });
        assert!(f <= 75, "贴近后应迅速断球: 用了 {f} 帧");
    }

    #[test]
    fn auto_press_tackle_scales_with_defender_ability() {
        // 同样按住 × 自动上抢：防守水平高的球员覆盖范围更大、出脚冷却更短、成功率更高，
        // 应明显更快断下同一位持球人。
        let frames_to_steal = |def: f32, seed: u32| -> Option<u32> {
            let mut sim = auto_press_tackle_setup(seed, def, 0.85, 4.0);
            let mut inp = FrameInput::default();
            inp.pass.held = true;
            for f in 0..300 {
                sim.step(FIXED_DT, &inp);
                if sim.ball.owner == Some(4) {
                    return Some(f);
                }
            }
            None
        };
        let hi = frames_to_steal(1.05, 1601).expect("高防守球员按住 × 自动上抢应能断球");
        let lo = frames_to_steal(0.45, 1601).expect("低防守球员按住 × 自动上抢也应有机会断球");
        assert!(
            hi <= 80,
            "高防守球员从 4m 扑上后应快速断球: {hi} 帧"
        );
        assert!(
            hi + 8 <= lo,
            "抢断效率应随防守水平明显提升: 高防守 {hi} 帧 vs 低防守 {lo} 帧"
        );
    }

    #[test]
    fn long_shots_are_saved_by_keeper_according_to_ability() {
        use crate::math::Vec2;
        use crate::sim::PracticeDrill;
        // 统计固定种子下「无干扰原地远射」的进球数（练习模式只计 practice_goals）
        let run = |gkf: f32, dist: f32, aim: f32, p: f32, seeds: u32| -> u32 {
            let mut goals = 0;
            for seed in 0..seeds {
                let mut cfg = MatchConfig::default();
                cfg.practice_mode = true;
                cfg.offside_enabled = false;
                cfg.ai_home = false;
                cfg.difficulty = Difficulty::Professional;
                let mut sim = MatchSim::new(cfg, 3100 + seed);
                sim.phase = MatchPhase::Playing;
                sim.practice_drill = PracticeDrill::Dribble;
                for i in 0..22 {
                    sim.players[i].red_card = !(i == 10 || i == 11);
                    sim.players[i].vel = Vec3::ZERO;
                    sim.players[i].action = PlayerAction::Normal;
                    sim.players[i].kick_cd = 0.0;
                    sim.players[i].has_ball = false;
                }
                sim.home_attack_dir = 1.0;
                let gx = 52.5f32;
                // 主队 10 号原地射门，客队门将 11 号守门
                sim.players[10].pos = Vec3::new(gx - dist, 0.0, 0.0);
                sim.players[10].facing = 0.0;
                sim.players[10].has_ball = true;
                sim.active_home = 10;
                sim.ball.owner = Some(10);
                sim.ball.pos = Vec3::new(gx - dist + 0.5, BALL_RADIUS, 0.0);
                sim.ball.vel = Vec3::ZERO;
                sim.ball.last_touch_team = 0;
                sim.players[11].pos = Vec3::new(gx - 1.8, 0.0, 0.0);
                sim.players[11].facing = std::f32::consts::PI;
                sim.players[11].gk = gkf;
                let empty = FrameInput::default();
                for _ in 0..30 {
                    sim.step(FIXED_DT, &empty);
                }
                let g0 = sim.practice_goals;
                sim.perform_shot(10, Vec2::new(1.0, aim), p, false, false, false);
                for _ in 0..150 {
                    sim.step(FIXED_DT, &empty);
                    if sim.practice_goals > g0 {
                        goals += 1;
                        break;
                    }
                    if sim.phase != MatchPhase::Playing {
                        break;
                    }
                }
            }
            goals
        };

        // 28m 重炮轰死角：强门将(0.90) 大多扑出，弱门将(0.55) 更容易丢球
        let hi_corner = 20;
        let strong_goals = run(0.90, 28.0, -0.9, 0.88, hi_corner)
            + run(0.90, 28.0, 0.9, 0.88, hi_corner);
        let weak_goals = run(0.55, 28.0, -0.9, 0.88, hi_corner)
            + run(0.55, 28.0, 0.9, 0.88, hi_corner);
        assert!(
            strong_goals <= 14,
            "强门将应扑出绝大多数 28m 重炮死角（旧版几乎全进）: {strong_goals}/{}",
            hi_corner * 2
        );
        assert!(
            weak_goals > strong_goals,
            "门将能力应区分远射失球率: 弱门将 {weak_goals} vs 强门将 {strong_goals}"
        );

        // 28m 正对球门中路的重炮：门将应稳稳封住（旧版也大量入网）
        let mid_goals = run(0.78, 28.0, 0.0, 0.88, 16) + run(0.78, 28.0, 0.0, 0.88, 16);
        assert_eq!(mid_goals, 0, "中路远射应被门将扑出，实际进 {mid_goals}/32");
    }
    #[test]
    fn cpu_vs_cpu_auto_match_runs_to_full_time_without_input() {
        // 自动比赛模式：双方 AI 自主踢完整场，半场休息自动推进，不需要任何输入。
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.difficulty = Difficulty::Professional;
        cfg.match_mins_real = 1.0; // 每半场最低 30s 实时
        cfg.extra_time_enabled = false;
        cfg.penalties_enabled = false;
        let mut sim = MatchSim::new(cfg, 8801);
        assert!(sim.cfg.ai_home, "自动比赛应强制双方均由 AI 驱动");
        let empty = FrameInput::default();
        let mut seen_half_time = false;
        let mut half2_seen = false;
        let mut full_time_frame = None;
        for f in 0..12000 {
            sim.step(FIXED_DT, &empty);
            if sim.phase == MatchPhase::HalfTime {
                seen_half_time = true;
            }
            if sim.half == 2 && sim.phase == MatchPhase::Playing {
                half2_seen = true;
            }
            if !sim.ball.pos.is_finite() || !sim.ball.vel.is_finite() {
                panic!("自动比赛第 {f} 帧球物理出现 NaN/Inf");
            }
            for p in &sim.players {
                if !p.pos.is_finite() {
                    panic!("自动比赛第 {f} 帧球员 {} 位置非法", p.name);
                }
                assert!(p.pos.x.abs() < PITCH_HALF_X + 6.0, "球员 {} 跑出球场 x={}", p.name, p.pos.x);
                assert!(p.pos.z.abs() < PITCH_HALF_Z + 6.0, "球员 {} 跑出球场 z={}", p.name, p.pos.z);
            }
            if sim.phase == MatchPhase::FullTime {
                full_time_frame = Some(f);
                break;
            }
        }
        assert!(seen_half_time, "自动比赛应能踢到中场休息");
        assert!(half2_seen, "中场休息应自动进入下半场（无需输入）");
        assert!(full_time_frame.is_some(), "自动比赛应在 12000 帧内踢完全场");
        // 统计与比分一致：每粒进球都记入比分与事件列表
        let goals_home = sim.goals.iter().filter(|g| g.team == 0).count() as u32;
        let goals_away = sim.goals.iter().filter(|g| g.team == 1).count() as u32;
        assert_eq!(sim.score, [goals_home, goals_away], "比分应与进球事件一致");
        assert_eq!(sim.winner, if sim.score[0] > sim.score[1] { Some(0) } else if sim.score[1] > sim.score[0] { Some(1) } else { None });
        assert!(sim.stats[0].passes + sim.stats[1].passes > 10, "自动比赛应有正常的传球组织");
        assert!(sim.stats[0].shots + sim.stats[1].shots > 0, "自动比赛应有射门");
        let (hp, ap) = sim.possession_pct();
        assert_eq!(hp + ap, 100, "控球率应合计 100%");
        println!(
            "自动比赛完整场: 帧{:?} 比分 {}-{} 射门 {}-{} 射正 {}-{} 传球 {}-{} 铲球 {}-{} 犯规 {}-{} 角球 {}-{}",
            full_time_frame, sim.score[0], sim.score[1],
            sim.stats[0].shots, sim.stats[1].shots, sim.stats[0].shots_on_target, sim.stats[1].shots_on_target,
            sim.stats[0].passes, sim.stats[1].passes, sim.stats[0].tackles, sim.stats[1].tackles,
            sim.stats[0].fouls, sim.stats[1].fouls, sim.stats[0].corners, sim.stats[1].corners
        );
    }

    #[test]
    fn cpu_vs_cpu_auto_play_runs_penalty_shootout_with_both_ai() {
        // 自动比赛平局进入点球大战：双方均由 AI 主罚/扑救，能自动踢到分出胜负。
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.match_mins_real = 1.0;
        cfg.extra_time_enabled = false;
        cfg.penalties_enabled = true;
        let mut sim = MatchSim::new(cfg, 8802);
        let empty = FrameInput::default();
        // 先推进到下半场尾声，再制造平局让终场触发点球大战
        for _ in 0..12000 {
            sim.step(FIXED_DT, &empty);
            if sim.half == 2 && sim.phase == MatchPhase::Playing && sim.match_clock_secs > 89.0 * 60.0 {
                break;
            }
        }
        sim.score = [2, 2];
        sim.match_clock_secs = 90.0 * 60.0 + sim.stoppage_secs.max(120.0) - 0.01;
        let mut reached_shootout = false;
        let mut finished = false;
        for _ in 0..30000 {
            sim.step(FIXED_DT, &empty);
            if sim.phase == MatchPhase::PenaltyShootout {
                reached_shootout = true;
            }
            if reached_shootout && sim.phase == MatchPhase::FullTime {
                finished = true;
                break;
            }
        }
        assert!(reached_shootout, "平局且开启点球时应自动进入点球大战");
        assert!(finished, "CPU 点球大战应能自动踢完并结束比赛");
        let so = sim.shootout.as_ref().expect("点球大战状态应保留");
        assert!(so.home_results.len() + so.away_results.len() >= 5, "点球大战应至少有 5 次主罚");
        assert!(sim.winner.is_some(), "点球大战结束后应产生胜者");
    }

    #[test]
    fn chip_and_overcharged_shots_carry_longitudinal_spin() {
        use crate::math::Vec2;
        let spin_z_for = |power: f32, chip: bool| -> f32 {
            let cfg = MatchConfig::default();
            let mut sim = MatchSim::new(cfg, 4401);
            sim.phase = MatchPhase::Playing;
            sim.ball.owner = Some(10);
            sim.ball.pos = Vec3::new(PITCH_HALF_X - 20.0, BALL_RADIUS, 0.0);
            sim.players[10].pos = Vec3::new(PITCH_HALF_X - 20.6, 0.0, 0.0);
            sim.perform_shot(10, Vec2::new(1.0, 0.0), power, chip, false, false);
            sim.ball.spin.z
        };
        let chip_z = spin_z_for(0.5, true);
        assert!(chip_z > 3.0, "挑射应带回旋 spin.z>0: {chip_z}");
        let mid_z = spin_z_for(0.5, false);
        assert!(mid_z.abs() < 0.05, "普通中等蓄力射门不应有明显纵旋: {mid_z}");
        let power_z = spin_z_for(1.0, false);
        assert!(power_z < -1.0, "过蓄力射门应附加下坠上旋 spin.z<0: {power_z}");
    }

    #[test]
    fn lofted_long_pass_has_backspin() {
        use crate::math::Vec2;
        use crate::sim::PassMode;
        let mut cfg = MatchConfig::default();
        cfg.pass_mode = PassMode::Manual;
        let mut sim = MatchSim::new(cfg, 4402);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(-20.0, BALL_RADIUS, 0.0);
        sim.players[10].pos = Vec3::new(-20.5, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.perform_long_pass(10, Vec2::new(1.0, 0.0), 0.75, true);
        assert!(sim.ball.spin.z > 2.0, "高球长传应带回旋: {:?}", sim.ball.spin);
    }

    #[test]
    fn fast_shot_never_tunnels_past_post_or_crossbar() {
        // 44 m/s 射门：单帧位移 0.73m 远大于可碰撞半径 0.305m，逐帧点检会穿透；
        // 扫掠碰撞必须把球挡回（x 方向速度反向且不越过门柱平面）。
        let cfg = MatchConfig::default();
        // 正对门柱
        let mut sim = MatchSim::new(cfg, 4403);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(PITCH_HALF_X - 2.0, 1.0, crate::sim::GOAL_HALF_Z);
        sim.ball.vel = Vec3::new(44.0, 0.0, 0.0);
        let mut reflected = false;
        for _ in 0..30 {
            sim.step_ball_physics(FIXED_DT, true);
            if sim.ball.vel.x < 0.0 {
                reflected = true;
                break;
            }
        }
        assert!(
            reflected,
            "正对门柱的 44m/s 射门必须被反弹回来（不能穿透）: pos={:?} vel={:?}",
            sim.ball.pos, sim.ball.vel
        );
        assert!(sim.ball.pos.x <= PITCH_HALF_X + 0.35, "球不应越过门柱位置");

        // 正对横梁（略高于横梁中心，确保先碰到横梁侧面）
        let mut sim2 = MatchSim::new(cfg, 4404);
        sim2.phase = MatchPhase::Playing;
        sim2.ball.owner = None;
        sim2.ball.pos = Vec3::new(PITCH_HALF_X - 2.0, GOAL_HEIGHT + 0.06, 0.0);
        sim2.ball.vel = Vec3::new(44.0, 0.0, 0.0);
        let mut hit_bar = false;
        for _ in 0..30 {
            sim2.step_ball_physics(FIXED_DT, true);
            if sim2.ball.vel.x < 0.0 {
                hit_bar = true;
                break;
            }
        }
        assert!(
            hit_bar,
            "正对横梁的 44m/s 射门必须被反弹（不能穿透）: pos={:?} vel={:?}",
            sim2.ball.pos, sim2.ball.vel
        );
        assert!(sim2.ball.pos.x <= PITCH_HALF_X + 0.35);
    }

    #[test]
    fn post_hit_bounces_ball_away_without_pinning() {
        // 正对门柱 20 m/s：反弹后必须真正飞离门柱，不能钉在门柱碰撞面上（旧版命中点略在半径
        // 内侧，下一帧起点被当成「已在柱体内」返回起点，球位逐帧被还原而永久卡在柱上）。
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 4405);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(PITCH_HALF_X - 2.0, 1.0, crate::sim::GOAL_HALF_Z);
        sim.ball.vel = Vec3::new(20.0, 0.0, 0.0);
        for _ in 0..60 {
            sim.step_ball_physics(FIXED_DT, true);
        }
        let d = Vec3::new(sim.ball.pos.x - PITCH_HALF_X, 0.0, sim.ball.pos.z - crate::sim::GOAL_HALF_Z).xz_len();
        assert!(
            d > 2.0,
            "撞柱后 1 秒球应远离门柱（不能卡在柱面上）: pos={:?} vel={:?}",
            sim.ball.pos, sim.ball.vel
        );
    }

    #[test]
    fn glancing_post_contact_does_not_glue_ball() {
        // 擦柱而过（离柱轴 0.30m，仅比碰撞半径 0.305m 小 5mm）：只应轻微偏折，
        // 切向速度不能被逐帧压掉，球必须越过门柱继续飞行。
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 4406);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(PITCH_HALF_X - 0.30, 2.0, crate::sim::GOAL_HALF_Z - 1.0);
        sim.ball.vel = Vec3::new(0.0, 0.0, 8.0);
        for _ in 0..18 {
            sim.step_ball_physics(FIXED_DT, true);
        }
        assert!(
            sim.ball.pos.z > crate::sim::GOAL_HALF_Z + 1.0,
            "擦柱后球应越过门柱继续飞行: pos={:?} vel={:?}",
            sim.ball.pos, sim.ball.vel
        );
        assert!(sim.ball.vel.z > 6.0, "擦柱不应吃掉大部分切向速度: vel={:?}", sim.ball.vel);
    }

    #[test]
    fn ball_on_crossbar_top_rolls_off() {
        // 球正压在横梁顶（法线竖直向上是不稳定平衡）：必须自己滚落，不能永久停在门楣上。
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 4407);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(
            PITCH_HALF_X,
            GOAL_HEIGHT + crate::sim::POST_RADIUS + BALL_RADIUS + 0.01,
            0.0,
        );
        sim.ball.vel = Vec3::ZERO;
        for _ in 0..120 {
            sim.step_ball_physics(FIXED_DT, true);
        }
        let off_top = sim.ball.pos.y < GOAL_HEIGHT - 0.1
            || (sim.ball.pos.x - PITCH_HALF_X).abs() > 1.0;
        assert!(
            off_top,
            "球落在横梁顶后应滚落，不能停在门楣上: pos={:?} vel={:?}",
            sim.ball.pos, sim.ball.vel
        );
    }

    /// 与 `renderer.rs::append_player_mesh` 三档步态（走路/慢跑/冲刺）一致的腿部 FK（鞋中心世界坐标 x,y）。
    fn gait_foot_world(pos: Vec3, facing: f32, phase: f32, anim_speed: f32, side: f32) -> (f32, f32) {
        let sm = |e0: f32, e1: f32, x: f32| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let walk_t = 1.0 - sm(2.0, 3.2, anim_speed);
        let sprint_t = sm(5.0, 7.2, anim_speed);
        let jog_t = (1.0 - walk_t - sprint_t).max(0.0);
        let swing = 0.30 * walk_t + 0.64 * jog_t + 1.12 * sprint_t;
        let knee_base = 0.10 * walk_t + 0.16 * jog_t + 0.20 * sprint_t;
        let knee_lift = 0.40 * walk_t + 0.92 * jog_t + 1.32 * sprint_t;
        let knee_swing = 0.10 * walk_t + 0.24 * jog_t + 0.30 * sprint_t;
        let knee_cap = 1.20 * walk_t + 1.65 * jog_t + 1.75 * sprint_t;
        let ankle_k = 0.20 * walk_t + 0.28 * jog_t + 0.36 * sprint_t;
        let pelvis_base = -0.02 * walk_t - 0.035 * jog_t - 0.05 * sprint_t;
        let bob = 0.015 * walk_t + 0.055 * jog_t + 0.085 * sprint_t;
        let hip_yaw_a = 0.04 * walk_t + 0.12 * jog_t + 0.22 * sprint_t;
        let (s, c) = phase.sin_cos();
        let pelvis_y = 0.90 + pelvis_base + c.abs() * bob;
        let hip_yaw = s * hip_yaw_a;
        let is_left = side < 0.0;
        let hip_a = if is_left { s * swing } else { -s * swing };
        let rec = if is_left { (-s).max(0.0) } else { s.max(0.0) };
        let cs = if is_left { c.max(0.0) } else { (-c).max(0.0) };
        let knee = (knee_base + rec * knee_lift + knee_swing * cs).min(knee_cap);
        let ank = -hip_a * 0.25 + knee * ankle_k;
        let (l1, l2) = (0.41f32, 0.41f32);
        let mut vx = l1 * hip_a.sin() + l2 * (hip_a - knee).sin();
        let mut vy = -l1 * hip_a.cos() - l2 * (hip_a - knee).cos();
        let fa = hip_a - knee + ank;
        vx += 0.075 * fa.cos() - (-0.045) * fa.sin();
        vy += 0.075 * fa.sin() + (-0.045) * fa.cos();
        let (sy, cy) = hip_yaw.sin_cos();
        let lz = side * 0.125;
        let rx = cy * vx + sy * lz;
        let rz = -sy * vx + cy * lz;
        let ry = -0.04 + vy;
        let (sf, cf) = facing.sin_cos();
        (pos.x + cf * rx - sf * rz, pos.y + pelvis_y + ry)
    }

    /// 旧版单一慢跑步态的腿部 FK（用于滑移对比基线）。
    fn gait_foot_world_legacy(pos: Vec3, facing: f32, phase: f32, anim_speed: f32, side: f32) -> (f32, f32) {
        let run_f = (anim_speed / 6.0).clamp(0.0, 1.25);
        let rf = run_f.min(1.18);
        let (s, c) = phase.sin_cos();
        let pelvis_y = 0.90 - 0.04 * rf + c.abs() * 0.078 * rf;
        let hip_yaw = s * 0.16 * rf;
        let swing = 0.50 + 0.48 * rf;
        let is_left = side < 0.0;
        let hip_a = if is_left { s * swing } else { -s * swing };
        let rec = if is_left { (-s).max(0.0) } else { s.max(0.0) };
        let cs = if is_left { c.max(0.0) } else { (-c).max(0.0) };
        let knee = (0.20 + rec * (0.95 + 0.55 * rf) + 0.25 * cs * rf).min(1.68);
        let ank = -hip_a * 0.25 + knee * 0.32;
        let (l1, l2) = (0.41f32, 0.41f32);
        let mut vx = l1 * hip_a.sin() + l2 * (hip_a - knee).sin();
        let mut vy = -l1 * hip_a.cos() - l2 * (hip_a - knee).cos();
        let fa = hip_a - knee + ank;
        vx += 0.075 * fa.cos() - (-0.045) * fa.sin();
        vy += 0.075 * fa.sin() + (-0.045) * fa.cos();
        let (sy, cy) = hip_yaw.sin_cos();
        let lz = side * 0.125;
        let rx = cy * vx + sy * lz;
        let rz = -sy * vx + cy * lz;
        let ry = -0.04 + vy;
        let (sf, cf) = facing.sin_cos();
        (pos.x + cf * rx - sf * rz, pos.y + pelvis_y + ry)
    }

    #[test]
    fn foot_slide_metric_improves_with_tiered_gait_and_velocity_driven_phase() {
        let cfg = MatchConfig::default();
        let mut sim = MatchSim::new(cfg, 4501);
        let idx = 10;
        for i in 0..22 {
            if i != idx {
                sim.players[i].red_card = true;
            }
        }
        let top = sim.players[idx].move_speed_cap(true, false);
        sim.players[idx].pos = Vec3::new(-30.0, 0.0, 0.0);
        sim.players[idx].facing = 0.0;
        sim.players[idx].action = PlayerAction::Normal;

        // 满速直线跑：每帧记录 位置/相位/动画速度（只驱动 step_players 的步态推进）
        let mut samples = Vec::new();
        for _ in 0..420 {
            sim.players[idx].vel = Vec3::new(top, 0.0, 0.0);
            sim.step_players(FIXED_DT);
            let p = &sim.players[idx];
            samples.push((p.pos.x, p.anim_phase, p.anim_speed));
        }

        // 同一段轨迹分别按新三档步态（实测位移驱动相位 4.2+0.58v）与旧单一步态
        // （旧相位 2.2+1.18v）重放，统计“支撑相落地脚”沿前进方向的世界位移。
        let mut new_disp = Vec::new();
        let mut old_disp = Vec::new();
        let mut old_phase = samples[59].1;
        let mut prev_new = samples[59];
        let mut prev_old_phase = old_phase;
        for k in 60..samples.len() {
            let (x, phase, anim_speed) = samples[k];
            old_phase += FIXED_DT * (2.2 + top * 1.18);
            let (px, _, pav) = prev_new;
            for side in [-1.0f32, 1.0] {
                let (cx, cy) = gait_foot_world(Vec3::new(x, 0.0, 0.0), 0.0, phase, anim_speed, side);
                let (qx, qy) = gait_foot_world(Vec3::new(px, 0.0, 0.0), 0.0, prev_new.1, pav, side);
                let stance = if side < 0.0 { phase.cos() < 0.05 } else { phase.cos() > -0.05 };
                if stance && cy <= 0.14 && qy <= 0.14 {
                    new_disp.push(cx - qx);
                }
                let (cx, cy) = gait_foot_world_legacy(Vec3::new(x, 0.0, 0.0), 0.0, old_phase, anim_speed, side);
                let (qx, qy) = gait_foot_world_legacy(Vec3::new(px, 0.0, 0.0), 0.0, prev_old_phase, pav, side);
                let stance = if side < 0.0 { old_phase.cos() < 0.05 } else { old_phase.cos() > -0.05 };
                if stance && cy <= 0.14 && qy <= 0.14 {
                    old_disp.push(cx - qx);
                }
            }
            prev_new = samples[k];
            prev_old_phase = old_phase;
        }
        assert!(new_disp.len() > 15 && old_disp.len() > 15, "应采到足够多的落地脚帧: new={} old={}", new_disp.len(), old_disp.len());
        let mean_abs = |v: &[f32]| v.iter().map(|x| x.abs()).sum::<f32>() / v.len() as f32;
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let new_abs = mean_abs(&new_disp);
        let old_abs = mean_abs(&old_disp);
        let new_signed = mean(&new_disp);
        let old_signed = mean(&old_disp);
        assert!(
            new_abs < 0.06,
            "三档步态下落地脚每帧滑移均值应受控(<0.06m): new={new_abs:.4} old={old_abs:.4}"
        );
        assert!(
            new_abs < old_abs * 0.80,
            "新步态+位移驱动相位应比旧慢跑步态滑移更小: new={new_abs:.4} old={old_abs:.4}"
        );
        assert!(
            new_signed.abs() < old_signed.abs() * 0.70,
            "前进方向滑步漂移应收敛: new={new_signed:.4} old={old_signed:.4}"
        );
    }

    #[test]
    fn accel_archetypes_shape_burst_and_top_end() {
        use crate::teams::PlayerRole;
        let base_sim = MatchSim::new(MatchConfig::default(), 4502);
        let mut explosive = base_sim.players[10].clone();
        let mut long_range = base_sim.players[10].clone();
        explosive.speed = 0.80;
        explosive.accel = 0.95;
        explosive.dribble = 1.00;
        long_range.speed = 0.80;
        long_range.accel = 0.52;
        long_range.dribble = 0.42;
        assert!(explosive.burst_index() > 0.8, "应判为爆发型: {}", explosive.burst_index());
        assert!(long_range.burst_index() < -0.8, "应判为长距型: {}", long_range.burst_index());

        let run = |mut p: crate::sim::Player| -> (f32, f32, f32) {
            p.pos = Vec3::ZERO;
            p.vel = Vec3::ZERO;
            p.facing = 0.0;
            let (mut t10, mut t_52, mut t_hi) = (None, None, None);
            let mut t = 0.0f32;
            for _ in 0..600 {
                p.steer_with_inertia(Vec3::X, 7.8, FIXED_DT, None);
                p.pos.x += p.vel.x * FIXED_DT;
                t += FIXED_DT;
                if t10.is_none() && p.pos.x >= 10.0 {
                    t10 = Some(t);
                }
                if t_52.is_none() && p.vel.x >= 5.2 {
                    t_52 = Some(t);
                }
                if t_hi.is_none() && p.vel.x >= 7.2 {
                    t_hi = Some(t);
                }
            }
            assert!(p.vel.x >= 7.79, "目标速度应由 steer_with_inertia 达到: {}", p.vel.x);
            (t10.expect("10m"), t_52.expect("5.2m/s"), t_hi.expect("7.2m/s"))
        };
        let (e10, e52, ehi) = run(explosive);
        let (l10, l52, lhi) = run(long_range);
        assert!(e10 < l10 - 0.03, "爆发型 10m 应更快: exp={e10:.3}s long={l10:.3}s");
        let e_top = ehi - e52;
        let l_top = lhi - l52;
        assert!(
            l_top < e_top * 0.85,
            "长距型 5.2→7.2 m/s 高速段应明显更快: long={l_top:.3}s exp={e_top:.3}s"
        );
        // 真实 16 队阵容里两类原型都存在
        let bs: Vec<f32> = base_sim
            .players
            .iter()
            .filter(|p| p.role != PlayerRole::Gk)
            .map(|p| p.burst_index())
            .collect();
        let hi = bs.iter().cloned().fold(f32::MIN, f32::max);
        let lo = bs.iter().cloned().fold(f32::MAX, f32::min);
        assert!(hi > 0.6 && lo < -0.2, "现役阵容应同时覆盖爆发型与长距型: hi={hi} lo={lo}");
    }

    #[test]
    fn off_ball_shoulder_charge_exchanges_momentum_and_stumbles_lighter_player() {
        let mut sim = MatchSim::new(MatchConfig::default(), 4504);
        for i in 0..22 {
            sim.players[i].red_card = i != 10 && i != 12;
        }
        // 10 号为轻量灵巧型，12 号为重型强力型（仅属性差异，无球状态）
        let (light, heavy) = (10usize, 12usize);
        sim.players[light].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[light].vel = Vec3::new(3.0, 0.0, 0.0);
        sim.players[light].action = PlayerAction::Normal;
        sim.players[light].has_ball = false;
        sim.players[light].defense = 0.42;
        sim.players[light].header = 0.42;
        sim.players[light].speed = 0.45;
        sim.players[heavy].pos = Vec3::new(0.87, 0.0, 0.0);
        sim.players[heavy].vel = Vec3::new(-2.0, 0.0, 0.0);
        sim.players[heavy].action = PlayerAction::Normal;
        sim.players[heavy].has_ball = false;
        sim.players[heavy].defense = 1.10;
        sim.players[heavy].header = 1.10;
        sim.players[heavy].speed = 1.00;
        sim.ball.owner = None;
        sim.phase = MatchPhase::Playing;
        let mi = sim.players[light].mass_index();
        let mj = sim.players[heavy].mass_index();
        assert!(mj > mi + 0.15, "质量指数应有显著差异: light={mi:.3} heavy={mj:.3}");

        let p_before = mi * sim.players[light].vel.x + mj * sim.players[heavy].vel.x;
        let v_light_before = sim.players[light].vel.x;
        sim.step_players(FIXED_DT);
        let p_after = mi * sim.players[light].vel.x + mj * sim.players[heavy].vel.x;
        assert!(
            (p_after - p_before).abs() < 1e-3,
            "冲量应保持动量守恒: {p_before:.4} → {p_after:.4}"
        );
        assert!(
            sim.players[light].vel.x < v_light_before - 1.0,
            "轻者应被明显顶开: {:.3} → {:.3}",
            v_light_before,
            sim.players[light].vel.x
        );
        assert_eq!(sim.players[light].action, PlayerAction::Stumbled, "轻者应被撞踉跄");
        assert_eq!(sim.players[heavy].action, PlayerAction::Normal, "重者不应踉跄");
        assert!(!sim.players[light].has_ball && !sim.players[heavy].has_ball);

        // 冷却期内同样迎面撞击不应重复施加冲量
        sim.players[light].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[heavy].pos = Vec3::new(0.87, 0.0, 0.0);
        sim.players[light].vel = Vec3::new(3.0, 0.0, 0.0);
        sim.players[heavy].vel = Vec3::new(-2.0, 0.0, 0.0);
        sim.players[light].action = PlayerAction::Normal;
        sim.players[heavy].action = PlayerAction::Normal;
        sim.step_players(FIXED_DT);
        assert!(
            (sim.players[light].vel.x - 3.0).abs() < 1e-4,
            "冷却期内不应再次冲量: {}",
            sim.players[light].vel.x
        );
    }

    #[test]
    fn cli_parses_seed_and_difficulty_and_rejects_invalid_values() {
        let parse = |args: &[&str]| -> Result<Cli, String> {
            parse_cli_args(args.iter().map(|s| s.to_string()))
        };
        let cli = parse(&["--auto", "--seed", "13", "--difficulty", "amateur", "--match-mins", "3"]).unwrap();
        assert!(cli.auto_play);
        assert_eq!(cli.seed, Some(13));
        assert!(matches!(cli.difficulty, Some(Difficulty::Amateur)));
        assert_eq!(cli.match_mins, Some(3.0));
        // 别名与大小写
        assert!(matches!(parse(&["--difficulty", "TOP"]).unwrap().difficulty, Some(Difficulty::TopPlayer)));
        assert!(matches!(parse(&["--difficulty", "pro"]).unwrap().difficulty, Some(Difficulty::Professional)));
        assert!(parse(&["--seed"]).is_err(), "缺少种子值应报错");
        assert!(parse(&["--seed", "-1"]).is_err(), "负种子应报错");
        assert!(parse(&["--difficulty", "godlike"]).is_err(), "未知难度应报错");
        assert_eq!(parse(&["--window", "960x540"]).unwrap().window, Some((960, 540)));
        assert!(parse(&["--window", "64x64"]).is_err(), "过小窗口应报错");
        assert!(parse(&["--window", "abc"]).is_err(), "窗口格式错误应报错");
        assert!(parse(&["--unknown"]).is_err(), "未知参数应报错");
    }

    #[test]
    fn gk_possession_forces_opponents_out_of_penalty_area_and_clears_lane() {
        use crate::sim::PENALTY_BOX_X;
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 9101);
        sim.phase = MatchPhase::Playing;
        let gx = -PITCH_HALF_X;
        // 清场：除主队门将 0 与客队 12/13 外全部拉到远处
        for i in 1..22 {
            sim.players[i].pos = Vec3::new(22.0, 0.0, -28.0 + i as f32 * 2.5);
            sim.players[i].vel = Vec3::ZERO;
        }
        // 主队门将 0 抱球
        sim.players[0].pos = Vec3::new(gx + 4.0, 0.0, 0.0);
        sim.players[0].vel = Vec3::ZERO;
        sim.players[0].action = PlayerAction::GkHolding;
        sim.players[0].has_ball = true;
        sim.ball.owner = Some(0);
        sim.ball.pos = Vec3::new(gx + 4.0, 1.15, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.gk_hold_timer = 0.0;
        // 12 紧贴门将正前方 1.2m；13 在禁区侧翼（不挡正面但也在禁区内）
        sim.players[12].pos = Vec3::new(gx + 5.2, 0.0, 0.0);
        sim.players[12].vel = Vec3::ZERO;
        sim.players[12].action = PlayerAction::Normal;
        sim.players[12].has_ball = false;
        sim.players[13].pos = Vec3::new(gx + 10.0, 0.0, 5.0);
        sim.players[13].vel = Vec3::ZERO;
        sim.players[13].action = PlayerAction::Normal;
        sim.players[13].has_ball = false;

        let empty = FrameInput::default();
        let start12 = sim.players[12].pos;
        let mut released_at = None;
        let mut out_at = None;
        for f in 0..260 {
            sim.step(FIXED_DT, &empty);
            // 门将一旦发球：对手必须已全部退出禁区（含 0.6m 缓冲）且门前走廊畅通
            if sim.ball.owner != Some(0) {
                released_at = Some(f);
                assert!(
                    !sim.opponents_in_gk_box(0, 0.6),
                    "门将发球瞬间仍有对手留在禁区: 12={:?} 13={:?}",
                    sim.players[12].pos,
                    sim.players[13].pos
                );
                assert!(sim.gk_release_lane_clear(0), "门将发球时正前方仍被挡住");
                break;
            }
            if out_at.is_none() && !sim.opponents_in_gk_box(0, 0.0) {
                out_at = Some(f);
            }
            // 1.5s 内：贴身挡在门将面前的 12 号必须已撤离原位、且不再处于门前阻挡走廊
            if f == 90 {
                let gk = sim.players[0].pos;
                let p12 = sim.players[12].pos;
                let moved = p12.dist_xz(start12);
                let ahead = p12.x - gk.x;
                let lateral = (p12.z - gk.z).abs();
                assert!(
                    moved > 4.0,
                    "对手应在 1.5s 内全速撤出禁区，实际位移 {moved:.2}m: p12={p12:?} gk={gk:?}"
                );
                assert!(
                    !(ahead > -0.4 && ahead < 9.5 && lateral < 3.4),
                    "1.5s 后仍挡在门将正前方: ahead={ahead:.2} lateral={lateral:.2} p12={p12:?} gk={gk:?}"
                );
            }
        }
        let rf = released_at.expect("门将应在对手清空禁区后正常发球（最长等待 3.2s 兜底）");
        assert!(rf >= 86, "门将不应在 1.45s 最短持球时间之前发球: f={rf}");
        assert!(rf <= 200, "门将等待对手退区超时（应 <=3.3s）: f={rf}");
        assert!(out_at.is_some(), "两名对手都应退出禁区");
        // 退区后不能站在门将正前方：12 号应已向侧面让开且位于禁区外/边线方向
        let gk = sim.players[0].pos;
        let p12 = sim.players[12].pos;
        assert!(
            p12.dist_xz(Vec3::new(gx + 5.2, 0.0, 0.0)) > 6.0,
            "12 号未被强制撤离: {p12:?}"
        );
        assert!(
            (p12.z - gk.z).abs() > 3.4 || (p12.x - gk.x) > 9.5 || p12.x < gx + PENALTY_BOX_X - 0.5,
            "12 号最终仍堵在门将身前: p12={p12:?} gk={gk:?}"
        );
    }

    #[test]
    fn human_cursor_opponent_is_forced_out_and_cannot_tackle_held_keeper() {
        use crate::math::Vec2;
        let mut cfg = MatchConfig::default();
        cfg.ai_home = false; // 玩家控制主队
        let mut sim = MatchSim::new(cfg, 9102);
        sim.phase = MatchPhase::Playing;
        let gx = PITCH_HALF_X; // 客队门将 11 防守右侧球门
        for i in 0..22 {
            if i == 11 || i == 10 {
                continue;
            }
            sim.players[i].pos = Vec3::new(-20.0, 0.0, -28.0 + i as f32 * 2.5);
            sim.players[i].vel = Vec3::ZERO;
        }
        // 客队门将 11 抱球；玩家光标 10 紧贴其正前方（向场内方向 1.2m）
        sim.players[11].pos = Vec3::new(gx - 4.0, 0.0, 0.0);
        sim.players[11].vel = Vec3::ZERO;
        sim.players[11].action = PlayerAction::GkHolding;
        sim.players[11].has_ball = true;
        sim.ball.owner = Some(11);
        sim.ball.pos = Vec3::new(gx - 4.0, 1.15, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.gk_hold_timer = 0.0;
        sim.players[10].pos = Vec3::new(gx - 5.2, 0.0, 0.0);
        sim.players[10].vel = Vec3::ZERO;
        sim.players[10].action = PlayerAction::Normal;
        sim.players[10].has_ball = false;
        sim.active_home = 10;
        // 门将抱球时铲球抢球应被禁止
        sim.attempt_slide_tackle(10, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(
            sim.players[10].action,
            PlayerAction::Normal,
            "门将抱球期间对方不应能起脚铲抢"
        );

        // 玩家一直推摇杆往门将身上挤 + 按冲刺：强制退区规则应接管光标球员
        let mut inp = FrameInput::default();
        inp.move_vec = Vec2::new(1.0, 0.0);
        inp.sprint.held = true;
        let start = sim.players[10].pos;
        let mut released = None;
        for f in 0..240 {
            sim.step(FIXED_DT, &inp);
            assert_eq!(sim.active_home, 10, "强制退区不应改变玩家光标");
            if sim.ball.owner != Some(11) {
                released = Some(f);
                assert!(
                    !sim.opponents_in_gk_box(1, 0.6),
                    "客队门将发球时玩家球员仍在禁区内: {:?}",
                    sim.players[10].pos
                );
                assert!(sim.gk_release_lane_clear(11), "客队门将发球通道仍被玩家球员挡住");
                break;
            }
        }
        assert!(
            sim.players[10].pos.dist_xz(start) > 5.0,
            "玩家球员也应被强制撤离门将身前: start={start:?} now={:?}",
            sim.players[10].pos
        );
        assert!(released.is_some(), "客队门将应在禁区清空后发球");
    }


    #[test]
    fn ai_midfield_duel_keeps_players_spaced_not_clumped() {
        // 自动比赛采样：统计有主球时 6m 内的人数分布（中场对抗是否一群人扎堆）。
        // 旧版基线（seed 2001）：near6avg≈1.85、5 人以上聚集帧≈12.6%；
        // 反扎堆后应明显下降（≈1.28 / 5.2%）。
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        cfg.auto_play = true;
        cfg.difficulty = Difficulty::Professional;
        cfg.extra_time_enabled = false;
        cfg.penalties_enabled = false;
        let mut sim = MatchSim::new(cfg, 2001);
        let empty = FrameInput::default();
        let mut frames = 0u32;
        let mut near_sum = 0.0f64;
        let mut tight_sum = 0.0f64;
        let mut crowd = 0u32;
        let mut max_near = 0u32;
        for f in 0..30000 {
            sim.step(FIXED_DT, &empty);
            if sim.phase == MatchPhase::FullTime {
                frames = f;
                break;
            }
            if sim.phase == MatchPhase::Playing && sim.ball.owner.is_some() {
                let bp = sim.ball.pos;
                let mut near = 0u32;
                let mut tight = 0u32;
                for p in &sim.players {
                    if p.red_card || p.role == crate::teams::PlayerRole::Gk {
                        continue;
                    }
                    let d = p.pos.dist_xz(bp);
                    if d < 6.0 {
                        near += 1;
                    }
                    if d < 3.5 {
                        tight += 1;
                    }
                }
                near_sum += near as f64;
                tight_sum += tight as f64;
                if near >= 5 {
                    crowd += 1;
                }
                max_near = max_near.max(near);
            }
        }
        assert!(frames > 8000, "测试场次应正常踢完: frames={frames}");
        let n = frames as f64;
        let near_avg = near_sum / n;
        let crowd_pct = 100.0 * crowd as f64 / n;
        println!(
            "midfield spacing: near6avg={near_avg:.2} tight35avg={:.2} crowd>=5={crowd_pct:.1}% max_near={max_near}",
            tight_sum / n
        );
        assert!(
            near_avg < 1.6,
            "中场持球时 6m 内平均人数应受控（不得一群人围抢扎堆）: near6avg={near_avg:.2}"
        );
        assert!(
            crowd_pct < 8.0,
            "5 人以上挤在球周 6m 内的帧占比应明显下降: {crowd_pct:.1}%"
        );
        assert!(
            max_near <= 8,
            "不应出现 9 人以上挤在球边: max_near={max_near}"
        );
    }

    #[test]
    fn ai_shoots_from_good_final_third_chance_instead_of_passing_back() {
        // 客队 AI 21 号在禁区弧顶持球（距门约 20m），一名防守者只是半挡线路（~1.3m），
        // 身后有完全空位的回传点：应果断起脚射门，而不是把球回敲。
        let mut cfg = MatchConfig::default(); // ai_home=false，客队始终 AI
        cfg.difficulty = Difficulty::Professional;
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 9301);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(24.0, 0.0, -30.0 + i as f32 * 2.6);
            sim.players[i].vel = Vec3::ZERO;
        }
        sim.ball.owner = Some(21);
        sim.players[21].pos = Vec3::new(-32.0, 0.0, 2.0);
        sim.players[21].vel = Vec3::ZERO;
        sim.players[21].facing = std::f32::consts::PI;
        sim.players[21].has_ball = true;
        sim.players[21].possession_time = 0.6;
        sim.players[21].shoot_acc = 0.85;
        sim.players[21].action = PlayerAction::Normal;
        sim.ball.pos = Vec3::new(-32.5, BALL_RADIUS, 2.0);
        // 主队门将偏一侧，AI 会瞄远角；防守者站在射门线上约 1.3m 处（半遮挡）
        sim.players[0].pos = Vec3::new(-PITCH_HALF_X + 1.5, 0.0, 1.2);
        sim.players[0].facing = 0.0;
        sim.players[4].pos = Vec3::new(-42.2, 0.0, -2.3);
        sim.players[4].vel = Vec3::ZERO;
        // 身后完全空位的回传点（25m 外）
        sim.players[18].pos = Vec3::new(-8.0, 0.0, -4.0);
        sim.players[18].vel = Vec3::ZERO;

        let empty = FrameInput::default();
        let mut shot_frame = None;
        for f in 0..45 {
            sim.step(FIXED_DT, &empty);
            if sim.pending_shot.is_some()
                || sim.players[21].action == PlayerAction::ShotWindup
                || sim.stats[1].shots > 0
            {
                shot_frame = Some(f);
                break;
            }
            assert_eq!(
                sim.ball.owner,
                Some(21),
                "有射门机会时不应把球回传出去（f={f} owner={:?}）",
                sim.ball.owner
            );
        }
        assert!(
            shot_frame.is_some(),
            "禁区弧顶半空位应直接起脚射门而不是回传: owner={:?} pos={:?} back={}",
            sim.ball.owner,
            sim.players[21].pos,
            sim.stats[1].back_passes
        );
        assert_eq!(sim.stats[1].back_passes, 0, "不应出现前场回传");
    }

    #[test]
    fn ai_uses_through_balls_into_space_behind_and_long_passes() {
        use crate::ai::evaluate_best_pass_target;
        // 1) 直塞：目标在进攻三区深处（距门约 14m，m_u≈38 > 旧上限 36.5），
        //    身后有 9m 提前空间且不越位 → 应被识别为直塞（prefer_through = true）
        let cfg = MatchConfig {
            offside_enabled: true,
            ..MatchConfig::default()
        };
        let mut s1 = MatchSim::new(cfg, 9302);
        s1.phase = MatchPhase::Playing;
        for i in 0..22 {
            s1.players[i].pos = Vec3::new(20.0, 0.0, -28.0 + i as f32 * 2.5);
        }
        s1.ball.owner = Some(21);
        s1.players[21].pos = Vec3::new(-10.0, 0.0, 0.0);
        s1.ball.pos = Vec3::new(-10.5, BALL_RADIUS, 0.0);
        // 客队攻击 -X：目标 19 号在 x=-38（u=38），不越位
        s1.players[19].pos = Vec3::new(-38.0, 0.0, 0.0);
        // 主队拖后中卫在 -51m（保持越位线 >38），但横向拉开不堵提前空间
        s1.players[4].pos = Vec3::new(-51.0, 0.0, 9.0);
        s1.players[0].pos = Vec3::new(-PITCH_HALF_X + 1.0, 0.0, 0.0);
        // 其余球员远离传球/提前区域
        for s in 1..11 {
            if s != 4 {
                s1.players[s].pos = Vec3::new(25.0, 0.0, -22.0 + s as f32 * 4.0);
            }
        }
        for s in 1..11 {
            if s != 8 && s != 10 {
                s1.players[11 + s].pos = Vec3::new(28.0, 0.0, -22.0 + s as f32 * 4.0);
            }
        }
        let res = evaluate_best_pass_target(&s1, 21);
        let (mi, _, prefer_through) = res.expect("应找到前插的 19 号");
        assert_eq!(mi, 19, "应选择前插的 19 号: {res:?}");
        assert!(prefer_through, "禁区前沿身后有空间的直塞应触发直塞传球: {res:?}");

        // 实际执行：21 号持球稳定后应送出直塞并计入 through_passes
        s1.players[21].possession_time = 0.7;
        s1.players[21].has_ball = true;
        let empty = FrameInput::default();
        for _ in 0..12 {
            s1.step(FIXED_DT, &empty);
            if s1.stats[1].through_passes > 0 {
                break;
            }
        }
        assert!(s1.stats[1].through_passes >= 1, "应实际踢出直塞: {:?}", s1.stats[1]);

        // 2) 长传：中场持球、远端 32m 外有完全空位队友（其身后空间被防守者占据，
        //    不是直塞场景），应选择长传并正确按距离设定力量（计入 long_passes）
        let mut s2 = MatchSim::new(cfg, 9303);
        s2.phase = MatchPhase::Playing;
        for i in 0..22 {
            s2.players[i].pos = Vec3::new(20.0, 0.0, -28.0 + i as f32 * 2.5);
        }
        s2.ball.owner = Some(21);
        s2.players[21].pos = Vec3::new(18.0, 0.0, 0.0);
        s2.players[21].possession_time = 0.7;
        s2.players[21].has_ball = true;
        s2.ball.pos = Vec3::new(17.5, BALL_RADIUS, 0.0);
        s2.players[19].pos = Vec3::new(-14.0, 0.0, 0.0); // 32m 外空位队友
        // 提前 9m 方向有人贴住 → 不触发直塞；传球走廊本身仍畅通
        s2.players[4].pos = Vec3::new(-23.0, 0.0, 0.5);
        s2.players[0].pos = Vec3::new(-PITCH_HALF_X + 1.0, 0.0, 0.0);
        let res2 = evaluate_best_pass_target(&s2, 21);
        let (mi2, _, _) = res2.expect("应找到远端 19 号");
        assert_eq!(mi2, 19, "应选择远端空位队友 19 号: {res2:?}");
        for _ in 0..20 {
            s2.step(FIXED_DT, &empty);
            if s2.stats[1].long_passes > 0 {
                break;
            }
        }
        assert!(s2.stats[1].long_passes >= 1, "应实际踢出长传: {:?}", s2.stats[1]);
        assert!(
            s2.ball.vel.y > 3.0,
            "长传应为明显高球（vy>3）: vel={:?}",
            s2.ball.vel
        );
    }


    #[test]
    fn gk_catch_immediately_stops_opponents_advancing_and_clears_them_out() {
        use crate::sim::{PENALTY_BOX_HALF_Z, PENALTY_BOX_X};
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 9401);
        sim.phase = MatchPhase::Playing;
        let gx = -PITCH_HALF_X;
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(22.0, 0.0, -28.0 + i as f32 * 2.5);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
        }
        // 主队门将 0 已倒地抱住射门（GkDiveRecover，扑救后起身阶段）
        sim.players[0].pos = Vec3::new(gx + 5.5, 0.0, -2.0);
        sim.players[0].action = PlayerAction::GkDiveRecover;
        sim.players[0].action_timer = 0.96;
        sim.players[0].has_ball = true;
        sim.ball.owner = Some(0);
        sim.ball.pos = Vec3::new(gx + 5.5, 0.65, -2.0);
        sim.ball.vel = Vec3::ZERO;
        sim.gk_hold_timer = 0.0;
        // 21 号刚完成射门（Kicking 随摆仍带朝门将的前冲惯性），距门将约 5.1m
        sim.players[21].pos = Vec3::new(gx + 10.5, 0.0, -3.0);
        sim.players[21].vel = Vec3::new(-4.0, 0.0, -1.0);
        sim.players[21].action = PlayerAction::Kicking;
        sim.players[21].action_timer = 0.28;
        sim.players[21].has_ball = false;
        // 12 号踉跄（Stumbled）在禁区内，同样必须立刻停止并撤出
        sim.players[12].pos = Vec3::new(gx + 11.0, 0.0, 3.0);
        sim.players[12].vel = Vec3::new(-3.0, 0.0, 0.0);
        sim.players[12].action = PlayerAction::Stumbled;
        sim.players[12].action_timer = 0.45;
        sim.players[12].has_ball = false;

        let empty = FrameInput::default();
        let gk0 = sim.players[0].pos;
        let start21 = sim.players[21].pos;
        let start12 = sim.players[12].pos;
        let d0_21 = start21.dist_xz(gk0);
        let mut prev_d = d0_21;
        let mut min_d = d0_21;

        sim.step(FIXED_DT, &empty);
        // 接球后的第一帧：射门随摆与踉跄立即被取消，朝门将的惯性被剥离
        assert_eq!(
            sim.players[21].action,
            PlayerAction::Normal,
            "门将抱球后射门随摆应立刻取消，不得继续上前"
        );
        assert_eq!(
            sim.players[12].action,
            PlayerAction::Normal,
            "门将抱球后踉跄状态应立刻让位于退区"
        );
        let to_gk = gk0.sub(sim.players[21].pos);
        let toward_dot = sim.players[21].vel.x * to_gk.x + sim.players[21].vel.z * to_gk.z;
        assert!(
            toward_dot <= 0.05,
            "接球首帧后 21 号不得再有朝门将的速度分量: vel={:?} to_gk={:?}",
            sim.players[21].vel,
            to_gk
        );
        let mut cleared_at = None;
        for f in 1..200 {
            sim.step(FIXED_DT, &empty);
            // 门将仍在控球期间：对手不得再向门将靠近（允许原地转向那一瞬）
            if sim.gk_holding_ball().is_some() {
                let d = sim.players[21].pos.dist_xz(sim.players[0].pos);
                min_d = min_d.min(d);
                assert!(
                    d >= prev_d - 0.02,
                    "门将持球期间 21 号不得上抢/靠近门将: f={f} d={d:.2} prev={prev_d:.2} pos={:?}",
                    sim.players[21].pos
                );
                prev_d = d;
                if !sim.opponents_in_gk_box(0, 0.6) && cleared_at.is_none() {
                    cleared_at = Some(f);
                }
            }
        }
        assert!(
            min_d >= d0_21 - 0.02,
            "门将接球后对手到门将的距离不得缩短: start={d0_21:.2} min={min_d:.2}"
        );
        assert!(cleared_at.is_some(), "对手应在门将持球期间撤出禁区");
        for oi in [21usize, 12] {
            let p = sim.players[oi].pos;
            let dx = (p.x - gx).abs();
            assert!(
                dx > PENALTY_BOX_X - 0.3 || p.z.abs() > PENALTY_BOX_HALF_Z - 0.3,
                "对手 {oi} 未退出禁区: pos={p:?}"
            );
        }
        let moved_out = sim.players[21].pos.x > start21.x + 4.0;
        assert!(moved_out, "21 号应大幅向禁区外撤离: start={start21:?} now={:?}", sim.players[21].pos);
        let _ = start12;
    }


    #[test]
    fn header_shot_power_is_realistic_not_rocket() {
        use crate::math::Vec2;
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        let mk = |power: f32, is_header: bool| -> f32 {
            let mut sim = MatchSim::new(cfg.clone(), 9501);
            sim.phase = MatchPhase::Playing;
            sim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
            sim.players[10].header = 0.9;
            sim.players[10].shoot_power = 0.8;
            sim.players[10].facing = 0.0;
            sim.ball.owner = Some(10);
            sim.ball.pos = Vec3::new(0.5, BALL_RADIUS, 0.0);
            sim.players[10].red_card = false;
            sim.perform_shot(10, Vec2::new(1.0, 0.0), power, false, false, is_header);
            sim.ball.vel.xz_len()
        };
        let weak_header = mk(0.15, true);
        let full_header = mk(1.0, true);
        let full_shot = mk(1.0, false);
        assert!(
            (7.5..=12.5).contains(&weak_header),
            "轻点头球出球速度应约 8~12m/s，实际 {weak_header:.1}"
        );
        assert!(
            (13.0..=20.0).contains(&full_header),
            "满力头球出球速度应 ≤20m/s（旧版最高 39m/s），实际 {full_header:.1}"
        );
        assert!(
            full_shot > full_header * 1.5,
            "同力量正脚背抽射应明显快于头球: shot={full_shot:.1} header={full_header:.1}"
        );
        assert!(full_header > weak_header, "头球力量应随蓄力增强");
    }

    #[test]
    fn loose_ball_far_from_everyone_still_sends_nearest_from_both_teams() {
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 9502);
        sim.phase = MatchPhase::Playing;
        // 全员很远；只留主队 9 号（距球 10m）与客队 19 号（距球 11m）
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(40.0, 0.0, -20.0 + i as f32 * 1.8);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
        }
        sim.players[9].pos = Vec3::new(-10.0, 0.0, 0.0);
        sim.players[19].pos = Vec3::new(11.0, 0.0, 0.0);
        sim.ball.owner = None;
        sim.ball.pass_team = None;
        sim.ball.was_shot = false;
        sim.ball.offside_mask = 0;
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.ball.spin = Vec3::ZERO;
        // 最后触球是主队：旧版主队会按“进攻方”落位且不派追球者（>1.10s），导致没人抢
        sim.ball.last_touch_team = 0;

        let empty = FrameInput::default();
        for _ in 0..45 {
            sim.step(FIXED_DT, &empty);
        }
        let toward_ball = |i: usize| -> f32 {
            let p = &sim.players[i];
            let to_b = sim.ball.pos.sub(p.pos);
            let d = to_b.xz_len().max(1e-4);
            (p.vel.x * to_b.x + p.vel.z * to_b.z) / d
        };
        assert!(
            sim.players[9].vel.x > 2.5 && sim.players[9].pos.x > -9.5,
            "主队最近者 9 号应主动跑向远处松球: pos={:?} vel={:?}",
            sim.players[9].pos,
            sim.players[9].vel
        );
        assert!(
            sim.players[19].vel.x < -2.5 && sim.players[19].pos.x < 10.5,
            "客队最近者 19 号也应主动跑向远处松球: pos={:?} vel={:?}",
            sim.players[19].pos,
            sim.players[19].vel
        );
        assert!(toward_ball(9) > 2.0 && toward_ball(19) > 2.0, "两人速度都应指向球");
    }

    #[test]
    fn loose_ball_sends_single_targeted_chaser_per_team() {
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 9503);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(32.0, 0.0, -20.0 + i as f32 * 1.8);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
        }
        // 球在中心静止松球，最后触球是客队；主队（防守方）7/8/9 三人在球周 4~7m，
        // 客队全员在远处。每队都应恰有 1 名球员把目标锁定在球上（唯一追球者），
        // 而不是 2~3 人一起扑向球，也不会因离球较远没人追。
        for (idx, pos) in [
            (7usize, Vec3::new(-4.0, 0.0, 0.5)),
            (8, Vec3::new(-5.0, 0.0, -2.0)),
            (9, Vec3::new(-7.0, 0.0, 3.0)),
        ] {
            sim.players[idx].pos = pos;
        }
        sim.ball.owner = None;
        sim.ball.pass_team = None;
        sim.ball.was_shot = false;
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.ball.spin = Vec3::ZERO;
        sim.ball.last_touch_team = 1;

        let empty = FrameInput::default();
        for f in 0..20 {
            sim.step(FIXED_DT, &empty);
            let bp = sim.ball.pos;
            for team in 0..2 {
                let mut targeting_ball = Vec::new();
                for slot in 1..11 {
                    let i = team * 11 + slot;
                    let p = &sim.players[i];
                    if p.red_card || sim.ball.owner == Some(i) {
                        continue;
                    }
                    if p.ai_cached_target.dist_xz(bp) < 1.2 {
                        targeting_ball.push(i);
                    }
                }
                assert_eq!(
                    targeting_ball.len(),
                    1,
                    "f={f} 队{team} 松球应恰有 1 人追球，实际 {targeting_ball:?}"
                );
            }
            // 防守方 7/8/9 中只有 1 号的缓存目标是球（其余按防守站位/进攻跑位）
            let defenders_targeting = [7usize, 8, 9]
                .iter()
                .filter(|&&i| sim.players[i].ai_cached_target.dist_xz(bp) < 1.2)
                .count();
            assert!(
                defenders_targeting <= 1,
                "f={f} 防守方不应多人同时把目标锁定在松球上: {defenders_targeting}"
            );
        }
    }

    #[test]
    fn through_pass_into_space_receiver_runs_onto_ball_not_to_feet() {
        use crate::math::Vec2;
        let mut cfg = MatchConfig::default();
        cfg.offside_enabled = false;
        cfg.ai_home = false;
        let mut sim = MatchSim::new(cfg, 9504);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].red_card = i != 9 && i != 10;
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
            sim.players[i].kick_cd = 0.0;
        }
        sim.players[10].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[10].facing = 0.0;
        sim.players[10].pass = 1.0;
        // 接球人 9 号静止站在 10m 外：直塞应把球送到他身前的空当，9 号前插追上接球
        sim.players[9].pos = Vec3::new(10.0, 0.0, 0.0);
        sim.players[9].vel = Vec3::ZERO;
        sim.active_home = 10;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(0.5, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.ball.last_touch_team = 0;

        sim.perform_pass(10, Vec2::new(1.0, 0.0), 0.45, true, false);
        assert_eq!(sim.pass_receiver, Some(9), "直塞应锁定 9 号");
        let lead = sim.pass_lead_pos.expect("直塞应记录提前落点");
        assert!(
            lead.x > 10.0 + 6.0,
            "直塞落点应深入接球人身前 6m+ 的空当（有侵略性）: lead={lead:?}"
        );

        let start9 = sim.players[9].pos;
        let empty = FrameInput::default();
        let mut caught = false;
        let mut catch_lead = 0.0f32;
        for _ in 0..180 {
            sim.step(FIXED_DT, &empty);
            if sim.ball.owner == Some(9) {
                caught = true;
                catch_lead = sim.ball.pos.x - start9.x;
                break;
            }
        }
        assert!(caught, "9 号应前插接到直塞球: ball={:?} recv={:?}", sim.ball.pos, sim.players[9].pos);
        assert!(
            catch_lead > 4.0,
            "直塞应深入空当让接球人大幅前插接球，而不是传到原地脚下: catch_lead={catch_lead:.2}m"
        );
        assert!(
            sim.players[9].pos.x > start9.x + 3.0,
            "接球人应大幅向前跑动迎球: start={start9:?} now={:?}",
            sim.players[9].pos
        );
        let _ = &mut sim;
    }

    #[test]
    fn red_zone_overcharged_shots_fly_over_crossbar_and_normal_power_stays_on_frame() {
        use crate::math::Vec2;
        use crate::sim::GOAL_HEIGHT;
        // 20m 正面射门，记录球越过门线平面（x = PITCH_HALF_X）时的高度。
        // 返回 (越过门线高度, 是否入网判定) ；用 step_ball_physics(ignore_out=true) 只看弹道。
        let cross_height = |power: f32, seed: u32| -> f32 {
            let mut cfg = MatchConfig::default();
            cfg.offside_enabled = false;
            cfg.ai_home = true;
            let mut sim = MatchSim::new(cfg, seed);
            sim.phase = MatchPhase::Playing;
            for i in 0..22 {
                sim.players[i].red_card = i != 10;
                sim.players[i].vel = Vec3::ZERO;
                sim.players[i].action = PlayerAction::Normal;
                sim.players[i].action_timer = 0.0;
            }
            let gx = PITCH_HALF_X;
            sim.players[10].pos = Vec3::new(gx - 20.0, 0.0, 0.0);
            sim.players[10].facing = 0.0;
            sim.players[10].shoot_acc = 0.85;
            sim.players[10].has_ball = true;
            sim.ball.owner = Some(10);
            sim.ball.pos = Vec3::new(gx - 19.5, BALL_RADIUS, 0.0);
            sim.ball.vel = Vec3::ZERO;
            sim.ball.last_touch_team = 0;
            sim.perform_shot(10, Vec2::new(1.0, 0.0), power, false, false, false);
            let mut prev = sim.ball.pos;
            for _ in 0..240 {
                sim.step_ball_physics(FIXED_DT, true);
                let cur = sim.ball.pos;
                if prev.x < gx && cur.x >= gx {
                    let f = ((gx - prev.x) / (cur.x - prev.x).max(1e-5)).clamp(0.0, 1.0);
                    return prev.y + (cur.y - prev.y) * f;
                }
                prev = cur;
            }
            f32::NEG_INFINITY
        };

        // 满红条（power=1.0）：绝大多数球越过横梁上方（球心高于 横梁+球半径）
        let mut over = 0;
        let mut heights = Vec::new();
        for seed in 0..12u32 {
            let h = cross_height(1.0, 9500 + seed);
            heights.push(h);
            if h > GOAL_HEIGHT + BALL_RADIUS {
                over += 1;
            }
        }
        assert!(
            over >= 9,
            "红色力量条满蓄力应大概率踢飞过横梁，实际过梁 {over}/12，高度={heights:?}"
        );

        // 0.85 刚进红区 / 0.6 黄区：全部仍在门框内（不会动不动打飞）
        for power in [0.6f32, 0.85] {
            let mut on_frame = 0;
            for seed in 0..10u32 {
                let h = cross_height(power, 9600 + seed);
                if h < GOAL_HEIGHT {
                    on_frame += 1;
                }
            }
            assert_eq!(
                on_frame, 10,
                "power={power} 时射门应稳定在门框内，实际 {on_frame}/10"
            );
        }
    }


    #[test]
    fn shots_are_not_laser_accurate_and_pressure_increases_spread() {
        use crate::math::Vec2;
        use crate::sim::{GOAL_HEIGHT, GOAL_HALF_Z};
        // 统计 24 个种子下：22m 斜角射门（摇杆瞄右侧）越过门线时的实际落点，
        // 返回 (命中门框内次数, 偏出/打高次数, 平均横向偏差)。
        let shoot = |acc: f32, pressure: bool, seeds: u32| -> (u32, u32, f32) {
            let mut on_frame = 0u32;
            let mut miss = 0u32;
            let mut abs_err = 0.0f32;
            let mut cnt = 0u32;
            for seed in 0..seeds {
                let mut cfg = MatchConfig::default();
                cfg.offside_enabled = false;
                cfg.ai_home = true;
                let mut sim = MatchSim::new(cfg, 9800 + seed);
                sim.phase = MatchPhase::Playing;
                for i in 0..22 {
                    sim.players[i].red_card = i != 10 && !(pressure && i == 19);
                    sim.players[i].vel = Vec3::ZERO;
                    sim.players[i].action = PlayerAction::Normal;
                    sim.players[i].action_timer = 0.0;
                }
                let gx = PITCH_HALF_X;
                sim.players[10].pos = Vec3::new(gx - 22.0, 0.0, 6.0);
                sim.players[10].facing = -0.2;
                sim.players[10].shoot_acc = acc;
                sim.players[10].shoot_power = 0.85;
                sim.players[10].shoot_power = 0.85;
                sim.players[10].has_ball = true;
                sim.ball.owner = Some(10);
                sim.ball.pos = Vec3::new(gx - 21.5, BALL_RADIUS, 6.0);
                sim.ball.vel = Vec3::ZERO;
                sim.ball.last_touch_team = 0;
                if pressure {
                    // 贴身防守者 1.3m（压迫散布）
                    sim.players[19].pos = Vec3::new(gx - 22.8, 0.0, 6.8);
                }
                // 摇杆瞄近柱死角（0.90 = 门框内侧 0.63m 余量，模拟玩家推死角）
                let aim = Vec2::new(0.44, 0.90);
                sim.perform_shot(10, aim, 0.62, false, false, false);
                let aim_z = 0.90 * GOAL_HALF_Z * 0.92;
                let mut prev = sim.ball.pos;
                let mut cross = None;
                for _ in 0..240 {
                    sim.step_ball_physics(FIXED_DT, true);
                    let cur = sim.ball.pos;
                    if prev.x < gx && cur.x >= gx {
                        let f = ((gx - prev.x) / (cur.x - prev.x).max(1e-5)).clamp(0.0, 1.0);
                        cross = Some((prev.y + (cur.y - prev.y) * f, prev.z + (cur.z - prev.z) * f));
                        break;
                    }
                    prev = cur;
                }
                match cross {
                    Some((y, z)) => {
                        let in_goal = z.abs() < GOAL_HALF_Z - BALL_RADIUS * 0.25
                            && y < GOAL_HEIGHT - BALL_RADIUS * 0.2
                            && y > -0.1;
                        if in_goal { on_frame += 1; } else { miss += 1; }
                        if y < GOAL_HEIGHT && z.abs() < GOAL_HALF_Z {
                            abs_err += (z - aim_z).abs();
                            cnt += 1;
                        }
                    }
                    None => miss += 1,
                }
            }
            (on_frame, miss, abs_err / cnt.max(1) as f32)
        };

        // 普通射术 0.80，22m 斜角射门：必须有相当比例偏出/打高（旧版几乎 100% 命中门框）
        let (on, miss, err) = shoot(0.80, false, 24);
        assert!(miss >= 6, "22m 射门应有不少偏出/打高（不再指哪打哪）: on={on} miss={miss}");
        assert!(on >= 6, "也不应全部打飞: on={on} miss={miss}");

        // 近距离/高射术也应有散布（不是零误差）
        let (_, _, err_elite) = shoot(0.96, false, 16);
        let (_, _, err_weak) = shoot(0.60, false, 16);
        assert!(err_elite > 0.35, "顶级射术也应有可感知散布: {err_elite:.2}m");
        assert!(err_weak > err_elite * 1.4, "射术差的球员散布应明显更大: weak={err_weak:.2} elite={err_elite:.2}");

        // 贴身压迫下散布进一步增大
        let (_, _, err_press) = shoot(0.80, true, 20);
        assert!(err_press > err * 1.15, "贴身逼抢下射门散布应更大: press={err_press:.2} free={err:.2}");
    }

    #[test]
    fn goal_side_and_top_nets_stop_high_speed_balls_from_both_sides() {
        use crate::sim::{GOAL_DEPTH, GOAL_HALF_Z, GOAL_HEIGHT};
        let make = |seed: u32| {
            let mut cfg = MatchConfig::default();
            cfg.offside_enabled = false;
            let mut sim = MatchSim::new(cfg, seed);
            sim.phase = MatchPhase::Playing;
            sim.ball.owner = None;
            sim.ball.spin = Vec3::ZERO;
            sim
        };
        let gx = PITCH_HALF_X;
        let back_center_x = gx + GOAL_DEPTH - BALL_RADIUS;

        // 1) 门内高速冲向侧网（一帧位移 0.75m，旧实现帧末已越过 in_goal_mouth 判定 → 直接穿网）
        let mut sim = make(9901);
        sim.ball.pos = Vec3::new(gx + 0.8, 1.0, GOAL_HALF_Z - 0.35);
        sim.ball.vel = Vec3::new(0.0, 0.0, 45.0);
        sim.step_ball_physics(FIXED_DT, true);
        assert!(
            sim.ball.pos.z <= GOAL_HALF_Z - BALL_RADIUS + 0.03,
            "45m/s 正面打侧网应被拦在网内: pos={:?} vel={:?}",
            sim.ball.pos,
            sim.ball.vel
        );
        assert!(sim.ball.vel.z <= 0.5, "撞侧网后 z 向速度应被反弹/衰减: {:?}", sim.ball.vel);

        // 2) 从球门侧外高速飞向球门：不得穿透侧网钻进网内
        let mut sim = make(9902);
        sim.ball.pos = Vec3::new(gx + 0.8, 1.0, GOAL_HALF_Z + 1.0);
        sim.ball.vel = Vec3::new(0.0, 0.0, -40.0);
        for _ in 0..6 {
            sim.step_ball_physics(FIXED_DT, true);
            assert!(
                sim.ball.pos.z >= GOAL_HALF_Z + BALL_RADIUS - 0.03,
                "外部球不得穿过侧网进入球门: pos={:?} vel={:?}",
                sim.ball.pos,
                sim.ball.vel
            );
        }
        assert!(sim.ball.vel.z >= -0.5, "撞侧网外侧应被弹回/停住: {:?}", sim.ball.vel);

        // 3) 门内高速向上冲顶网
        let mut sim = make(9903);
        sim.ball.pos = Vec3::new(gx + 0.8, GOAL_HEIGHT - 0.30, 0.5);
        sim.ball.vel = Vec3::new(0.0, 32.0, 0.0);
        sim.step_ball_physics(FIXED_DT, true);
        assert!(
            sim.ball.pos.y <= GOAL_HEIGHT - BALL_RADIUS + 0.04,
            "高速上冲应被顶网拦下: pos={:?} vel={:?}",
            sim.ball.pos,
            sim.ball.vel
        );
        assert!(sim.ball.vel.y <= 0.5, "撞顶网后应回落/衰减: {:?}", sim.ball.vel);

        // 4) 门内高速冲后网（原逻辑可拦，回归确认）
        let mut sim = make(9904);
        sim.ball.pos = Vec3::new(back_center_x - 0.3, 1.0, 0.5);
        sim.ball.vel = Vec3::new(45.0, 0.0, 0.0);
        sim.step_ball_physics(FIXED_DT, true);
        assert!(
            sim.ball.pos.x <= back_center_x + 0.03,
            "高速球应被后网拦住: pos={:?} vel={:?}",
            sim.ball.pos,
            sim.ball.vel
        );
        assert!(sim.ball.vel.x <= 0.5, "撞后网后应回弹/衰减: {:?}", sim.ball.vel);
    }

    #[test]
    fn title_idle_timer_triggers_auto_match_after_30s() {
        // 29 秒无操作：只累计不触发
        let mut idle = 0.0f32;
        for _ in 0..(29.0 / FIXED_DT) as usize {
            let (i, go) = tick_title_idle(idle, false, FIXED_DT);
            idle = i;
            assert!(!go, "未满 30 秒不应自动进入自动比赛");
        }
        assert!((idle - 29.0).abs() < 0.05, "空闲计时应持续累计: {idle}");
        // 满 30 秒：触发一次并把计时归零（避免连续重复触发）
        let mut go = false;
        for _ in 0..70 {
            let (i, g) = tick_title_idle(idle, false, FIXED_DT);
            idle = i;
            if g {
                go = true;
                assert_eq!(idle, 0.0, "触发瞬间计时应归零");
                break;
            }
        }
        assert!(go, "主界面 30 秒无操作应自动进入自动比赛模式");
        // 任意操作立即清零计时
        let (after, g) = tick_title_idle(12.5, true, FIXED_DT);
        assert_eq!(after, 0.0);
        assert!(!g);
    }

    #[test]
    fn frame_input_activity_detection() {
        assert!(!FrameInput::default().any_activity(), "无输入不应算作玩家操作");
        let mut a = FrameInput::default();
        a.menu_dir = (0, 1);
        assert!(a.any_activity(), "菜单方向应算操作");
        let mut b = FrameInput::default();
        b.pass.held = true;
        assert!(b.any_activity(), "按住任意按键应算操作");
        let mut c = FrameInput::default();
        c.exit = true;
        assert!(c.any_activity(), "Esc/右键应算操作");
        let mut d = FrameInput::default();
        d.move_vec = crate::math::Vec2::new(0.8, 0.0);
        assert!(d.any_activity(), "方向/摇杆输入应算操作");
    }

    #[test]
    fn league_cli_flags_and_sim_club_teams() {
        assert_eq!(league_index_from_key("pl"), Some(0));
        assert_eq!(league_index_from_key("LL"), Some(1));
        assert_eq!(league_index_from_key("sa"), Some(2));
        assert_eq!(league_index_from_key("bl"), Some(3));
        assert_eq!(league_index_from_key("l1"), Some(4));
        assert_eq!(league_index_from_key("4"), Some(4));
        assert_eq!(league_index_from_key("xx"), None);

        let cli = parse_cli_args(["--league", "ll", "--league-club", "3", "--league-screen", "clubs"].map(String::from)).unwrap();
        assert_eq!(cli.league.as_deref(), Some("ll"));
        assert_eq!(cli.league_club, Some(3));
        assert_eq!(cli.league_screen.as_deref(), Some("clubs"));
        let cli = parse_cli_args(["--league", "pl", "--league-screen", "stats"].map(String::from)).unwrap();
        assert_eq!(cli.league_screen.as_deref(), Some("stats"));
        let cli = parse_cli_args(["--league-screen", "slots"].map(String::from)).unwrap();
        assert_eq!(cli.league_screen.as_deref(), Some("slots"));
        assert!(cli.league.is_none());
        let cli = parse_cli_args(["--league", "pl", "--league-screen", "team"].map(String::from)).unwrap();
        assert_eq!(cli.league_screen.as_deref(), Some("team"));
        assert!(parse_cli_args(["--league", "xx"].map(String::from)).is_err());
        assert!(parse_cli_args(["--league-club", "20"].map(String::from)).is_err());
        assert!(parse_cli_args(["--league-screen", "foo"].map(String::from)).is_err());

        // 俱乐部球队可直接进入 11v11 仿真：阿森纳(16) vs 巴塞罗那(36)
        use football_core::league::club_team_id;
        let mut cfg = MatchConfig::default();
        cfg.home_team = club_team_id(0, 0);
        cfg.away_team = club_team_id(1, 0);
        cfg.home_formation = crate::teams::team_def(cfg.home_team).default_formation;
        cfg.away_formation = crate::teams::team_def(cfg.away_team).default_formation;
        cfg.extra_time_enabled = false;
        cfg.penalties_enabled = false;
        let mut sim = MatchSim::new(cfg, 20261223);
        assert_eq!(sim.home_def().code, "ARS");
        assert_eq!(sim.away_def().code, "BAR");
        assert_eq!(sim.players.len(), 22);
        assert!(sim.players.iter().all(|p| p.name.is_ascii() && !p.name.is_empty()));
        sim.title_demo = false;
        let empty = FrameInput::default();
        for _ in 0..180 {
            sim.step(FIXED_DT, &empty);
            assert!(sim.ball.pos.x.is_finite() && sim.ball.pos.y.is_finite() && sim.ball.pos.z.is_finite());
        }
        let _ = sim.phase;
    }

    #[test]
    fn league_save_cli_and_default_path() {
        let cli = parse_cli_args(["--league-save", "foo/bar.txt"].map(String::from)).unwrap();
        assert_eq!(cli.league_save, Some(PathBuf::from("foo/bar.txt")));
        assert!(parse_cli_args(["--league-save"].map(String::from)).is_err());
        assert!(parse_cli_args(["--league-save", "   "].map(String::from)).is_err());
        let ps = default_league_save_paths();
        assert_eq!(ps.len(), 3);
        assert_eq!(ps[0].file_name().and_then(|s| s.to_str()), Some("league_save.txt"));
        assert_eq!(ps[1].file_name().and_then(|s| s.to_str()), Some("league_save_2.txt"));
        assert_eq!(ps[2].file_name().and_then(|s| s.to_str()), Some("league_save_3.txt"));
        if std::env::var("KIDBOX_SOCCER_DATA_DIR").map(|v| v.trim().is_empty()).unwrap_or(true) {
            assert!(ps[0].to_string_lossy().replace('\\', "/").contains("soccer/league_save.txt"));
        }
    }

    #[test]
    fn league_team_setup_drives_real_match_lineup_formation_and_tactics() {
        use football_core::team_manage::{squad_player, TeamStyle, SQUAD_SIZE};
        use football_core::teams::Formation;
        let mut st = LeagueState::new(0, 4);
        let def = st.club_def(st.player_club);
        // 换人：首发 9 号位（前锋）与替补席前锋对换；改阵型 5-3-2 与高压逼抢风格
        let bench_fwd = (11..SQUAD_SIZE as u8)
            .find(|&i| squad_player(def, i).role == football_core::teams::PlayerRole::Fwd)
            .expect("替补席应有前锋");
        let swapped_out = st.setup.starters[9];
        assert!(st.setup.swap_indices(swapped_out, bench_fwd));
        st.setup.style = TeamStyle::HighPress;
        st.setup.set_formation(def, Formation::F532);
        let setup = st.setup.clone();
        let lineup = setup.starter_templates(def);

        let mut cfg = MatchConfig::default();
        cfg.home_team = st.player_team_id();
        cfg.away_team = st.club_team_id(1);
        cfg.home_formation = setup.formation;
        cfg.away_formation = st.club_def(1).default_formation;
        cfg.home_lineup = Some(lineup);
        cfg.extra_time_enabled = false;
        cfg.penalties_enabled = false;
        let mut sim = MatchSim::new(cfg, 20261224);
        // 实踢名单：9 号位应是换上的替补，且位置角色跟随 5-3-2 锚点
        let anchors = Formation::F532.anchors();
        assert_eq!(sim.players[9].name, squad_player(def, bench_fwd).name);
        assert_eq!(sim.players[9].role, anchors[9].2);
        assert_eq!(sim.players[0].role, football_core::teams::PlayerRole::Gk);
        // 被撤下的原首发不在 22 人比赛名单中
        let benched_name = squad_player(def, swapped_out).name;
        assert!(sim.players[..11].iter().all(|p| p.name != benched_name));
        // 赛前战术：玩家高压逼抢 → 进攻心态 + 高压迫滑块；客队按其流派
        let (ment, sliders) = setup.style.tactics();
        sim.apply_pre_match_tactics(0, ment, sliders);
        assert_eq!(sim.home_mentality, football_core::sim::Mentality::Attacking);
        assert!(sim.cmd_state.sliders[0].press_intensity > 0.75);
        assert_eq!(sim.cmd_state.sliders[1], football_core::command::TacticalSliders::default());
        // 开球后球与球员坐标有限且名单保持
        sim.title_demo = false;
        let empty = FrameInput::default();
        for _ in 0..180 {
            sim.step(FIXED_DT, &empty);
            assert!(sim.ball.pos.x.is_finite() && sim.ball.pos.y.is_finite() && sim.ball.pos.z.is_finite());
        }
        assert_eq!(sim.players[9].name, squad_player(def, bench_fwd).name);
    }

    #[test]
    fn cli_parses_replay_flag() {
        let cli = parse_cli_args(["--headless", "0", "--replay", "demo.kbrep"].map(String::from)).unwrap();
        assert_eq!(cli.headless, Some(0));
        assert_eq!(cli.replay, Some(PathBuf::from("demo.kbrep")));
        assert!(parse_cli_args(["--replay"].map(String::from)).is_err());
    }

    #[test]
    fn auto_speed_cycles_and_cli_parses_auto_speed() {
        // 默认 4× (idx=2) -> R1 加速: 8× -> 16× -> 32× -> 1× -> 2× -> 4×
        let mut idx = DEFAULT_AUTO_SPEED_IDX;
        assert_eq!(AUTO_SPEED_STEPS[idx], 4);
        idx = cycle_auto_speed_idx(idx, 1);
        assert_eq!(AUTO_SPEED_STEPS[idx], 8);
        idx = cycle_auto_speed_idx(idx, 1);
        assert_eq!(AUTO_SPEED_STEPS[idx], 16);
        idx = cycle_auto_speed_idx(idx, 1);
        assert_eq!(AUTO_SPEED_STEPS[idx], 32);
        idx = cycle_auto_speed_idx(idx, 1);
        assert_eq!(AUTO_SPEED_STEPS[idx], 1);
        idx = cycle_auto_speed_idx(idx, -1);
        assert_eq!(AUTO_SPEED_STEPS[idx], 32);
        idx = cycle_auto_speed_idx(idx, -1);
        assert_eq!(AUTO_SPEED_STEPS[idx], 16);

        for spd in AUTO_SPEED_STEPS {
            let cli = parse_cli_args(["--auto-speed", &spd.to_string()].map(String::from)).unwrap();
            assert_eq!(cli.auto_speed, Some(spd));
        }
        assert!(parse_cli_args(["--auto-speed"].map(String::from)).is_err());
        assert!(parse_cli_args(["--auto-speed", "3"].map(String::from)).is_err());
        assert!(parse_cli_args(["--auto-speed", "0"].map(String::from)).is_err());
        assert!(parse_cli_args(["--auto-speed", "64"].map(String::from)).is_err());
    }
}
