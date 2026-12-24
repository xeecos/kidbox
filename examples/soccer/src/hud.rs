//! WE2002 经典电视转播 HUD、主菜单、友谊赛设置、8 队国际杯锦标赛、点球大战 UI、暂停与技术统计。

use crate::math::{world_to_screen, Mat4, Rng, Vec3};
use crate::sim::{ChargeKind, MatchPhase, MatchSim, PITCH_HALF_X, PITCH_HALF_Z};
use crate::teams::TEAMS;
use eframe::egui::{self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Rect, Stroke, StrokeKind};
use football_core::command::{MicroCommandKind, TacticalSliders};

fn micro_cmd_color(kind: MicroCommandKind) -> Color32 {
    match kind {
        MicroCommandKind::RunInBehind => Color32::from_rgb(64, 240, 190),
        MicroCommandKind::DropSupport => Color32::from_rgb(96, 190, 255),
        MicroCommandKind::PressTarget => Color32::from_rgb(255, 118, 64),
        MicroCommandKind::CallForPass => Color32::from_rgb(255, 224, 72),
        MicroCommandKind::None => Color32::WHITE,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenState {
    Title,
    ExhibitionSetup,
    CupSelect,
    CupBracket,
    PenaltySetup,
    ControlsHelp,
    /// 联赛模式：存档槽选择（读取已有联赛 / 在空槽开启新联赛）。
    LeagueSlots,
    /// 联赛模式：选择五大联赛。
    LeagueSelect,
    /// 联赛模式：选择当前联赛的俱乐部。
    LeagueClubSelect,
    /// 联赛模式：积分榜 / 本轮赛程 / 操作菜单。
    LeagueHub,
    /// 联赛模式：射手榜 / 助攻榜 / 赛季奖项。
    LeagueStats,
    /// 联赛模式：球队管理（阵型 / 首发 / 替补 / 技战术风格）。
    LeagueTeam,
    InMatch,
    PauseOverlay,
    MatchStatsOverlay,
}

#[derive(Clone, Debug)]
pub struct CupMatch {
    pub team_a: usize,
    pub team_b: usize,
    pub score_a: Option<u32>,
    pub score_b: Option<u32>,
    pub winner: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct CupState {
    pub player_team: usize,
    pub round: usize, // 0=8强, 1=半决赛, 2=决赛, 3=结束
    pub qf: [CupMatch; 4],
    pub sf: [CupMatch; 2],
    pub final_match: CupMatch,
    pub champion: Option<usize>,
}

impl CupState {
    pub fn new(player_team: usize, seed: u32) -> Self {
        let mut rng = Rng::new(seed);
        let mut pool: Vec<usize> = (0..TEAMS.len()).filter(|&i| i != player_team).collect();
        // 洗牌选 7 个对手
        for i in (1..pool.len()).rev() {
            let j = rng.usize(i + 1);
            pool.swap(i, j);
        }
        let mk = |a: usize, b: usize| CupMatch {
            team_a: a,
            team_b: b,
            score_a: None,
            score_b: None,
            winner: None,
        };
        Self {
            player_team,
            round: 0,
            qf: [
                mk(player_team, pool[0]),
                mk(pool[1], pool[2]),
                mk(pool[3], pool[4]),
                mk(pool[5], pool[6]),
            ],
            sf: [mk(0, 0), mk(0, 0)],
            final_match: mk(0, 0),
            champion: None,
        }
    }

    pub fn next_player_opponent(&self) -> Option<usize> {
        let m = match self.round {
            0 => self.qf.iter().find(|m| m.winner.is_none() && (m.team_a == self.player_team || m.team_b == self.player_team))?,
            1 => self.sf.iter().find(|m| m.winner.is_none() && (m.team_a == self.player_team || m.team_b == self.player_team))?,
            2 => &self.final_match,
            _ => return None,
        };
        if m.team_a == self.player_team {
            Some(m.team_b)
        } else {
            Some(m.team_a)
        }
    }

    /// 录入玩家本场胜负并自动模拟同轮其余 AI 比赛、晋级下一轮。
    pub fn record_player_result(&mut self, player_score: u32, opp_score: u32, player_won: bool, seed: u32) {
        let mut rng = Rng::new(seed);
        let sim_cpu = |m: &mut CupMatch, r: &mut Rng| {
            if m.winner.is_some() {
                return;
            }
            let ra = TEAMS[m.team_a].rating as f32;
            let rb = TEAMS[m.team_b].rating as f32;
            let sa = (r.range(0.0, 3.0) + (ra - rb) * 0.04).max(0.0).round() as u32;
            let sb = (r.range(0.0, 3.0) + (rb - ra) * 0.04).max(0.0).round() as u32;
            let (sa, sb) = if sa == sb {
                if ra >= rb { (sa + 1, sb) } else { (sa, sb + 1) }
            } else {
                (sa, sb)
            };
            m.score_a = Some(sa);
            m.score_b = Some(sb);
            m.winner = Some(if sa > sb { m.team_a } else { m.team_b });
        };

        let pt = self.player_team;
        let apply_player = |m: &mut CupMatch| {
            if m.team_a == pt {
                m.score_a = Some(player_score);
                m.score_b = Some(opp_score);
                m.winner = Some(if player_won { m.team_a } else { m.team_b });
            } else if m.team_b == pt {
                m.score_a = Some(opp_score);
                m.score_b = Some(player_score);
                m.winner = Some(if player_won { m.team_b } else { m.team_a });
            }
        };

        match self.round {
            0 => {
                for m in &mut self.qf {
                    apply_player(m);
                    sim_cpu(m, &mut rng);
                }
                self.sf[0] = CupMatch {
                    team_a: self.qf[0].winner.unwrap_or(0),
                    team_b: self.qf[1].winner.unwrap_or(1),
                    score_a: None,
                    score_b: None,
                    winner: None,
                };
                self.sf[1] = CupMatch {
                    team_a: self.qf[2].winner.unwrap_or(2),
                    team_b: self.qf[3].winner.unwrap_or(3),
                    score_a: None,
                    score_b: None,
                    winner: None,
                };
                self.round = if player_won { 1 } else { 3 };
            }
            1 => {
                for m in &mut self.sf {
                    apply_player(m);
                    sim_cpu(m, &mut rng);
                }
                self.final_match = CupMatch {
                    team_a: self.sf[0].winner.unwrap_or(0),
                    team_b: self.sf[1].winner.unwrap_or(1),
                    score_a: None,
                    score_b: None,
                    winner: None,
                };
                self.round = if player_won { 2 } else { 3 };
            }
            2 => {
                apply_player(&mut self.final_match);
                self.champion = self.final_match.winner;
                self.round = 3;
            }
            _ => {}
        }
    }
}

pub fn draw_title_screen(
    ui: &mut egui::Ui,
    full: Rect,
    cursor: usize,
    auto_in_secs: f32,
    ai_badge: Option<&str>,
) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 118));

    // 主标题（WE2002 经典金蓝广播质感）
    let cy = full.center().y - 120.0;
    p.text(
        pos2(full.center().x + 3.0, cy + 3.0),
        Align2::CENTER_CENTER,
        "WINNING ELEVEN 3D",
        FontId::proportional(58.0),
        Color32::from_black_alpha(180),
    );
    p.text(
        pos2(full.center().x, cy),
        Align2::CENTER_CENTER,
        "WINNING ELEVEN 3D",
        FontId::proportional(58.0),
        Color32::from_rgb(255, 220, 74),
    );
    p.text(
        pos2(full.center().x, cy + 48.0),
        Align2::CENTER_CENTER,
        "实 况 足 球  2002  ·  KidBox 原生 3D",
        FontId::proportional(24.0),
        Color32::from_rgb(225, 240, 255),
    );

    // 菜单按钮列表
    let items = [
        ("友谊赛", "EXHIBITION MATCH"),
        ("联赛模式 (五大联赛)", "LEAGUE MODE"),
        ("国际杯 (8强锦标赛)", "INTERNATIONAL CUP"),
        ("点球大战", "PENALTY SHOOTOUT"),
        ("自动比赛", "CPU vs CPU"),
        ("自由练习", "FREE TRAINING"),
        ("操作说明", "CONTROLS"),
        ("退出游戏", "EXIT"),
    ];
    let start_y = full.center().y - 62.0;
    for (i, (zh, en)) in items.iter().enumerate() {
        let sel = i == cursor;
        let rect = Rect::from_center_size(pos2(full.center().x, start_y + i as f32 * 43.0), vec2(430.0, 38.0));
        let bg = if sel {
            Color32::from_rgba_unmultiplied(24, 92, 200, 232)
        } else {
            Color32::from_rgba_unmultiplied(8, 16, 32, 168)
        };
        let border = if sel {
            Stroke::new(2.5, Color32::from_rgb(255, 220, 74))
        } else {
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(180, 210, 255, 70))
        };
        p.rect_filled(rect, CornerRadius::same(10), bg);
        p.rect_stroke(rect, CornerRadius::same(10), border, StrokeKind::Inside);
        let text_col = if sel { Color32::from_rgb(255, 242, 150) } else { Color32::from_rgb(225, 234, 248) };
        p.text(pos2(rect.left() + 26.0, rect.center().y), Align2::LEFT_CENTER, *zh, FontId::proportional(22.0), text_col);
        p.text(pos2(rect.right() - 18.0, rect.center().y), Align2::RIGHT_CENTER, *en, FontId::proportional(13.0), Color32::from_rgba_unmultiplied(200, 220, 250, 175));
    }

    // 空闲自动比赛倒计时提示（30 秒无操作自动进入 CPU vs CPU 自动比赛）
    let secs = auto_in_secs.ceil().max(1.0) as u32;
    p.text(
        pos2(full.center().x, full.bottom() - 60.0),
        Align2::CENTER_CENTER,
        format!("{secs} 秒无操作将自动进入 CPU 自动比赛"),
        FontId::proportional(14.0),
        Color32::from_rgba_unmultiplied(200, 222, 255, 200),
    );
    if let Some(badge) = ai_badge {
        p.text(
            pos2(full.center().x, full.bottom() - 84.0),
            Align2::CENTER_CENTER,
            badge,
            FontId::proportional(14.5),
            Color32::from_rgb(125, 240, 175),
        );
    }

    draw_bottom_pill(ui, full, "↑↓ 选择   ·   × / Enter / 空格 确认   ·   Esc / 右键 退出");
}

pub fn draw_exhibition_setup(
    ui: &mut egui::Ui,
    full: Rect,
    cursor: usize,
    home_team: usize,
    away_team: usize,
    difficulty: &str,
    match_mins: f32,
    tod: &str,
    home_form: &str,
    pass_mode: &str,
    offside: bool,
    penalty_only: bool,
) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 195));
    let title = if penalty_only { "点球大战设置  PENALTY SHOOTOUT" } else { "友谊赛设置  EXHIBITION MATCH" };
    p.text(pos2(full.center().x, full.top() + 66.0), Align2::CENTER_CENTER, title, FontId::proportional(34.0), Color32::from_rgb(255, 220, 74));

    let ht = &TEAMS[home_team];
    let at = &TEAMS[away_team];
    // 顶部双队对比卡
    let card_w = 340.0;
    let card_h = 156.0;
    let h_rect = Rect::from_center_size(pos2(full.center().x - 240.0, full.top() + 188.0), vec2(card_w, card_h));
    let a_rect = Rect::from_center_size(pos2(full.center().x + 240.0, full.top() + 188.0), vec2(card_w, card_h));
    draw_team_card(p, h_rect, ht, home_team, "主队 HOME", cursor == 0);
    draw_team_card(p, a_rect, at, away_team, "客队 AWAY", cursor == 1);
    p.text(pos2(full.center().x, full.top() + 188.0), Align2::CENTER_CENTER, "VS", FontId::proportional(38.0), Color32::from_rgb(255, 210, 72));

    let rows: Vec<(&str, String)> = if penalty_only {
        vec![
            ("主队", format!("{} ({})", ht.name_zh, ht.code)),
            ("客队", format!("{} ({})", at.name_zh, at.code)),
            ("难度", difficulty.to_string()),
            ("场地时间", tod.to_string()),
            ("开始比赛", "KICK OFF ▶".to_string()),
        ]
    } else {
        vec![
            ("主队", format!("{} ({})", ht.name_zh, ht.code)),
            ("客队", format!("{} ({})", at.name_zh, at.code)),
            ("主队阵型", home_form.to_string()),
            ("传球模式", pass_mode.to_string()),
            ("难度", difficulty.to_string()),
            ("比赛时长", format!("{:.0} 分钟", match_mins)),
            ("场地时间", tod.to_string()),
            ("越位规则", if offside { "开启" } else { "关闭" }.to_string()),
            ("开始比赛", "KICK OFF ▶".to_string()),
        ]
    };

    let y0 = if penalty_only { full.top() + 298.0 } else { full.top() + 294.0 };
    let row_h = if penalty_only { 52.0 } else { 40.0 };
    for (i, (k, v)) in rows.iter().enumerate() {
        let sel = i == cursor;
        let is_go = i == rows.len() - 1;
        let rect = Rect::from_center_size(pos2(full.center().x, y0 + i as f32 * row_h), vec2(520.0, row_h - 6.0));
        let bg = if is_go && sel {
            Color32::from_rgba_unmultiplied(28, 152, 68, 240)
        } else if sel {
            Color32::from_rgba_unmultiplied(24, 92, 200, 225)
        } else {
            Color32::from_rgba_unmultiplied(12, 20, 38, 185)
        };
        let stroke = if sel { Stroke::new(2.0, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.0, Color32::from_rgba_unmultiplied(160, 190, 235, 60)) };
        p.rect_filled(rect, CornerRadius::same(8), bg);
        p.rect_stroke(rect, CornerRadius::same(8), stroke, StrokeKind::Inside);
        if is_go {
            p.text(rect.center(), Align2::CENTER_CENTER, v, FontId::proportional(22.0), Color32::WHITE);
        } else {
            p.text(pos2(rect.left() + 22.0, rect.center().y), Align2::LEFT_CENTER, *k, FontId::proportional(19.0), Color32::from_rgb(200, 216, 240));
            p.text(pos2(rect.right() - 22.0, rect.center().y), Align2::RIGHT_CENTER, format!("◀  {v}  ▶"), FontId::proportional(19.0), Color32::from_rgb(255, 242, 160));
        }
    }
    draw_bottom_pill(ui, full, "↑↓ 选择项目   ·   ←→ 切换球队/选项   ·   × / Enter 确认   ·   ○ 返回");
}

fn draw_team_card(p: &egui::Painter, rect: Rect, team: &crate::teams::TeamDef, team_idx: usize, role: &str, highlight: bool) {
    let border = if highlight { Stroke::new(3.0, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.5, Color32::from_rgba_unmultiplied(180, 205, 240, 90)) };
    p.rect_filled(rect, CornerRadius::same(14), Color32::from_rgba_unmultiplied(10, 18, 36, 220));
    p.rect_stroke(rect, CornerRadius::same(14), border, StrokeKind::Inside);

    // 三色国旗色条
    let fw = 54.0;
    let fh = 32.0;
    let fx = rect.left() + 20.0;
    let fy = rect.top() + 22.0;
    for s in 0..3 {
        let c = team.flag_colors[s];
        let seg = Rect::from_min_size(pos2(fx + s as f32 * (fw / 3.0), fy), vec2(fw / 3.0 + 0.5, fh));
        p.rect_filled(seg, CornerRadius::ZERO, Color32::from_rgb(c[0], c[1], c[2]));
    }
    let style_zh = football_ai_runtime::team_style(team_idx).label_zh();
    p.text(pos2(rect.right() - 18.0, fy + 16.0), Align2::RIGHT_CENTER, format!("{role} · {style_zh}风"), FontId::proportional(14.5), Color32::from_rgb(165, 210, 255));
    p.text(pos2(rect.left() + 20.0, fy + 62.0), Align2::LEFT_CENTER, format!("{}  {}", team.name_zh, team.code), FontId::proportional(28.0), Color32::WHITE);
    p.text(pos2(rect.right() - 18.0, fy + 62.0), Align2::RIGHT_CENTER, format!("★{}", team.rating), FontId::proportional(22.0), Color32::from_rgb(255, 212, 74));

    // 攻/中/防能力条
    let bars = [("攻", team.attack, [255, 108, 86]), ("中", team.midfield, [88, 210, 130]), ("防", team.defense, [86, 168, 255])];
    for (i, (label, val, col)) in bars.iter().enumerate() {
        let by = rect.bottom() - 44.0 + i as f32 * 14.0 - 4.0;
        p.text(pos2(rect.left() + 20.0, by), Align2::LEFT_CENTER, *label, FontId::proportional(13.0), Color32::from_rgb(210, 224, 244));
        let track = Rect::from_min_size(pos2(rect.left() + 44.0, by - 5.0), vec2(rect.width() - 96.0, 9.0));
        p.rect_filled(track, CornerRadius::same(4), Color32::from_rgba_unmultiplied(255, 255, 255, 30));
        let fill_w = track.width() * (*val as f32 / 100.0).clamp(0.1, 1.0);
        p.rect_filled(Rect::from_min_size(track.min, vec2(fill_w, track.height())), CornerRadius::same(4), Color32::from_rgb(col[0], col[1], col[2]));
        p.text(pos2(rect.right() - 18.0, by), Align2::RIGHT_CENTER, format!("{val}"), FontId::proportional(13.0), Color32::from_rgb(235, 240, 250));
    }
}

pub fn draw_cup_select(ui: &mut egui::Ui, full: Rect, cursor: usize) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 208));
    p.text(pos2(full.center().x, full.top() + 62.0), Align2::CENTER_CENTER, "国际杯 · 选择参赛国家队", FontId::proportional(34.0), Color32::from_rgb(255, 220, 74));

    let cols = 4;
    let cw = 260.0;
    let ch = 104.0;
    let gap = 18.0;
    let total_w = cols as f32 * cw + (cols - 1) as f32 * gap;
    let x0 = full.center().x - total_w * 0.5;
    let y0 = full.top() + 126.0;

    for (i, team) in TEAMS.iter().enumerate() {
        let r = i / cols;
        let c = i % cols;
        let rect = Rect::from_min_size(pos2(x0 + c as f32 * (cw + gap), y0 + r as f32 * (ch + gap)), vec2(cw, ch));
        let sel = i == cursor;
        p.rect_filled(rect, CornerRadius::same(10), if sel { Color32::from_rgba_unmultiplied(24, 92, 200, 238) } else { Color32::from_rgba_unmultiplied(12, 20, 38, 205) });
        p.rect_stroke(rect, CornerRadius::same(10), if sel { Stroke::new(3.0, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.2, Color32::from_rgba_unmultiplied(180, 205, 240, 70)) }, StrokeKind::Inside);

        for s in 0..3 {
            let fc = team.flag_colors[s];
            p.rect_filled(Rect::from_min_size(pos2(rect.left() + 14.0 + s as f32 * 13.0, rect.top() + 18.0), vec2(13.5, 24.0)), CornerRadius::ZERO, Color32::from_rgb(fc[0], fc[1], fc[2]));
        }
        p.text(pos2(rect.left() + 64.0, rect.top() + 30.0), Align2::LEFT_CENTER, team.name_zh, FontId::proportional(22.0), Color32::WHITE);
        let style_zh = football_ai_runtime::team_style(i).label_zh();
        p.text(pos2(rect.right() - 14.0, rect.top() + 30.0), Align2::RIGHT_CENTER, format!("{} · {style_zh}", team.code), FontId::proportional(13.5), Color32::from_rgb(175, 215, 255));
        p.text(pos2(rect.left() + 14.0, rect.bottom() - 26.0), Align2::LEFT_CENTER, format!("综合 {}  攻 {}  中 {}  防 {}", team.rating, team.attack, team.midfield, team.defense), FontId::proportional(14.5), Color32::from_rgb(255, 230, 140));
    }
    draw_bottom_pill(ui, full, "方向键 选择球队   ·   × / Enter 进入 8 强淘汰赛   ·   ○ 返回主菜单");
}

pub fn draw_cup_bracket(ui: &mut egui::Ui, full: Rect, cup: &CupState) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 218));
    let round_title = match cup.round {
        0 => "国际杯 · 四分之一决赛 (1/4 FINAL)",
        1 => "国际杯 · 半决赛 (SEMI FINAL)",
        2 => "国际杯 · 决赛 (FINAL)",
        _ if cup.champion == Some(cup.player_team) => "🏆 恭喜夺得国际杯冠军！CHAMPION!",
        _ => "国际杯 · 赛程结束",
    };
    p.text(pos2(full.center().x, full.top() + 66.0), Align2::CENTER_CENTER, round_title, FontId::proportional(34.0), Color32::from_rgb(255, 220, 74));

    let draw_box = |m: &CupMatch, center: egui::Pos2, label: &str| {
        let rect = Rect::from_center_size(center, vec2(260.0, 82.0));
        let active = m.winner.is_none() && (m.team_a == cup.player_team || m.team_b == cup.player_team) && m.team_a != m.team_b;
        p.rect_filled(rect, CornerRadius::same(10), if active { Color32::from_rgba_unmultiplied(28, 92, 185, 230) } else { Color32::from_rgba_unmultiplied(14, 22, 42, 210) });
        p.rect_stroke(rect, CornerRadius::same(10), if active { Stroke::new(2.5, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.2, Color32::from_rgba_unmultiplied(160, 190, 230, 80)) }, StrokeKind::Inside);
        p.text(pos2(rect.left() + 12.0, rect.top() + 13.0), Align2::LEFT_CENTER, label, FontId::proportional(11.5), Color32::from_rgb(175, 200, 235));
        if m.team_a == m.team_b && m.winner.is_none() {
            p.text(rect.center(), Align2::CENTER_CENTER, "待定 TBD", FontId::proportional(18.0), Color32::from_rgb(140, 155, 180));
            return;
        }
        let ta = &TEAMS[m.team_a];
        let tb = &TEAMS[m.team_b];
        let sa = m.score_a.map(|s| s.to_string()).unwrap_or_else(|| "-".into());
        let sb = m.score_b.map(|s| s.to_string()).unwrap_or_else(|| "-".into());
        p.text(pos2(rect.left() + 14.0, rect.top() + 38.0), Align2::LEFT_CENTER, format!("{} {}", ta.code, ta.name_zh), FontId::proportional(18.0), if m.winner == Some(m.team_a) { Color32::from_rgb(255, 224, 96) } else { Color32::WHITE });
        p.text(pos2(rect.right() - 16.0, rect.top() + 38.0), Align2::RIGHT_CENTER, sa, FontId::proportional(19.0), Color32::WHITE);
        p.text(pos2(rect.left() + 14.0, rect.top() + 64.0), Align2::LEFT_CENTER, format!("{} {}", tb.code, tb.name_zh), FontId::proportional(18.0), if m.winner == Some(m.team_b) { Color32::from_rgb(255, 224, 96) } else { Color32::WHITE });
        p.text(pos2(rect.right() - 16.0, rect.top() + 64.0), Align2::RIGHT_CENTER, sb, FontId::proportional(19.0), Color32::WHITE);
    };

    let qx = full.left() + 210.0;
    let sx = full.center().x;
    let fx = full.right() - 220.0;
    for i in 0..4 {
        draw_box(&cup.qf[i], pos2(qx, full.top() + 175.0 + i as f32 * 124.0), &format!("QF {}", i + 1));
    }
    draw_box(&cup.sf[0], pos2(sx, full.top() + 237.0), "SEMI 1");
    draw_box(&cup.sf[1], pos2(sx, full.top() + 485.0), "SEMI 2");
    draw_box(&cup.final_match, pos2(fx, full.top() + 361.0), "FINAL");

    let hint = if cup.round < 3 {
        "× / Enter 开始下一场比赛   ·   ○ 返回主菜单"
    } else {
        "× / Enter / ○ 返回主菜单"
    };
    draw_bottom_pill(ui, full, hint);
}

pub fn draw_controls_help(ui: &mut egui::Ui, full: Rect) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 222));
    p.text(pos2(full.center().x, full.top() + 64.0), Align2::CENTER_CENTER, "实况足球 WE2002 操作说明", FontId::proportional(34.0), Color32::from_rgb(255, 220, 74));

    let card = Rect::from_center_size(full.center() + vec2(0.0, 14.0), vec2(960.0, 544.0));
    p.rect_filled(card, CornerRadius::same(16), Color32::from_rgba_unmultiplied(12, 22, 42, 228));
    p.rect_stroke(card, CornerRadius::same(16), Stroke::new(2.0, Color32::from_rgba_unmultiplied(140, 190, 255, 110)), StrokeKind::Inside);

    let rows = [
        ("方向键 / 左摇杆", "移动 / 射门瞄准 / 菜单选择"),
        ("×（Z / 空格）", "进攻：短传（蓄力）/ 防守：按住自动逼抢，靠近自动伸脚抢断"),
        ("○（X）", "进攻：长传 / 边路传中（双击低平传中）/ 防守：铲球"),
        ("□（A）", "进攻：射门 / 头球 / 凌空 / 防守：按住第二协防球员"),
        ("△（S）", "进攻：直塞身后球（L1+△ 挑传）· 守门员全自动防守出击"),
        ("传球模式", "半自动（默认：方向锥锁队友+摇杆微调）/ 自动 / 手动"),
        ("L1（Q）", "防守：手动切换操控球员 / L1+× 二过一 / L1+□ 吊射"),
        ("R1（E / Shift）", "冲刺加速（双击 R1 趟球加速突破）"),
        ("L1 / R1（自动比赛）", "降低 / 提高自动比赛倍速（1×–32×，加速 AI 进化）"),
        ("L2（W）", "短按：循环攻守心态（防守/均衡/进攻）"),
        ("1/2/3/4 · L2+△×□○", "AI微操指令：前插空当 / 回撤接应 / 紧逼盯人 / 要球传球（亦可用右摇杆轻拨）"),
        ("5/6/7/8 · 暂停菜单", "全局战术滑块：防线高度 / 压迫强度 / 进攻宽度 / 传球冒险"),
        ("R2（R）", "精密盘带 / 点按踩单车 / R2+□ 弧线搓射"),
        ("Select（Backspace/V）", "切换 4 种 3D 视角（实况广角 / 标准 / 转播 / 纵向）"),
        ("Start（Enter） / Esc", "暂停比赛 · 跳过回放 · Esc/右键退出 · F3 帧率"),
    ];

    for (i, (k, v)) in rows.iter().enumerate() {
        let y = card.top() + 26.0 + i as f32 * 33.0;
        p.text(pos2(card.left() + 32.0, y), Align2::LEFT_CENTER, *k, FontId::proportional(17.5), Color32::from_rgb(255, 224, 96));
        p.text(pos2(card.left() + 318.0, y), Align2::LEFT_CENTER, *v, FontId::proportional(17.0), Color32::from_rgb(225, 236, 250));
    }

    draw_bottom_pill(ui, full, "按 × / ○ / Enter / Esc 返回");
}

pub fn draw_match_hud(
    ui: &mut egui::Ui,
    full: Rect,
    sim: &MatchSim,
    vp: Mat4,
    show_stats: bool,
    fps: f32,
    ai_badge: Option<&str>,
    auto_speed: u32,
) {
    let p = ui.painter();
    let ht = sim.home_def();
    let at = sim.away_def();
    let hc = ht.home_kit.primary;
    let ac = sim.away_kit.primary;

    // 1) 3D 投影头顶游标（默认只显示倒三角，不显示球员姓名，保持画面干净）
    if !sim.title_demo
        && !sim.cfg.ai_home
        && matches!(sim.phase, MatchPhase::Playing | MatchPhase::KickOff | MatchPhase::FreeKick | MatchPhase::CornerKick | MatchPhase::ThrowIn)
    {
        let ap = &sim.players[sim.active_home];
        if let Some((sx, sy, _)) = world_to_screen(vp, ap.pos.add(Vec3::new(0.0, 2.28, 0.0)), full.width(), full.height()) {
            let cx = full.left() + sx;
            let cy = full.top() + sy;
            // 倒三角游标
            let tri = vec![pos2(cx - 8.0, cy - 12.0), pos2(cx + 8.0, cy - 12.0), pos2(cx, cy - 2.0)];
            p.add(egui::Shape::convex_polygon(tri, Color32::from_rgb(255, 212, 48), Stroke::new(1.2, Color32::BLACK)));
            // 球员头顶悬浮蓄力条（射门/传球蓄力时目光无需离开球场）
            let head_charge = if let Some(ps) = sim.pending_shot {
                if ps.shooter == sim.active_home {
                    Some(ps.power)
                } else {
                    None
                }
            } else if sim.charge_kind != ChargeKind::None && sim.charge_val > 0.01 {
                Some(sim.charge_val)
            } else {
                None
            };
            if let Some(val) = head_charge {
                let bw = 58.0;
                let bh = 7.0;
                let bg = Rect::from_center_size(pos2(cx, cy - 22.0), vec2(bw, bh));
                p.rect_filled(bg, CornerRadius::same(2), Color32::from_rgba_unmultiplied(10, 16, 28, 225));
                p.rect_stroke(bg, CornerRadius::same(2), Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 160)), StrokeKind::Inside);
                let fill_col = if val < 0.55 {
                    Color32::from_rgb(64, 228, 108)
                } else if val < 0.82 {
                    Color32::from_rgb(255, 212, 48)
                } else {
                    Color32::from_rgb(255, 68, 56)
                };
                p.rect_filled(
                    Rect::from_min_size(bg.min + vec2(1.0, 1.0), vec2(((bw - 2.0) * val.clamp(0.0, 1.0)).max(2.0), bh - 2.0)),
                    CornerRadius::same(1),
                    fill_col,
                );
            }
        }
        if let Some(sp_i) = sim.second_press_idx {
            let sp = &sim.players[sp_i];
            if let Some((sx, sy, _)) = world_to_screen(vp, sp.pos.add(Vec3::new(0.0, 2.25, 0.0)), full.width(), full.height()) {
                let cx = full.left() + sx;
                let cy = full.top() + sy;
                let tri = vec![pos2(cx - 6.0, cy - 10.0), pos2(cx + 6.0, cy - 10.0), pos2(cx, cy - 2.0)];
                p.add(egui::Shape::convex_polygon(tri, Color32::from_rgb(76, 224, 112), Stroke::new(1.0, Color32::BLACK)));
            }
        }
    }

    // 1.5) M4.2: 3D 世界投影 AI 指令反馈环（脚下倒计时弧环 + 目标连线 + 头顶短标签）
    if !sim.title_demo && matches!(sim.phase, MatchPhase::Playing) {
        for s in 1..11 {
            let cmd = sim.cmd_state.micro[s];
            if cmd.kind == MicroCommandKind::None {
                continue;
            }
            let pl = &sim.players[s];
            if !pl.is_available() {
                continue;
            }
            let col = micro_cmd_color(cmd.kind);
            let decay = cmd.decay();
            if let Some((fx, fy, _)) =
                world_to_screen(vp, pl.pos.add(Vec3::new(0.0, 0.12, 0.0)), full.width(), full.height())
            {
                let fpt = pos2(full.left() + fx, full.top() + fy);
                // 目标连线与目标圆环（距离 > 2.5m 时显示）
                if pl.pos.dist_xz(cmd.target_world) > 2.5 {
                    if let Some((tx, ty, _)) = world_to_screen(
                        vp,
                        cmd.target_world.add(Vec3::new(0.0, 0.12, 0.0)),
                        full.width(),
                        full.height(),
                    ) {
                        let tpt = pos2(full.left() + tx, full.top() + ty);
                        p.line_segment(
                            [fpt, tpt],
                            Stroke::new(
                                1.6,
                                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), (135.0 * decay + 35.0) as u8),
                            ),
                        );
                        p.circle_stroke(
                            tpt,
                            8.0,
                            Stroke::new(
                                1.8,
                                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), (180.0 * decay + 40.0) as u8),
                            ),
                        );
                    }
                }
                // 脚下分段椭圆倒计时环
                let segs = 20usize;
                let lit = ((segs as f32 * decay).ceil() as usize).clamp(1, segs);
                let rx = 20.0;
                let ry = 9.0;
                for k in 0..segs {
                    let a0 = (k as f32 / segs as f32) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                    let a1 = ((k + 1) as f32 / segs as f32) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                    let p0 = pos2(fpt.x + a0.cos() * rx, fpt.y + a0.sin() * ry);
                    let p1 = pos2(fpt.x + a1.cos() * rx, fpt.y + a1.sin() * ry);
                    let sc = if k < lit {
                        Stroke::new(2.8, col)
                    } else {
                        Stroke::new(1.4, Color32::from_rgba_unmultiplied(255, 255, 255, 48))
                    };
                    p.line_segment([p0, p1], sc);
                }
            }
            if let Some((hx, hy, _)) =
                world_to_screen(vp, pl.pos.add(Vec3::new(0.0, 2.38, 0.0)), full.width(), full.height())
            {
                let hpt = pos2(full.left() + hx, full.top() + hy - 14.0);
                let pill = Rect::from_center_size(hpt, vec2(40.0, 17.0));
                p.rect_filled(pill, CornerRadius::same(5), Color32::from_rgba_unmultiplied(10, 16, 28, 212));
                p.rect_stroke(pill, CornerRadius::same(5), Stroke::new(1.1, col), StrokeKind::Inside);
                p.text(pill.center(), Align2::CENTER_CENTER, cmd.kind.short_label_zh(), FontId::proportional(11.5), col);
            }
        }
    }

    // 2) 左上角转播比分牌（或自由练习训练仪表盘）
    if sim.cfg.practice_mode {
        let card = Rect::from_min_size(full.min + vec2(22.0, 18.0), vec2(436.0, 86.0));
        p.rect_filled(card, CornerRadius::same(8), Color32::from_rgba_unmultiplied(10, 18, 34, 224));
        p.rect_stroke(card, CornerRadius::same(8), Stroke::new(1.5, Color32::from_rgba_unmultiplied(110, 232, 162, 185)), StrokeKind::Inside);
        p.text(
            pos2(card.left() + 16.0, card.top() + 20.0),
            Align2::LEFT_CENTER,
            format!("训练模式 · {}", sim.practice_drill.label_zh()),
            FontId::proportional(20.0),
            Color32::from_rgb(130, 245, 175),
        );
        p.text(
            pos2(card.left() + 16.0, card.top() + 46.0),
            Align2::LEFT_CENTER,
            format!(
                "进球/射门: {}/{}   短传 {} · 直传 {} · 长传 {}",
                sim.practice_goals,
                sim.practice_shots,
                sim.practice_short_passes,
                sim.practice_through_passes,
                sim.practice_long_passes
            ),
            FontId::proportional(15.0),
            Color32::WHITE,
        );
        let d_foot = sim.players[sim.active_home].pos.dist_xz(sim.ball.pos);
        let b_spd = sim.ball.vel.xz_len();
        p.text(
            pos2(card.left() + 16.0, card.top() + 70.0),
            Align2::LEFT_CENTER,
            format!(
                "球距脚: {d_foot:.2}m · 球速: {b_spd:.1} m/s · 传球: {}",
                sim.cfg.pass_mode.label_zh()
            ),
            FontId::proportional(13.5),
            Color32::from_rgb(168, 218, 255),
        );

        let guide = "L2 切换项目 · L1点按 重置 · ×短传 △直传 ○长传 □射门 · R1加速 R2微操";
        let g = p.layout_no_wrap(guide.to_string(), FontId::proportional(13.5), Color32::from_rgb(232, 244, 255));
        let gs = g.size();
        let pill = Rect::from_min_size(pos2(full.right() - gs.x - 42.0, full.bottom() - 48.0), vec2(gs.x + 26.0, 30.0));
        p.rect_filled(pill, CornerRadius::same(10), Color32::from_rgba_unmultiplied(10, 16, 30, 205));
        p.rect_stroke(pill, CornerRadius::same(10), Stroke::new(1.0, Color32::from_rgba_unmultiplied(130, 232, 175, 110)), StrokeKind::Inside);
        p.galley(pos2(pill.center().x - gs.x * 0.5, pill.center().y - gs.y * 0.5), g, Color32::WHITE);
    } else {
        let sb = Rect::from_min_size(full.min + vec2(22.0, 18.0), vec2(328.0, 44.0));
        p.rect_filled(sb, CornerRadius::same(6), Color32::from_rgba_unmultiplied(10, 16, 30, 224));
        p.rect_stroke(sb, CornerRadius::same(6), Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 215, 72, 160)), StrokeKind::Inside);

        // 主队色条 + 队名 + 比分 + 客队色条
        p.rect_filled(Rect::from_min_size(pos2(sb.left() + 6.0, sb.top() + 8.0), vec2(6.0, 28.0)), CornerRadius::same(2), Color32::from_rgb((hc[0] * 255.0) as u8, (hc[1] * 255.0) as u8, (hc[2] * 255.0) as u8));
        p.text(pos2(sb.left() + 20.0, sb.center().y), Align2::LEFT_CENTER, ht.code, FontId::proportional(20.0), Color32::WHITE);
        p.text(pos2(sb.left() + 108.0, sb.center().y), Align2::CENTER_CENTER, format!("{} - {}", sim.score[0], sim.score[1]), FontId::proportional(22.0), Color32::from_rgb(255, 224, 74));
        p.text(pos2(sb.left() + 196.0, sb.center().y), Align2::RIGHT_CENTER, at.code, FontId::proportional(20.0), Color32::WHITE);
        p.rect_filled(Rect::from_min_size(pos2(sb.left() + 202.0, sb.top() + 8.0), vec2(6.0, 28.0)), CornerRadius::same(2), Color32::from_rgb((ac[0] * 255.0) as u8, (ac[1] * 255.0) as u8, (ac[2] * 255.0) as u8));

        // 时钟区
        let clk_rect = Rect::from_min_max(pos2(sb.left() + 216.0, sb.top() + 2.0), pos2(sb.right() - 2.0, sb.bottom() - 2.0));
        p.rect_filled(clk_rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(28, 42, 72, 240));
        let clk_str = if sim.phase == MatchPhase::PenaltyShootout {
            "PK".to_string()
        } else {
            sim.formatted_clock()
        };
        p.text(clk_rect.center(), Align2::CENTER_CENTER, clk_str, FontId::proportional(17.5), Color32::from_rgb(230, 246, 255));

        // 战术心态 & 传球模式小标签
        let ment_rect = Rect::from_min_size(pos2(sb.left(), sb.bottom() + 6.0), vec2(106.0, 24.0));
        p.rect_filled(ment_rect, CornerRadius::same(5), Color32::from_rgba_unmultiplied(12, 18, 34, 190));
        p.text(ment_rect.center(), Align2::CENTER_CENTER, format!("心态: {}", sim.home_mentality.label_zh()), FontId::proportional(13.0), Color32::from_rgb(255, 224, 120));

        let pm_rect = Rect::from_min_size(pos2(ment_rect.right() + 8.0, sb.bottom() + 6.0), vec2(114.0, 24.0));
        p.rect_filled(pm_rect, CornerRadius::same(5), Color32::from_rgba_unmultiplied(12, 18, 34, 190));
        p.text(pm_rect.center(), Align2::CENTER_CENTER, format!("传球: {}", sim.cfg.pass_mode.label_zh()), FontId::proportional(13.0), Color32::from_rgb(130, 220, 255));

        // M4.2: 左上角紧凑四维战术滑块状态条（线/压/宽/险）
        let sl_rect = Rect::from_min_size(pos2(sb.left(), ment_rect.bottom() + 5.0), vec2(228.0, 22.0));
        p.rect_filled(sl_rect, CornerRadius::same(5), Color32::from_rgba_unmultiplied(10, 18, 32, 188));
        let sl = sim.cmd_state.sliders[0].clamped();
        for k in 0..4 {
            let x0 = sl_rect.left() + 8.0 + k as f32 * 54.0;
            let lbl = TacticalSliders::SHORT_LABELS_ZH[k];
            let v = sl.get(k);
            p.text(
                pos2(x0, sl_rect.center().y),
                Align2::LEFT_CENTER,
                lbl,
                FontId::proportional(11.5),
                Color32::from_rgb(200, 224, 245),
            );
            let bar_bg = Rect::from_min_size(pos2(x0 + 15.0, sl_rect.center().y - 3.5), vec2(32.0, 7.0));
            p.rect_filled(bar_bg, CornerRadius::same(2), Color32::from_rgba_unmultiplied(255, 255, 255, 34));
            let bar_col = if (v - 0.5).abs() < 0.05 {
                Color32::from_rgb(140, 200, 240)
            } else if v > 0.5 {
                Color32::from_rgb(255, 198, 72)
            } else {
                Color32::from_rgb(96, 224, 170)
            };
            p.rect_filled(
                Rect::from_min_size(bar_bg.min, vec2((bar_bg.width() * v).max(2.0), bar_bg.height())),
                CornerRadius::same(2),
                bar_col,
            );
        }

        if let Some(badge) = ai_badge {
            let fg = Color32::from_rgb(125, 240, 175);
            let font = FontId::proportional(12.5);
            let g = p.layout_no_wrap(badge.to_string(), font.clone(), fg);
            let bw = (g.size().x + 22.0).clamp(150.0, 560.0);
            let ai_rect = Rect::from_min_size(pos2(sb.left(), sl_rect.bottom() + 5.0), vec2(bw, 22.0));
            p.rect_filled(ai_rect, CornerRadius::same(5), Color32::from_rgba_unmultiplied(10, 28, 22, 185));
            p.text(ai_rect.center(), Align2::CENTER_CENTER, badge, font, fg);
        }
    }

    // 点球大战圆点计分板
    if let Some(so) = &sim.shootout {
        let pk_rect = Rect::from_center_size(pos2(full.center().x, full.top() + 42.0), vec2(320.0, 62.0));
        p.rect_filled(pk_rect, CornerRadius::same(10), Color32::from_rgba_unmultiplied(10, 16, 30, 224));
        for row in 0..2 {
            let y = pk_rect.top() + 20.0 + row as f32 * 24.0;
            let code = if row == 0 { ht.code } else { at.code };
            let res = if row == 0 { &so.home_results } else { &so.away_results };
            p.text(pos2(pk_rect.left() + 18.0, y), Align2::LEFT_CENTER, code, FontId::proportional(16.0), Color32::WHITE);
            for k in 0..5 {
                let col = match res.get(k) {
                    Some(true) => Color32::from_rgb(76, 232, 108),
                    Some(false) => Color32::from_rgb(236, 72, 72),
                    None => Color32::from_rgba_unmultiplied(255, 255, 255, 50),
                };
                p.circle_filled(pos2(pk_rect.left() + 86.0 + k as f32 * 36.0, y), 7.5, col);
            }
        }
    }

    // 3) 底部中央半透明 WE2002 经典雷达小地图
    let mw = 216.0;
    let mh = 136.0;
    let mrect = Rect::from_center_size(pos2(full.center().x, full.bottom() - mh * 0.5 - 14.0), vec2(mw, mh));
    p.rect_filled(mrect, CornerRadius::same(6), Color32::from_rgba_unmultiplied(12, 42, 22, 148));
    p.rect_stroke(mrect, CornerRadius::same(6), Stroke::new(1.2, Color32::from_rgba_unmultiplied(235, 248, 235, 130)), StrokeKind::Inside);
    p.line_segment([pos2(mrect.center().x, mrect.top()), pos2(mrect.center().x, mrect.bottom())], Stroke::new(1.0, Color32::from_rgba_unmultiplied(235, 248, 235, 90)));
    p.circle_stroke(mrect.center(), 16.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(235, 248, 235, 90)));

    let map_pt = |wx: f32, wz: f32| {
        let u = (wx / PITCH_HALF_X) * 0.5 + 0.5;
        let v = (wz / PITCH_HALF_Z) * 0.5 + 0.5;
        pos2(mrect.left() + u * mrect.width(), mrect.top() + v * mrect.height())
    };
    for pl in &sim.players {
        if !pl.is_available() {
            continue;
        }
        let col = if pl.team == 0 {
            Color32::from_rgb((hc[0] * 255.0) as u8, (hc[1] * 255.0) as u8, (hc[2] * 255.0) as u8)
        } else {
            Color32::from_rgb((ac[0] * 255.0) as u8, (ac[1] * 255.0) as u8, (ac[2] * 255.0) as u8)
        };
        let pt = map_pt(pl.pos.x, pl.pos.z);
        p.circle_filled(pt, if pl.id == sim.active_home { 4.2 } else { 3.0 }, col);
        if pl.id == sim.active_home {
            p.circle_stroke(pt, 5.5, Stroke::new(1.5, Color32::from_rgb(255, 224, 64)));
        }
        if pl.team == 0 && sim.cmd_state.micro[pl.id].kind != MicroCommandKind::None {
            let cmd = sim.cmd_state.micro[pl.id];
            let ccol = micro_cmd_color(cmd.kind);
            let tpt = map_pt(cmd.target_world.x, cmd.target_world.z);
            p.line_segment([pt, tpt], Stroke::new(1.0, Color32::from_rgba_unmultiplied(ccol.r(), ccol.g(), ccol.b(), 150)));
            p.circle_stroke(pt, 5.2, Stroke::new(1.5, ccol));
            p.circle_stroke(tpt, 2.8, Stroke::new(1.1, ccol));
        }
    }
    p.circle_filled(map_pt(sim.ball.pos.x, sim.ball.pos.z), 3.4, Color32::WHITE);

    // 3.5) M4.2: 右下角当前激活指令倒计时胶囊（丢球自动清零时立即消失）
    if !sim.title_demo && !sim.cfg.practice_mode {
        let mut active_cmds = Vec::new();
        for s in 1..11 {
            let c = sim.cmd_state.micro[s];
            if c.kind != MicroCommandKind::None && sim.players[s].is_available() {
                active_cmds.push((s, c));
            }
        }
        for (row, (s, c)) in active_cmds.iter().take(3).enumerate() {
            let col = micro_cmd_color(c.kind);
            let y = full.bottom() - 48.0 - row as f32 * 30.0;
            let toast = Rect::from_min_size(pos2(full.right() - 234.0, y), vec2(212.0, 24.0));
            p.rect_filled(toast, CornerRadius::same(6), Color32::from_rgba_unmultiplied(10, 18, 34, 212));
            p.rect_stroke(toast, CornerRadius::same(6), Stroke::new(1.1, col), StrokeKind::Inside);
            p.text(
                pos2(toast.left() + 10.0, toast.center().y),
                Align2::LEFT_CENTER,
                format!("#{} {} · {:.1}s", sim.players[*s].number, c.kind.label_zh(), c.remaining_secs.max(0.0)),
                FontId::proportional(12.5),
                col,
            );
            let dec_bg = Rect::from_min_size(pos2(toast.right() - 52.0, toast.center().y - 3.0), vec2(44.0, 6.0));
            p.rect_filled(dec_bg, CornerRadius::same(2), Color32::from_rgba_unmultiplied(255, 255, 255, 36));
            p.rect_filled(
                Rect::from_min_size(dec_bg.min, vec2((dec_bg.width() * c.decay()).max(1.0), dec_bg.height())),
                CornerRadius::same(2),
                col,
            );
        }
    }

    // 4) 左下角当前球员信息卡（号/名/状态箭头/体力条/蓄力槽）
    if !sim.cfg.ai_home {
        let ap = &sim.players[sim.active_home];
        let pcard = Rect::from_min_size(pos2(full.left() + 20.0, full.bottom() - 78.0), vec2(252.0, 60.0));
        p.rect_filled(pcard, CornerRadius::same(8), Color32::from_rgba_unmultiplied(10, 18, 34, 210));
        p.rect_stroke(pcard, CornerRadius::same(8), Stroke::new(1.2, Color32::from_rgba_unmultiplied(255, 220, 74, 120)), StrokeKind::Inside);
        let ar_col = ap.condition.color_rgb();
        p.text(pos2(pcard.left() + 14.0, pcard.top() + 20.0), Align2::LEFT_CENTER, format!("#{}  {}", ap.number, ap.name), FontId::proportional(17.5), Color32::WHITE);
        p.text(pos2(pcard.right() - 14.0, pcard.top() + 20.0), Align2::RIGHT_CENTER, ap.condition.arrow_char(), FontId::proportional(20.0), Color32::from_rgb(ar_col[0], ar_col[1], ar_col[2]));

        // 体力条
        let st_bg = Rect::from_min_size(pos2(pcard.left() + 14.0, pcard.top() + 36.0), vec2(224.0, 7.0));
        p.rect_filled(st_bg, CornerRadius::same(3), Color32::from_rgba_unmultiplied(255, 255, 255, 35));
        let st_col = if ap.stamina > 0.5 { Color32::from_rgb(76, 224, 112) } else if ap.stamina > 0.25 { Color32::from_rgb(245, 200, 48) } else { Color32::from_rgb(240, 72, 72) };
        p.rect_filled(Rect::from_min_size(st_bg.min, vec2(st_bg.width() * ap.stamina.clamp(0.0, 1.0), st_bg.height())), CornerRadius::same(3), st_col);

        // 蓄力条（射门/长传/直塞/短传，含射门引腿阶段）
        let show_charge = if let Some(so) = &sim.shootout {
            if so.active_team == 0 && so.charge > 0.01 { Some(("射门", so.charge)) } else { None }
        } else if let Some(ps) = sim.pending_shot {
            if ps.shooter < 11 { Some(("射门", ps.power)) } else { None }
        } else if sim.charge_kind != ChargeKind::None && sim.charge_val > 0.01 {
            let lbl = match sim.charge_kind {
                ChargeKind::Shoot => "射门",
                ChargeKind::LongPass => "长传",
                ChargeKind::Through => "直塞",
                ChargeKind::Pass => "短传",
                ChargeKind::None => "",
            };
            Some((lbl, sim.charge_val))
        } else {
            None
        };
        if let Some((lbl, val)) = show_charge {
            let cg = Rect::from_min_size(pos2(pcard.left(), pcard.top() - 28.0), vec2(252.0, 20.0));
            p.rect_filled(cg, CornerRadius::same(4), Color32::from_rgba_unmultiplied(10, 16, 28, 220));
            let fill_col = if val < 0.55 {
                Color32::from_rgb(64, 228, 108)
            } else if val < 0.82 {
                Color32::from_rgb(255, 212, 48)
            } else {
                Color32::from_rgb(255, 68, 56)
            };
            p.rect_filled(Rect::from_min_size(cg.min + vec2(48.0, 4.0), vec2((cg.width() - 54.0) * val.clamp(0.0, 1.0), cg.height() - 8.0)), CornerRadius::same(3), fill_col);
            p.text(pos2(cg.left() + 8.0, cg.center().y), Align2::LEFT_CENTER, lbl, FontId::proportional(13.0), Color32::WHITE);
        }

        // 连续预输入队列提示胶囊
        if !sim.action_queue.is_empty() {
            let chain: Vec<&str> = sim
                .action_queue
                .iter()
                .map(|a| match a.kind {
                    ChargeKind::Pass => "短传",
                    ChargeKind::Through => "直塞",
                    ChargeKind::LongPass => "长传",
                    ChargeKind::Shoot => "射门",
                    ChargeKind::None => "",
                })
                .filter(|s| !s.is_empty())
                .collect();
            if !chain.is_empty() {
                let txt = format!("预输入: {}", chain.join(" → "));
                let g = p.layout_no_wrap(txt, FontId::proportional(13.0), Color32::from_rgb(255, 232, 130));
                let gs = g.size();
                let qr = Rect::from_min_size(pos2(pcard.right() + 10.0, pcard.bottom() - 26.0), vec2(gs.x + 20.0, 24.0));
                p.rect_filled(qr, CornerRadius::same(6), Color32::from_rgba_unmultiplied(10, 18, 36, 212));
                p.rect_stroke(qr, CornerRadius::same(6), Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 215, 255, 130)), StrokeKind::Inside);
                p.galley(pos2(qr.center().x - gs.x * 0.5, qr.center().y - gs.y * 0.5), g, Color32::WHITE);
            }
        }
    }

    // 4.5) 自动比赛徽标（CPU vs CPU + 倍速 + 手柄按键提示）
    if sim.cfg.auto_play {
        let (fg, stroke_col) = if auto_speed >= 16 {
            (
                Color32::from_rgb(255, 184, 76),
                Color32::from_rgba_unmultiplied(255, 166, 56, 210),
            )
        } else if auto_speed >= 4 {
            (
                Color32::from_rgb(255, 224, 108),
                Color32::from_rgba_unmultiplied(255, 212, 84, 190),
            )
        } else {
            (
                Color32::from_rgb(190, 240, 255),
                Color32::from_rgba_unmultiplied(120, 220, 255, 160),
            )
        };
        let g = p.layout_no_wrap(
            format!("CPU vs CPU · 自动比赛 · {auto_speed}×  [L1/R1 调速]"),
            FontId::proportional(14.0),
            fg,
        );
        let gs = g.size();
        let badge = Rect::from_center_size(pos2(full.center().x, full.top() + 30.0), vec2(gs.x + 28.0, 28.0));
        p.rect_filled(badge, CornerRadius::same(8), Color32::from_rgba_unmultiplied(10, 22, 44, 214));
        p.rect_stroke(
            badge,
            CornerRadius::same(8),
            Stroke::new(1.2, stroke_col),
            StrokeKind::Inside,
        );
        p.galley(pos2(badge.center().x - gs.x * 0.5, badge.center().y - gs.y * 0.5), g, Color32::WHITE);
    }

    // 5) 事件横幅（GOAL! / 越位 / 黄牌 / 点球 / REPLAY / 半场）
    if let Some(b) = &sim.banner {
        let alpha = ((b.timer / 0.35).min(1.0) * 235.0) as u8;
        let rect = Rect::from_center_size(pos2(full.center().x, full.top() + 146.0), vec2(520.0, 86.0));
        p.rect_filled(rect, CornerRadius::same(14), Color32::from_rgba_unmultiplied(10, 16, 32, alpha));
        p.rect_stroke(rect, CornerRadius::same(14), Stroke::new(2.5, Color32::from_rgba_unmultiplied(b.color[0], b.color[1], b.color[2], alpha)), StrokeKind::Inside);
        p.text(pos2(rect.center().x, rect.center().y - 14.0), Align2::CENTER_CENTER, &b.title, FontId::proportional(34.0), Color32::from_rgba_unmultiplied(b.color[0], b.color[1], b.color[2], alpha));
        p.text(pos2(rect.center().x, rect.center().y + 20.0), Align2::CENTER_CENTER, &b.subtitle, FontId::proportional(19.0), Color32::from_rgba_unmultiplied(238, 244, 255, alpha));
    }

    // 6) 右上角 F3 帧率监控
    if show_stats {
        let osd = Rect::from_min_size(pos2(full.right() - 230.0, full.top() + 18.0), vec2(208.0, 32.0));
        p.rect_filled(osd, CornerRadius::same(6), Color32::from_rgba_unmultiplied(8, 12, 24, 185));
        p.text(osd.center(), Align2::CENTER_CENTER, format!("{fps:.1} FPS · {}", sim.camera.mode.label_zh()), FontId::proportional(14.5), Color32::from_rgb(165, 225, 255));
    }
}

pub fn draw_pause_overlay(ui: &mut egui::Ui, full: Rect, cursor: usize, sim: &MatchSim) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 8, 18, 195));
    let is_practice = sim.cfg.practice_mode;
    let card_h = if is_practice { 370.0 } else { 604.0 };
    let card = Rect::from_center_size(full.center(), vec2(476.0, card_h));
    p.rect_filled(card, CornerRadius::same(16), Color32::from_rgba_unmultiplied(12, 20, 40, 238));
    p.rect_stroke(card, CornerRadius::same(16), Stroke::new(2.0, Color32::from_rgb(255, 220, 74)), StrokeKind::Inside);
    p.text(pos2(card.center().x, card.top() + 38.0), Align2::CENTER_CENTER, if is_practice { "训练菜单 TRAINING" } else { "暂停 PAUSE" }, FontId::proportional(30.0), Color32::from_rgb(255, 220, 74));

    let sl = sim.cmd_state.sliders[0].clamped();
    let items: Vec<String> = if is_practice {
        vec![
            "继续练习  RESUME".to_string(),
            format!("切换项目: {}", sim.practice_drill.label_zh()),
            format!("传球模式: {}", sim.cfg.pass_mode.label_zh()),
            "重置球位  RESET".to_string(),
            format!("视角模式: {}", sim.camera.mode.label_zh()),
            "返回主菜单  QUIT".to_string(),
        ]
    } else {
        vec![
            "继续比赛  RESUME".to_string(),
            format!("传球模式: {}", sim.cfg.pass_mode.label_zh()),
            format!("切换阵型: {}", sim.cfg.home_formation.label()),
            format!("战术心态: {}", sim.home_mentality.label_zh()),
            format!("防线高度: ◀ {}% ▶", (sl.def_line * 100.0).round() as i32),
            format!("压迫强度: ◀ {}% ▶", (sl.press_intensity * 100.0).round() as i32),
            format!("进攻宽度: ◀ {}% ▶", (sl.attack_width * 100.0).round() as i32),
            format!("传球冒险: ◀ {}% ▶", (sl.pass_risk * 100.0).round() as i32),
            format!("视角模式: {}", sim.camera.mode.label_zh()),
            "技术统计  STATS".to_string(),
            "重新开始  RESTART".to_string(),
            "返回主菜单  QUIT".to_string(),
        ]
    };
    let row_step = if is_practice { 44.0 } else { 42.0 };
    for (i, label) in items.iter().enumerate() {
        let r = Rect::from_center_size(pos2(card.center().x, card.top() + 86.0 + i as f32 * row_step), vec2(376.0, 35.0));
        let sel = i == cursor;
        p.rect_filled(r, CornerRadius::same(8), if sel { Color32::from_rgba_unmultiplied(28, 96, 205, 238) } else { Color32::from_rgba_unmultiplied(20, 30, 54, 175) });
        p.text(r.center(), Align2::CENTER_CENTER, label, FontId::proportional(18.0), if sel { Color32::from_rgb(255, 240, 140) } else { Color32::WHITE });
    }
}

pub fn draw_match_stats(ui: &mut egui::Ui, full: Rect, sim: &MatchSim, title: &str, hint: &str) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 218));
    let card = Rect::from_center_size(full.center(), vec2(680.0, 470.0));
    p.rect_filled(card, CornerRadius::same(16), Color32::from_rgba_unmultiplied(12, 20, 38, 238));
    p.rect_stroke(card, CornerRadius::same(16), Stroke::new(2.0, Color32::from_rgb(255, 220, 74)), StrokeKind::Inside);

    p.text(pos2(card.center().x, card.top() + 40.0), Align2::CENTER_CENTER, title, FontId::proportional(30.0), Color32::from_rgb(255, 220, 74));
    let ht = sim.home_def();
    let at = sim.away_def();
    p.text(pos2(card.left() + 120.0, card.top() + 86.0), Align2::CENTER_CENTER, format!("{} {}", ht.code, ht.name_zh), FontId::proportional(22.0), Color32::WHITE);
    p.text(pos2(card.center().x, card.top() + 86.0), Align2::CENTER_CENTER, format!("{} - {}", sim.score[0], sim.score[1]), FontId::proportional(32.0), Color32::from_rgb(255, 224, 96));
    p.text(pos2(card.right() - 120.0, card.top() + 86.0), Align2::CENTER_CENTER, format!("{} {}", at.code, at.name_zh), FontId::proportional(22.0), Color32::WHITE);

    let (hp, ap) = sim.possession_pct();
    let h = &sim.stats[0];
    let a = &sim.stats[1];
    let rows = [
        ("控球率", format!("{hp}%"), format!("{ap}%")),
        ("射门", h.shots.to_string(), a.shots.to_string()),
        ("射正", h.shots_on_target.to_string(), a.shots_on_target.to_string()),
        ("传球 / 成功", format!("{} / {}", h.passes, h.passes_completed), format!("{} / {}", a.passes, a.passes_completed)),
        ("抢断 / 铲球", h.tackles.to_string(), a.tackles.to_string()),
        ("犯规", h.fouls.to_string(), a.fouls.to_string()),
        ("角球", h.corners.to_string(), a.corners.to_string()),
        ("越位", h.offsides.to_string(), a.offsides.to_string()),
        ("黄牌 / 红牌", format!("{} / {}", h.yellow_cards, h.red_cards), format!("{} / {}", a.yellow_cards, a.red_cards)),
    ];
    for (i, (label, hv, av)) in rows.iter().enumerate() {
        let y = card.top() + 136.0 + i as f32 * 33.0;
        p.text(pos2(card.left() + 120.0, y), Align2::CENTER_CENTER, hv, FontId::proportional(18.5), Color32::from_rgb(160, 225, 255));
        p.text(pos2(card.center().x, y), Align2::CENTER_CENTER, *label, FontId::proportional(18.0), Color32::from_rgb(225, 232, 244));
        p.text(pos2(card.right() - 120.0, y), Align2::CENTER_CENTER, av, FontId::proportional(18.5), Color32::from_rgb(255, 200, 140));
    }
    draw_bottom_pill(ui, full, hint);
}

pub(crate) fn draw_bottom_pill(ui: &mut egui::Ui, full: Rect, text: &str) {
    let p = ui.painter();
    let galley = p.layout_no_wrap(text.to_string(), FontId::proportional(17.0), Color32::from_rgb(235, 244, 255));
    let sz = galley.size();
    let rect = Rect::from_center_size(pos2(full.center().x, full.bottom() - 28.0), vec2(sz.x + 42.0, sz.y + 18.0));
    p.rect_filled(rect, CornerRadius::same(14), Color32::from_rgba_unmultiplied(10, 16, 30, 210));
    p.rect_stroke(rect, CornerRadius::same(14), Stroke::new(1.2, Color32::from_rgba_unmultiplied(160, 195, 245, 90)), StrokeKind::Inside);
    p.galley(pos2(rect.center().x - sz.x * 0.5, rect.center().y - sz.y * 0.5), galley, Color32::WHITE);
}

/// 录像角标（右上角）：红点 + REC + 已录时长 + 已请求帧数。
/// 由 `SoccerApp::ui` 在整帧绘制末尾调用，因此也会被录进视频里（便于确认录像状态）。
pub fn draw_rec_indicator(ui: &mut egui::Ui, full: Rect, elapsed_secs: f32, frames: u32, show_stats: bool) {
    let p = ui.painter();
    let total = elapsed_secs.max(0.0);
    let mins = (total / 60.0).floor() as u32;
    let secs = total - mins as f32 * 60.0;
    let text = format!("REC {mins:02}:{secs:04.1} · {frames} 帧");
    let g = p.layout_no_wrap(text, FontId::proportional(14.0), Color32::from_rgb(255, 236, 236));
    let gs = g.size();
    let y = full.top() + if show_stats { 62.0 } else { 24.0 };
    let w = gs.x + 46.0;
    let rect = Rect::from_min_size(pos2(full.right() - 22.0 - w, y), vec2(w, 28.0));
    p.rect_filled(rect, CornerRadius::same(8), Color32::from_rgba_unmultiplied(38, 10, 12, 220));
    p.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(255, 96, 88, 200)),
        StrokeKind::Inside,
    );
    p.circle_filled(pos2(rect.left() + 16.0, rect.center().y), 5.0, Color32::from_rgb(255, 70, 62));
    p.galley(
        pos2(rect.left() + 28.0, rect.center().y - gs.y * 0.5),
        g,
        Color32::WHITE,
    );
}
