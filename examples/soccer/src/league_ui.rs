//! 五大联赛模式界面：联赛选择（英超/西甲/意甲/德甲/法甲）、俱乐部选择、联赛中心
//! （真实积分榜 + 当前轮次赛程 + 开始比赛/模拟本轮操作菜单）。

use crate::hud::draw_bottom_pill;
use eframe::egui::{self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Rect, Stroke, StrokeKind};
use football_core::league::{FixtureState, LeagueState};
use football_core::league_data::{CLUB_SEEDS, CLUB_TEAMS, LEAGUES};
use football_core::team_manage::{squad_player, TeamStyle, BENCH_COUNT, SQUAD_SIZE, STARTER_COUNT};
use football_core::teams::{Formation, PlayerRole, TeamDef};

#[inline]
fn kit_color(c: [f32; 3]) -> Color32 {
    Color32::from_rgb(
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

#[inline]
fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// 赛程日期显示：`YYYY-MM-DD` → `MM-DD`；虚拟后续赛季日期为空时显示 `—`。
#[inline]
fn date_short(date: &str) -> &str {
    if date.is_empty() {
        "—"
    } else {
        date.get(5..).unwrap_or(date)
    }
}

fn club_color_bar(p: &egui::Painter, rect: Rect, team: &TeamDef) {
    let p_col = kit_color(team.home_kit.primary);
    let s_col = kit_color(team.home_kit.secondary);
    let s_col2 = kit_color(team.home_kit.shorts);
    let w = rect.width() / 3.0;
    p.rect_filled(Rect::from_min_size(rect.min, vec2(w + 0.5, rect.height())), CornerRadius::ZERO, p_col);
    p.rect_filled(Rect::from_min_size(pos2(rect.left() + w, rect.top()), vec2(w + 0.5, rect.height())), CornerRadius::ZERO, s_col);
    p.rect_filled(Rect::from_min_size(pos2(rect.left() + 2.0 * w, rect.top()), vec2(w, rect.height())), CornerRadius::ZERO, s_col2);
}

/// 联赛选择界面：五大联赛卡片列表。
pub fn draw_league_select(ui: &mut egui::Ui, full: Rect, cursor: usize) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 226));
    p.text(
        pos2(full.center().x, full.top() + 58.0),
        Align2::CENTER_CENTER,
        "联赛模式 · 选择联赛  LEAGUE MODE",
        FontId::proportional(34.0),
        Color32::from_rgb(255, 220, 74),
    );
    p.text(
        pos2(full.center().x, full.top() + 96.0),
        Align2::CENTER_CENTER,
        "2026-27 赛季 · 现实积分榜快照 2026-12-23 · 从真实下一轮接手",
        FontId::proportional(16.0),
        Color32::from_rgb(196, 216, 244),
    );

    let card_w = 840.0;
    let card_h = 86.0;
    let gap = 10.0;
    let y0 = full.top() + 120.0;
    for (i, lg) in LEAGUES.iter().enumerate() {
        let sel = i == cursor;
        let rect = Rect::from_center_size(pos2(full.center().x, y0 + i as f32 * (card_h + gap) + card_h * 0.5), vec2(card_w, card_h));
        let bg = if sel { Color32::from_rgba_unmultiplied(24, 92, 200, 238) } else { Color32::from_rgba_unmultiplied(12, 20, 38, 212) };
        let border = if sel { Stroke::new(3.0, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.2, Color32::from_rgba_unmultiplied(180, 205, 240, 70)) };
        p.rect_filled(rect, CornerRadius::same(12), bg);
        p.rect_stroke(rect, CornerRadius::same(12), border, StrokeKind::Inside);

        // 国旗三色条
        for s in 0..3 {
            let fc = rgb(lg.flag[s]);
            p.rect_filled(
                Rect::from_min_size(pos2(rect.left() + 22.0 + s as f32 * 18.0, rect.top() + 22.0), vec2(18.5, 42.0)),
                CornerRadius::same(2),
                fc,
            );
        }
        // 联赛名称
        p.text(pos2(rect.left() + 96.0, rect.top() + 31.0), Align2::LEFT_CENTER, lg.name_zh, FontId::proportional(30.0), Color32::WHITE);
        p.text(pos2(rect.left() + 176.0, rect.top() + 30.0), Align2::LEFT_CENTER, lg.name_en, FontId::proportional(20.0), Color32::from_rgb(255, 232, 140));
        p.text(pos2(rect.left() + 96.0, rect.top() + 60.0), Align2::LEFT_CENTER, format!("{} · {} 队", lg.full_zh, lg.club_count), FontId::proportional(14.5), Color32::from_rgb(190, 208, 236));

        // 进度与榜首
        let leader = &CLUB_TEAMS[lg.club_offset];
        let leader_seed = &CLUB_SEEDS[lg.club_offset];
        let played_rounds = lg.first_round - 1;
        let left_rounds = lg.total_rounds - played_rounds;
        p.text(
            pos2(rect.right() - 24.0, rect.top() + 28.0),
            Align2::RIGHT_CENTER,
            format!("已赛 {} / {} 轮 · 剩余 {} 轮", played_rounds, lg.total_rounds, left_rounds),
            FontId::proportional(15.5),
            Color32::from_rgb(225, 236, 250),
        );
        p.text(
            pos2(rect.right() - 24.0, rect.top() + 58.0),
            Align2::RIGHT_CENTER,
            format!("现实榜首  {} {} · {} 分", leader.code, leader.name_zh, leader_seed.points),
            FontId::proportional(15.0),
            Color32::from_rgb(255, 226, 132),
        );
    }
    draw_bottom_pill(ui, full, "↑↓ 选择联赛   ·   × / Enter 选择俱乐部   ·   ○ / Esc 返回主菜单");
}

/// 俱乐部选择界面：当前联赛全部球队（按现实积分榜排序）。
pub fn draw_league_club_select(ui: &mut egui::Ui, full: Rect, league_idx: usize, cursor: usize) {
    let p = ui.painter();
    let lg = &LEAGUES[league_idx];
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 230));
    p.text(
        pos2(full.center().x, full.top() + 44.0),
        Align2::CENTER_CENTER,
        format!("{} · 选择俱乐部  SELECT CLUB", lg.full_zh),
        FontId::proportional(32.0),
        Color32::from_rgb(255, 220, 74),
    );
    p.text(
        pos2(full.center().x, full.top() + 80.0),
        Align2::CENTER_CENTER,
        format!("2026-27 现实积分榜（截至 2026-12-23）· 接手后从第 {} 轮继续 · {} 轮", lg.first_round, lg.total_rounds - lg.first_round + 1),
        FontId::proportional(15.5),
        Color32::from_rgb(196, 216, 244),
    );

    let cols = 4usize;
    let n = lg.club_count;
    let cw = 286.0;
    let ch = 94.0;
    let gx = 14.0;
    let gy = 10.0;
    let total_w = cols as f32 * cw + (cols - 1) as f32 * gx;
    let x0 = full.center().x - total_w * 0.5;
    let y0 = full.top() + 102.0;

    for club in 0..n {
        let r = club / cols;
        let c = club % cols;
        let rect = Rect::from_min_size(pos2(x0 + c as f32 * (cw + gx), y0 + r as f32 * (ch + gy)), vec2(cw, ch));
        let sel = club == cursor;
        let team = &CLUB_TEAMS[lg.club_offset + club];
        let seed = &CLUB_SEEDS[lg.club_offset + club];
        p.rect_filled(rect, CornerRadius::same(10), if sel { Color32::from_rgba_unmultiplied(24, 92, 200, 240) } else { Color32::from_rgba_unmultiplied(12, 20, 38, 212) });
        p.rect_stroke(
            rect,
            CornerRadius::same(10),
            if sel { Stroke::new(3.0, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.2, Color32::from_rgba_unmultiplied(180, 205, 240, 70)) },
            StrokeKind::Inside,
        );
        // 左侧排名 + 球衣色条
        p.text(pos2(rect.left() + 20.0, rect.top() + 24.0), Align2::CENTER_CENTER, format!("{}", club + 1), FontId::proportional(20.0), Color32::from_rgb(255, 226, 132));
        club_color_bar(p, Rect::from_min_size(pos2(rect.left() + 12.0, rect.top() + 42.0), vec2(18.0, 36.0)), team);
        // 名称与代码
        p.text(pos2(rect.left() + 40.0, rect.top() + 24.0), Align2::LEFT_CENTER, team.name_zh, FontId::proportional(20.0), Color32::WHITE);
        p.text(pos2(rect.right() - 16.0, rect.top() + 24.0), Align2::RIGHT_CENTER, format!("{} ★{}", team.code, team.rating), FontId::proportional(14.5), Color32::from_rgb(255, 224, 130));
        p.text(pos2(rect.left() + 40.0, rect.top() + 48.0), Align2::LEFT_CENTER, team.name_en, FontId::proportional(11.5), Color32::from_rgba_unmultiplied(190, 208, 236, 210));
        // 现实战绩
        p.text(
            pos2(rect.left() + 40.0, rect.top() + 72.0),
            Align2::LEFT_CENTER,
            format!("{}场 {}胜{}平{}负 {}:{} {}分", seed.played, seed.won, seed.drawn, seed.lost, seed.gf, seed.ga, seed.points),
            FontId::proportional(13.0),
            Color32::from_rgb(214, 228, 248),
        );
    }
    draw_bottom_pill(ui, full, "方向键 选择俱乐部   ·   × / Enter 进入联赛   ·   ○ / Esc 返回联赛选择");
}

#[allow(clippy::too_many_arguments)]
fn draw_table_row(p: &egui::Painter, x0: f32, y: f32, width: f32, rank: usize, team: &TeamDef, row: &football_core::league::TableRow, is_player: bool, zone: i8, row_h: f32, pulse: f32, champion: bool) {
    let rect = Rect::from_min_size(pos2(x0, y - row_h * 0.5), vec2(width, row_h - 1.0));
    let bg = if is_player {
        Color32::from_rgba_unmultiplied(26, 92, 190, 225)
    } else if rank % 2 == 0 {
        Color32::from_rgba_unmultiplied(14, 24, 44, 170)
    } else {
        Color32::from_rgba_unmultiplied(10, 18, 34, 150)
    };
    p.rect_filled(rect, CornerRadius::same(4), bg);
    if is_player {
        p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.6, Color32::from_rgb(255, 220, 74)), StrokeKind::Inside);
    }
    // 欧战区 / 降级区左侧色条（赛季结束后随 pulse 呼吸高亮）
    let a = (150.0 + 105.0 * pulse).clamp(0.0, 255.0) as u8;
    let zone_col = match zone {
        1 => Some(Color32::from_rgba_unmultiplied(72, 214, 126, a)),
        -1 => Some(Color32::from_rgba_unmultiplied(240, 86, 86, a)),
        _ => None,
    };
    if let Some(zc) = zone_col {
        p.rect_filled(Rect::from_min_size(pos2(rect.left(), rect.top() + 1.0), vec2(4.0, rect.height() - 2.0)), CornerRadius::same(2), zc);
    }
    if champion {
        let ga = (90.0 + 150.0 * pulse).clamp(0.0, 255.0) as u8;
        p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.8, Color32::from_rgba_unmultiplied(255, 220, 74, ga)), StrokeKind::Inside);
    }
    let base = if is_player { Color32::from_rgb(255, 240, 160) } else { Color32::from_rgb(226, 236, 250) };
    let muted = Color32::from_rgba_unmultiplied(196, 212, 236, 220);
    p.text(pos2(rect.left() + 20.0, y), Align2::CENTER_CENTER, format!("{rank}"), FontId::proportional(13.5), base);
    // 小队徽色块 + 代码 + 中文名
    let badge = Rect::from_min_size(pos2(rect.left() + 38.0, y - 7.0), vec2(5.0, 14.0));
    p.rect_filled(badge, CornerRadius::same(2), kit_color(team.home_kit.primary));
    p.text(pos2(rect.left() + 50.0, y), Align2::LEFT_CENTER, team.code, FontId::proportional(13.5), Color32::from_rgb(174, 212, 255));
    p.text(pos2(rect.left() + 96.0, y), Align2::LEFT_CENTER, team.name_zh, FontId::proportional(14.0), base);
    let cols = [
        (rect.left() + 276.0, format!("{}", row.played)),
        (rect.left() + 314.0, format!("{}", row.won)),
        (rect.left() + 348.0, format!("{}", row.drawn)),
        (rect.left() + 382.0, format!("{}", row.lost)),
        (rect.left() + 420.0, format!("{}", row.gf)),
        (rect.left() + 456.0, format!("{}", row.ga)),
        (rect.left() + 496.0, format!("{:+}", row.goal_diff())),
    ];
    for (cx, txt) in cols {
        p.text(pos2(cx, y), Align2::CENTER_CENTER, txt, FontId::proportional(13.0), muted);
    }
    p.text(pos2(rect.right() - 22.0, y), Align2::CENTER_CENTER, format!("{}", row.points), FontId::proportional(15.0), if is_player { Color32::from_rgb(255, 226, 120) } else { Color32::WHITE });
}

/// 联赛中心：左侧完整积分榜，右侧玩家卡片 + 当前轮次赛程 + 操作菜单。
///
/// 菜单项顺序：进行中 `[开始本轮比赛/本轮轮空, 模拟本轮, 数据榜, 返回主菜单]`；赛季结束 `[数据榜/赛季奖项, 返回主菜单]`。
pub fn draw_league_hub(ui: &mut egui::Ui, full: Rect, st: &LeagueState, cursor: usize, toast: Option<&str>) {
    let p = ui.painter();
    let lg = st.def();
    let finished = st.is_finished();
    let pulse = if finished {
        0.5 + 0.5 * (((ui.input(|i| i.time) as f32) * 3.2).sin() * 0.5 + 0.5)
    } else {
        0.5
    };
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 236));

    // 顶部标题栏
    p.text(
        pos2(full.left() + 26.0, full.top() + 34.0),
        Align2::LEFT_CENTER,
        format!("{} {}  LEAGUE", lg.name_zh, st.season_label()),
        FontId::proportional(28.0),
        Color32::from_rgb(255, 220, 74),
    );
    let sub_line = if st.season_no <= 1 {
        format!("{} · 现实积分榜快照 2026-12-23 · 从第 {} 轮接手", lg.full_zh, lg.first_round)
    } else {
        format!("{} · 第 {} 季（{} 队同级别双循环 · 升降级待二线联赛数据）", lg.full_zh, st.season_no, lg.club_count)
    };
    p.text(
        pos2(full.left() + 26.0, full.top() + 62.0),
        Align2::LEFT_CENTER,
        sub_line,
        FontId::proportional(13.5),
        Color32::from_rgb(186, 206, 234),
    );
    let round_text = if finished {
        format!("赛季结束 · 共 {} 轮", lg.total_rounds)
    } else {
        format!("第 {} / {} 轮", st.round, lg.total_rounds)
    };
    p.text(pos2(full.right() - 26.0, full.top() + 62.0), Align2::RIGHT_CENTER, round_text, FontId::proportional(18.0), Color32::from_rgb(255, 232, 140));

    // ---------- 左侧积分榜 ----------
    let table_x = full.left() + 22.0;
    let table_w = 636.0;
    let order = st.table_order();
    let row_h = ((full.height() - 260.0) / lg.club_count as f32).clamp(21.0, 27.0);
    let header_y = full.top() + 92.0;
    p.text(pos2(table_x + 20.0, header_y), Align2::CENTER_CENTER, "名次", FontId::proportional(12.0), Color32::from_rgb(170, 190, 220));
    p.text(pos2(table_x + 50.0, header_y), Align2::LEFT_CENTER, "球队", FontId::proportional(12.0), Color32::from_rgb(170, 190, 220));
    let headers = [
        (table_x + 276.0, "赛"),
        (table_x + 314.0, "胜"),
        (table_x + 348.0, "平"),
        (table_x + 382.0, "负"),
        (table_x + 420.0, "进"),
        (table_x + 456.0, "失"),
        (table_x + 496.0, "净"),
    ];
    for (x, txt) in headers {
        p.text(pos2(x, header_y), Align2::CENTER_CENTER, txt, FontId::proportional(12.0), Color32::from_rgb(170, 190, 220));
    }
    p.text(pos2(table_x + table_w - 22.0, header_y), Align2::CENTER_CENTER, "分", FontId::proportional(12.0), Color32::from_rgb(170, 190, 220));

    for (rank_idx, &club) in order.iter().enumerate() {
        let rank = rank_idx + 1;
        let y = header_y + 14.0 + rank_idx as f32 * row_h + row_h * 0.5;
        let zone = if rank <= lg.europe as usize {
            1
        } else if rank + lg.relegation as usize > lg.club_count {
            -1
        } else {
            0
        };
        draw_table_row(p, table_x, y, table_w, rank, st.club_def(club), &st.table[club], club == st.player_club, zone, row_h, pulse, finished && rank == 1);
    }
    let legend_y = header_y + 26.0 + lg.club_count as f32 * row_h;
    p.text(pos2(table_x + 8.0, legend_y), Align2::LEFT_CENTER, format!("▎绿色 = 欧冠区（前 {}）", lg.europe), FontId::proportional(12.0), Color32::from_rgb(110, 214, 150));
    p.text(pos2(table_x + 206.0, legend_y), Align2::LEFT_CENTER, format!("▎红色 = 降级区（后 {}）", lg.relegation), FontId::proportional(12.0), Color32::from_rgb(242, 110, 110));
    p.text(pos2(table_x + 420.0, legend_y), Align2::LEFT_CENTER, "▎金色 = 你的球队", FontId::proportional(12.0), Color32::from_rgb(255, 226, 132));

    // ---------- 右侧面板 ----------
    let rx = full.left() + 676.0;
    let rw = full.width() - 676.0 - 22.0;

    // 1) 玩家球队卡片
    let my = st.club_def(st.player_club);
    let card = Rect::from_min_size(pos2(rx, full.top() + 84.0), vec2(rw, 78.0));
    p.rect_filled(card, CornerRadius::same(10), Color32::from_rgba_unmultiplied(12, 24, 46, 235));
    p.rect_stroke(card, CornerRadius::same(10), Stroke::new(1.4, Color32::from_rgba_unmultiplied(255, 220, 74, 150)), StrokeKind::Inside);
    club_color_bar(p, Rect::from_min_size(pos2(card.left() + 14.0, card.top() + 14.0), vec2(16.0, 50.0)), my);
    p.text(pos2(card.left() + 42.0, card.top() + 22.0), Align2::LEFT_CENTER, format!("{} {}", my.code, my.name_zh), FontId::proportional(21.0), Color32::WHITE);
    p.text(
        pos2(card.right() - 16.0, card.top() + 22.0),
        Align2::RIGHT_CENTER,
        format!(
            "{}{} · {} 分 · ★{}",
            if st.season_no <= 1 { "现实第 " } else { "第 " },
            order.iter().position(|&c| c == st.player_club).map(|i| i + 1).unwrap_or(0),
            st.table[st.player_club].points,
            my.rating
        ),
        FontId::proportional(14.5),
        Color32::from_rgb(255, 226, 132),
    );
    let next_line = if finished {
        let champ = st.champion.unwrap_or(st.player_club);
        let ct = st.club_def(champ);
        if champ == st.player_club {
            format!("赛季结束 · 你的球队夺得 {} 冠军！", lg.name_zh)
        } else {
            format!("赛季结束 · 冠军：{} {}（{} 分）", ct.code, ct.name_zh, st.table[champ].points)
        }
    } else if let Some((opp, is_home)) = st.player_next_opponent() {
        let ot = st.club_def(opp);
        let fx = st.player_fixture_index().map(|i| st.fixtures[i]);
        let date = fx.map(|f| date_short(f.date)).unwrap_or("");
        format!("下一场：{} {}（{}）· {}", if is_home { "主场 vs" } else { "客场 @" }, ot.name_zh, ot.code, date)
    } else {
        "本轮无比赛（补赛轮空）".to_string()
    };
    p.text(pos2(card.left() + 42.0, card.top() + 54.0), Align2::LEFT_CENTER, next_line, FontId::proportional(15.0), Color32::from_rgb(204, 224, 250));

    // 2) 当前轮次赛程 / 末轮赛果
    let fx_top = full.top() + 172.0;
    let display_round = if finished { lg.total_rounds } else { st.round };
    let fx_panel = Rect::from_min_size(pos2(rx, fx_top), vec2(rw, 232.0));
    p.rect_filled(fx_panel, CornerRadius::same(10), Color32::from_rgba_unmultiplied(10, 18, 34, 220));
    p.rect_stroke(fx_panel, CornerRadius::same(10), Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 180, 225, 60)), StrokeKind::Inside);
    let fx_title = if finished {
        format!("第 {} 轮 · 最终赛果", display_round)
    } else {
        format!("第 {} 轮 · 本轮对阵", display_round)
    };
    p.text(pos2(fx_panel.left() + 14.0, fx_panel.top() + 16.0), Align2::LEFT_CENTER, fx_title, FontId::proportional(16.0), Color32::from_rgb(255, 224, 120));
    p.text(
        pos2(fx_panel.right() - 14.0, fx_panel.top() + 16.0),
        Align2::RIGHT_CENTER,
        format!("{} 联赛 · 共 {} 场", lg.name_zh, lg.club_count / 2),
        FontId::proportional(12.5),
        Color32::from_rgb(170, 190, 220),
    );
    let fixtures: Vec<&FixtureState> = st.fixtures.iter().filter(|f| f.round == display_round).collect();
    let line_h = ((232.0 - 38.0) / (lg.club_count as f32 / 2.0)).clamp(16.0, 21.0);
    for (i, f) in fixtures.iter().enumerate() {
        let y = fx_panel.top() + 36.0 + i as f32 * line_h + line_h * 0.5;
        let is_mine = !finished && f.is_player_match(st.player_club);
        if is_mine {
            let hl = Rect::from_min_size(pos2(fx_panel.left() + 6.0, y - line_h * 0.5 + 1.0), vec2(fx_panel.width() - 12.0, line_h - 2.0));
            p.rect_filled(hl, CornerRadius::same(4), Color32::from_rgba_unmultiplied(30, 96, 190, 160));
        }
        let ht = st.club_def(f.home as usize);
        let at = st.club_def(f.away as usize);
        let col = if is_mine { Color32::from_rgb(255, 242, 170) } else { Color32::from_rgb(224, 234, 248) };
        let mid_x = fx_panel.left() + fx_panel.width() * 0.5;
        p.text(pos2(mid_x - 50.0, y), Align2::RIGHT_CENTER, format!("{} {}", ht.code, ht.name_zh), FontId::proportional(12.5), col);
        match f.score {
            Some((hg, ag)) => p.text(pos2(mid_x, y), Align2::CENTER_CENTER, format!("{hg}-{ag}"), FontId::proportional(13.5), Color32::WHITE),
            None => p.text(pos2(mid_x, y), Align2::CENTER_CENTER, date_short(f.date), FontId::proportional(10.5), Color32::from_rgba_unmultiplied(184, 204, 234, 210)),
        };
        p.text(pos2(mid_x + 50.0, y), Align2::LEFT_CENTER, format!("{} {}", at.name_zh, at.code), FontId::proportional(12.5), col);
    }

    // 3) 操作菜单
    let menu_top = fx_top + 244.0;
    let team_sub = format!(
        "阵型 {} · {} · 首发/替补/战术",
        st.setup.formation.label(),
        st.setup.style.label_zh()
    );
    let items: Vec<(&str, String)> = if finished {
        let next_start = 2025u32 + st.season_no as u32 + 1;
        let next_label = format!("{next_start}-{:02}", (next_start + 1) % 100);
        vec![
            ("查看数据榜 / 赛季奖项", "射手榜 · 助攻榜 · 金靴 / 助攻王".to_string()),
            ("开启下一赛季", format!("进入 {next_label} · 积分清零，重新生成双循环赛程")),
            ("球队管理", team_sub),
            ("返回主菜单", "进度已自动保存".to_string()),
        ]
    } else if let Some((opp, is_home)) = st.player_next_opponent() {
        let ot = st.club_def(opp);
        vec![
            ("开始本轮比赛", format!("{} {} · KICK OFF →", if is_home { "主场 vs" } else { "客场 @" }, ot.name_zh)),
            ("模拟本轮", format!("CPU 完成第 {} 轮全部 {} 场比赛", st.round, lg.club_count / 2)),
            ("球队管理", team_sub),
            ("数据榜", "射手榜 · 助攻榜".to_string()),
            ("返回主菜单", "进度已自动保存".to_string()),
        ]
    } else {
        vec![
            ("本轮轮空 · 模拟本轮", "你的球队本轮无比赛，直接模拟".to_string()),
            ("模拟本轮", format!("CPU 完成第 {} 轮全部 {} 场比赛", st.round, lg.club_count / 2)),
            ("球队管理", team_sub),
            ("数据榜", "射手榜 · 助攻榜".to_string()),
            ("返回主菜单", "进度已自动保存".to_string()),
        ]
    };
    for (i, (label, sub)) in items.iter().enumerate() {
        let sel = i == cursor;
        let rect = Rect::from_min_size(pos2(rx, menu_top + i as f32 * 42.0), vec2(rw, 38.0));
        let bg = if sel {
            if i == 0 && !finished {
                Color32::from_rgba_unmultiplied(26, 146, 68, 240)
            } else {
                Color32::from_rgba_unmultiplied(24, 92, 200, 232)
            }
        } else {
            Color32::from_rgba_unmultiplied(12, 20, 38, 205)
        };
        p.rect_filled(rect, CornerRadius::same(8), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(8),
            if sel { Stroke::new(2.2, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.0, Color32::from_rgba_unmultiplied(160, 190, 235, 60)) },
            StrokeKind::Inside,
        );
        p.text(pos2(rect.left() + 18.0, rect.center().y), Align2::LEFT_CENTER, *label, FontId::proportional(18.0), if sel { Color32::WHITE } else { Color32::from_rgb(218, 230, 248) });
        p.text(pos2(rect.right() - 16.0, rect.center().y), Align2::RIGHT_CENTER, sub, FontId::proportional(12.5), Color32::from_rgba_unmultiplied(208, 228, 252, 220));
    }

    // 4) 提示 / 上轮结果 toast
    let tip_y = menu_top + items.len() as f32 * 42.0 + 12.0;
    let tip = toast.unwrap_or(if finished {
        "联赛已结束 · 查看数据榜，或开启下一赛季"
    } else {
        "↑↓ 选择操作 · × / Enter / 空格 确认 · ○ / Esc 返回主菜单"
    });
    p.text(pos2(rx + 4.0, tip_y), Align2::LEFT_CENTER, tip, FontId::proportional(13.5), if toast.is_some() { Color32::from_rgb(255, 232, 140) } else { Color32::from_rgba_unmultiplied(190, 210, 240, 220) });

    draw_bottom_pill(ui, full, "联赛模式 · 真实积分榜随每轮结果实时更新");
}

/// 存档槽界面：列出全部存档槽（默认 3 个；`--league-save` 单槽模式下为 1 个）。
///
/// 占用槽：`×/Enter` 读取进入联赛中心，`□`（二次确认）删除存档；
/// 空槽：`×/Enter` 进入联赛选择并在该槽开启新联赛。
pub fn draw_league_slots(
    ui: &mut egui::Ui,
    full: Rect,
    cursor: usize,
    slots: &[Option<LeagueState>],
    note: Option<&str>,
    delete_armed: Option<usize>,
) {
    let p = ui.painter();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 232));
    p.text(
        pos2(full.center().x, full.top() + 54.0),
        Align2::CENTER_CENTER,
        "联赛模式 · 存档槽  LEAGUE SAVE SLOTS",
        FontId::proportional(34.0),
        Color32::from_rgb(255, 220, 74),
    );
    p.text(
        pos2(full.center().x, full.top() + 92.0),
        Align2::CENTER_CENTER,
        "每轮结算后自动存档 · 读取已有联赛，或在空槽开启 2026-27 新联赛",
        FontId::proportional(15.5),
        Color32::from_rgb(196, 216, 244),
    );

    let n = slots.len().max(1);
    let card_w = 880.0;
    let card_h = 132.0;
    let gap = 14.0;
    let y0 = full.top() + 120.0;
    let total_h = n as f32 * card_h + (n as f32 - 1.0) * gap;
    for i in 0..n {
        let sel = i == cursor;
        let armed = sel && delete_armed == Some(i);
        let rect = Rect::from_center_size(
            pos2(full.center().x, y0 + i as f32 * (card_h + gap) + card_h * 0.5),
            vec2(card_w, card_h),
        );
        let bg = if sel {
            Color32::from_rgba_unmultiplied(24, 92, 200, 238)
        } else {
            Color32::from_rgba_unmultiplied(12, 20, 38, 212)
        };
        let border = if armed {
            Stroke::new(3.0, Color32::from_rgb(255, 96, 96))
        } else if sel {
            Stroke::new(3.0, Color32::from_rgb(255, 220, 74))
        } else {
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(180, 205, 240, 70))
        };
        p.rect_filled(rect, CornerRadius::same(12), bg);
        p.rect_stroke(rect, CornerRadius::same(12), border, StrokeKind::Inside);
        p.text(
            pos2(rect.left() + 22.0, rect.top() + 22.0),
            Align2::LEFT_CENTER,
            format!("存档槽 {}", i + 1),
            FontId::proportional(14.0),
            Color32::from_rgb(170, 194, 228),
        );

        match slots.get(i).and_then(|s| s.as_ref()) {
            Some(st) => {
                let lg = st.def();
                let my = st.club_def(st.player_club);
                let finished = st.is_finished();
                p.text(
                    pos2(rect.left() + 22.0, rect.top() + 54.0),
                    Align2::LEFT_CENTER,
                    format!("{} {}", lg.name_zh, st.season_label()),
                    FontId::proportional(26.0),
                    Color32::WHITE,
                );
                if st.season_no > 1 {
                    p.text(
                        pos2(rect.left() + 206.0, rect.top() + 56.0),
                        Align2::LEFT_CENTER,
                        format!("第 {} 季", st.season_no),
                        FontId::proportional(13.0),
                        Color32::from_rgb(190, 214, 245),
                    );
                }
                club_color_bar(p, Rect::from_min_size(pos2(rect.left() + 22.0, rect.top() + 78.0), vec2(16.0, 38.0)), my);
                p.text(
                    pos2(rect.left() + 48.0, rect.top() + 88.0),
                    Align2::LEFT_CENTER,
                    format!("{} {}", my.code, my.name_zh),
                    FontId::proportional(19.0),
                    Color32::from_rgb(255, 240, 170),
                );
                p.text(
                    pos2(rect.left() + 48.0, rect.top() + 110.0),
                    Align2::LEFT_CENTER,
                    my.name_en,
                    FontId::proportional(11.5),
                    Color32::from_rgba_unmultiplied(190, 208, 236, 210),
                );

                let rank = st.player_rank();
                let row = st.table[st.player_club];
                if finished {
                    let champ = st.champion.unwrap_or(st.player_club);
                    let ct = st.club_def(champ);
                    let line1 = if champ == st.player_club {
                        format!("赛季结束 · 你的球队夺得冠军！（{} 分）", st.table[champ].points)
                    } else {
                        format!("赛季结束 · 冠军：{} {}（{} 分）", ct.code, ct.name_zh, st.table[champ].points)
                    };
                    p.text(pos2(rect.right() - 24.0, rect.top() + 44.0), Align2::RIGHT_CENTER, line1, FontId::proportional(16.5), Color32::from_rgb(255, 232, 140));
                    p.text(
                        pos2(rect.right() - 24.0, rect.top() + 74.0),
                        Align2::RIGHT_CENTER,
                        format!("你的球队：第 {} 名 · {} 胜 {} 平 {} 负 · {} 分", rank, row.won, row.drawn, row.lost, row.points),
                        FontId::proportional(13.5),
                        Color32::from_rgb(214, 228, 248),
                    );
                    p.text(
                        pos2(rect.right() - 24.0, rect.top() + 104.0),
                        Align2::RIGHT_CENTER,
                        "× / Enter 查看赛季最终积分榜与数据榜",
                        FontId::proportional(12.0),
                        Color32::from_rgba_unmultiplied(190, 208, 236, 210),
                    );
                } else {
                    let next_txt = if let Some((opp, is_home)) = st.player_next_opponent() {
                        let ot = st.club_def(opp);
                        let date = st.player_fixture_index().map(|k| date_short(st.fixtures[k].date)).unwrap_or("");
                        format!(
                            "下一场：{} {}（{}）· {}",
                            if is_home { "主场 vs" } else { "客场 @" },
                            ot.name_zh,
                            ot.code,
                            date
                        )
                    } else {
                        "本轮轮空（补赛周）".to_string()
                    };
                    p.text(
                        pos2(rect.right() - 24.0, rect.top() + 40.0),
                        Align2::RIGHT_CENTER,
                        format!("第 {} / {} 轮 · 第 {} 名 · {} 分", st.round, lg.total_rounds, rank, row.points),
                        FontId::proportional(16.5),
                        Color32::from_rgb(255, 232, 140),
                    );
                    p.text(pos2(rect.right() - 24.0, rect.top() + 70.0), Align2::RIGHT_CENTER, next_txt, FontId::proportional(13.5), Color32::from_rgb(214, 228, 248));
                    p.text(
                        pos2(rect.right() - 24.0, rect.top() + 102.0),
                        Align2::RIGHT_CENTER,
                        if armed { "再次按 □ 确认删除该存档（不可撤销）" } else { "× / Enter 继续联赛 · □ 删除该存档" },
                        FontId::proportional(12.0),
                        if armed { Color32::from_rgb(255, 160, 150) } else { Color32::from_rgba_unmultiplied(190, 208, 236, 210) },
                    );
                }
            }
            None => {
                if armed {
                    p.text(pos2(rect.center().x, rect.center().y - 10.0), Align2::CENTER_CENTER, "空存档槽", FontId::proportional(22.0), Color32::from_rgb(190, 208, 236));
                } else {
                    p.text(pos2(rect.left() + 22.0, rect.top() + 54.0), Align2::LEFT_CENTER, "空存档槽", FontId::proportional(24.0), Color32::from_rgb(200, 216, 240));
                    p.text(
                        pos2(rect.left() + 22.0, rect.top() + 88.0),
                        Align2::LEFT_CENTER,
                        "尚未保存联赛进度",
                        FontId::proportional(13.0),
                        Color32::from_rgba_unmultiplied(180, 200, 230, 200),
                    );
                    p.text(
                        pos2(rect.right() - 24.0, rect.center().y),
                        Align2::RIGHT_CENTER,
                        "按 × / Enter 在此槽开始新联赛",
                        FontId::proportional(16.0),
                        if sel { Color32::WHITE } else { Color32::from_rgb(214, 228, 248) },
                    );
                }
            }
        }
    }

    let note_y = y0 + total_h + 24.0;
    p.text(
        pos2(full.center().x, note_y),
        Align2::CENTER_CENTER,
        note.unwrap_or("空槽可直接开始新联赛；已有存档的槽位需先删除（□ 二次确认）才能在此槽新建"),
        FontId::proportional(14.0),
        if note.is_some() { Color32::from_rgb(255, 232, 140) } else { Color32::from_rgba_unmultiplied(190, 210, 240, 215) },
    );
    draw_bottom_pill(ui, full, "↑↓ 选择存档槽   ·   × / Enter 读取/新建   ·   □ 删除存档   ·   ○ / Esc 返回主菜单");
}

/// 数据榜界面：射手榜（左）与助攻榜（右），赛季结束后顶部展示赛季奖项。
pub fn draw_league_stats(ui: &mut egui::Ui, full: Rect, st: &LeagueState) {
    let p = ui.painter();
    let lg = st.def();
    let finished = st.is_finished();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 236));
    p.text(
        pos2(full.center().x, full.top() + 46.0),
        Align2::CENTER_CENTER,
        format!("{} {} · 数据榜  PLAYER STATS", lg.name_zh, st.season_label()),
        FontId::proportional(32.0),
        Color32::from_rgb(255, 220, 74),
    );
    let stats_sub = if st.season_no <= 1 {
        "现实射手榜 / 助攻榜种子（截至 2026-12-23） + 本赛季已进行比赛累加（玩家实踢进球按真实进球者记录）".to_string()
    } else {
        format!("第 {} 季射手榜 / 助攻榜：由 CPU 模拟与玩家实踢累加（每粒进球 72% 概率分配助攻）", st.season_no)
    };
    p.text(
        pos2(full.center().x, full.top() + 80.0),
        Align2::CENTER_CENTER,
        stats_sub,
        FontId::proportional(14.0),
        Color32::from_rgb(190, 210, 240),
    );

    let mut top_y = full.top() + 104.0;
    if finished {
        let (boot, playmaker) = st.season_awards();
        let champ = st.champion.unwrap_or(0);
        let ct = st.club_def(champ);
        let mut award = format!("★ 联赛冠军：{} {}（{} 分）", ct.code, ct.name_zh, st.table[champ].points);
        if let Some(b) = boot {
            award.push_str(&format!("   ·   金靴：{}（{} 球）", b.name, b.goals));
        }
        if let Some(a) = playmaker {
            award.push_str(&format!("   ·   助攻王：{}（{} 助）", a.name, a.assists));
        }
        let bar = Rect::from_center_size(pos2(full.center().x, top_y + 12.0), vec2(1040.0, 34.0));
        p.rect_filled(bar, CornerRadius::same(8), Color32::from_rgba_unmultiplied(60, 44, 12, 230));
        p.rect_stroke(bar, CornerRadius::same(8), Stroke::new(1.6, Color32::from_rgb(255, 220, 74)), StrokeKind::Inside);
        p.text(bar.center(), Align2::CENTER_CENTER, award, FontId::proportional(15.0), Color32::from_rgb(255, 238, 170));
        top_y += 44.0;
    }

    let panel_w = 580.0;
    let gap = 24.0;
    let left_x = full.center().x - panel_w - gap * 0.5;
    let right_x = full.center().x + gap * 0.5;
    let panel_h = full.bottom() - 58.0 - top_y;
    let row_h = 27.0;

    // 左：射手榜 top 15
    let l_rect = Rect::from_min_size(pos2(left_x, top_y), vec2(panel_w, panel_h));
    p.rect_filled(l_rect, CornerRadius::same(12), Color32::from_rgba_unmultiplied(10, 18, 34, 225));
    p.rect_stroke(l_rect, CornerRadius::same(12), Stroke::new(1.2, Color32::from_rgba_unmultiplied(150, 180, 225, 70)), StrokeKind::Inside);
    p.text(pos2(l_rect.left() + 20.0, l_rect.top() + 24.0), Align2::LEFT_CENTER, "射手榜  TOP SCORERS", FontId::proportional(20.0), Color32::from_rgb(255, 224, 120));
    p.text(pos2(l_rect.right() - 20.0, l_rect.top() + 24.0), Align2::RIGHT_CENTER, "进球 / 助攻", FontId::proportional(12.5), Color32::from_rgb(170, 190, 220));
    let scorers = st.top_scorers(15);
    if scorers.is_empty() {
        p.text(l_rect.center(), Align2::CENTER_CENTER, "暂无进球数据", FontId::proportional(16.0), Color32::from_rgb(160, 178, 205));
    }
    for (i, r) in scorers.iter().enumerate() {
        let y = l_rect.top() + 56.0 + i as f32 * row_h;
        let team = st.club_def(r.club as usize);
        let is_mine = r.club as usize == st.player_club;
        if is_mine {
            let hl = Rect::from_min_size(pos2(l_rect.left() + 8.0, y - row_h * 0.5 + 1.0), vec2(l_rect.width() - 16.0, row_h - 2.0));
            p.rect_filled(hl, CornerRadius::same(5), Color32::from_rgba_unmultiplied(30, 96, 190, 140));
        }
        let medal = match i {
            0 => Color32::from_rgb(255, 214, 64),
            1 => Color32::from_rgb(206, 220, 238),
            2 => Color32::from_rgb(214, 150, 88),
            _ => Color32::from_rgb(170, 190, 220),
        };
        p.text(pos2(l_rect.left() + 32.0, y), Align2::CENTER_CENTER, format!("{}", i + 1), FontId::proportional(14.5), medal);
        p.text(pos2(l_rect.left() + 56.0, y), Align2::LEFT_CENTER, r.name.as_str(), FontId::proportional(15.0), if is_mine { Color32::from_rgb(255, 242, 170) } else { Color32::WHITE });
        p.text(pos2(l_rect.left() + 350.0, y), Align2::LEFT_CENTER, format!("{} {}", team.code, team.name_zh), FontId::proportional(12.5), Color32::from_rgb(188, 208, 238));
        p.text(pos2(l_rect.right() - 74.0, y), Align2::CENTER_CENTER, format!("{}", r.goals), FontId::proportional(16.5), Color32::from_rgb(255, 226, 120));
        p.text(pos2(l_rect.right() - 28.0, y), Align2::CENTER_CENTER, format!("{}", r.assists), FontId::proportional(13.0), Color32::from_rgb(170, 210, 245));
    }

    // 右：助攻榜 top 12
    let r_rect = Rect::from_min_size(pos2(right_x, top_y), vec2(panel_w, panel_h));
    p.rect_filled(r_rect, CornerRadius::same(12), Color32::from_rgba_unmultiplied(10, 18, 34, 225));
    p.rect_stroke(r_rect, CornerRadius::same(12), Stroke::new(1.2, Color32::from_rgba_unmultiplied(150, 180, 225, 70)), StrokeKind::Inside);
    p.text(pos2(r_rect.left() + 20.0, r_rect.top() + 24.0), Align2::LEFT_CENTER, "助攻榜  TOP ASSISTS", FontId::proportional(20.0), Color32::from_rgb(150, 224, 255));
    p.text(pos2(r_rect.right() - 20.0, r_rect.top() + 24.0), Align2::RIGHT_CENTER, "助攻 / 进球", FontId::proportional(12.5), Color32::from_rgb(170, 190, 220));
    let assists = st.top_assists(12);
    if assists.is_empty() {
        p.text(r_rect.center(), Align2::CENTER_CENTER, "暂无助攻数据", FontId::proportional(16.0), Color32::from_rgb(160, 178, 205));
    }
    for (i, r) in assists.iter().enumerate() {
        let y = r_rect.top() + 56.0 + i as f32 * row_h;
        let team = st.club_def(r.club as usize);
        let is_mine = r.club as usize == st.player_club;
        if is_mine {
            let hl = Rect::from_min_size(pos2(r_rect.left() + 8.0, y - row_h * 0.5 + 1.0), vec2(r_rect.width() - 16.0, row_h - 2.0));
            p.rect_filled(hl, CornerRadius::same(5), Color32::from_rgba_unmultiplied(30, 96, 190, 140));
        }
        let medal = match i {
            0 => Color32::from_rgb(255, 214, 64),
            1 => Color32::from_rgb(206, 220, 238),
            2 => Color32::from_rgb(214, 150, 88),
            _ => Color32::from_rgb(170, 190, 220),
        };
        p.text(pos2(r_rect.left() + 32.0, y), Align2::CENTER_CENTER, format!("{}", i + 1), FontId::proportional(14.5), medal);
        p.text(pos2(r_rect.left() + 56.0, y), Align2::LEFT_CENTER, r.name.as_str(), FontId::proportional(15.0), if is_mine { Color32::from_rgb(255, 242, 170) } else { Color32::WHITE });
        p.text(pos2(r_rect.left() + 350.0, y), Align2::LEFT_CENTER, format!("{} {}", team.code, team.name_zh), FontId::proportional(12.5), Color32::from_rgb(188, 208, 238));
        p.text(pos2(r_rect.right() - 74.0, y), Align2::CENTER_CENTER, format!("{}", r.assists), FontId::proportional(16.5), Color32::from_rgb(150, 224, 255));
        p.text(pos2(r_rect.right() - 28.0, y), Align2::CENTER_CENTER, format!("{}", r.goals), FontId::proportional(13.0), Color32::from_rgb(255, 226, 150));
    }

    draw_bottom_pill(ui, full, "× / ○ / Esc 返回联赛中心");
}

/// 球队管理界面总行数：0=阵型、1=技战术风格、2..13=首发 11 人、13..20=替补 7 人。
pub const TEAM_ROWS: usize = 2 + STARTER_COUNT + BENCH_COUNT;

/// 行号 → 名单下标（阵型/风格控制行为 None）。
pub fn team_row_squad_idx(st: &LeagueState, row: usize) -> Option<u8> {
    if row >= 2 && row < 2 + STARTER_COUNT {
        Some(st.setup.starters[row - 2])
    } else if row >= 2 + STARTER_COUNT && row < TEAM_ROWS {
        Some(st.setup.bench[row - 2 - STARTER_COUNT])
    } else {
        None
    }
}

/// 由阵型锚点推导中文位置名（用于球队管理首发列表）。
fn slot_position_label(form: Formation, slot: usize) -> &'static str {
    let (x, z, role) = form.anchors()[slot];
    match role {
        PlayerRole::Gk => "门将",
        PlayerRole::Def => {
            if z.abs() < 0.15 {
                "中后卫"
            } else if z < 0.0 {
                if x <= -0.62 { "左后卫" } else { "左翼卫" }
            } else if x <= -0.62 {
                "右后卫"
            } else {
                "右翼卫"
            }
        }
        PlayerRole::Mid => {
            if x <= -0.30 && z.abs() <= 0.16 {
                "后腰"
            } else if z < -0.15 {
                "左中场"
            } else if z > 0.15 {
                "右中场"
            } else if x < -0.02 {
                "中场"
            } else {
                "前腰"
            }
        }
        PlayerRole::Wing => {
            if x >= 0.15 {
                if z < 0.0 { "左边锋" } else { "右边锋" }
            } else if z < 0.0 {
                "左前卫"
            } else {
                "右前卫"
            }
        }
        PlayerRole::Fwd => {
            if z < -0.15 {
                "左前锋"
            } else if z > 0.15 {
                "右前锋"
            } else {
                "中锋"
            }
        }
    }
}

#[inline]
fn role_color(role: PlayerRole) -> Color32 {
    match role {
        PlayerRole::Gk => Color32::from_rgb(255, 196, 88),
        PlayerRole::Def => Color32::from_rgb(118, 190, 255),
        PlayerRole::Mid => Color32::from_rgb(128, 226, 170),
        PlayerRole::Wing => Color32::from_rgb(180, 170, 255),
        PlayerRole::Fwd => Color32::from_rgb(255, 130, 120),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_team_row(
    p: &egui::Painter,
    x: f32,
    y: f32,
    w: f32,
    row_h: f32,
    slot_label: &str,
    player: &football_core::teams::PlayerTemplate,
    idx: u8,
    is_cursor: bool,
    is_picked: bool,
) {
    let rect = Rect::from_min_size(pos2(x, y), vec2(w, row_h - 3.0));
    let bg = if is_picked {
        Color32::from_rgba_unmultiplied(22, 108, 70, 245)
    } else if is_cursor {
        Color32::from_rgba_unmultiplied(24, 92, 200, 240)
    } else {
        Color32::from_rgba_unmultiplied(12, 20, 38, 208)
    };
    p.rect_filled(rect, CornerRadius::same(7), bg);
    let border = if is_picked {
        Stroke::new(2.4, Color32::from_rgb(120, 255, 170))
    } else if is_cursor {
        Stroke::new(2.4, Color32::from_rgb(255, 220, 74))
    } else {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(160, 190, 235, 52))
    };
    p.rect_stroke(rect, CornerRadius::same(7), border, StrokeKind::Inside);

    // 位置名
    p.text(
        pos2(rect.left() + 10.0, rect.center().y),
        Align2::LEFT_CENTER,
        slot_label,
        FontId::proportional(12.5),
        Color32::from_rgb(180, 205, 240),
    );
    // 号码
    p.text(
        pos2(rect.left() + 82.0, rect.center().y),
        Align2::RIGHT_CENTER,
        format!("#{}", player.number),
        FontId::proportional(12.5),
        Color32::from_rgb(255, 226, 132),
    );
    // 姓名
    p.text(
        pos2(rect.left() + 96.0, rect.center().y),
        Align2::LEFT_CENTER,
        player.name,
        FontId::proportional(14.5),
        if is_picked || is_cursor { Color32::WHITE } else { Color32::from_rgb(232, 240, 252) },
    );
    // 自然位置标签
    let rc = role_color(player.role);
    let role_rect = Rect::from_min_size(pos2(rect.right() - 128.0, rect.center().y - 8.0), vec2(26.0, 16.0));
    p.rect_filled(role_rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(rc.r() / 3, rc.g() / 3, rc.b() / 3, 220));
    p.text(role_rect.center(), Align2::CENTER_CENTER, player.role.short_label_zh(), FontId::proportional(11.0), rc);
    // 综合
    p.text(
        pos2(rect.right() - 16.0, rect.center().y),
        Align2::RIGHT_CENTER,
        format!("★{}", player.overall_rating()),
        FontId::proportional(14.0),
        if is_picked { Color32::from_rgb(190, 255, 210) } else { Color32::from_rgb(255, 234, 150) },
    );
    if is_picked {
        p.text(
            pos2(rect.right() - 140.0, rect.center().y),
            Align2::RIGHT_CENTER,
            "已选",
            FontId::proportional(11.5),
            Color32::from_rgb(150, 255, 190),
        );
    }
    let _ = idx;
}

/// 球队管理界面：阵型 / 技战术风格切换 + 首发 11 / 替补 7 列表与换人。
///
/// `cursor`: 0=阵型，1=风格，2..13=首发槽位 0..11，13..20=替补槽位 0..7；`pick`: 已选中待交换的名单下标。
pub fn draw_league_team(
    ui: &mut egui::Ui,
    full: Rect,
    st: &LeagueState,
    cursor: usize,
    pick: Option<u8>,
) {
    let p = ui.painter();
    let lg = st.def();
    let def = st.club_def(st.player_club);
    let setup = &st.setup;
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 238));

    // 顶部标题
    p.text(
        pos2(full.left() + 24.0, full.top() + 32.0),
        Align2::LEFT_CENTER,
        format!("{} {} · 球队管理  TEAM MANAGEMENT", lg.name_zh, st.season_label()),
        FontId::proportional(27.0),
        Color32::from_rgb(255, 220, 74),
    );
    p.text(
        pos2(full.left() + 24.0, full.top() + 58.0),
        Align2::LEFT_CENTER,
        format!(
            "{} {}（{}）· 阵型 / 首发 / 替补 / 技战术风格即时生效并自动保存（实踢与模拟共用）",
            def.code, def.name_zh, def.name_en
        ),
        FontId::proportional(13.0),
        Color32::from_rgb(190, 210, 238),
    );

    // 控制区：左阵型 / 右风格
    let margin = 22.0;
    let gap = 14.0;
    let col_w = (full.width() - margin * 2.0 - gap) * 0.5;
    let ctrl_y = full.top() + 82.0;
    let ctrl_h = 72.0;
    let left_ctrl = Rect::from_min_size(pos2(full.left() + margin, ctrl_y), vec2(col_w, ctrl_h));
    let right_ctrl = Rect::from_min_size(pos2(left_ctrl.right() + gap, ctrl_y), vec2(col_w, ctrl_h));
    for (i, rect) in [left_ctrl, right_ctrl].into_iter().enumerate() {
        let sel = cursor == i;
        p.rect_filled(
            rect,
            CornerRadius::same(10),
            if sel { Color32::from_rgba_unmultiplied(24, 92, 200, 238) } else { Color32::from_rgba_unmultiplied(12, 20, 38, 214) },
        );
        p.rect_stroke(
            rect,
            CornerRadius::same(10),
            if sel { Stroke::new(2.4, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.0, Color32::from_rgba_unmultiplied(160, 190, 235, 60)) },
            StrokeKind::Inside,
        );
    }
    // 阵型卡
    p.text(pos2(left_ctrl.left() + 18.0, left_ctrl.top() + 17.0), Align2::LEFT_CENTER, "阵型  FORMATION", FontId::proportional(12.0), Color32::from_rgb(170, 194, 228));
    p.text(
        pos2(left_ctrl.left() + 18.0, left_ctrl.top() + 42.0),
        Align2::LEFT_CENTER,
        setup.formation.label(),
        FontId::proportional(25.0),
        Color32::WHITE,
    );
    p.text(
        pos2(left_ctrl.left() + 118.0, left_ctrl.top() + 44.0),
        Align2::LEFT_CENTER,
        if setup.formation == def.default_formation {
            format!("俱乐部默认 {}", def.default_formation.label())
        } else {
            format!("默认 {}", def.default_formation.label())
        },
        FontId::proportional(12.0),
        Color32::from_rgb(190, 214, 244),
    );
    p.text(
        pos2(left_ctrl.right() - 18.0, left_ctrl.center().y),
        Align2::RIGHT_CENTER,
        "←   →",
        FontId::proportional(19.0),
        if cursor == 0 { Color32::from_rgb(255, 232, 140) } else { Color32::from_rgba_unmultiplied(180, 200, 230, 160) },
    );
    p.text(
        pos2(left_ctrl.left() + 18.0, left_ctrl.bottom() - 13.0),
        Align2::LEFT_CENTER,
        "换阵型会自动按位置重排首发（门将固定 0 号位），首发集合不变",
        FontId::proportional(11.0),
        Color32::from_rgba_unmultiplied(180, 202, 232, 205),
    );

    // 风格卡
    p.text(pos2(right_ctrl.left() + 18.0, right_ctrl.top() + 16.0), Align2::LEFT_CENTER, "技战术风格  TACTICS", FontId::proportional(12.0), Color32::from_rgb(170, 194, 228));
    p.text(
        pos2(right_ctrl.left() + 18.0, right_ctrl.top() + 40.0),
        Align2::LEFT_CENTER,
        setup.style.label_zh(),
        FontId::proportional(23.0),
        Color32::WHITE,
    );
    let (mentality, sliders) = setup.style.tactics();
    p.text(
        pos2(right_ctrl.right() - 74.0, right_ctrl.top() + 17.0),
        Align2::RIGHT_CENTER,
        format!("心态 {} · 防线 {:.0} 压迫 {:.0} 宽度 {:.0} 冒险 {:.0}",
            mentality.label_zh(), sliders.def_line * 100.0, sliders.press_intensity * 100.0,
            sliders.attack_width * 100.0, sliders.pass_risk * 100.0),
        FontId::proportional(10.5),
        Color32::from_rgb(255, 226, 150),
    );
    p.text(
        pos2(right_ctrl.left() + 18.0, right_ctrl.bottom() - 14.0),
        Align2::LEFT_CENTER,
        setup.style.desc_zh(),
        FontId::proportional(11.0),
        Color32::from_rgba_unmultiplied(180, 202, 232, 205),
    );
    p.text(
        pos2(right_ctrl.right() - 18.0, right_ctrl.center().y),
        Align2::RIGHT_CENTER,
        "←   →",
        FontId::proportional(19.0),
        if cursor == 1 { Color32::from_rgb(255, 232, 140) } else { Color32::from_rgba_unmultiplied(180, 200, 230, 160) },
    );

    // 列表区
    let list_top = ctrl_y + ctrl_h + 14.0;
    let row_h = 35.0;
    let header_y = list_top + 10.0;
    let rows_y = list_top + 26.0;

    // 左：首发 11
    p.text(pos2(full.left() + margin + 4.0, header_y), Align2::LEFT_CENTER, "首发 11  STARTERS", FontId::proportional(16.0), Color32::from_rgb(255, 224, 120));
    p.text(pos2(full.left() + margin + col_w - 4.0, header_y), Align2::RIGHT_CENTER, "位置 · 号码 · 姓名 · 自然位置 · ★综合", FontId::proportional(11.0), Color32::from_rgb(168, 190, 222));
    for slot in 0..STARTER_COUNT {
        let idx = setup.starters[slot];
        let player = squad_player(def, idx);
        let row = 2 + slot;
        let y = rows_y + slot as f32 * row_h;
        draw_team_row(
            p,
            full.left() + margin,
            y,
            col_w,
            row_h,
            slot_position_label(setup.formation, slot),
            player,
            idx,
            cursor == row,
            pick == Some(idx),
        );
    }

    // 右：替补 7
    let rx = full.left() + margin + col_w + gap;
    p.text(pos2(rx + 4.0, header_y), Align2::LEFT_CENTER, "替补 7  BENCH", FontId::proportional(16.0), Color32::from_rgb(150, 224, 255));
    p.text(pos2(rx + col_w - 4.0, header_y), Align2::RIGHT_CENTER, "选人后可互换：首发 ↔ 替补 / 同区换位", FontId::proportional(11.0), Color32::from_rgb(168, 190, 222));
    for slot in 0..BENCH_COUNT {
        let idx = setup.bench[slot];
        let player = squad_player(def, idx);
        let row = 2 + STARTER_COUNT + slot;
        let y = rows_y + slot as f32 * row_h;
        draw_team_row(
            p,
            rx,
            y,
            col_w,
            row_h,
            "替补席",
            player,
            idx,
            cursor == row,
            pick == Some(idx),
        );
    }

    // 右下：首发战力摘要卡片
    let summary_y = rows_y + BENCH_COUNT as f32 * row_h + 12.0;
    let summary_h = full.bottom() - 56.0 - summary_y;
    if summary_h > 60.0 {
        let card = Rect::from_min_size(pos2(rx, summary_y), vec2(col_w, summary_h.min(136.0)));
        p.rect_filled(card, CornerRadius::same(10), Color32::from_rgba_unmultiplied(10, 18, 34, 222));
        p.rect_stroke(card, CornerRadius::same(10), Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 180, 225, 66)), StrokeKind::Inside);
        let (atk, dfs) = setup.effective_ratings(def);
        p.text(pos2(card.left() + 16.0, card.top() + 20.0), Align2::LEFT_CENTER, "首发战力（模拟 xG 换算）", FontId::proportional(14.5), Color32::from_rgb(255, 224, 130));
        p.text(
            pos2(card.left() + 16.0, card.top() + 52.0),
            Align2::LEFT_CENTER,
            format!("进攻 {:.0}", atk),
            FontId::proportional(22.0),
            Color32::from_rgb(255, 170, 120),
        );
        p.text(
            pos2(card.left() + 148.0, card.top() + 52.0),
            Align2::LEFT_CENTER,
            format!("防守 {:.0}", dfs),
            FontId::proportional(22.0),
            Color32::from_rgb(130, 206, 255),
        );
        p.text(
            pos2(card.left() + 284.0, card.top() + 50.0),
            Align2::LEFT_CENTER,
            format!("现实种子 攻 {} / 防 {}", def.attack, def.defense),
            FontId::proportional(12.0),
            Color32::from_rgb(182, 204, 236),
        );
        // 名单信息行
        let starters_avg: f32 = setup.starters.iter().map(|&i| squad_player(def, i).overall_rating() as f32).sum::<f32>() / 11.0;
        let bench_avg: f32 = setup.bench.iter().map(|&i| squad_player(def, i).overall_rating() as f32).sum::<f32>() / 7.0;
        p.text(
            pos2(card.left() + 16.0, card.top() + 84.0),
            Align2::LEFT_CENTER,
            format!("首发平均 ★{starters_avg:.1} · 替补平均 ★{bench_avg:.1} · 18 人名单 {} 人可用", SQUAD_SIZE),
            FontId::proportional(12.5),
            Color32::from_rgb(196, 216, 246),
        );
        let style_note = match setup.style {
            TeamStyle::Balanced => "均衡：无模拟修正",
            TeamStyle::Possession => "传控：模拟进攻 ×1.03 / 防守 ×0.99",
            TeamStyle::HighPress => "高压逼抢：模拟进攻 ×1.055 / 防守 ×0.955",
            TeamStyle::Counter => "防守反击：模拟进攻 ×0.975 / 防守 ×1.07",
        };
        p.text(
            pos2(card.left() + 16.0, card.top() + 108.0),
            Align2::LEFT_CENTER,
            style_note,
            FontId::proportional(12.0),
            Color32::from_rgb(255, 226, 150),
        );
    }

    // 底部提示
    let pill = if let Some(pick_idx) = pick {
        let name = squad_player(def, pick_idx).name;
        format!("已选中 {name}（#{num}） · 移动到目标球员按 × / Enter 交换 · ○ / Esc 取消选择",
            num = squad_player(def, pick_idx).number)
    } else {
        "↑↓ 选择行 · ←→ 切换阵型/风格 · × / Enter 选中/交换球员 · ○ / Esc 返回联赛中心".to_string()
    };
    draw_bottom_pill(ui, full, &pill);
}
