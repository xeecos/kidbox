//! 五大联赛模式界面：联赛选择（英超/西甲/意甲/德甲/法甲）、俱乐部选择、联赛中心
//! （真实积分榜 + 当前轮次赛程 + 开始比赛/模拟本轮操作菜单）。

use crate::hud::draw_bottom_pill;
use eframe::egui::{self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Rect, Stroke, StrokeKind};
use football_core::league::{FixtureState, LeagueState};
use football_core::league_data::{CLUB_SEEDS, CLUB_TEAMS, LEAGUES};
use football_core::teams::TeamDef;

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

fn draw_table_row(p: &egui::Painter, x0: f32, y: f32, width: f32, rank: usize, team: &TeamDef, row: &football_core::league::TableRow, is_player: bool, zone: i8, row_h: f32) {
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
    // 欧战区 / 降级区左侧色条
    let zone_col = match zone {
        1 => Some(Color32::from_rgb(72, 214, 126)),
        -1 => Some(Color32::from_rgb(240, 86, 86)),
        _ => None,
    };
    if let Some(zc) = zone_col {
        p.rect_filled(Rect::from_min_size(pos2(rect.left(), rect.top() + 1.0), vec2(4.0, rect.height() - 2.0)), CornerRadius::same(2), zc);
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
/// `cursor` 为操作菜单高亮项（0=开始/模拟本轮，1=模拟本轮，2=返回主菜单；赛季结束后仅 1 项=返回主菜单）。
pub fn draw_league_hub(ui: &mut egui::Ui, full: Rect, st: &LeagueState, cursor: usize, toast: Option<&str>) {
    let p = ui.painter();
    let lg = st.def();
    let finished = st.is_finished();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 236));

    // 顶部标题栏
    p.text(
        pos2(full.left() + 26.0, full.top() + 34.0),
        Align2::LEFT_CENTER,
        format!("{} 2026-27  LEAGUE", lg.name_zh),
        FontId::proportional(28.0),
        Color32::from_rgb(255, 220, 74),
    );
    p.text(
        pos2(full.left() + 26.0, full.top() + 62.0),
        Align2::LEFT_CENTER,
        format!("{} · 现实积分榜快照 2026-12-23 · 从第 {} 轮接手", lg.full_zh, lg.first_round),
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
        draw_table_row(p, table_x, y, table_w, rank, st.club_def(club), &st.table[club], club == st.player_club, zone, row_h);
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
        format!("现实第 {} · {} 分 · ★{}", order.iter().position(|&c| c == st.player_club).map(|i| i + 1).unwrap_or(0), st.table[st.player_club].points, my.rating),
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
        let date = fx.map(|f| f.date.get(5..).unwrap_or(f.date)).unwrap_or("");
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
            None => p.text(pos2(mid_x, y), Align2::CENTER_CENTER, f.date.get(5..).unwrap_or(f.date), FontId::proportional(10.5), Color32::from_rgba_unmultiplied(184, 204, 234, 210)),
        };
        p.text(pos2(mid_x + 50.0, y), Align2::LEFT_CENTER, format!("{} {}", at.name_zh, at.code), FontId::proportional(12.5), col);
    }

    // 3) 操作菜单
    let menu_top = fx_top + 244.0;
    let items: Vec<(&str, String)> = if finished {
        vec![("返回主菜单", "BACK TO TITLE".to_string())]
    } else if let Some((opp, is_home)) = st.player_next_opponent() {
        let ot = st.club_def(opp);
        vec![
            ("开始本轮比赛", format!("{} {} · KICK OFF ▶", if is_home { "主场 vs" } else { "客场 @" }, ot.name_zh)),
            ("模拟本轮", format!("CPU 完成第 {} 轮全部 {} 场比赛", st.round, lg.club_count / 2)),
            ("返回主菜单", "进度已自动保存".to_string()),
        ]
    } else {
        vec![
            ("本轮轮空 · 模拟本轮", "你的球队本轮无比赛，直接模拟".to_string()),
            ("模拟本轮", format!("CPU 完成第 {} 轮全部 {} 场比赛", st.round, lg.club_count / 2)),
            ("返回主菜单", "进度已自动保存".to_string()),
        ]
    };
    for (i, (label, sub)) in items.iter().enumerate() {
        let sel = i == cursor;
        let rect = Rect::from_min_size(pos2(rx, menu_top + i as f32 * 46.0), vec2(rw, 42.0));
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
    let tip_y = menu_top + items.len() as f32 * 46.0 + 16.0;
    let tip = toast.unwrap_or(if finished {
        "联赛已结束 · 按 × / Enter 返回主菜单"
    } else {
        "↑↓ 选择操作 · × / Enter / 空格 确认 · ○ / Esc 返回主菜单"
    });
    p.text(pos2(rx + 4.0, tip_y), Align2::LEFT_CENTER, tip, FontId::proportional(13.5), if toast.is_some() { Color32::from_rgb(255, 232, 140) } else { Color32::from_rgba_unmultiplied(190, 210, 240, 220) });

    draw_bottom_pill(ui, full, "联赛模式 · 真实积分榜随每轮结果实时更新");
}

/// 联赛存档继续界面：显示自动存档的联赛/俱乐部/轮次/排名，二选一「继续上次联赛 / 开始新联赛」。
pub fn draw_league_resume(ui: &mut egui::Ui, full: Rect, cursor: usize, saved: &LeagueState) {
    let p = ui.painter();
    let lg = saved.def();
    let finished = saved.is_finished();
    p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 10, 22, 232));
    p.text(
        pos2(full.center().x, full.top() + 58.0),
        Align2::CENTER_CENTER,
        "联赛模式 · 继续存档  LEAGUE SAVE",
        FontId::proportional(34.0),
        Color32::from_rgb(255, 220, 74),
    );
    p.text(
        pos2(full.center().x, full.top() + 96.0),
        Align2::CENTER_CENTER,
        format!("检测到 2026-27 赛季自动存档 · {} · 每轮结算后自动保存", lg.full_zh),
        FontId::proportional(16.0),
        Color32::from_rgb(196, 216, 244),
    );

    let card = Rect::from_center_size(pos2(full.center().x, full.top() + 282.0), vec2(840.0, 262.0));
    p.rect_filled(card, CornerRadius::same(14), Color32::from_rgba_unmultiplied(12, 22, 42, 236));
    p.rect_stroke(
        card,
        CornerRadius::same(14),
        Stroke::new(1.8, Color32::from_rgba_unmultiplied(255, 220, 74, 170)),
        StrokeKind::Inside,
    );

    // 左侧：联赛 + 俱乐部
    let my = saved.club_def(saved.player_club);
    club_color_bar(p, Rect::from_min_size(pos2(card.left() + 28.0, card.top() + 30.0), vec2(20.0, 86.0)), my);
    p.text(pos2(card.left() + 64.0, card.top() + 50.0), Align2::LEFT_CENTER, format!("{} 2026-27", lg.name_zh), FontId::proportional(30.0), Color32::from_rgb(255, 220, 74));
    p.text(pos2(card.left() + 64.0, card.top() + 82.0), Align2::LEFT_CENTER, format!("{} · {}", lg.full_zh, lg.name_en), FontId::proportional(13.5), Color32::from_rgb(190, 208, 236));
    p.text(pos2(card.left() + 64.0, card.top() + 116.0), Align2::LEFT_CENTER, format!("{}  {}", my.code, my.name_zh), FontId::proportional(22.0), Color32::WHITE);
    p.text(pos2(card.left() + 28.0, card.top() + 160.0), Align2::LEFT_CENTER, format!("★{}  ·  {} 风", my.rating, football_ai_runtime::team_style(saved.player_team_id()).label_zh()), FontId::proportional(15.0), Color32::from_rgb(255, 226, 132));
    // 分隔线
    p.line_segment(
        [pos2(card.left() + 400.0, card.top() + 28.0), pos2(card.left() + 400.0, card.bottom() - 28.0)],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 180, 225, 70)),
    );

    // 右侧：进度信息
    let lx = card.left() + 428.0;
    let vx = card.left() + 540.0;
    let rank = saved.player_rank();
    let row = saved.table[saved.player_club];
    let lines: Vec<(&str, String, Color32)> = if finished {
        let champ = saved.champion.unwrap_or(saved.player_club);
        let ct = saved.club_def(champ);
        let champ_txt = if champ == saved.player_club {
            format!("你的球队夺冠！（{} 分）", saved.table[champ].points)
        } else {
            format!("{} {}（{} 分）", ct.code, ct.name_zh, saved.table[champ].points)
        };
        vec![
            ("赛季进度", format!("已结束 · 共 {} 轮", lg.total_rounds), Color32::from_rgb(225, 236, 250)),
            ("最终排名", format!("第 {} 名 · {} 赛 {} 分", rank, row.played, row.points), Color32::from_rgb(255, 232, 140)),
            ("联赛冠军", champ_txt, Color32::from_rgb(255, 220, 96)),
            ("赛果记录", format!("{} 胜 {} 平 {} 负 · 进 {} 失 {}", row.won, row.drawn, row.lost, row.gf, row.ga), Color32::from_rgb(200, 220, 246)),
        ]
    } else {
        let next_txt = if let Some((opp, is_home)) = saved.player_next_opponent() {
            let ot = saved.club_def(opp);
            let date = saved.player_fixture_index().map(|i| saved.fixtures[i].date.get(5..).unwrap_or(saved.fixtures[i].date)).unwrap_or("");
            format!("{} {}（{}）· {}", if is_home { "主场 vs" } else { "客场 @" }, ot.name_zh, ot.code, date)
        } else {
            "本轮无比赛（补赛轮空）".to_string()
        };
        let left = lg.total_rounds.saturating_sub(saved.round) + 1;
        vec![
            ("当前进度", format!("第 {} / {} 轮 · 剩余 {} 轮", saved.round, lg.total_rounds, left), Color32::from_rgb(225, 236, 250)),
            ("你的排名", format!("第 {} 名 · {} 赛 {} 分", rank, row.played, row.points), Color32::from_rgb(255, 232, 140)),
            ("下一场", next_txt, Color32::from_rgb(255, 240, 180)),
            ("战绩", format!("{} 胜 {} 平 {} 负 · 进 {} 失 {}", row.won, row.drawn, row.lost, row.gf, row.ga), Color32::from_rgb(200, 220, 246)),
        ]
    };
    for (i, (label, val, col)) in lines.iter().enumerate() {
        let y = card.top() + 46.0 + i as f32 * 42.0;
        p.text(pos2(lx, y), Align2::LEFT_CENTER, *label, FontId::proportional(15.0), Color32::from_rgb(170, 192, 224));
        p.text(pos2(vx, y), Align2::LEFT_CENTER, val, FontId::proportional(17.0), *col);
    }

    // 操作按钮
    let items: [(&str, String); 2] = if finished {
        [
            ("继续上次联赛", "查看赛季最终积分榜与赛果".to_string()),
            ("开始新联赛（覆盖当前存档）", "重新选择联赛与俱乐部，旧存档将被覆盖".to_string()),
        ]
    } else {
        let sub = match saved.player_next_opponent() {
            Some((opp, is_home)) => format!("第 {} 轮 · {} {}（{}）", saved.round, if is_home { "主场 vs" } else { "客场 @" }, saved.club_def(opp).name_zh, saved.club_def(opp).code),
            None => format!("第 {} 轮 · 本轮轮空", saved.round),
        };
        [
            ("继续上次联赛", sub),
            ("开始新联赛（覆盖当前存档）", "重新选择联赛与俱乐部，旧存档将被覆盖".to_string()),
        ]
    };
    let btn_w = 620.0;
    let y0 = card.bottom() + 28.0;
    for (i, (label, sub)) in items.iter().enumerate() {
        let sel = i == cursor;
        let rect = Rect::from_center_size(pos2(full.center().x, y0 + i as f32 * 58.0), vec2(btn_w, 48.0));
        let bg = if sel {
            if i == 0 { Color32::from_rgba_unmultiplied(26, 146, 68, 240) } else { Color32::from_rgba_unmultiplied(24, 92, 200, 232) }
        } else {
            Color32::from_rgba_unmultiplied(12, 20, 38, 210)
        };
        p.rect_filled(rect, CornerRadius::same(10), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(10),
            if sel { Stroke::new(2.4, Color32::from_rgb(255, 220, 74)) } else { Stroke::new(1.0, Color32::from_rgba_unmultiplied(160, 190, 235, 65)) },
            StrokeKind::Inside,
        );
        p.text(pos2(rect.left() + 22.0, rect.center().y), Align2::LEFT_CENTER, *label, FontId::proportional(20.0), if sel { Color32::WHITE } else { Color32::from_rgb(220, 232, 248) });
        p.text(pos2(rect.right() - 20.0, rect.center().y), Align2::RIGHT_CENTER, sub, FontId::proportional(12.5), Color32::from_rgba_unmultiplied(210, 228, 252, 225));
    }
    draw_bottom_pill(ui, full, "↑↓ 选择   ·   × / Enter 确认   ·   ○ / Esc 返回主菜单");
}
