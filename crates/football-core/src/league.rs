//! 五大联赛模式核心引擎：现实积分榜种子 + 2026-27 真实剩余赛程 + 轮次推进 + CPU 比赛模拟。
//!
//! 设计要点：
//! - 开局积分榜直接采用现实快照（`CLUB_SEEDS`，截至 2026-12-23），玩家从真实下一轮接手；
//! - 剩余赛程来自 `openfootball/football.json` 的 2026-27 真实赛程（按真实轮次与日期）；
//! - 玩家亲自踢的比赛调用 `record_player_result` 录入真实比分，同轮其余比赛由 `simulate_fixture` 模拟；
//! - 「模拟本轮」调用 `simulate_round` 由 CPU 完成整轮（含玩家所在球队）；
//! - 所有模拟只依赖传入的 `seed` 与当前状态，完全确定、可复现。

use crate::league_data::{
    ClubSeed, FixtureDef, LeagueDef, CLUB_SEEDS, CLUB_TEAMS, CLUB_TEAM_BASE, LEAGUES,
};
use crate::math::Rng;
use crate::teams::{team_def, TeamDef};

/// 联赛内一家俱乐部在全局球队编号中的编号（可直接写入 `MatchConfig::home_team/away_team`）。
#[inline]
pub fn club_team_id(league: usize, club: usize) -> usize {
    let def = &LEAGUES[league];
    CLUB_TEAM_BASE + def.club_offset + (club % def.club_count)
}

/// 现实积分榜种子（按联赛内下标）。
#[inline]
pub fn club_seed(league: usize, club: usize) -> &'static ClubSeed {
    let def = &LEAGUES[league];
    &CLUB_SEEDS[def.club_offset + club % def.club_count]
}

/// 已完赛/进行中的积分榜一行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableRow {
    pub played: u16,
    pub won: u16,
    pub drawn: u16,
    pub lost: u16,
    pub gf: u16,
    pub ga: u16,
    pub points: u16,
}

impl TableRow {
    fn from_seed(s: &ClubSeed) -> Self {
        Self {
            played: s.played,
            won: s.won,
            drawn: s.drawn,
            lost: s.lost,
            gf: s.gf,
            ga: s.ga,
            points: s.points,
        }
    }

    #[inline]
    pub fn goal_diff(&self) -> i16 {
        self.gf as i16 - self.ga as i16
    }

    fn add_result(&mut self, scored: u8, conceded: u8) {
        self.played += 1;
        self.gf += scored as u16;
        self.ga += conceded as u16;
        if scored > conceded {
            self.won += 1;
            self.points += 3;
        } else if scored == conceded {
            self.drawn += 1;
            self.points += 1;
        } else {
            self.lost += 1;
        }
    }
}

/// 剩余赛程中的一场比赛；`score` 为 `(主队进球, 客队进球)`，None 表示尚未进行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixtureState {
    pub round: u16,
    pub home: u8,
    pub away: u8,
    pub date: &'static str,
    pub score: Option<(u8, u8)>,
}

impl FixtureState {
    pub fn is_player_match(&self, player_club: usize) -> bool {
        self.home as usize == player_club || self.away as usize == player_club
    }

    /// 从玩家视角返回 `(对手俱乐部下标, 玩家是否主场)`。
    pub fn from_player_view(&self, player_club: usize) -> Option<(usize, bool)> {
        if self.home as usize == player_club {
            Some((self.away as usize, true))
        } else if self.away as usize == player_club {
            Some((self.home as usize, false))
        } else {
            None
        }
    }
}

/// 联赛存档魔数与版本（文本格式，零外部依赖）。
pub const LEAGUE_SAVE_MAGIC: &str = "KBSL1";

/// 一次完整赛季的联赛状态（不可变元数据来自 `LEAGUES`，可变状态集中在这里）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeagueState {
    pub league: usize,
    pub player_club: usize,
    /// 即将进行的真实轮次（1-based）；赛季结束后为 `total_rounds + 1`。
    pub round: u16,
    /// 按俱乐部下标索引的积分榜。
    pub table: Vec<TableRow>,
    /// 接手后的全部剩余赛程（已模拟的比赛保留比分）。
    pub fixtures: Vec<FixtureState>,
    /// 赛季结束后的冠军俱乐部下标。
    pub champion: Option<usize>,
}

impl LeagueState {
    /// 用现实积分榜种子与真实剩余赛程创建联赛；玩家从 `first_round` 开始接手。
    pub fn new(league: usize, player_club: usize) -> Self {
        let def = &LEAGUES[league];
        let player_club = player_club % def.club_count;
        let table = (0..def.club_count)
            .map(|c| TableRow::from_seed(club_seed(league, c)))
            .collect();
        let fixtures = def.fixtures.iter().map(fixture_from_def).collect();
        Self {
            league,
            player_club,
            round: def.first_round,
            table,
            fixtures,
            champion: None,
        }
    }

    #[inline]
    pub fn def(&self) -> &'static LeagueDef {
        &LEAGUES[self.league]
    }

    #[inline]
    pub fn club_count(&self) -> usize {
        self.def().club_count
    }

    /// 联赛内俱乐部的 `TeamDef`。
    #[inline]
    pub fn club_def(&self, club: usize) -> &'static TeamDef {
        &CLUB_TEAMS[self.def().club_offset + club]
    }

    /// 联赛内俱乐部的全局球队编号（传给 `MatchConfig`）。
    #[inline]
    pub fn club_team_id(&self, club: usize) -> usize {
        club_team_id(self.league, club)
    }

    #[inline]
    pub fn player_team_id(&self) -> usize {
        self.club_team_id(self.player_club)
    }

    /// 按 积分 → 净胜球 → 进球 降序排列的俱乐部下标；同分同净胜球同进球按俱乐部下标稳定排序。
    pub fn table_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.club_count()).collect();
        order.sort_by(|&a, &b| {
            let ra = &self.table[a];
            let rb = &self.table[b];
            rb.points
                .cmp(&ra.points)
                .then_with(|| rb.goal_diff().cmp(&ra.goal_diff()))
                .then_with(|| rb.gf.cmp(&ra.gf))
                .then_with(|| a.cmp(&b))
        });
        order
    }

    /// 玩家当前排名（1-based）。
    pub fn player_rank(&self) -> usize {
        self.table_order()
            .iter()
            .position(|&c| c == self.player_club)
            .map(|p| p + 1)
            .unwrap_or(self.club_count())
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.champion.is_some()
    }

    /// 当前轮次的比赛在 `fixtures` 中的下标列表。
    pub fn current_round_indices(&self) -> Vec<usize> {
        if self.is_finished() {
            return Vec::new();
        }
        self.round_indices(self.round)
    }

    /// 指定轮次的比赛在 `fixtures` 中的下标列表。
    pub fn round_indices(&self, round: u16) -> Vec<usize> {
        self.fixtures
            .iter()
            .enumerate()
            .filter(|(_, f)| f.round == round)
            .map(|(i, _)| i)
            .collect()
    }

    /// 玩家在当前轮次的比赛（`fixtures` 下标）。
    pub fn player_fixture_index(&self) -> Option<usize> {
        if self.is_finished() {
            return None;
        }
        self.fixtures
            .iter()
            .position(|f| f.round == self.round && f.is_player_match(self.player_club))
    }

    /// 当前轮次玩家的对手与主客场信息：`(对手俱乐部下标, 玩家是否主场)`。
    pub fn player_next_opponent(&self) -> Option<(usize, bool)> {
        let idx = self.player_fixture_index()?;
        self.fixtures[idx].from_player_view(self.player_club)
    }

    fn apply_fixture(&mut self, idx: usize, home_goals: u8, away_goals: u8) {
        let (home, away) = {
            let f = &self.fixtures[idx];
            (f.home as usize, f.away as usize)
        };
        self.fixtures[idx].score = Some((home_goals, away_goals));
        self.table[home].add_result(home_goals, away_goals);
        self.table[away].add_result(away_goals, home_goals);
    }

    /// 推进到下一轮；若最后一轮已结束则结算冠军。
    fn advance_round(&mut self) {
        let def = self.def();
        loop {
            self.round += 1;
            if self.round > def.total_rounds {
                self.champion = self.table_order().first().copied();
                self.round = def.total_rounds + 1;
                return;
            }
            if self.fixtures.iter().any(|f| f.round == self.round) {
                return;
            }
        }
    }

    /// 模拟当前轮次剩余未进行的比赛，然后推进轮次。`seed` 决定本轮所有 CPU 比赛的随机数。
    fn finish_current_round(&mut self, seed: u32) {
        let mut rng = Rng::new(seed);
        let indices = self.current_round_indices();
        for idx in indices {
            if self.fixtures[idx].score.is_none() {
                let (home, away) = (self.fixtures[idx].home as usize, self.fixtures[idx].away as usize);
                let (hg, ag) = simulate_fixture(self.club_def(home), self.club_def(away), &mut rng);
                self.apply_fixture(idx, hg, ag);
            }
        }
        self.advance_round();
    }

    /// 录入玩家亲自比赛的结果（从玩家视角），随后模拟同轮其余比赛并推进轮次。
    ///
    /// 返回 `true` 表示成功录入；若当前轮次没有玩家的比赛（理论上不会发生）返回 `false` 且不改变状态。
    pub fn record_player_result(&mut self, player_goals: u8, opponent_goals: u8, seed: u32) -> bool {
        let Some(idx) = self.player_fixture_index() else {
            return false;
        };
        let (hg, ag) = if self.fixtures[idx].home as usize == self.player_club {
            (player_goals, opponent_goals)
        } else {
            (opponent_goals, player_goals)
        };
        self.apply_fixture(idx, hg, ag);
        self.finish_current_round(seed);
        true
    }

    /// 由 CPU 完整模拟当前轮次（包括玩家所在球队），并推进轮次。返回被模拟的轮次号。
    pub fn simulate_round(&mut self, seed: u32) -> u16 {
        if self.is_finished() {
            return 0;
        }
        let round = self.round;
        // 先把本轮所有未完成比赛模拟完（含玩家比赛），再统一推进
        let mut rng = Rng::new(seed);
        let indices = self.current_round_indices();
        for idx in indices {
            if self.fixtures[idx].score.is_none() {
                let (home, away) = (self.fixtures[idx].home as usize, self.fixtures[idx].away as usize);
                let (hg, ag) = simulate_fixture(self.club_def(home), self.club_def(away), &mut rng);
                self.apply_fixture(idx, hg, ag);
            }
        }
        self.advance_round();
        round
    }

    /// 序列化为紧凑文本存档（`KBSL1`）。
    ///
    /// 只保存可变状态：联赛/玩家俱乐部/轮次/冠军、积分榜与已完赛比赛的比分；
    /// 俱乐部、赛程与种子积分榜属于静态数据，读档时从 `league_data.rs` 重新取。
    /// 以 `#` 开头的注释行会被解码器忽略（客户端可写入保存时间等元信息）。
    pub fn encode_save(&self) -> String {
        let mut out = String::with_capacity(1024 + self.table.len() * 24 + self.fixtures.len() * 8);
        out.push_str(LEAGUE_SAVE_MAGIC);
        out.push('\n');
        let champ = self.champion.map(|c| c as i32).unwrap_or(-1);
        out.push_str(&format!("{} {} {} {}\n", self.league, self.player_club, self.round, champ));
        out.push_str(&format!("{}\n", self.table.len()));
        for r in &self.table {
            out.push_str(&format!(
                "{} {} {} {} {} {} {}\n",
                r.played, r.won, r.drawn, r.lost, r.gf, r.ga, r.points
            ));
        }
        let played: Vec<(usize, u8, u8)> = self
            .fixtures
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.score.map(|(h, a)| (i, h, a)))
            .collect();
        out.push_str(&format!("{}\n", played.len()));
        for (idx, hg, ag) in played {
            out.push_str(&format!("{idx} {hg} {ag}\n"));
        }
        out
    }

    /// 从 `KBSL1` 文本存档还原联赛状态，并校验范围、轮次与比分一致性。
    ///
    /// 任何损坏/篡改/版本不匹配都返回 `Err`，不会产生半初始化的状态。
    pub fn decode_save(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let magic = lines.next().ok_or_else(|| "存档为空".to_string())?;
        if magic != LEAGUE_SAVE_MAGIC {
            return Err(format!("存档版本不匹配（期望 {LEAGUE_SAVE_MAGIC}，收到 {magic}）"));
        }
        let header: Vec<&str> = lines.next().ok_or_else(|| "存档缺少头部".to_string())?.split_whitespace().collect();
        if header.len() != 4 {
            return Err("存档头部字段数量错误".to_string());
        }
        let parse_u = |s: &str, what: &str| -> Result<u32, String> {
            s.parse::<u32>().map_err(|_| format!("存档{what}不是合法非负整数: {s}"))
        };
        let league = parse_u(header[0], "联赛编号")? as usize;
        let def = LEAGUES.get(league).ok_or_else(|| format!("存档联赛编号越界: {league}"))?;
        let player_club = parse_u(header[1], "俱乐部编号")? as usize;
        if player_club >= def.club_count {
            return Err(format!("存档俱乐部编号越界: {player_club}"));
        }
        let round = parse_u(header[2], "轮次")?;
        if round > u16::MAX as u32 {
            return Err(format!("存档轮次越界: {round}"));
        }
        let round = round as u16;
        let champ_raw = header[3].parse::<i32>().map_err(|_| format!("存档冠军字段无效: {}", header[3]))?;
        let champion = if champ_raw < 0 {
            None
        } else if (champ_raw as usize) < def.club_count {
            Some(champ_raw as usize)
        } else {
            return Err(format!("存档冠军编号越界: {champ_raw}"));
        };

        // 赛季结束态：round == total_rounds + 1 且 champion 必填；进行中：first_round..=total_rounds 且无冠军
        let finished = round == def.total_rounds + 1;
        if finished {
            if champion.is_none() {
                return Err("存档已结束但缺少冠军".to_string());
            }
        } else {
            if champion.is_some() {
                return Err("存档未结束却带有冠军".to_string());
            }
            if round < def.first_round || round > def.total_rounds {
                return Err(format!("存档轮次越界: {round}（合法范围 {}..={}）", def.first_round, def.total_rounds));
            }
        }

        let row_count = parse_u(
            lines.next().ok_or_else(|| "存档缺少积分榜行数".to_string())?,
            "积分榜行数",
        )? as usize;
        if row_count != def.club_count {
            return Err(format!("存档积分榜行数不符: {row_count} != {}", def.club_count));
        }
        let mut table = Vec::with_capacity(row_count);
        for i in 0..row_count {
            let line = lines.next().ok_or_else(|| format!("存档积分榜第 {} 行缺失", i + 1))?;
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() != 7 {
                return Err(format!("存档积分榜第 {} 行列数错误", i + 1));
            }
            let mut vals = [0u16; 7];
            for (k, c) in cols.iter().enumerate() {
                let v = parse_u(c, "积分榜字段")?;
                if v > u16::MAX as u32 {
                    return Err(format!("存档积分榜第 {} 行数值越界", i + 1));
                }
                vals[k] = v as u16;
            }
            let row = TableRow {
                played: vals[0],
                won: vals[1],
                drawn: vals[2],
                lost: vals[3],
                gf: vals[4],
                ga: vals[5],
                points: vals[6],
            };
            if row.won + row.drawn + row.lost != row.played || row.won * 3 + row.drawn != row.points {
                return Err(format!("存档积分榜第 {} 行逻辑不一致", i + 1));
            }
            table.push(row);
        }

        let score_count = parse_u(
            lines.next().ok_or_else(|| "存档缺少比分数量".to_string())?,
            "比分数量",
        )? as usize;
        if score_count > def.fixtures.len() {
            return Err(format!("存档比分数量越界: {score_count}"));
        }
        let mut fixtures: Vec<FixtureState> = def.fixtures.iter().map(fixture_from_def).collect();
        let mut prev_idx: Option<usize> = None;
        for k in 0..score_count {
            let line = lines.next().ok_or_else(|| format!("存档比分第 {} 行缺失", k + 1))?;
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() != 3 {
                return Err(format!("存档比分第 {} 行列数错误", k + 1));
            }
            let idx = parse_u(cols[0], "比赛下标")? as usize;
            if idx >= fixtures.len() {
                return Err(format!("存档比赛下标越界: {idx}"));
            }
            if let Some(p) = prev_idx {
                if idx <= p {
                    return Err("存档比赛下标未严格递增（可能重复）".to_string());
                }
            }
            prev_idx = Some(idx);
            let hg = parse_u(cols[1], "主队进球")?;
            let ag = parse_u(cols[2], "客队进球")?;
            if hg > 9 || ag > 9 {
                return Err(format!("存档比赛比分越界: {hg}-{ag}"));
            }
            if fixtures[idx].round >= round {
                return Err(format!("存档包含未进行轮次的比分: 第 {} 轮", fixtures[idx].round));
            }
            fixtures[idx].score = Some((hg as u8, ag as u8));
        }
        // 已进行轮次的全部比赛都必须有比分；未进行轮次不得有比分
        if let Some(unplayed) = fixtures.iter().find(|f| f.round < round && f.score.is_none()) {
            return Err(format!("存档缺少已进行轮次的比分: 第 {} 轮", unplayed.round));
        }
        if fixtures.iter().any(|f| f.round >= round && f.score.is_some()) {
            return Err("存档包含未进行轮次的比分".to_string());
        }

        Ok(Self {
            league,
            player_club,
            round,
            table,
            fixtures,
            champion,
        })
    }

    /// 将存档写入指定路径：先写 `<path>.tmp` 再替换目标文件，避免写一半导致存档损坏。
    pub fn save_to_path(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension("tmp");
        let text = self.encode_save();
        std::fs::write(&tmp, text.as_bytes())?;
        if let Err(first) = std::fs::rename(&tmp, path) {
            // Windows 上 rename 无法覆盖已存在目标：先删旧档再重命名
            if path.exists() {
                std::fs::remove_file(path)?;
                std::fs::rename(&tmp, path)?;
            } else {
                let _ = std::fs::remove_file(&tmp);
                return Err(first);
            }
        }
        Ok(())
    }

    /// 从指定路径读取并校验存档。
    pub fn load_from_path(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("读取存档失败: {e}"))?;
        Self::decode_save(&text)
    }
}

fn fixture_from_def(f: &FixtureDef) -> FixtureState {
    FixtureState {
        round: f.round,
        home: f.home,
        away: f.away,
        date: f.date,
        score: None,
    }
}

/// 单场 CPU 模拟的预期进球 `(主队, 客队)`：基于现实积分榜推导的攻防评分 + 主场优势。
pub fn expected_goals(home: &TeamDef, away: &TeamDef) -> (f32, f32) {
    let ha = home.attack as f32;
    let hd = home.defense as f32;
    let aa = away.attack as f32;
    let ad = away.defense as f32;
    let xh = (1.28 * (ha / ad).powf(1.55) + 0.24).clamp(0.25, 3.8);
    let xa = (1.15 * (aa / hd).powf(1.55)).clamp(0.20, 3.4);
    (xh, xa)
}

fn poisson(rng: &mut Rng, lambda: f32) -> u8 {
    // Knuth 采样：lambda <= 3.8，期望迭代 1+lambda 次
    let l = (-lambda.max(0.05)).exp();
    let mut k = 0u8;
    let mut p = 1.0f32;
    loop {
        p *= rng.f32().max(1e-6);
        if p <= l || k >= 9 {
            break;
        }
        k += 1;
    }
    k
}

/// 由 CPU 模拟一场联赛比赛（确定性依赖 `rng` 状态）。
pub fn simulate_fixture(home: &TeamDef, away: &TeamDef, rng: &mut Rng) -> (u8, u8) {
    let (xh, xa) = expected_goals(home, away);
    (poisson(rng, xh), poisson(rng, xa))
}

/// 全局球队编号是否为五大联赛俱乐部。
#[inline]
pub fn is_club_team_id(team_id: usize) -> bool {
    team_id >= CLUB_TEAM_BASE
}

/// 通过全局球队编号反查联赛与联赛内下标（非俱乐部返回 None）。
pub fn locate_club(team_id: usize) -> Option<(usize, usize)> {
    let off = team_id.checked_sub(CLUB_TEAM_BASE)?;
    if off >= CLUB_TEAMS.len() {
        return None;
    }
    for (li, lg) in LEAGUES.iter().enumerate() {
        if off >= lg.club_offset && off < lg.club_offset + lg.club_count {
            return Some((li, off - lg.club_offset));
        }
    }
    None
}

/// 便捷函数：取全局编号对应的 `TeamDef`（与 `team_def` 一致，语义更明确）。
#[inline]
pub fn team_by_id(id: usize) -> &'static TeamDef {
    team_def(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::teams::TEAMS;

    #[test]
    fn league_data_counts_and_seed_integrity() {
        assert_eq!(LEAGUES.len(), 5);
        assert_eq!(CLUB_TEAMS.len(), 96);
        assert_eq!(CLUB_SEEDS.len(), 96);
        assert_eq!(CLUB_TEAM_BASE, TEAMS.len());
        let expect_counts = [20usize, 20, 20, 18, 18];
        let mut offset = 0usize;
        for (li, lg) in LEAGUES.iter().enumerate() {
            assert_eq!(lg.club_count, expect_counts[li], "{} 球队数", lg.name_zh);
            assert_eq!(lg.club_offset, offset);
            assert_eq!(lg.total_rounds, if lg.club_count == 20 { 38 } else { 34 });
            assert!(lg.first_round >= 2 && lg.first_round <= lg.total_rounds);
            // 每个俱乐部：11 人、能力合法、种子与积分榜一致
            for c in 0..lg.club_count {
                let t = &CLUB_TEAMS[lg.club_offset + c];
                assert_eq!(t.players.len(), 11, "{}-{} 首发人数", lg.name_zh, t.code);
                for p in &t.players {
                    for v in [p.speed, p.accel, p.shoot_power, p.shoot_acc, p.pass, p.dribble, p.defense, p.header, p.gk, p.stamina] {
                        assert!((30..=99).contains(&v), "{} {} 属性越界: {v}", t.code, p.name);
                    }
                    assert!(!p.name.is_empty());
                    assert!(p.number >= 1 && p.number <= 99, "{} 号码非法: {}", t.code, p.number);
                }
                assert!(t.rating >= 63 && t.rating <= 95);
                let s = &CLUB_SEEDS[lg.club_offset + c];
                assert_eq!(s.league as usize, li);
                assert_eq!(s.club as usize, c);
                assert_eq!(s.won + s.drawn + s.lost, s.played);
                assert_eq!(s.won * 3 + s.drawn, s.points);
            }
            // 剩余赛程：覆盖 first_round..=total_rounds，每轮每队恰好一次，主客场各一场
            let mut per_club = vec![0usize; lg.club_count];
            let mut rem_rounds: Vec<u16> = lg.fixtures.iter().map(|f| f.round).collect();
            rem_rounds.sort_unstable();
            rem_rounds.dedup();
            let expect_rounds: Vec<u16> = (lg.first_round..=lg.total_rounds).collect();
            assert_eq!(rem_rounds, expect_rounds, "{} 剩余轮次", lg.name_zh);
            for rd in &rem_rounds {
                let mut seen_home = vec![false; lg.club_count];
                let mut seen_away = vec![false; lg.club_count];
                for f in lg.fixtures.iter().filter(|f| f.round == *rd) {
                    assert_ne!(f.home, f.away);
                    assert!(!seen_home[f.home as usize]);
                    assert!(!seen_away[f.away as usize]);
                    seen_home[f.home as usize] = true;
                    seen_away[f.away as usize] = true;
                    per_club[f.home as usize] += 1;
                    per_club[f.away as usize] += 1;
                }
                assert_eq!(seen_home.iter().filter(|b| **b).count(), lg.club_count / 2);
            }
            for (c, n) in per_club.iter().enumerate() {
                assert_eq!(*n, (lg.total_rounds - lg.first_round + 1) as usize, "{} 第 {c} 队剩余场次", lg.name_zh);
            }
            offset += lg.club_count;
        }
        assert_eq!(offset, 96);
    }

    #[test]
    fn team_def_resolves_nations_and_clubs() {
        assert_eq!(team_def(0).code, "BRA");
        assert_eq!(team_def(16).code, CLUB_TEAMS[0].code);
        assert_eq!(team_def(16 + 95).code, CLUB_TEAMS[95].code);
        assert_eq!(team_def(16 + 96).code, CLUB_TEAMS[0].code, "越界按俱乐部数回绕");
        assert_eq!(CLUB_TEAMS[0].code, "ARS");
        assert_eq!(CLUB_TEAMS[20].code, "BAR");
        assert_eq!(CLUB_TEAMS[40].code, "LAZ");
        assert_eq!(CLUB_TEAMS[60].code, "B04");
        assert_eq!(CLUB_TEAMS[78].code, "PSG");
        assert_eq!(locate_club(16 + 20), Some((1, 0)));
        assert_eq!(locate_club(16 + 95), Some((4, 17)));
        assert_eq!(locate_club(16 + 96), None);
        assert_eq!(locate_club(3), None);
        assert!(is_club_team_id(16));
        assert!(!is_club_team_id(15));
    }

    #[test]
    fn new_state_seeds_real_table() {
        let pl = LeagueState::new(0, 0); // 阿森纳
        assert_eq!(pl.round, 17);
        let order = pl.table_order();
        assert_eq!(order[0], 0, "英超种子榜首应为阿森纳");
        assert_eq!(pl.player_rank(), 1);
        assert_eq!(pl.table[0].points, 37);
        assert_eq!(pl.table[19].points, 11);
        assert!(!pl.is_finished());
        assert_eq!(pl.fixtures.len(), 220);
        // 每队剩余赛程 22 场
        assert_eq!(pl.fixtures.iter().filter(|f| f.is_player_match(0)).count(), 22);

        let ll = LeagueState::new(1, 0); // 巴塞罗那
        assert_eq!(ll.round, 19);
        assert_eq!(ll.table_order()[0], 0);
        assert_eq!(ll.table[0].points, 51);
        let mut expected_play_counts = vec![0usize; 20];
        for f in &ll.fixtures {
            expected_play_counts[f.home as usize] += 1;
            expected_play_counts[f.away as usize] += 1;
        }
        // 西甲现实补赛：各队已赛场次 16/17/18 不等，接手轮次后剩余场次相应为 20/20/20
        assert_eq!(ll.fixtures.len(), 200);

        let bl = LeagueState::new(3, 3); // 拜仁
        assert_eq!(bl.round, 15);
        assert_eq!(bl.club_count(), 18);
        assert_eq!(bl.fixtures.len(), 180);
        assert_eq!(bl.club_def(3).code, "FCB");
    }

    #[test]
    fn player_result_is_recorded_from_player_perspective() {
        // 找一个在首轮主场的玩家比赛，以及一个在首轮客场的玩家比赛
        for league in 0..LEAGUES.len() {
            let def = &LEAGUES[league];
            let first = def.first_round;
            let mut checked_home = false;
            let mut checked_away = false;
            for club in 0..def.club_count {
                let mut st = LeagueState::new(league, club);
                let idx = st.player_fixture_index().unwrap();
                let f = st.fixtures[idx];
                assert_eq!(f.round, first);
                let (opp, is_home) = st.player_next_opponent().unwrap();
                let before_me = st.table[club];
                let before_opp = st.table[opp];
                assert!(st.record_player_result(3, 1, 424242));
                // 玩家视角 3-1 获胜
                assert_eq!(st.table[club].points, before_me.points + 3);
                assert_eq!(st.table[club].gf, before_me.gf + 3);
                assert_eq!(st.table[club].ga, before_me.ga + 1);
                assert_eq!(st.table[club].won, before_me.won + 1);
                assert_eq!(st.table[opp].points, before_opp.points);
                assert_eq!(st.table[opp].lost, before_opp.lost + 1);
                let score = st.fixtures[idx].score.unwrap();
                if is_home {
                    assert_eq!(score, (3, 1));
                    checked_home = true;
                } else {
                    assert_eq!(score, (1, 3));
                    checked_away = true;
                }
                // 同轮其余比赛全部模拟完成
                for i in st.round_indices(first) {
                    assert!(st.fixtures[i].score.is_some(), "同轮其余比赛应已模拟");
                }
                assert_eq!(st.round, first + 1);
                if checked_home && checked_away {
                    break;
                }
            }
            assert!(checked_home && checked_away, "每个联赛首轮都应同时存在主场与客场玩家");
        }
    }

    #[test]
    fn simulate_round_is_deterministic_and_advances() {
        let mut a = LeagueState::new(0, 4);
        let mut b = LeagueState::new(0, 4);
        let r1 = a.simulate_round(20261223);
        let r2 = b.simulate_round(20261223);
        assert_eq!(r1, 17);
        assert_eq!(r2, 17);
        assert_eq!(a.fixtures, b.fixtures, "相同种子模拟结果应一致");
        assert_eq!(a.table, b.table);
        assert_eq!(a.round, 18);
        for i in a.round_indices(17) {
            assert!(a.fixtures[i].score.is_some());
        }
        for i in a.round_indices(18) {
            assert!(a.fixtures[i].score.is_none());
        }
    }

    #[test]
    fn full_season_ends_with_champion_and_consistent_table() {
        for league in 0..LEAGUES.len() {
            let def = &LEAGUES[league];
            let mut st = LeagueState::new(league, 1);
            let initial: Vec<TableRow> = st.table.clone();
            let mut seed = 1000u32 + league as u32;
            let mut rounds = 0;
            while !st.is_finished() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let simulated = st.simulate_round(seed);
                assert!(simulated >= def.first_round && simulated <= def.total_rounds);
                rounds += 1;
                assert!(rounds <= 40, "轮次推进异常");
            }
            assert_eq!(rounds as u16, def.total_rounds - def.first_round + 1);
            let champion = st.champion.unwrap();
            assert_eq!(Some(champion), st.table_order().first().copied());
            assert_eq!(st.round, def.total_rounds + 1);
            assert!(st.current_round_indices().is_empty());
            assert!(!st.record_player_result(1, 0, 1));
            assert_eq!(st.simulate_round(2), 0);

            // 所有剩余比赛都有比分；积分榜增量为 (3/2/1/0) 分与主客进球一致
            let mut add_played = vec![0u16; def.club_count];
            let mut add_points = vec![0u16; def.club_count];
            let mut add_gf = vec![0u16; def.club_count];
            let mut add_ga = vec![0u16; def.club_count];
            for f in &st.fixtures {
                let (hg, ag) = f.score.expect("赛季结束后所有比赛应有比分");
                assert!(hg <= 9 && ag <= 9);
                let h = f.home as usize;
                let a = f.away as usize;
                add_played[h] += 1;
                add_played[a] += 1;
                add_gf[h] += hg as u16;
                add_gf[a] += ag as u16;
                add_ga[h] += ag as u16;
                add_ga[a] += hg as u16;
                if hg > ag {
                    add_points[h] += 3;
                } else if hg == ag {
                    add_points[h] += 1;
                    add_points[a] += 1;
                } else {
                    add_points[a] += 3;
                }
            }
            for c in 0..def.club_count {
                let row = st.table[c];
                assert_eq!(row.points, initial[c].points + add_points[c]);
                assert_eq!(row.played, initial[c].played + add_played[c]);
                assert_eq!(row.gf, initial[c].gf + add_gf[c]);
                assert_eq!(row.ga, initial[c].ga + add_ga[c]);
                assert_eq!(row.won + row.drawn + row.lost, row.played);
                assert_eq!(row.won * 3 + row.drawn, row.points);
            }
            // 英超/意甲/德甲/法甲各队场次补齐为 38/38/34/34；西甲因现实补赛存在差异
            if league != 1 {
                for c in 0..def.club_count {
                    assert_eq!(st.table[c].played, def.total_rounds, "{} 第 {c} 队总场次", def.name_zh);
                }
            }
        }
    }

    #[test]
    fn save_roundtrip_rounds_player_result_and_finished_state() {
        for league in 0..LEAGUES.len() {
            let def = &LEAGUES[league];
            // 1) 刚接手（第 0 轮已踢）：往返一致
            let fresh = LeagueState::new(league, 0);
            let text = fresh.encode_save();
            assert!(text.starts_with(LEAGUE_SAVE_MAGIC));
            let back = LeagueState::decode_save(&text).expect("新联赛存档应可解码");
            assert_eq!(back, fresh, "{} 初始存档往返不一致", def.name_zh);

            // 2) 实踢一轮（按玩家视角录入）后往返一致
            let mut st = LeagueState::new(league, 1);
            assert!(st.record_player_result(2, 1, 777));
            let text = st.encode_save();
            let back = LeagueState::decode_save(&text).expect("进行中存档应可解码");
            assert_eq!(back, st, "{} 进行中存档往返不一致", def.name_zh);
            assert_eq!(back.round, def.first_round + 1);

            // 3) 模拟到赛季结束：冠军态往返一致，继续读写幂等
            let mut seed = 99u32;
            while !st.is_finished() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                st.simulate_round(seed);
            }
            let text = st.encode_save();
            let back = LeagueState::decode_save(&text).expect("赛季结束存档应可解码");
            assert_eq!(back, st, "{} 赛季结束存档往返不一致", def.name_zh);
            assert!(back.is_finished());
            assert_eq!(back.round, def.total_rounds + 1);
            assert!(back.champion.is_some());
            assert_eq!(back.encode_save(), text, "解码后再编码应逐字节一致");
        }
    }

    #[test]
    fn save_accepts_comment_lines_and_crlf() {
        let mut st = LeagueState::new(2, 5);
        st.record_player_result(0, 3, 42);
        let text = st.encode_save();
        // 模拟客户端写入的注释行与 Windows CRLF
        let with_meta = format!("# saved_unix=1798046400\n# app=soccer\n{}", text.replace('\n', "\r\n"));
        let back = LeagueState::decode_save(&with_meta).expect("带注释/CRLF 的存档应可解码");
        assert_eq!(back, st);
    }

    #[test]
    fn save_rejects_corrupt_or_inconsistent_data() {
        let mut st = LeagueState::new(0, 4);
        st.record_player_result(3, 0, 11);
        // 再模拟一轮，制造多个已进行轮次
        st.simulate_round(12);
        let good = st.encode_save();
        let lines: Vec<&str> = good.lines().collect();
        let decode = |s: &str| LeagueState::decode_save(s);

        assert!(decode("").is_err(), "空存档应拒绝");
        assert!(decode("KBSL2\n0 0 1 -1\n").is_err(), "版本不匹配应拒绝");
        assert!(decode(&good.replace("KBSL1", "KBSL9")).is_err());
        assert!(decode(&good[..good.len() / 2]).is_err(), "截断存档应拒绝");

        // 联赛/俱乐部/轮次越界
        let mut bad = lines.clone();
        bad[1] = "99 0 17 -1";
        assert!(decode(&bad.join("\n")).is_err());
        bad[1] = "0 99 17 -1";
        assert!(decode(&bad.join("\n")).is_err());
        bad[1] = "0 4 39 -1";
        assert!(decode(&bad.join("\n")).is_err());
        bad[1] = "0 4 16 -1";
        assert!(decode(&bad.join("\n")).is_err(), "轮次小于接手轮次应拒绝");
        bad[1] = "0 4 19 3";
        assert!(decode(&bad.join("\n")).is_err(), "未结束却带冠军应拒绝");
        bad[1] = "0 4 19 99";
        assert!(decode(&bad.join("\n")).is_err(), "冠军编号越界应拒绝");

        // 积分榜逻辑不一致（Pts != 3W+D）
        let mut bad = lines.clone();
        let mut cols: Vec<String> = bad[4].split_whitespace().map(|s| s.to_string()).collect();
        cols[6] = (cols[6].parse::<u32>().unwrap() + 1).to_string();
        let fixed = cols.join(" ");
        bad[4] = &fixed;
        assert!(decode(&bad.join("\n")).is_err(), "积分榜逻辑不一致应拒绝");

        // 行数不符
        let mut bad = lines.clone();
        bad[2] = "19";
        assert!(decode(&bad.join("\n")).is_err());

        // 比分指向未进行轮次 / 越界 / 重复
        let scores_line = 3 + 1 + 20 + 1; // magic, header, count, 20 rows -> score count index? compute robustly
        let _ = scores_line;
        let score_count_idx = 3 + 20; // lines[0]=magic, [1]=header, [2]=rowcount, [3..3+20]=rows, [3+20]=score count
        assert_eq!(lines[score_count_idx - 1].split_whitespace().count(), 7, "偏移应指向最后一行积分榜");
        assert!(lines[score_count_idx].parse::<usize>().unwrap() > 0, "应有已完赛比分");

        // 修改第一条比分：主队进球 99
        let mut bad = lines.clone();
        let parts: Vec<&str> = bad[score_count_idx + 1].split_whitespace().collect();
        let fixed = format!("{} 99 {}", parts[0], parts[2]);
        bad[score_count_idx + 1] = &fixed;
        assert!(decode(&bad.join("\n")).is_err(), "比分越界应拒绝");

        // 重复下标
        let mut bad = lines.clone();
        let dup = bad[score_count_idx + 1].to_string();
        bad[score_count_idx + 2] = &dup;
        assert!(decode(&bad.join("\n")).is_err(), "重复比赛下标应拒绝");

        // 将一条比分改成属于未来轮次的比赛下标（找下一个未进行轮次的首场比赛）
        let next_round = st.round;
        let future_idx = st.fixtures.iter().position(|f| f.round == next_round).unwrap();
        let mut bad = lines.clone();
        let parts: Vec<&str> = bad[score_count_idx + 1].split_whitespace().collect();
        let fixed = format!("{future_idx} {} {}", parts[1], parts[2]);
        bad[score_count_idx + 1] = &fixed;
        assert!(decode(&bad.join("\n")).is_err(), "未进行轮次带比分应拒绝");

        // 缺少已进行轮次比分
        let mut bad = lines.clone();
        let cnt: usize = bad[score_count_idx].parse().unwrap();
        let cnt_minus_one = (cnt - 1).to_string();
        bad[score_count_idx] = &cnt_minus_one;
        // 删掉最后一行比分行以保持数量一致
        bad.remove(score_count_idx + cnt);
        assert!(decode(&bad.join("\n")).is_err(), "缺少已进行轮次比分应拒绝");
    }

    #[test]
    fn save_file_roundtrip_and_atomic_overwrite() {
        let dir = std::env::temp_dir().join(format!("kidbox_league_save_test_{}", std::process::id()));
        let path = dir.join("nested").join("league_save.txt");
        let mut st = LeagueState::new(4, 2);
        st.record_player_result(1, 1, 2026);
        st.save_to_path(&path).expect("首次写档应成功");
        assert!(path.is_file());
        assert!(!path.with_extension("tmp").exists(), "临时文件应已替换");
        assert_eq!(LeagueState::load_from_path(&path).unwrap(), st);

        // 模拟继续一轮后覆盖旧存档
        st.simulate_round(2027);
        st.save_to_path(&path).expect("覆盖写档应成功");
        let loaded = LeagueState::load_from_path(&path).unwrap();
        assert_eq!(loaded, st);
        assert_eq!(loaded.round, LEAGUES[4].first_round + 2);

        // 不存在的存档返回 Err
        assert!(LeagueState::load_from_path(&dir.join("missing.txt")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
