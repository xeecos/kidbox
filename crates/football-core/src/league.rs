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
use crate::team_manage::{squad_player, TeamSetup, SQUAD_SIZE};
use crate::teams::{team_def, PlayerRole, PlayerTemplate, TeamDef};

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
/// `KBSL4` 在 `KBSL3` 基础上追加球队管理段（阵型 / 技战术风格 / 首发 11 / 替补 7）；
/// 解码器同时兼容读取旧版 `KBSL3`（多赛季无球队管理）、`KBSL2`（含射手榜、无赛季号）与 `KBSL1`（无射手榜）。
pub const LEAGUE_SAVE_MAGIC: &str = "KBSL4";
/// 旧版（含赛季号与射手榜，无球队管理）存档魔数。
pub const LEAGUE_SAVE_MAGIC_V3: &str = "KBSL3";
/// 旧版（积分榜+比分+射手榜，无赛季号）存档魔数。
pub const LEAGUE_SAVE_MAGIC_V2: &str = "KBSL2";
/// 旧版（仅积分榜+比分，无射手榜）存档魔数。
pub const LEAGUE_SAVE_MAGIC_V1: &str = "KBSL1";
/// `ScorerRow::slot` 哨兵：现实榜单种子球员不在游戏 18 人名单中。
pub const SCORER_SLOT_EXTERNAL: u8 = 255;

/// 射手榜 / 助攻榜一行（同一个球员一行，同时累计进球与助攻）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScorerRow {
    pub name: String,
    /// 俱乐部下标（联赛内 0..club_count）。
    pub club: u8,
    /// 俱乐部 18 人名单下标（0..18：0..11 默认首发、11..18 替补席；随球队管理换人变化）；
    /// `SCORER_SLOT_EXTERNAL`（255）表示现实榜单种子但不在本游戏 18 人名单中。
    pub slot: u8,
    pub goals: u16,
    pub assists: u16,
}

/// 玩家实踢比赛中的一个进球事件（由客户端 `MatchSim::goals` 传入，用于把进球记到真实进球者名下）。
#[derive(Clone, Copy, Debug)]
pub struct RealGoalEvent {
    /// 0 = 玩家球队，1 = 对手。
    pub team: u8,
    pub scorer_name: &'static str,
    pub scorer_num: u8,
    pub own_goal: bool,
}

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
    /// 射手榜 / 助攻榜：开局来自现实榜单种子，CPU 模拟与玩家实踢的进球/助攻持续累加。
    pub scorers: Vec<ScorerRow>,
    /// 赛季序号：1 = 现实 2026-27 赛季（真实积分榜种子 + 真实剩余赛程），>=2 = 游戏内生成的后续赛季（双循环赛程、积分清零）。
    pub season_no: u16,
    /// 玩家球队管理：阵型 / 首发 11 人 / 替补 7 人 / 技战术风格（实踢与 CPU 模拟共用）。
    pub setup: TeamSetup,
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
        let scorers = def
            .scorer_seeds
            .iter()
            .map(|s| ScorerRow {
                name: s.name.to_string(),
                club: s.club,
                slot: s.slot,
                goals: s.goals,
                assists: s.assists,
            })
            .collect();
        let setup = TeamSetup::default_for(
            &CLUB_TEAMS[def.club_offset + player_club],
            club_seed(league, player_club).style,
        );
        Self {
            league,
            player_club,
            round: def.first_round,
            table,
            fixtures,
            champion: None,
            scorers,
            season_no: 1,
            setup,
        }
    }

    /// 本赛季首个待赛轮次：第 1 季为现实接手轮次（如英超第 17 轮），后续赛季从第 1 轮开始。
    #[inline]
    pub fn first_round(&self) -> u16 {
        if self.season_no <= 1 {
            self.def().first_round
        } else {
            1
        }
    }

    /// 赛季标签（如 `2026-27`、`2027-28`）。
    pub fn season_label(&self) -> String {
        let start = 2025u32 + self.season_no as u32;
        format!("{start}-{:02}", (start + 1) % 100)
    }

    /// 开启下一赛季：要求当前赛季已结束；保留同一俱乐部（同级别联赛），
    /// 生成新的双循环赛程（轮转签位避免与上季完全相同）、积分清零、射手榜清空。
    pub fn next_season(&self) -> Option<LeagueState> {
        if !self.is_finished() {
            return None;
        }
        let season_no = self.season_no.checked_add(1)?;
        if season_no > 50 {
            return None;
        }
        let def = self.def();
        let n = def.club_count;
        let table = vec![
            TableRow {
                played: 0,
                won: 0,
                drawn: 0,
                lost: 0,
                gf: 0,
                ga: 0,
                points: 0,
            };
            n
        ];
        Some(LeagueState {
            league: self.league,
            player_club: self.player_club,
            round: 1,
            table,
            fixtures: generate_fixtures(n, season_no),
            champion: None,
            scorers: Vec::new(),
            season_no,
            setup: self.setup.clone(),
        })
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

    /// 给射手榜/助攻榜记一笔：相同 `(club, slot)` 合并到已有行，否则追加新行。
    fn add_credit(&mut self, club: usize, slot: u8, name: &str, goals: u16, assists: u16) {
        let club_u8 = club as u8;
        if let Some(row) = self.scorers.iter_mut().find(|r| r.club == club_u8 && r.slot == slot) {
            row.goals += goals;
            row.assists += assists;
            return;
        }
        self.scorers.push(ScorerRow {
            name: name.to_string(),
            club: club_u8,
            slot,
            goals,
            assists,
        });
    }

    fn weighted_pick(rng: &mut Rng, weights: &[f32]) -> usize {
        let total: f32 = weights.iter().sum();
        let mut r = rng.f32() * total;
        for (i, w) in weights.iter().enumerate() {
            if r < *w {
                return i;
            }
            r -= *w;
        }
        weights.len().saturating_sub(1)
    }

    /// 有效比赛池：`(名单下标, 球员模板)`。
    /// - 玩家俱乐部：按球队管理当前首发 11 人（阵容下标 0..18 中的首发子集）；
    /// - CPU 俱乐部：`TeamDef::players` 默认 11 人（下标 0..11）。
    fn effective_pool(&self, club: usize) -> Vec<(u8, &'static PlayerTemplate)> {
        let def = self.club_def(club);
        if club == self.player_club {
            self.setup
                .starters
                .iter()
                .map(|&idx| (idx, squad_player(def, idx)))
                .collect()
        } else {
            def.players.iter().enumerate().map(|(i, p)| (i as u8, p)).collect()
        }
    }

    /// 为一次进球模拟分配助攻（72% 概率有助攻），返回 `(助攻者名单下标, 姓名)`。
    fn pick_pool_assist(pool: &[(u8, &'static PlayerTemplate)], scorer_pos: usize, rng: &mut Rng) -> Option<(u8, &'static str)> {
        if rng.f32() >= 0.72 {
            return None;
        }
        let weights: Vec<f32> = pool
            .iter()
            .enumerate()
            .map(|(i, (_, p))| {
                if i == scorer_pos {
                    0.0
                } else {
                    let base = match p.role {
                        PlayerRole::Gk => 0.05,
                        PlayerRole::Def => 1.2,
                        PlayerRole::Mid => 4.0,
                        PlayerRole::Wing => 4.0,
                        PlayerRole::Fwd => 2.8,
                    };
                    base * (0.4 + p.pass as f32 / 100.0)
                }
            })
            .collect();
        let a = Self::weighted_pick(rng, &weights);
        let (idx, p) = pool[a];
        Some((idx, p.name))
    }

    fn pick_pool_scorer_pos(pool: &[(u8, &'static PlayerTemplate)], rng: &mut Rng) -> usize {
        let weights: Vec<f32> = pool
            .iter()
            .map(|(_, p)| {
                let base = match p.role {
                    PlayerRole::Gk => 0.02,
                    PlayerRole::Def => 0.7,
                    PlayerRole::Mid => 2.4,
                    PlayerRole::Wing => 4.0,
                    PlayerRole::Fwd => 6.5,
                };
                base * (0.4 + p.shoot_acc as f32 / 100.0)
            })
            .collect();
        Self::weighted_pick(rng, &weights)
    }

    /// CPU 模拟的一粒进球：按位置/射术权重从有效首发中挑选进球者，并按概率分配助攻。
    fn credit_simulated_goal(&mut self, club: usize, rng: &mut Rng) {
        let pool = self.effective_pool(club);
        let pos = Self::pick_pool_scorer_pos(&pool, rng);
        let (squad_idx, p) = pool[pos];
        let assist = Self::pick_pool_assist(&pool, pos, rng);
        self.add_credit(club, squad_idx, p.name, 1, 0);
        if let Some((a_idx, aname)) = assist {
            self.add_credit(club, a_idx, aname, 0, 1);
        }
    }

    fn simulate_and_apply_fixture(&mut self, idx: usize, rng: &mut Rng) {
        let (home, away) = (self.fixtures[idx].home as usize, self.fixtures[idx].away as usize);
        // 玩家球队按当前首发/阵型/技战术风格换算攻防评分；其余俱乐部沿用现实种子评分
        let (h_atk, h_def) = if home == self.player_club {
            self.setup.effective_ratings(self.club_def(home))
        } else {
            let d = self.club_def(home);
            (d.attack as f32, d.defense as f32)
        };
        let (a_atk, a_def) = if away == self.player_club {
            self.setup.effective_ratings(self.club_def(away))
        } else {
            let d = self.club_def(away);
            (d.attack as f32, d.defense as f32)
        };
        let (xg_h, xg_a) = expected_goals_rated(h_atk, h_def, a_atk, a_def);
        let hg = poisson(rng, xg_h);
        let ag = poisson(rng, xg_a);
        self.apply_fixture(idx, hg, ag);
        for _ in 0..hg {
            self.credit_simulated_goal(home, rng);
        }
        for _ in 0..ag {
            self.credit_simulated_goal(away, rng);
        }
    }

    /// 把进球事件记到真实进球者名下：优先按姓名（其次号码）匹配有效首发；
    /// 匹配不到或事件缺失时按权重模拟归属；并为该进球按概率分配游戏内助攻。
    /// `slot` 记录为 18 人名单下标（玩家球队被换上首发的替补也会归到其名单下标）。
    fn credit_real_goal(&mut self, club: usize, scorer_name: Option<&str>, scorer_num: Option<u8>, rng: &mut Rng) {
        let pool = self.effective_pool(club);
        let mut pos: Option<usize> = None;
        if let Some(name) = scorer_name {
            pos = pool.iter().position(|(_, p)| p.name == name);
        }
        if pos.is_none() {
            if let Some(num) = scorer_num {
                pos = pool.iter().position(|(_, p)| p.number == num);
            }
        }
        let pos = match pos {
            Some(i) => i,
            None => Self::pick_pool_scorer_pos(&pool, rng),
        };
        let (squad_idx, p) = pool[pos];
        let assist = Self::pick_pool_assist(&pool, pos, rng);
        self.add_credit(club, squad_idx, p.name, 1, 0);
        if let Some((a_idx, aname)) = assist {
            self.add_credit(club, a_idx, aname, 0, 1);
        }
    }

    /// 模拟当前轮次剩余未进行的比赛，然后推进轮次。`seed` 决定本轮所有 CPU 比赛的随机数。
    fn finish_current_round(&mut self, seed: u32) {
        let mut rng = Rng::new(seed);
        let indices = self.current_round_indices();
        for idx in indices {
            if self.fixtures[idx].score.is_none() {
                self.simulate_and_apply_fixture(idx, &mut rng);
            }
        }
        self.advance_round();
    }

    /// 录入玩家亲自比赛的结果（从玩家视角），随后模拟同轮其余比赛并推进轮次。
    ///
    /// 不传进球事件时，双方进球按权重模拟归属射手/助攻。
    /// 返回 `true` 表示成功录入；若当前轮次没有玩家的比赛（理论上不会发生）返回 `false` 且不改变状态。
    pub fn record_player_result(&mut self, player_goals: u8, opponent_goals: u8, seed: u32) -> bool {
        self.record_player_result_with_events(player_goals, opponent_goals, &[], seed)
    }

    /// 录入玩家实踢比赛结果（从玩家视角）并带上真实进球事件。
    ///
    /// - `events`: 由客户端 `MatchSim::goals` 转换而来，`team` 0 = 玩家球队、1 = 对手；
    ///   乌龙球不计入球员进球；事件数量不足时剩余进球按权重模拟归属；
    /// - 双方进球都会累加到射手榜，并为每个进球按 72% 概率模拟分配助攻；
    /// - 随后模拟同轮其余比赛并推进轮次。
    pub fn record_player_result_with_events(
        &mut self,
        player_goals: u8,
        opponent_goals: u8,
        events: &[RealGoalEvent],
        seed: u32,
    ) -> bool {
        let Some(idx) = self.player_fixture_index() else {
            return false;
        };
        let (home_club, away_club) = (self.fixtures[idx].home as usize, self.fixtures[idx].away as usize);
        let player_is_home = home_club == self.player_club;
        let (hg, ag) = if player_is_home {
            (player_goals, opponent_goals)
        } else {
            (opponent_goals, player_goals)
        };
        self.apply_fixture(idx, hg, ag);
        let opp_club = if player_is_home { away_club } else { home_club };
        let mut rng = Rng::new(seed ^ 0x9E37_79B9);
        // 统计事件中可计入的进球（排除乌龙球），剩余部分按权重模拟
        let mut credited_player = 0u8;
        let mut credited_opp = 0u8;
        for ev in events {
            if ev.own_goal {
                continue;
            }
            if ev.team == 0 {
                if credited_player >= player_goals {
                    continue;
                }
                self.credit_real_goal(self.player_club, Some(ev.scorer_name), Some(ev.scorer_num), &mut rng);
                credited_player += 1;
            } else {
                if credited_opp >= opponent_goals {
                    continue;
                }
                self.credit_real_goal(opp_club, Some(ev.scorer_name), Some(ev.scorer_num), &mut rng);
                credited_opp += 1;
            }
        }
        for _ in credited_player..player_goals {
            self.credit_real_goal(self.player_club, None, None, &mut rng);
        }
        for _ in credited_opp..opponent_goals {
            self.credit_real_goal(opp_club, None, None, &mut rng);
        }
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
                self.simulate_and_apply_fixture(idx, &mut rng);
            }
        }
        self.advance_round();
        round
    }

    /// 射手榜前 `n` 名（进球降序 → 助攻降序 → 姓名升序；只含进球 > 0 的球员）。
    pub fn top_scorers(&self, n: usize) -> Vec<&ScorerRow> {
        let mut rows: Vec<&ScorerRow> = self.scorers.iter().filter(|r| r.goals > 0).collect();
        rows.sort_by(|a, b| {
            b.goals
                .cmp(&a.goals)
                .then_with(|| b.assists.cmp(&a.assists))
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.club.cmp(&b.club))
        });
        rows.truncate(n);
        rows
    }

    /// 助攻榜前 `n` 名（助攻降序 → 进球降序 → 姓名升序；只含助攻 > 0 的球员）。
    pub fn top_assists(&self, n: usize) -> Vec<&ScorerRow> {
        let mut rows: Vec<&ScorerRow> = self.scorers.iter().filter(|r| r.assists > 0).collect();
        rows.sort_by(|a, b| {
            b.assists
                .cmp(&a.assists)
                .then_with(|| b.goals.cmp(&a.goals))
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.club.cmp(&b.club))
        });
        rows.truncate(n);
        rows
    }

    /// 赛季奖项：`(金靴, 助攻王)`（取射手榜/助攻榜第一；无数据时返回 None）。
    pub fn season_awards(&self) -> (Option<&ScorerRow>, Option<&ScorerRow>) {
        (self.top_scorers(1).into_iter().next(), self.top_assists(1).into_iter().next())
    }

    /// 序列化为紧凑文本存档（`KBSL4`）。
    ///
    /// 保存可变状态：联赛/玩家俱乐部/轮次/冠军/赛季号、积分榜、已完赛比赛的比分、射手榜/助攻榜、
    /// 玩家球队管理（阵型 / 技战术风格 / 首发 11 / 替补 7）；
    /// 俱乐部、赛程与种子积分榜属于静态数据，读档时从 `league_data.rs` 重新取。
    /// 以 `#` 开头的注释行会被解码器忽略（客户端可写入保存时间等元信息）。
    pub fn encode_save(&self) -> String {
        let mut out = String::with_capacity(1024 + self.table.len() * 24 + self.fixtures.len() * 8);
        out.push_str(LEAGUE_SAVE_MAGIC);
        out.push('\n');
        let champ = self.champion.map(|c| c as i32).unwrap_or(-1);
        out.push_str(&format!("{} {} {} {} {}\n", self.league, self.player_club, self.round, champ, self.season_no));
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
        out.push_str(&format!("{}\n", self.scorers.len()));
        for r in &self.scorers {
            // 姓名放在最后，按 4 个空格分隔字段 + 行尾剩余文本还原（姓名可含空格）
            out.push_str(&format!("{} {} {} {} {}\n", r.club, r.slot, r.goals, r.assists, r.name));
        }
        out.push_str(&format!("{}\n", self.setup.encode_line()));
        out
    }

    /// 从 `KBSL4` 文本存档还原联赛状态（兼容 `KBSL1`–`KBSL3`），并校验范围、轮次、比分与球队设置一致性。
    ///
    /// 任何损坏/篡改/版本不匹配都返回 `Err`，不会产生半初始化的状态。
    pub fn decode_save(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let magic = lines.next().ok_or_else(|| "存档为空".to_string())?;
        let legacy_v1 = magic == LEAGUE_SAVE_MAGIC_V1;
        let legacy_v2 = magic == LEAGUE_SAVE_MAGIC_V2;
        let legacy_v3 = magic == LEAGUE_SAVE_MAGIC_V3;
        if magic != LEAGUE_SAVE_MAGIC && !legacy_v1 && !legacy_v2 && !legacy_v3 {
            return Err(format!(
                "存档版本不匹配（期望 {LEAGUE_SAVE_MAGIC} / {LEAGUE_SAVE_MAGIC_V3} / {LEAGUE_SAVE_MAGIC_V2} / {LEAGUE_SAVE_MAGIC_V1}，收到 {magic}）"
            ));
        }
        let header: Vec<&str> = lines.next().ok_or_else(|| "存档缺少头部".to_string())?.split_whitespace().collect();
        let expect_fields = if legacy_v1 || legacy_v2 { 4 } else { 5 };
        if header.len() != expect_fields {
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
        let season_no = if expect_fields == 5 {
            let v = parse_u(header[4], "赛季序号")?;
            if v == 0 || v > 50 {
                return Err(format!("存档赛季序号越界: {v}"));
            }
            v as u16
        } else {
            1
        };
        let first_round: u16 = if season_no <= 1 { def.first_round } else { 1 };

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
            if round < first_round || round > def.total_rounds {
                return Err(format!("存档轮次越界: {round}（合法范围 {first_round}..={}）", def.total_rounds));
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
        let max_fixture_count = if season_no <= 1 {
            def.fixtures.len()
        } else {
            2 * (def.club_count - 1) * (def.club_count / 2)
        };
        if score_count > max_fixture_count {
            return Err(format!("存档比分数量越界: {score_count}"));
        }
        let mut fixtures: Vec<FixtureState> = if season_no <= 1 {
            def.fixtures.iter().map(fixture_from_def).collect()
        } else {
            generate_fixtures(def.club_count, season_no)
        };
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

        let scorers = if legacy_v1 {
            // 旧版存档无射手榜：以现实种子初始化（旧档期间进行的轮次无法追溯归属）
            def.scorer_seeds
                .iter()
                .map(|s| ScorerRow {
                    name: s.name.to_string(),
                    club: s.club,
                    slot: s.slot,
                    goals: s.goals,
                    assists: s.assists,
                })
                .collect()
        } else {
            let scorer_count = parse_u(
                lines.next().ok_or_else(|| "存档缺少射手榜行数".to_string())?,
                "射手榜行数",
            )? as usize;
            if scorer_count > 512 {
                return Err(format!("存档射手榜行数越界: {scorer_count}"));
            }
            let mut scorers: Vec<ScorerRow> = Vec::with_capacity(scorer_count);
            for k in 0..scorer_count {
                let line = lines.next().ok_or_else(|| format!("存档射手榜第 {} 行缺失", k + 1))?;
                // 前 4 个字段为 club / slot / goals / assists，第 5 段起为姓名（可能包含空格）
                let mut parts = line.splitn(5, ' ');
                let c = parts.next().ok_or_else(|| format!("存档射手榜第 {} 行格式错误", k + 1))?;
                let sl = parts.next().ok_or_else(|| format!("存档射手榜第 {} 行格式错误", k + 1))?;
                let g = parts.next().ok_or_else(|| format!("存档射手榜第 {} 行格式错误", k + 1))?;
                let a = parts.next().ok_or_else(|| format!("存档射手榜第 {} 行格式错误", k + 1))?;
                let name = parts.next().unwrap_or("").trim();
                let club = parse_u(c, "射手榜俱乐部")? as usize;
                if club >= def.club_count {
                    return Err(format!("存档射手榜俱乐部越界: {club}"));
                }
                let slot = parse_u(sl, "射手榜首发下标")? as u8;
                // 重新以 u32 校验范围，避免溢出
                let slot_raw = parse_u(sl, "射手榜首发下标")?;
                if slot_raw >= SQUAD_SIZE as u32 && slot != SCORER_SLOT_EXTERNAL {
                    return Err(format!("存档射手榜名单下标越界: {slot_raw}"));
                }
                let goals = parse_u(g, "射手榜进球")?;
                let assists = parse_u(a, "射手榜助攻")?;
                if goals > 999 || assists > 999 {
                    return Err(format!("存档射手榜数值越界: {goals}/{assists}"));
                }
                if name.is_empty() {
                    return Err(format!("存档射手榜第 {} 行缺少姓名", k + 1));
                }
                if slot != SCORER_SLOT_EXTERNAL && scorers.iter().any(|r| r.club == club as u8 && r.slot == slot) {
                    return Err(format!("存档射手榜存在重复球员（俱乐部 {club} / 首发 {slot}）"));
                }
                scorers.push(ScorerRow {
                    name: name.to_string(),
                    club: club as u8,
                    slot,
                    goals: goals as u16,
                    assists: assists as u16,
                });
            }
            scorers
        };

        let default_setup = || {
            TeamSetup::default_for(
                &CLUB_TEAMS[def.club_offset + player_club],
                club_seed(league, player_club).style,
            )
        };
        let setup = if magic == LEAGUE_SAVE_MAGIC {
            let line = lines.next().ok_or_else(|| "存档缺少球队管理设置".to_string())?;
            TeamSetup::decode_line(line)?
        } else {
            // KBSL1–KBSL3 无球队管理段：使用俱乐部默认阵型/首发/替补/现实流派
            default_setup()
        };

        Ok(Self {
            league,
            player_club,
            round,
            table,
            fixtures,
            champion,
            scorers,
            season_no,
            setup,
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

/// 生成双循环赛程（圆圈法）：偶数 `club_count` 队共 `2*(n-1)` 轮，每轮 `n/2` 场，
/// 每对球队主客各交手一次；`season_no` 轮转初始签位让不同赛季的赛程不完全相同。
/// 日期留空（`""`），由客户端展示为 `—`。
pub fn generate_fixtures(club_count: usize, season_no: u16) -> Vec<FixtureState> {
    assert!(club_count >= 2 && club_count % 2 == 0, "club_count 需为偶数");
    let n = club_count;
    let half = n - 1;
    let mut arr: Vec<usize> = (0..n).collect();
    let rot = (season_no as usize) % n;
    arr.rotate_left(rot);
    let mut fixtures = Vec::with_capacity(2 * half * (n / 2));
    for r in 0..half {
        for i in 0..n / 2 {
            let a = arr[i];
            let b = arr[n - 1 - i];
            // 交替主客场，避免同一球队长期主场
            let (home, away) = if (r + i) % 2 == 0 { (a, b) } else { (b, a) };
            fixtures.push(FixtureState {
                round: (r + 1) as u16,
                home: home as u8,
                away: away as u8,
                date: "",
                score: None,
            });
            fixtures.push(FixtureState {
                round: (half + r + 1) as u16,
                home: away as u8,
                away: home as u8,
                date: "",
                score: None,
            });
        }
        // 固定 arr[0]，其余顺时针轮转一位
        let last = arr[n - 1];
        for i in (2..n).rev() {
            arr.swap(i, i - 1);
        }
        arr[1] = last;
    }
    fixtures.sort_by_key(|f| f.round);
    fixtures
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

/// 单场 CPU 模拟的预期进球 `(主队, 客队)`：给定双方 `(进攻, 防守)` 评分 + 主场优势。
pub fn expected_goals_rated(home_attack: f32, home_defense: f32, away_attack: f32, away_defense: f32) -> (f32, f32) {
    let xh = (1.28 * (home_attack / away_defense.max(1.0)).powf(1.55) + 0.24).clamp(0.25, 3.8);
    let xa = (1.15 * (away_attack / home_defense.max(1.0)).powf(1.55)).clamp(0.20, 3.4);
    (xh, xa)
}

/// 单场 CPU 模拟的预期进球 `(主队, 客队)`：基于现实积分榜推导的攻防评分 + 主场优势。
pub fn expected_goals(home: &TeamDef, away: &TeamDef) -> (f32, f32) {
    expected_goals_rated(
        home.attack as f32,
        home.defense as f32,
        away.attack as f32,
        away.defense as f32,
    )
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
        assert!(decode("KBSL0\n0 0 1 -1 1\n").is_err(), "版本不匹配应拒绝");
        assert!(decode(&good.replace("KBSL4", "KBSL9")).is_err());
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
    #[test]
    fn scorer_board_seeded_and_full_season_invariants() {
        for league in 0..LEAGUES.len() {
            let def = &LEAGUES[league];
            let seed_goals: u32 = def.scorer_seeds.iter().map(|s| s.goals as u32).sum();
            let seed_assists: u32 = def.scorer_seeds.iter().map(|s| s.assists as u32).sum();
            assert!(!def.scorer_seeds.is_empty(), "{} 应有现实射手榜种子", def.name_zh);
            for s in def.scorer_seeds {
                assert!((s.club as usize) < def.club_count);
                assert!(s.slot < 11 || s.slot == SCORER_SLOT_EXTERNAL);
                assert!(!s.name.is_empty() && s.name.is_ascii());
            }
            let mut st = LeagueState::new(league, 0);
            assert_eq!(st.scorers.len(), def.scorer_seeds.len());
            // 种子榜首 = 现实射手榜进球最多者
            let top = &st.top_scorers(1)[0];
            let max_goals = def.scorer_seeds.iter().map(|s| s.goals).max().unwrap();
            assert_eq!(top.goals, max_goals, "{} 榜首应为种子最高进球", def.name_zh);
            // 种子榜按进球降序、同进球按助攻降序
            let board = st.top_scorers(200);
            for w in board.windows(2) {
                assert!(w[0].goals > w[1].goals || (w[0].goals == w[1].goals && w[0].assists >= w[1].assists));
            }
            let ab = st.top_assists(200);
            assert!(!ab.is_empty(), "{} 应有助攻种子", def.name_zh);
            for w in ab.windows(2) {
                assert!(w[0].assists > w[1].assists || (w[0].assists == w[1].assists && w[0].goals >= w[1].goals));
            }
            let awards = st.season_awards();
            assert_eq!(awards.0.unwrap().goals, max_goals);

            // 整季模拟：射手榜总进球 = 种子总进球 + 全部已完赛比赛进球；总助攻 >= 种子助攻
            let mut seed = 500 + league as u32;
            while !st.is_finished() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                st.simulate_round(seed);
            }
            let fixture_goals: u32 = st.fixtures.iter().map(|f| f.score.unwrap().0 as u32 + f.score.unwrap().1 as u32).sum();
            let scorer_goals: u32 = st.scorers.iter().map(|r| r.goals as u32).sum();
            let scorer_assists: u32 = st.scorers.iter().map(|r| r.assists as u32).sum();
            assert_eq!(scorer_goals, seed_goals + fixture_goals, "{} 射手榜总进球应守恒", def.name_zh);
            assert!(scorer_assists >= seed_assists, "{} 助攻只增不减", def.name_zh);
            assert!(scorer_assists <= scorer_goals + seed_assists, "{} 每粒进球至多 1 次助攻", def.name_zh);
            // 动态球员（首发 slot < 11）应已出现并累计
            assert!(st.scorers.iter().any(|r| r.slot < 11 && r.goals > 0), "{} CPU 模拟应产生新的进球记录", def.name_zh);
            // 榜单无重复 (club, slot<11)
            for (i, a) in st.scorers.iter().enumerate() {
                if a.slot < 11 {
                    assert!(!st.scorers[i + 1..].iter().any(|b| b.club == a.club && b.slot == a.slot));
                }
            }
        }
    }

    #[test]
    fn real_goal_events_credit_scorers_and_assists() {
        let mut st = LeagueState::new(0, 0); // 阿森纳
        let (opp, _is_home) = st.player_next_opponent().unwrap();
        let p_def = st.club_def(st.player_club);
        let o_def = st.club_def(opp);
        let p_scorer = p_def.players[9].name;
        let p_scorer2 = p_def.players[8].name;
        let o_scorer = o_def.players[9].name;
        let before = st.scorers.clone();
        let goals_of = |rows: &[ScorerRow], club: usize, name: &str| -> (u16, u16) {
            rows.iter().find(|r| r.club == club as u8 && r.name == name).map(|r| (r.goals, r.assists)).unwrap_or((0, 0))
        };
        let (pg0, _) = goals_of(&before, st.player_club, p_scorer);
        let (pg1, _) = goals_of(&before, st.player_club, p_scorer2);
        let (og0, _) = goals_of(&before, opp, o_scorer);
        let events = [
            RealGoalEvent { team: 0, scorer_name: p_scorer, scorer_num: p_def.players[9].number, own_goal: false },
            RealGoalEvent { team: 0, scorer_name: p_scorer2, scorer_num: p_def.players[8].number, own_goal: false },
            RealGoalEvent { team: 1, scorer_name: o_scorer, scorer_num: o_def.players[9].number, own_goal: false },
        ];
        assert!(st.record_player_result_with_events(2, 1, &events, 20261223));
        let after = &st.scorers;
        assert_eq!(goals_of(after, st.player_club, p_scorer).0, pg0 + 1, "玩家第 1 球应记到真实进球者");
        assert_eq!(goals_of(after, st.player_club, p_scorer2).0, pg1 + 1, "玩家第 2 球应记到真实进球者");
        assert_eq!(goals_of(after, opp, o_scorer).0, og0 + 1, "对手进球应记到对手真实进球者");
        // 对手的进球不应记到玩家球队
        let player_goal_gain: i32 = after
            .iter()
            .filter(|r| r.club as usize == st.player_club)
            .map(|r| r.goals as i32)
            .sum::<i32>()
            - before
                .iter()
                .filter(|r| r.club as usize == st.player_club)
                .map(|r| r.goals as i32)
                .sum::<i32>();
        assert_eq!(player_goal_gain, 2);

        // 事件不足（例如乌龙球被跳过）时，剩余进球由模拟兜底，总数仍守恒
        let mut st2 = LeagueState::new(0, 0);
        let before_c0: i32 = st2.scorers.iter().filter(|r| r.club == 0).map(|r| r.goals as i32).sum();
        let events2 = [RealGoalEvent { team: 0, scorer_name: "UNKNOWN PLAYER", scorer_num: 99, own_goal: false }];
        assert!(st2.record_player_result_with_events(2, 0, &events2, 7));
        let after_c0: i32 = st2.scorers.iter().filter(|r| r.club == 0).map(|r| r.goals as i32).sum();
        assert_eq!(after_c0, before_c0 + 2, "未匹配到的事件与缺失事件都应记为本队 2 粒进球");
    }

    #[test]
    fn legacy_kbsl1_and_kbsl2_saves_still_load() {
        let mut st = LeagueState::new(0, 3);
        st.record_player_result(1, 0, 88);
        let v3 = st.encode_save();
        let lines: Vec<&str> = v3.lines().collect();
        let n_scores: usize = lines[2 + 1 + 20].parse().unwrap();
        let cut = 1 + 1 + 1 + 20 + 1 + n_scores; // magic+header+rowcount+rows+scorecount+scores
        let header4 = lines[1].split_whitespace().take(4).collect::<Vec<_>>().join(" ");

        // KBSL1：4 字段头 + 无射手榜段落
        let mut v1_lines: Vec<String> = lines[..cut].iter().map(|s| s.to_string()).collect();
        v1_lines[0] = LEAGUE_SAVE_MAGIC_V1.to_string();
        v1_lines[1] = header4.clone();
        let v1 = v1_lines.join("\n") + "\n";
        let back = LeagueState::decode_save(&v1).expect("旧版 KBSL1 存档应兼容读取");
        assert_eq!(back.round, st.round);
        assert_eq!(back.table, st.table);
        assert_eq!(back.fixtures, st.fixtures);
        assert_eq!(back.champion, st.champion);
        assert_eq!(back.season_no, 1);
        // 旧档没有射手榜：以现实种子初始化
        let fresh = LeagueState::new(0, 3);
        assert_eq!(back.scorers, fresh.scorers);

        // KBSL2：4 字段头 + 含射手榜段落（内容与 KBSL3 相同，只是没有赛季号）
        let mut v2_lines: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        v2_lines[0] = LEAGUE_SAVE_MAGIC_V2.to_string();
        v2_lines[1] = header4;
        let v2 = v2_lines.join("\n") + "\n";
        let back2 = LeagueState::decode_save(&v2).expect("旧版 KBSL2 存档应兼容读取");
        assert_eq!(back2, st, "KBSL2 读入后应与原状态一致");
    }

    #[test]
    fn generated_schedule_is_complete_double_round_robin() {
        for &n in &[18usize, 20] {
            let f2 = generate_fixtures(n, 2);
            let f3 = generate_fixtures(n, 3);
            assert_eq!(f2.len(), 2 * (n - 1) * n / 2);
            assert_ne!(f2, f3, "不同赛季签位轮转后赛程应不同");
            for f in [&f2, &f3] {
                // 每轮每队恰好一场
                for rd in 1..=(2 * (n - 1)) as u16 {
                    let mut cnt = vec![0usize; n];
                    let mut games = 0;
                    for m in f.iter().filter(|m| m.round == rd) {
                        assert_ne!(m.home, m.away);
                        cnt[m.home as usize] += 1;
                        cnt[m.away as usize] += 1;
                        games += 1;
                    }
                    assert_eq!(games, n / 2);
                    assert!(cnt.iter().all(|&c| c == 1), "第 {rd} 轮每队应恰好一场");
                }
                // 每个有序对 (主, 客) 恰好一次
                let mut seen = std::collections::HashSet::new();
                for m in f {
                    assert!(seen.insert((m.home, m.away)), "重复对阵 {} vs {}", m.home, m.away);
                    assert!(m.score.is_none() && m.date.is_empty());
                }
                assert_eq!(seen.len(), n * (n - 1));
                for a in 0..n {
                    for b in 0..n {
                        if a != b {
                            assert!(seen.contains(&(a as u8, b as u8)));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn next_season_resets_and_plays_through_with_save_roundtrip() {
        let mut st = LeagueState::new(0, 7);
        assert!(st.next_season().is_none(), "赛季未结束不能开启下一赛季");
        let mut seed = 424242u32;
        while !st.is_finished() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            st.simulate_round(seed);
        }
        // 赛季 1 结束后进入赛季 2
        let mut s2 = st.next_season().expect("赛季结束后应可开启下一赛季");
        assert_eq!(s2.season_no, 2);
        assert_eq!(s2.season_label(), "2027-28");
        assert_eq!(s2.round, 1);
        assert_eq!(s2.first_round(), 1);
        assert_eq!(s2.champion, None);
        assert!(!s2.is_finished());
        assert!(s2.scorers.is_empty(), "新赛季射手榜应清空");
        assert_eq!(s2.fixtures.len(), 380);
        assert!(s2.table.iter().all(|r| r.played == 0 && r.points == 0));
        assert_eq!(s2.player_club, 7);
        assert_eq!(s2.player_team_id(), st.player_team_id());

        // 新赛季踢 5 轮后存档往返
        for _ in 0..5 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            s2.simulate_round(seed);
        }
        assert_eq!(s2.round, 6);
        let text = s2.encode_save();
        let back = LeagueState::decode_save(&text).expect("赛季 2 进行中存档应可解码");
        assert_eq!(back, s2, "赛季 2 存档往返一致（赛程由赛季号重建）");
        assert_eq!(back.fixtures.len(), 380);
        assert!(back.fixtures.iter().filter(|f| f.round < 6).all(|f| f.score.is_some()));
        assert!(back.fixtures.iter().filter(|f| f.round >= 6).all(|f| f.score.is_none()));

        // 踢完赛季 2：所有球队 38 场，冠军结算；存档往返后还能进入赛季 3
        while !s2.is_finished() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            s2.simulate_round(seed);
        }
        assert!(s2.champion.is_some());
        assert!(s2.table.iter().all(|r| r.played == 38));
        let back = LeagueState::decode_save(&s2.encode_save()).expect("赛季 2 结束存档应可解码");
        assert_eq!(back, s2);
        let s3 = back.next_season().expect("赛季 2 结束后应可开启赛季 3");
        assert_eq!(s3.season_no, 3);
        assert_eq!(s3.season_label(), "2028-29");
        assert_eq!(s3.round, 1);
        // 赛季 3 首轮即每队一场，且第 1 轮全部未赛
        assert_eq!(s3.current_round_indices().len(), 10);
        let player_fx = s3.player_fixture_index();
        assert!(player_fx.is_some(), "新赛季首轮玩家应有比赛");
    }

    #[test]
    fn save_rejects_bad_season_header() {
        let mut st = LeagueState::new(0, 0);
        st.record_player_result(1, 0, 9);
        let good = st.encode_save();
        let lines: Vec<String> = good.lines().map(|s| s.to_string()).collect();
        let decode = |v: &[String]| LeagueState::decode_save(&v.join("\n"));
        assert!(decode(&lines).is_ok());
        // 赛季号 0 / 99
        for bad_season in ["0", "99"] {
            let mut v = lines.clone();
            v[1] = format!("{} {} {} {} {}", 0, 0, 17, -1, bad_season);
            assert!(decode(&v).is_err(), "非法赛季号应拒绝: {bad_season}");
        }
        // 赛季 2 档不允许 round=0；允许 round=18（进行中）但必须重建 380 场赛程
        let mut v = lines.clone();
        v[1] = "0 0 18 -1 2".to_string();
        assert!(decode(&v).is_err(), "赛季 2 存档含第 1 赛季已完赛比分数量与轮次不符应拒绝");
        let mut v = lines.clone();
        v[1] = "0 0 0 -1 2".to_string();
        assert!(decode(&v).is_err(), "赛季 2 轮次 0 应拒绝");
    }

    #[test]
    fn save_rejects_bad_scorer_section() {
        let mut st = LeagueState::new(0, 0);
        st.record_player_result(2, 0, 5);
        let good = st.encode_save();
        let lines: Vec<&str> = good.lines().collect();
        let idx = lines.len() - 2 - st.scorers.len(); // scorer count line（末行为球队管理段）
        let decode = |v: &[String]| LeagueState::decode_save(&v.join("\n"));
        // 基础正向确认
        assert!(decode(&lines.iter().map(|s| s.to_string()).collect::<Vec<_>>()).is_ok());

        // 射手榜俱乐部越界
        let base_line = lines[idx + 1].to_string();
        let parts: Vec<&str> = base_line.splitn(5, ' ').collect();
        let mut bad: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        bad[idx + 1] = format!("99 {} {} {} {}", parts[1], parts[2], parts[3], parts[4]);
        assert!(decode(&bad).is_err());

        // 替补席名单下标 11..18 合法（换人后替补进球会记到 11..17）
        let mut ok_bench: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        ok_bench[idx + 1] = format!("{} 17 {} {} {}", parts[0], parts[2], parts[3], parts[4]);
        assert!(decode(&ok_bench).is_ok(), "名单下标 17 应为合法替补槽位");

        // 首发/替补下标越界（不是 255 且 >= 18）
        let mut bad: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        bad[idx + 1] = format!("{} 25 {} {} {}", parts[0], parts[2], parts[3], parts[4]);
        assert!(decode(&bad).is_err());

        // 重复 (club, slot<11)
        let mut bad: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        let dup = bad[idx + 1].clone();
        bad[idx + 2] = dup;
        assert!(decode(&bad).is_err(), "重复首发球员应拒绝");

        // 姓名为空
        let mut bad: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        bad[idx + 1] = format!("{} {} {} {}", parts[0], parts[1], parts[2], parts[3]);
        assert!(decode(&bad).is_err(), "缺少姓名应拒绝");

        // 行数多于实际
        let mut bad: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        bad[idx] = (st.scorers.len() + 1).to_string();
        assert!(decode(&bad).is_err(), "行数不符应拒绝");
    }

    #[test]
    fn team_management_changes_lineup_scorers_and_roundtrips() {
        use crate::team_manage::TeamStyle;
        use crate::teams::Formation;
        let mut st = LeagueState::new(0, 4);
        assert!(st.setup.is_valid());
        let club = st.player_club;
        let t = st.club_def(club);
        // 找到首发中射术最高的前锋与替补席上的前锋
        let star_slot = (0..11)
            .max_by_key(|&i| {
                let p = squad_player(t, st.setup.starters[i]);
                (p.role == PlayerRole::Fwd, p.shoot_acc, p.shoot_power)
            })
            .unwrap();
        let star_idx = st.setup.starters[star_slot];
        let bench_fwd = (11..SQUAD_SIZE as u8)
            .find(|&i| squad_player(t, i).role == PlayerRole::Fwd)
            .expect("18 人名单替补席应有前锋");
        assert!(st.setup.swap_indices(star_idx, bench_fwd));
        assert_eq!(st.setup.starters[star_slot], bench_fwd);
        assert!(st.setup.bench.contains(&star_idx));
        assert!(st.setup.is_valid());

        // 阵型与风格切换
        st.setup.set_formation(t, Formation::F532);
        st.setup.style = TeamStyle::HighPress;
        assert!(st.setup.is_valid());
        assert!(st.setup.starters.contains(&bench_fwd), "换上的替补应仍在首发集合");
        assert!(!st.setup.starters.contains(&star_idx));
        let (atk, def) = st.setup.effective_ratings(t);
        assert!(atk.is_finite() && def.is_finite() && atk >= 50.0 && def >= 50.0);

        // 玩家实踢：换上首发的替补进球记到其名单下标（11..17）；被撤下者不再得分
        let bench_name = squad_player(t, bench_fwd).name;
        let goals_before: u16 = st.scorers.iter().filter(|r| r.club == club as u8 && r.slot == bench_fwd).map(|r| r.goals).sum();
        let star_before: u16 = st.scorers.iter().filter(|r| r.club == club as u8 && r.slot == star_idx).map(|r| r.goals).sum();
        let events = [RealGoalEvent { team: 0, scorer_name: bench_name, scorer_num: squad_player(t, bench_fwd).number, own_goal: false }];
        assert!(st.record_player_result_with_events(1, 0, &events, 20261224));
        let goals_after: u16 = st.scorers.iter().filter(|r| r.club == club as u8 && r.slot == bench_fwd).map(|r| r.goals).sum();
        assert_eq!(goals_after, goals_before + 1, "换上首发的替补进球应记入 18 人名单下标 {bench_fwd}");
        let row = st.scorers.iter().find(|r| r.club == club as u8 && r.slot == bench_fwd).unwrap();
        assert_eq!(row.name, bench_name);
        let star_after: u16 = st.scorers.iter().filter(|r| r.club == club as u8 && r.slot == star_idx).map(|r| r.goals).sum();
        assert_eq!(star_after, star_before, "被换到替补席的球员不应再进球");

        // 后续 CPU 模拟同样只从当前首发记分：被撤下者进球数不再增加
        for seed in [11u32, 12, 13] {
            st.simulate_round(seed);
        }
        let star_after_sim: u16 = st.scorers.iter().filter(|r| r.club == club as u8 && r.slot == star_idx).map(|r| r.goals).sum();
        assert_eq!(star_after_sim, star_before, "CPU 模拟不应再给替补席上的原主力记进球");
        // 当前首发中的任意动态进球者必须是首发名单成员
        let starters: std::collections::HashSet<u8> = st.setup.starters.iter().copied().collect();
        for r in st.scorers.iter().filter(|r| r.club == club as u8 && r.slot != SCORER_SLOT_EXTERNAL) {
            if r.slot >= 11 {
                assert!(starters.contains(&r.slot), "非首发名单下标不应出现新增进球行: slot={}", r.slot);
            }
        }

        // 存档往返保留全部球队管理设置
        let text = st.encode_save();
        assert!(text.starts_with("KBSL4\n"));
        let back = LeagueState::decode_save(&text).expect("KBSL4 应可解码");
        assert_eq!(back, st);
        assert_eq!(back.setup.formation, Formation::F532);
        assert_eq!(back.setup.style, TeamStyle::HighPress);
        assert_eq!(back.setup.starters[star_slot], bench_fwd);
    }

    #[test]
    fn legacy_kbsl3_save_loads_with_default_team_setup() {
        use crate::team_manage::TeamStyle;
        use crate::teams::Formation;
        let mut st = LeagueState::new(2, 5);
        st.record_player_result(2, 1, 42);
        let t = st.club_def(st.player_club);
        st.setup.set_formation(t, Formation::F352);
        st.setup.style = TeamStyle::Counter;
        assert!(st.setup.swap_indices(9, 15));
        let v4 = st.encode_save();
        let mut lines: Vec<String> = v4.lines().map(|s| s.to_string()).collect();
        let last = lines.pop().expect("KBSL4 末行应为球队管理段");
        assert_eq!(last, st.setup.encode_line());
        lines[0] = LEAGUE_SAVE_MAGIC_V3.to_string();
        let v3 = lines.join("\n") + "\n";
        let back = LeagueState::decode_save(&v3).expect("旧版 KBSL3 存档应兼容读取");
        assert_eq!(back.round, st.round);
        assert_eq!(back.table, st.table);
        assert_eq!(back.fixtures, st.fixtures);
        assert_eq!(back.champion, st.champion);
        assert_eq!(back.scorers, st.scorers);
        assert_eq!(back.season_no, st.season_no);
        assert_eq!(
            back.setup,
            TeamSetup::default_for(t, club_seed(st.league, st.player_club).style),
            "旧档应回落到俱乐部默认阵型/首发/替补/流派"
        );
        assert_ne!(back.setup, st.setup);
        // 旧档读入后可继续修改设置并存成 KBSL4
        let mut upgraded = back;
        upgraded.setup.set_formation(t, Formation::F442);
        let round = LeagueState::decode_save(&upgraded.encode_save()).unwrap();
        assert_eq!(round.setup.formation, Formation::F442);
    }

    #[test]
    fn save_rejects_bad_or_missing_team_setup_section() {
        let mut st = LeagueState::new(0, 0);
        st.record_player_result(1, 0, 5);
        let good = st.encode_save();
        let lines: Vec<String> = good.lines().map(|s| s.to_string()).collect();
        let last = lines.len() - 1;
        let toks: Vec<&str> = lines[last].split_whitespace().collect();
        assert_eq!(toks.len(), 2 + SQUAD_SIZE);
        let decode = |v: &[String]| LeagueState::decode_save(&v.join("\n"));
        assert!(decode(&lines).is_ok());

        // 缺少球队管理段（截断）
        assert!(decode(&lines[..last]).is_err(), "缺少球队设置行应拒绝");
        // 段内字段缺失/过多
        let mut bad = lines.clone();
        bad[last] = toks[..toks.len() - 1].join(" ");
        assert!(decode(&bad).is_err());
        let mut bad = lines.clone();
        bad[last] = format!("{} 0", bad[last]);
        assert!(decode(&bad).is_err());
        // 阵型 / 风格越界
        let mut bad = lines.clone();
        let mut t = toks.clone();
        t[0] = "6";
        bad[last] = t.join(" ");
        assert!(decode(&bad).is_err());
        let mut bad = lines.clone();
        let mut t = toks.clone();
        t[1] = "4";
        bad[last] = t.join(" ");
        assert!(decode(&bad).is_err());
        // 名单下标越界 / 重复
        let mut bad = lines.clone();
        let mut t = toks.clone();
        t[2] = "18";
        bad[last] = t.join(" ");
        assert!(decode(&bad).is_err());
        let mut bad = lines.clone();
        let mut t = toks.clone();
        let dup_tok = t[3];
        t[5] = dup_tok;
        bad[last] = t.join(" ");
        assert!(decode(&bad).is_err(), "重复名单下标应拒绝");
    }

    #[test]
    fn next_season_keeps_custom_team_setup_and_ratings_match_defaults() {
        use crate::team_manage::TeamStyle;
        use crate::teams::Formation;
        // expected_goals_rated 与 expected_goals 对默认球队一致
        for (h, a) in [(0usize, 1usize), (20, 36), (40, 55), (60, 70), (80, 90)] {
            let (hd, ad) = (&CLUB_TEAMS[h], &CLUB_TEAMS[a]);
            assert_eq!(expected_goals(hd, ad), expected_goals_rated(hd.attack as f32, hd.defense as f32, ad.attack as f32, ad.defense as f32));
        }
        // 默认设置 + 均衡风格的换算等于原始评分
        let t = &CLUB_TEAMS[47];
        let mut setup = TeamSetup::default_for(t, 1);
        setup.style = TeamStyle::Balanced;
        let (atk, def) = setup.effective_ratings(t);
        assert!((atk - t.attack as f32).abs() < 0.01 && (def - t.defense as f32).abs() < 0.01);

        // 自定义设置跨赛季保留
        let mut st = LeagueState::new(1, 3);
        let t = st.club_def(st.player_club);
        st.setup.set_formation(t, Formation::F4231);
        st.setup.style = TeamStyle::Possession;
        assert!(st.setup.swap_indices(10, 14));
        let custom = st.setup.clone();
        let mut seed = 9001u32;
        while !st.is_finished() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            st.simulate_round(seed);
        }
        let next = st.next_season().expect("赛季结束应可开启下一季");
        assert_eq!(next.setup, custom, "新赛季应保留球队管理设置");
        let back = LeagueState::decode_save(&next.encode_save()).expect("新赛季 KBSL4 应可解码");
        assert_eq!(back.setup, custom);
    }

}
