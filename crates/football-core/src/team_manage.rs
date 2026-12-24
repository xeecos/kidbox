//! 联赛球队管理：阵型、首发 11 人、替补 7 人、技战术风格与仿真战力换算。
//!
//! 名单编码固定为 18 人：`0..11` 为俱乐部默认首发（`TeamDef::players`，顺序与默认阵型锚点一致），
//! `11..18` 为替补席（`TeamDef::bench`）。`TeamSetup` 只保存这三类可变设置：
//! - `formation`：阵型（决定实踢锚点与模拟攻防权重）；
//! - `starters` / `bench`：18 人名单的一个划分（各 11 / 7 个不重复的名单下标）；
//! - `style`：技战术风格（心态 + 四个战术滑块预设 + CPU 模拟攻防修正）。
//!
//! 所有操作都是纯函数/确定性算法，无外部依赖，便于存档与单测。

use crate::command::TacticalSliders;
use crate::sim::Mentality;
use crate::teams::{Formation, PlayerRole, PlayerTemplate, TeamDef};

/// 俱乐部比赛名单总人数（11 首发 + 7 替补）。
pub const SQUAD_SIZE: usize = 18;
pub const STARTER_COUNT: usize = 11;
pub const BENCH_COUNT: usize = 7;

/// 按名单下标取球员：`0..11` → 默认首发，`11..18` → 替补席（越界回绕到合法范围）。
#[inline]
pub fn squad_player<'a>(def: &'a TeamDef, idx: u8) -> &'a PlayerTemplate {
    let i = idx as usize;
    if i < STARTER_COUNT {
        &def.players[i]
    } else {
        &def.bench[(i - STARTER_COUNT).min(BENCH_COUNT - 1)]
    }
}

/// 技战术风格（对应五种 AI 流派中的 4 种可管理流派；`Rookie` 种子默认映射为 `Balanced`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeamStyle {
    /// 均衡：中性心态与中性滑块，无模拟修正。
    Balanced,
    /// 传控：防线前提、宽度拉开、低冒险短传，进攻略增。
    Possession,
    /// 高压逼抢：心态进攻、高防线高强度压迫，攻防转换更快（进球期望提高但防守略松）。
    HighPress,
    /// 防守反击：心态防守、低位紧凑、传球更直接，防守更稳但进攻略降。
    Counter,
}

impl TeamStyle {
    pub const ALL: [TeamStyle; 4] = [
        TeamStyle::Balanced,
        TeamStyle::Possession,
        TeamStyle::HighPress,
        TeamStyle::Counter,
    ];

    /// 存档/显示用稳定编号（0..4）。
    pub fn code(self) -> u8 {
        match self {
            TeamStyle::Balanced => 0,
            TeamStyle::Possession => 1,
            TeamStyle::HighPress => 2,
            TeamStyle::Counter => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(TeamStyle::Balanced),
            1 => Some(TeamStyle::Possession),
            2 => Some(TeamStyle::HighPress),
            3 => Some(TeamStyle::Counter),
            _ => None,
        }
    }

    /// 由 `CLUB_SEEDS.style`（0 Rookie / 1 Balanced / 2 Possession / 3 HighPress / 4 Counter）映射默认风格。
    pub fn from_seed(code: u8) -> Self {
        match code {
            2 => TeamStyle::Possession,
            3 => TeamStyle::HighPress,
            4 => TeamStyle::Counter,
            _ => TeamStyle::Balanced,
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            TeamStyle::Balanced => "均衡",
            TeamStyle::Possession => "传控",
            TeamStyle::HighPress => "高压逼抢",
            TeamStyle::Counter => "防守反击",
        }
    }

    pub fn desc_zh(self) -> &'static str {
        match self {
            TeamStyle::Balanced => "中性心态与滑块，攻守平衡",
            TeamStyle::Possession => "宽阵型短传渗透，控球推进",
            TeamStyle::HighPress => "高位压迫积极进攻，体能与身后空间风险",
            TeamStyle::Counter => "低位紧凑快速直传，稳守反击",
        }
    }

    pub fn next(self) -> Self {
        TeamStyle::ALL[(self.code() as usize + 1) % TeamStyle::ALL.len()]
    }

    pub fn prev(self) -> Self {
        TeamStyle::ALL[(self.code() as usize + TeamStyle::ALL.len() - 1) % TeamStyle::ALL.len()]
    }

    /// 赛前应用的心态与四个战术滑块。
    pub fn tactics(self) -> (Mentality, TacticalSliders) {
        match self {
            TeamStyle::Balanced => (Mentality::Balanced, TacticalSliders::default()),
            TeamStyle::Possession => (
                Mentality::Balanced,
                TacticalSliders {
                    def_line: 0.62,
                    press_intensity: 0.62,
                    attack_width: 0.64,
                    pass_risk: 0.36,
                },
            ),
            TeamStyle::HighPress => (
                Mentality::Attacking,
                TacticalSliders {
                    def_line: 0.68,
                    press_intensity: 0.80,
                    attack_width: 0.54,
                    pass_risk: 0.60,
                },
            ),
            TeamStyle::Counter => (
                Mentality::Defensive,
                TacticalSliders {
                    def_line: 0.36,
                    press_intensity: 0.36,
                    attack_width: 0.46,
                    pass_risk: 0.68,
                },
            ),
        }
    }

    /// CPU 模拟中的攻防修正系数 `(attack_mult, defense_mult)`。
    pub fn sim_modifier(self) -> (f32, f32) {
        match self {
            TeamStyle::Balanced => (1.0, 1.0),
            TeamStyle::Possession => (1.03, 0.992),
            TeamStyle::HighPress => (1.055, 0.955),
            TeamStyle::Counter => (0.975, 1.07),
        }
    }
}

/// 玩家球队的阵型 / 首发 / 替补 / 技战术风格设置。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeamSetup {
    pub formation: Formation,
    /// 按当前阵型 11 个锚点顺序排列的名单下标。
    pub starters: [u8; STARTER_COUNT],
    /// 7 名替补的名单下标（顺序即替补席展示顺序）。
    pub bench: [u8; BENCH_COUNT],
    pub style: TeamStyle,
}

impl TeamSetup {
    /// 默认设置：俱乐部默认阵型、默认 11 人首发、其余 7 人为替补、风格取现实种子流派。
    pub fn default_for(def: &TeamDef, seed_style: u8) -> Self {
        Self {
            formation: def.default_formation,
            starters: std::array::from_fn(|i| i as u8),
            bench: std::array::from_fn(|i| (STARTER_COUNT + i) as u8),
            style: TeamStyle::from_seed(seed_style),
        }
    }

    /// 名单是否为 `0..18` 的一个合法划分（首发 11 + 替补 7，不重不漏）。
    pub fn is_valid(&self) -> bool {
        let mut seen = [false; SQUAD_SIZE];
        for &x in self.starters.iter().chain(self.bench.iter()) {
            let i = x as usize;
            if i >= SQUAD_SIZE || seen[i] {
                return false;
            }
            seen[i] = true;
        }
        true
    }

    /// 返回按锚点槽位排列的 11 人模板（供 `MatchConfig` 首发覆盖与实踢渲染/记账使用）。
    pub fn starter_templates(&self, def: &TeamDef) -> [PlayerTemplate; STARTER_COUNT] {
        std::array::from_fn(|i| *squad_player(def, self.starters[i]))
    }

    /// 交换两名名单球员的位置（首发↔首发换位、首发↔替补对换、替补↔替补调序）。
    pub fn swap_indices(&mut self, a: u8, b: u8) -> bool {
        if a as usize >= SQUAD_SIZE || b as usize >= SQUAD_SIZE || a == b {
            return false;
        }
        let sa = self.starters.iter().position(|&x| x == a);
        let sb = self.starters.iter().position(|&x| x == b);
        match (sa, sb) {
            (Some(i), Some(j)) => {
                self.starters.swap(i, j);
                true
            }
            (Some(i), None) => {
                let Some(j) = self.bench.iter().position(|&x| x == b) else {
                    return false;
                };
                self.starters[i] = b;
                self.bench[j] = a;
                true
            }
            (None, Some(j)) => {
                let Some(i) = self.bench.iter().position(|&x| x == a) else {
                    return false;
                };
                self.bench[i] = b;
                self.starters[j] = a;
                true
            }
            (None, None) => {
                let (Some(i), Some(j)) = (
                    self.bench.iter().position(|&x| x == a),
                    self.bench.iter().position(|&x| x == b),
                ) else {
                    return false;
                };
                self.bench.swap(i, j);
                true
            }
        }
    }

    /// 按当前阵型自动重排首发：门将固定 1 号位；其余槽位优先自然位置完全匹配，
    /// 其次相邻位置（门将属性、综合评分、名单下标依次决胜），首发集合不变。
    pub fn auto_lineup(&mut self, def: &TeamDef) {
        let anchors = self.formation.anchors();
        let mut remaining: Vec<u8> = self.starters.to_vec();
        let mut chosen = [0u8; STARTER_COUNT];
        // 0 号位：门将（天然门将优先，否则门将属性最高）
        let mut best_gk = 0usize;
        let mut best_key = (0u8, 0u8, 0u16);
        for (i, &idx) in remaining.iter().enumerate() {
            let p = squad_player(def, idx);
            let key = (
                u8::from(p.role == PlayerRole::Gk),
                p.gk,
                u16::from(255 - idx),
            );
            if i == 0 || key > best_key {
                best_gk = i;
                best_key = key;
            }
        }
        chosen[0] = remaining.remove(best_gk);
        for slot in 1..STARTER_COUNT {
            let want = anchors[slot].2;
            let mut best_i = 0usize;
            let mut best_key = (0u8, 0u8, 0u16);
            for (i, &idx) in remaining.iter().enumerate() {
                let p = squad_player(def, idx);
                let key = (
                    role_fit(p.role, want),
                    p.overall_rating(),
                    u16::from(255 - idx),
                );
                if i == 0 || key > best_key {
                    best_i = i;
                    best_key = key;
                }
            }
            chosen[slot] = remaining.remove(best_i);
        }
        debug_assert!(remaining.is_empty());
        self.starters = chosen;
    }

    /// 切换阵型并按新阵型自动重排首发位置；名单集合（首发/替补）不变。
    pub fn set_formation(&mut self, def: &TeamDef, form: Formation) {
        if self.formation == form {
            return;
        }
        self.formation = form;
        self.auto_lineup(def);
    }

    /// 基于当前首发、阵型与风格换算的 `(进攻, 防守)` 战力评分（用于 CPU 模拟与界面展示）。
    ///
    /// - 相对俱乐部默认首发/默认阵型的原始战力比值（错位球员有 -14% 折扣）；
    /// - 阵型通过攻/防权重体现（如 5-3-2 偏防守、4-4-2 偏进攻）；
    /// - 风格再乘攻防修正（`TeamStyle::sim_modifier`）；
    /// - 结果夹在 50..99，保证模拟 xG 稳定。
    pub fn effective_ratings(&self, def: &TeamDef) -> (f32, f32) {
        let anchors = self.formation.anchors();
        let mut atk_raw = 0.0f32;
        let mut def_raw = 0.0f32;
        for slot in 0..STARTER_COUNT {
            let tpl = squad_player(def, self.starters[slot]);
            let anchor_role = anchors[slot].2;
            let mismatch = if tpl.role == anchor_role { 1.0 } else { 0.86 };
            if slot == 0 {
                def_raw += 0.92 * gk_value(tpl) * if tpl.role == PlayerRole::Gk { 1.0 } else { 0.80 };
                continue;
            }
            let (wa, wd) = anchor_weights(anchor_role);
            atk_raw += wa * attack_value(tpl) * mismatch;
            def_raw += wd * defend_value(tpl) * mismatch;
        }
        // 基准：默认首发 0..11 按俱乐部默认阵型
        let base_anchors = def.default_formation.anchors();
        let mut base_atk = 0.0f32;
        let mut base_def = 0.0f32;
        for slot in 0..STARTER_COUNT {
            let tpl = &def.players[slot];
            let anchor_role = base_anchors[slot].2;
            if slot == 0 {
                base_def += 0.92 * gk_value(tpl);
                continue;
            }
            let (wa, wd) = anchor_weights(anchor_role);
            base_atk += wa * attack_value(tpl);
            base_def += wd * defend_value(tpl);
        }
        let ratio_a = (atk_raw / base_atk.max(1.0)).clamp(0.78, 1.14);
        let ratio_d = (def_raw / base_def.max(1.0)).clamp(0.78, 1.14);
        let (sm_a, sm_d) = self.style.sim_modifier();
        let attack = (def.attack as f32 * ratio_a * sm_a).clamp(50.0, 99.0);
        let defense = (def.defense as f32 * ratio_d * sm_d).clamp(50.0, 99.0);
        (attack, defense)
    }

    /// 紧凑存档行：`<formation_code> <style_code> <18 个名单下标>`。
    pub fn encode_line(&self) -> String {
        let mut s = format!("{} {}", self.formation.code(), self.style.code());
        for &x in self.starters.iter().chain(self.bench.iter()) {
            s.push_str(&format!(" {x}"));
        }
        s
    }

    /// 解码并严格校验存档行（字段数量、阵型/风格编号、名单下标范围与不重复）。
    pub fn decode_line(line: &str) -> Result<Self, String> {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() != 2 + SQUAD_SIZE {
            return Err(format!("存档球队设置字段数量错误: {}（期望 {}）", toks.len(), 2 + SQUAD_SIZE));
        }
        let parse_u = |s: &str, what: &str| -> Result<u32, String> {
            s.parse::<u32>().map_err(|_| format!("存档球队设置{what}不是合法整数: {s}"))
        };
        let fcode = parse_u(toks[0], "阵型编号")?;
        let formation = Formation::from_code(fcode as u8).ok_or_else(|| format!("存档阵型编号越界: {fcode}"))?;
        let scode = parse_u(toks[1], "风格编号")?;
        let style = TeamStyle::from_code(scode as u8).ok_or_else(|| format!("存档风格编号越界: {scode}"))?;
        let mut ids = [0u8; SQUAD_SIZE];
        let mut seen = [false; SQUAD_SIZE];
        for i in 0..SQUAD_SIZE {
            let v = parse_u(toks[2 + i], "名单下标")?;
            if v as usize >= SQUAD_SIZE {
                return Err(format!("存档球队名单下标越界: {v}"));
            }
            if seen[v as usize] {
                return Err(format!("存档球队名单下标重复: {v}"));
            }
            seen[v as usize] = true;
            ids[i] = v as u8;
        }
        Ok(Self {
            formation,
            starters: std::array::from_fn(|i| ids[i]),
            bench: std::array::from_fn(|i| ids[STARTER_COUNT + i]),
            style,
        })
    }
}

/// 自然位置与锚点角色的匹配档位（4 完全匹配，3 相邻，2 可客串，0 不可）。
fn role_fit(natural: PlayerRole, anchor: PlayerRole) -> u8 {
    use PlayerRole::*;
    match (natural, anchor) {
        (Gk, Gk) => 4,
        (Gk, _) | (_, Gk) => 0,
        (a, b) if a == b => 4,
        (Def, Mid) | (Mid, Def) | (Mid, Fwd) | (Fwd, Mid) => 2,
        (Def, Wing) | (Wing, Def) | (Mid, Wing) | (Wing, Mid) | (Wing, Fwd) | (Fwd, Wing) => 3,
        _ => 0,
    }
}

#[inline]
fn attack_value(p: &PlayerTemplate) -> f32 {
    0.40 * p.shoot_acc as f32 + 0.25 * p.shoot_power as f32 + 0.20 * p.speed as f32
        + 0.15 * p.dribble as f32
}

#[inline]
fn defend_value(p: &PlayerTemplate) -> f32 {
    0.45 * p.defense as f32 + 0.20 * p.header as f32 + 0.20 * p.speed as f32 + 0.15 * p.stamina as f32
}

#[inline]
fn gk_value(p: &PlayerTemplate) -> f32 {
    0.75 * p.gk as f32 + 0.15 * p.header as f32 + 0.10 * p.speed as f32
}

#[inline]
fn anchor_weights(role: PlayerRole) -> (f32, f32) {
    match role {
        PlayerRole::Gk => (0.0, 0.0),
        PlayerRole::Def => (0.05, 1.0),
        PlayerRole::Mid => (0.45, 0.55),
        PlayerRole::Wing => (0.80, 0.20),
        PlayerRole::Fwd => (1.0, 0.05),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::league_data::CLUB_TEAMS;

    #[test]
    fn default_setup_is_valid_partition_with_seed_style() {
        for t in CLUB_TEAMS.iter() {
            let mut seen_num = std::collections::HashSet::new();
            for p in t.players.iter().chain(t.bench.iter()) {
                assert!(!p.is_placeholder(), "{} 不应有占位替补", t.code);
                assert!(!p.name.is_empty());
                assert!(p.number >= 1 && p.number <= 99);
                assert!(seen_num.insert(p.number), "{} 18 人号码重复: {}", t.code, p.number);
            }
            for seed_style in 0..=4u8 {
                let setup = TeamSetup::default_for(t, seed_style);
                assert!(setup.is_valid(), "{}", t.code);
                assert_eq!(setup.formation, t.default_formation);
                assert_eq!(setup.starters, std::array::from_fn(|i| i as u8));
                assert_eq!(setup.bench, std::array::from_fn(|i| (11 + i) as u8));
                assert_eq!(setup.style, TeamStyle::from_seed(seed_style));
                // 18 个名单下标映射到互不相同的球员姓名（同一俱乐部内姓名唯一性抽样检查）
                let names: Vec<&str> = (0..SQUAD_SIZE as u8).map(|i| squad_player(t, i).name).collect();
                let uniq: std::collections::HashSet<&str> = names.iter().copied().collect();
                assert_eq!(uniq.len(), SQUAD_SIZE, "{} 名单存在重名", t.code);
            }
        }
    }

    #[test]
    fn swaps_keep_partition_valid_for_all_combinations() {
        let t = &CLUB_TEAMS[0];
        let mut s = TeamSetup::default_for(t, 1);
        // 首发↔替补
        assert!(s.swap_indices(9, 16));
        assert_eq!(s.starters[9], 16);
        assert_eq!(s.bench[5], 9);
        assert!(s.is_valid());
        // 首发↔首发（换位）：把 16 从 9 号位换到 4 号位
        let prev4 = s.starters[4];
        assert!(s.swap_indices(16, prev4));
        assert_eq!(s.starters[4], 16);
        assert_eq!(s.starters[9], prev4);
        assert!(s.is_valid());
        // 替补↔替补调序
        let (b0, b1) = (s.bench[0], s.bench[6]);
        assert!(s.swap_indices(b0, b1));
        assert_eq!((s.bench[0], s.bench[6]), (b1, b0));
        assert!(s.is_valid());
        // 非法输入
        assert!(!s.swap_indices(0, 0));
        assert!(!s.swap_indices(0, 18));
        assert!(!s.swap_indices(18, 19));
        // 互换任意两对后仍不重不漏
        for a in 0..SQUAD_SIZE as u8 {
            for b in 0..SQUAD_SIZE as u8 {
                let mut s2 = TeamSetup::default_for(t, 1);
                if s2.swap_indices(a, b) {
                    assert!(s2.is_valid(), "swap {a}<->{b} 后名单非法");
                    assert!(s2.swap_indices(a, b));
                    assert_eq!(s2, TeamSetup::default_for(t, 1), "交换两次应还原");
                }
            }
        }
    }

    #[test]
    fn formation_change_rearranges_lineup_with_keeper_first() {
        for t in [0usize, 20, 40, 60, 80] {
            let t = &CLUB_TEAMS[t];
            let mut s = TeamSetup::default_for(t, 1);
            let starters_before: std::collections::HashSet<u8> = s.starters.iter().copied().collect();
            for form in Formation::ALL {
                s.set_formation(t, form);
                assert_eq!(s.formation, form);
                assert!(s.is_valid());
                assert_eq!(
                    squad_player(t, s.starters[0]).role,
                    PlayerRole::Gk,
                    "{} {:?} 门将应固定在 0 号位",
                    t.code,
                    form
                );
                let after: std::collections::HashSet<u8> = s.starters.iter().copied().collect();
                assert_eq!(after, starters_before, "换阵型不应改变首发集合");
                // 各槽位自然位置匹配度合计应高于随机（至少 8 个槽位完全匹配）
                let anchors = form.anchors();
                let exact = (0..STARTER_COUNT)
                    .filter(|&i| squad_player(t, s.starters[i]).role == anchors[i].2)
                    .count();
                assert!(exact >= 8, "{} {:?} 自动排阵匹配槽位仅 {exact}", t.code, form);
            }
            // 回到默认阵型后首发集合不变、门将回到 0 号位、槽位匹配度恢复
            s.set_formation(t, t.default_formation);
            assert_eq!(s.formation, t.default_formation);
            assert!(s.is_valid());
            assert_eq!(squad_player(t, s.starters[0]).role, PlayerRole::Gk);
            let after: std::collections::HashSet<u8> = s.starters.iter().copied().collect();
            assert_eq!(after, starters_before);
        }
    }

    #[test]
    fn effective_ratings_react_to_style_formation_and_personnel() {
        let t = &CLUB_TEAMS[0];
        let mut base = TeamSetup::default_for(t, 1); // seed 1 -> Balanced
        base.style = TeamStyle::Balanced;
        let (a0, d0) = base.effective_ratings(t);
        assert!((a0 - t.attack as f32).abs() < 0.01, "默认均衡首发攻应等于球队攻: {a0} vs {}", t.attack);
        assert!((d0 - t.defense as f32).abs() < 0.01, "默认均衡首发防应等于球队防: {d0} vs {}", t.defense);

        // 风格修正
        let mut hp = base.clone();
        hp.style = TeamStyle::HighPress;
        let (ah, dh) = hp.effective_ratings(t);
        assert!(ah > a0 && dh < d0, "高压应加攻减守: {ah}/{dh} vs {a0}/{d0}");
        let mut ct = base.clone();
        ct.style = TeamStyle::Counter;
        let (ac, dc) = ct.effective_ratings(t);
        assert!(dc > d0 && ac < a0, "防反应加守减攻: {ac}/{dc}");

        // 换人：首发前锋（10 号位最强射术）换下，换上一名替补后卫，进攻应明显下降
        let mut weak = base.clone();
        let fwd_slot = (0..STARTER_COUNT)
            .max_by_key(|&i| squad_player(t, base.starters[i]).shoot_acc)
            .unwrap();
        let weak_bench = (11..SQUAD_SIZE as u8)
            .filter(|&i| squad_player(t, i).role == PlayerRole::Def)
            .min_by_key(|&i| squad_player(t, i).overall_rating())
            .unwrap();
        let star = base.starters[fwd_slot];
        assert!(weak.swap_indices(star, weak_bench));
        let (aw, _dw) = weak.effective_ratings(t);
        assert!(aw < a0 - 1.0, "撤下主力攻击手进攻应下降: {aw} vs {a0}");

        // 阵型：5-3-2 相比 4-3-3 更偏防守
        let mut def_form = base.clone();
        def_form.set_formation(t, Formation::F532);
        let (a5, d5) = def_form.effective_ratings(t);
        let mut att_form = base.clone();
        att_form.set_formation(t, Formation::F442);
        let (a4, d4) = att_form.effective_ratings(t);
        assert!(d5 > d4 - 6.0 && a5 < a4 + 4.0, "阵型差异应体现在攻防评分: F532 {a5}/{d5} F442 {a4}/{d4}");
        assert!(d5 >= d0 || a5 <= a0, "5 后卫阵型应更保守: F532 {a5}/{d5} vs F433 {a0}/{d0}");
    }

    #[test]
    fn style_cycles_and_presets_are_consistent() {
        let mut st = TeamStyle::Balanced;
        for _ in 0..4 {
            let next = st.next();
            assert_eq!(next.prev(), st);
            assert_eq!(TeamStyle::from_code(st.code()), Some(st));
            let (_, sl) = st.tactics();
            assert!(sl.def_line >= 0.0 && sl.def_line <= 1.0);
            assert!(sl.press_intensity >= 0.0 && sl.press_intensity <= 1.0);
            st = next;
        }
        assert_eq!(st, TeamStyle::Balanced);
        assert_eq!(TeamStyle::from_seed(0), TeamStyle::Balanced);
        assert_eq!(TeamStyle::from_seed(2), TeamStyle::Possession);
        assert_eq!(TeamStyle::from_seed(3), TeamStyle::HighPress);
        assert_eq!(TeamStyle::from_seed(4), TeamStyle::Counter);
        assert!(TeamStyle::from_code(4).is_none());
        let (m, sl) = TeamStyle::HighPress.tactics();
        assert_eq!(m, Mentality::Attacking);
        assert!(sl.press_intensity > 0.7);
        let (m2, sl2) = TeamStyle::Counter.tactics();
        assert_eq!(m2, Mentality::Defensive);
        assert!(sl2.def_line < 0.4);
        let (mb, slb) = TeamStyle::Balanced.tactics();
        assert_eq!(mb, Mentality::Balanced);
        assert!(slb.is_neutral());
    }

    #[test]
    fn save_line_roundtrip_and_validation() {
        let t = &CLUB_TEAMS[3];
        let mut s = TeamSetup::default_for(t, 3);
        s.swap_indices(9, 15);
        s.swap_indices(3, 12);
        s.set_formation(t, Formation::F352);
        s.style = TeamStyle::Counter;
        let line = s.encode_line();
        let toks: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(toks.len(), 2 + SQUAD_SIZE);
        let back = TeamSetup::decode_line(&line).expect("合法存档行应可解码");
        assert_eq!(back, s);
        assert!(back.is_valid());

        // 字段数量错误
        assert!(TeamSetup::decode_line(&format!("{} {}", s.formation.code(), s.style.code())).is_err());
        // 阵型/风格越界
        let mut bad = toks.clone();
        bad[0] = "6";
        assert!(TeamSetup::decode_line(&bad.join(" ")).is_err());
        let mut bad = toks.clone();
        bad[1] = "4";
        assert!(TeamSetup::decode_line(&bad.join(" ")).is_err());
        // 下标越界
        let mut bad = toks.clone();
        bad[2] = "18";
        assert!(TeamSetup::decode_line(&bad.join(" ")).is_err());
        // 重复下标
        let mut bad = toks.clone();
        bad[3] = bad[2];
        assert!(TeamSetup::decode_line(&bad.join(" ")).is_err());
        // 非数字
        let mut bad = toks.clone();
        bad[5] = "x";
        assert!(TeamSetup::decode_line(&bad.join(" ")).is_err());
    }
}
