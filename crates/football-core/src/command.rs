//! 玩家实时指令向量契约、虚拟教练（Synthetic Commander）与防盲从奖励塑形（M4.1）。
//!
//! 精确复用 `obs_v1` 预留的 `CMD_DIM = 12` 槽位（`ego[36..48]`），零改动 `EGO_OBS_DIM`
//! 与 `.kbm` 网络格式：
//! - `c[0]`: 是否有激活的局部微操指令（`1.0` 激活，`0.0` 无指令）
//! - `c[1..5]`: 互斥微操类型位（`RunInBehind=1 / DropSupport=2 / PressTarget=3 / CallForPass=4`）
//! - `c[5..7]`: 进攻归一化相对目标坐标 `((tu - pu)/PITCH_HALF_X, (tv - pv)/PITCH_HALF_Z)`
//! - `c[7]`: 剩余有效时间线性衰减 `decay ∈ [0, 1]`
//! - `c[8..12]`: 全局战术滑块中心化编码 `2 * (slider - 0.5) ∈ [-1, 1]`（默认中性 `0.5 -> 0.0`）
//!
//! 当无微操指令且滑块处于中性 `0.5` 时，编码结果恒为精确 `[0.0; 12]`，保证与 M1–M3
//! 模型权重零分布偏移无缝兼容。

use crate::ai;
use crate::math::{Vec2, Vec3};
use crate::obs::CMD_DIM;
use crate::sim::{MatchPhase, MatchSim, Mentality, PITCH_HALF_X, PITCH_HALF_Z};
use crate::teams::PlayerRole;

/// 局部微操指令类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MicroCommandKind {
    None = 0,
    /// 无球前插空当
    RunInBehind = 1,
    /// 无球回撤接应
    DropSupport = 2,
    /// 防守紧逼盯人/上抢目标
    PressTarget = 3,
    /// 持球人收到队友要球/直塞信号，向目标队友传球
    CallForPass = 4,
}

impl MicroCommandKind {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "" => Some(Self::None),
            "run_in_behind" | "run" => Some(Self::RunInBehind),
            "drop_support" | "drop" => Some(Self::DropSupport),
            "press_target" | "press" => Some(Self::PressTarget),
            "call_for_pass" | "pass" | "call" => Some(Self::CallForPass),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RunInBehind => "run_in_behind",
            Self::DropSupport => "drop_support",
            Self::PressTarget => "press_target",
            Self::CallForPass => "call_for_pass",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::None => "无",
            Self::RunInBehind => "前插空当",
            Self::DropSupport => "回撤接应",
            Self::PressTarget => "紧逼盯人",
            Self::CallForPass => "要球传球",
        }
    }

    pub fn short_label_zh(self) -> &'static str {
        match self {
            Self::None => "",
            Self::RunInBehind => "前插",
            Self::DropSupport => "回撤",
            Self::PressTarget => "逼抢",
            Self::CallForPass => "要球",
        }
    }

    /// 进攻类微操指令（丢球瞬间自动清零，避免 AI 盲目往前冲不回防）。
    #[inline]
    pub fn is_offensive(self) -> bool {
        matches!(
            self,
            Self::RunInBehind | Self::DropSupport | Self::CallForPass
        )
    }

    /// 防守类微操指令（本方夺回球权后自动清零）。
    #[inline]
    pub fn is_defensive(self) -> bool {
        matches!(self, Self::PressTarget)
    }
}

/// 全局战术滑块（存储于 `[0.0, 1.0]`，中性默认值均为 `0.5`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TacticalSliders {
    pub def_line: f32,
    pub press_intensity: f32,
    pub attack_width: f32,
    pub pass_risk: f32,
}

impl Default for TacticalSliders {
    fn default() -> Self {
        Self {
            def_line: 0.5,
            press_intensity: 0.5,
            attack_width: 0.5,
            pass_risk: 0.5,
        }
    }
}

impl TacticalSliders {
    #[inline]
    pub fn clamped(self) -> Self {
        Self {
            def_line: self.def_line.clamp(0.0, 1.0),
            press_intensity: self.press_intensity.clamp(0.0, 1.0),
            attack_width: self.attack_width.clamp(0.0, 1.0),
            pass_risk: self.pass_risk.clamp(0.0, 1.0),
        }
    }

    #[inline]
    pub fn is_neutral(self) -> bool {
        (self.def_line - 0.5).abs() <= 1e-6
            && (self.press_intensity - 0.5).abs() <= 1e-6
            && (self.attack_width - 0.5).abs() <= 1e-6
            && (self.pass_risk - 0.5).abs() <= 1e-6
    }

    pub const LABELS_ZH: [&'static str; 4] = ["防线高度", "压迫强度", "进攻宽度", "传球冒险"];
    pub const SHORT_LABELS_ZH: [&'static str; 4] = ["线", "压", "宽", "险"];

    pub fn from_mentality(m: Mentality) -> Self {
        match m {
            Mentality::Defensive => Self {
                def_line: 0.25,
                press_intensity: 0.30,
                attack_width: 0.40,
                pass_risk: 0.30,
            },
            Mentality::Balanced => Self::default(),
            Mentality::Attacking => Self {
                def_line: 0.80,
                press_intensity: 0.78,
                attack_width: 0.75,
                pass_risk: 0.72,
            },
        }
    }

    #[inline]
    pub fn get(self, idx: usize) -> f32 {
        match idx {
            0 => self.def_line,
            1 => self.press_intensity,
            2 => self.attack_width,
            _ => self.pass_risk,
        }
    }

    #[inline]
    pub fn set(&mut self, idx: usize, val: f32) {
        let v = val.clamp(0.0, 1.0);
        match idx {
            0 => self.def_line = v,
            1 => self.press_intensity = v,
            2 => self.attack_width = v,
            _ => self.pass_risk = v,
        }
    }

    /// 钳位步进（用于暂停菜单 `←/→` 微调，步长 25%）。
    pub fn adjust_clamped(&mut self, idx: usize, delta: i8) -> (&'static str, f32) {
        let idx = idx.min(3);
        let cur = self.get(idx);
        let next = (cur + delta as f32 * 0.25).clamp(0.0, 1.0);
        self.set(idx, next);
        (Self::LABELS_ZH[idx], next)
    }

    /// 循环步进（用于比赛内单键 `5/6/7/8` 循环 `0%→25%→50%→75%→100%→0%`）。
    pub fn cycle_step(&mut self, idx: usize, delta: i8) -> (&'static str, f32) {
        let idx = idx.min(3);
        let cur_q = (self.get(idx) * 4.0).round() as i32;
        let next_q = (cur_q + delta as i32).rem_euclid(5);
        let next = next_q as f32 * 0.25;
        self.set(idx, next);
        (Self::LABELS_ZH[idx], next)
    }
}

/// M4.4: CMA-ES 局内自适应防守阵型与压迫参数维度（打包至单个 `AtomicU64` 无锁切换）。
pub const ADAPT_DIM: usize = 6;

/// 局内自适应 `TeamBlock` 与逼抢偏置参数（默认全零，中性时零行为变化）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TacticalAdaptParams {
    /// 防线纵深偏移（米，`[-8, +8]`，正值前提压迫，负值回收）
    pub def_line_offset_m: f32,
    /// 防守阵型纵深紧凑度偏移（米，`[-8, +8]`，负值更紧凑）
    pub compactness_offset_m: f32,
    /// 防守宽度乘数偏置（`[-0.25, +0.25]`，正值拉宽封边路，负值内收锁中路）
    pub width_bias: f32,
    /// 阵型整体横向偏移（米，`[-6, +6]`，针对玩家习惯攻击边路）
    pub flank_shift_z: f32,
    /// 封堵/盯人搜索半径偏移（米，`[-6, +6]`）
    pub press_radius_offset_m: f32,
    /// 传入神经策略条件向量的压迫滑块偏置（`[-0.35, +0.35]`）
    pub slider_press_bias: f32,
}

impl TacticalAdaptParams {
    #[inline]
    pub fn clamped(self) -> Self {
        Self {
            def_line_offset_m: self.def_line_offset_m.clamp(-8.0, 8.0),
            compactness_offset_m: self.compactness_offset_m.clamp(-8.0, 8.0),
            width_bias: self.width_bias.clamp(-0.25, 0.25),
            flank_shift_z: self.flank_shift_z.clamp(-6.0, 6.0),
            press_radius_offset_m: self.press_radius_offset_m.clamp(-6.0, 6.0),
            slider_press_bias: self.slider_press_bias.clamp(-0.35, 0.35),
        }
    }

    #[inline]
    pub fn is_neutral(self) -> bool {
        self.def_line_offset_m.abs() <= 1e-6
            && self.compactness_offset_m.abs() <= 1e-6
            && self.width_bias.abs() <= 1e-6
            && self.flank_shift_z.abs() <= 1e-6
            && self.press_radius_offset_m.abs() <= 1e-6
            && self.slider_press_bias.abs() <= 1e-6
    }

    #[inline]
    pub fn from_unit(u: &[f32; ADAPT_DIM]) -> Self {
        Self {
            def_line_offset_m: u[0].clamp(-1.0, 1.0) * 8.0,
            compactness_offset_m: u[1].clamp(-1.0, 1.0) * 8.0,
            width_bias: u[2].clamp(-1.0, 1.0) * 0.25,
            flank_shift_z: u[3].clamp(-1.0, 1.0) * 6.0,
            press_radius_offset_m: u[4].clamp(-1.0, 1.0) * 6.0,
            slider_press_bias: u[5].clamp(-1.0, 1.0) * 0.35,
        }
    }

    #[inline]
    pub fn to_unit(self) -> [f32; ADAPT_DIM] {
        let c = self.clamped();
        [
            c.def_line_offset_m / 8.0,
            c.compactness_offset_m / 8.0,
            c.width_bias / 0.25,
            c.flank_shift_z / 6.0,
            c.press_radius_offset_m / 6.0,
            c.slider_press_bias / 0.35,
        ]
    }

    /// 将 6 个归一化参数（各 1 字节 `i8 ∈ [-120, +120]`）与 `generation: u16` 打包进单个 `u64`。
    pub fn pack_u64(self, generation: u16) -> u64 {
        let u = self.to_unit();
        let mut bits = (generation as u64) << 48;
        for (i, &val) in u.iter().enumerate() {
            let q = (val * 120.0).round().clamp(-120.0, 120.0) as i8;
            bits |= ((q as u8) as u64) << (i * 8);
        }
        bits
    }

    /// 从单个 `u64` 无锁解包 `(TacticalAdaptParams, generation)`。
    pub fn unpack_u64(bits: u64) -> (Self, u16) {
        let generation = (bits >> 48) as u16;
        let mut u = [0.0f32; ADAPT_DIM];
        for (i, slot) in u.iter_mut().enumerate() {
            let q = ((bits >> (i * 8)) & 0xFF) as u8 as i8;
            *slot = (q as f32 / 120.0).clamp(-1.0, 1.0);
        }
        (Self::from_unit(&u), generation)
    }

    /// 映射至中心化 `TacticalSliders`（供神经策略 `obs_v1` 条件向量协同响应）。
    #[inline]
    pub fn to_tactical_sliders(self) -> TacticalSliders {
        let c = self.clamped();
        TacticalSliders {
            def_line: (0.5 + c.def_line_offset_m / 20.0).clamp(0.15, 0.85),
            press_intensity: (0.5 + c.slider_press_bias).clamp(0.15, 0.85),
            attack_width: (0.5 + c.width_bias * 1.2).clamp(0.20, 0.80),
            pass_risk: 0.5,
        }
    }
}

/// 玩家在 3D 客户端触发的实时微操指令选人器与下发入口（M4.2）。
///
/// 根据当前球权与光标球员 `active_player` 自动选择最合法的队友并写入 `TeamCommandState`：
/// - `RunInBehind`: 进攻/松球时选最合适的前插队友（优先 `Fwd/Wing/Mid`），目标在越位线附近空当；
/// - `DropSupport`: 进攻/松球时选最靠前的无球攻击手回撤至持球点侧后方接应；
/// - `PressTarget`: 选距对手持球人（或松球）最近的非光标队友上前紧逼；
/// - `CallForPass`: 队友持球时向持球人下达 `CallForPass`（目标=光标球员）；
///   光标球员自己持球时回退呼叫最近队友 `DropSupport` 接应要球。
pub fn issue_player_micro_command(
    state: &mut TeamCommandState,
    sim: &MatchSim,
    team: usize,
    active_player: usize,
    kind: MicroCommandKind,
    aim_dir: Option<Vec2>,
) -> Option<(usize, MicroCommandKind)> {
    if team >= 2 || kind == MicroCommandKind::None {
        return None;
    }
    let atk = sim.attack_dir(team);
    let base = team * 11;
    let opp_base = (1 - team) * 11;
    let owner = sim.ball.owner;
    let owner_team = owner.map(|o| o / 11);
    let aim_norm = aim_dir.and_then(|v| (v.len() > 0.2).then(|| v.normalize_or_zero()));

    match kind {
        MicroCommandKind::None => None,
        MicroCommandKind::RunInBehind => {
            if owner_team == Some(1 - team) {
                return None;
            }
            let ap_pos = sim.players[active_player.min(21)].pos;
            let mut best_idx = None;
            let mut best_score = f32::MIN;
            for s in 1..11 {
                let idx = base + s;
                let p = &sim.players[idx];
                if idx == active_player
                    || owner == Some(idx)
                    || !p.is_available()
                    || p.role == PlayerRole::Gk
                {
                    continue;
                }
                let role_bonus = match p.role {
                    PlayerRole::Fwd => 16.0,
                    PlayerRole::Wing => 13.0,
                    PlayerRole::Mid => 7.0,
                    _ => 0.0,
                };
                let pu = p.pos.x * atk;
                let aim_bonus = if let Some(ad) = aim_norm {
                    let delta = p.pos.sub(ap_pos);
                    let len = delta.xz_len().max(1e-3);
                    ((delta.x * ad.x + delta.z * ad.y) / len) * 10.0
                } else {
                    0.0
                };
                let already_bonus = if state.micro[idx].kind == MicroCommandKind::RunInBehind {
                    -12.0
                } else {
                    0.0
                };
                let score = role_bonus + pu * 0.28 + aim_bonus + already_bonus;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(idx);
                }
            }
            let idx = best_idx?;
            let pu = sim.players[idx].pos.x * atk;
            let pv = sim.players[idx].pos.z * atk;
            let mut max_opp_u = 20.0f32;
            let mut found_opp = false;
            for os in 1..11 {
                let op = &sim.players[opp_base + os];
                if op.is_available() && op.role != PlayerRole::Gk {
                    let ou = op.pos.x * atk;
                    if !found_opp || ou > max_opp_u {
                        max_opp_u = ou;
                        found_opp = true;
                    }
                }
            }
            let aim_z_bias = aim_norm.map(|ad| ad.y * atk * 8.0).unwrap_or(0.0);
            let tu = (pu + 16.0)
                .min(max_opp_u + 0.8)
                .clamp(-15.0, PITCH_HALF_X - 4.0);
            let tv = (pv + aim_z_bias).clamp(-PITCH_HALF_Z + 4.0, PITCH_HALF_Z - 4.0);
            state.issue_micro(
                idx,
                MicroCommandKind::RunInBehind,
                Vec3::new(tu * atk, 0.0, tv * atk),
                None,
                3.8,
            );
            Some((idx, MicroCommandKind::RunInBehind))
        }
        MicroCommandKind::DropSupport => {
            if owner_team == Some(1 - team) {
                return None;
            }
            let bu = sim.ball.pos.x * atk;
            let bv = sim.ball.pos.z * atk;
            let mut best_idx = None;
            let mut best_score = f32::MIN;
            for s in 1..11 {
                let idx = base + s;
                let p = &sim.players[idx];
                if idx == active_player
                    || owner == Some(idx)
                    || !p.is_available()
                    || p.role == PlayerRole::Gk
                {
                    continue;
                }
                let role_bonus = match p.role {
                    PlayerRole::Fwd => 10.0,
                    PlayerRole::Mid => 8.0,
                    PlayerRole::Wing => 7.0,
                    _ => 0.0,
                };
                let pu = p.pos.x * atk;
                let d_ball = p.pos.dist_xz(sim.ball.pos);
                let already_bonus = if state.micro[idx].kind == MicroCommandKind::DropSupport {
                    -10.0
                } else {
                    0.0
                };
                let score = role_bonus + (pu - bu) * 0.25 - (d_ball - 14.0).abs() * 0.35 + already_bonus;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(idx);
                }
            }
            let idx = best_idx?;
            let pv = sim.players[idx].pos.z * atk;
            let side = if pv >= bv { 1.0 } else { -1.0 };
            let tu = (bu - 7.5).clamp(-PITCH_HALF_X + 8.0, PITCH_HALF_X - 8.0);
            let tv = (bv + side * 8.5).clamp(-PITCH_HALF_Z + 4.0, PITCH_HALF_Z - 4.0);
            state.issue_micro(
                idx,
                MicroCommandKind::DropSupport,
                Vec3::new(tu * atk, 0.0, tv * atk),
                None,
                3.8,
            );
            Some((idx, MicroCommandKind::DropSupport))
        }
        MicroCommandKind::PressTarget => {
            let (tgt_pos, tgt_player) = match owner {
                Some(o) if o / 11 == 1 - team => (sim.players[o].pos, Some(o)),
                _ => (sim.ball.pos, None),
            };
            let mut best_idx = None;
            let mut best_d = f32::MAX;
            for s in 1..11 {
                let idx = base + s;
                let p = &sim.players[idx];
                if idx == active_player || !p.is_available() || p.role == PlayerRole::Gk {
                    continue;
                }
                let d = p.pos.dist_xz(tgt_pos);
                if d < best_d {
                    best_d = d;
                    best_idx = Some(idx);
                }
            }
            let idx = best_idx?;
            state.issue_micro(idx, MicroCommandKind::PressTarget, tgt_pos, tgt_player, 3.5);
            Some((idx, MicroCommandKind::PressTarget))
        }
        MicroCommandKind::CallForPass => {
            if let Some(carrier) = owner {
                if carrier / 11 == team
                    && carrier != active_player
                    && sim.players[carrier].role != PlayerRole::Gk
                {
                    let target_pos = sim.players[active_player.min(21)].pos;
                    state.issue_micro(
                        carrier,
                        MicroCommandKind::CallForPass,
                        target_pos,
                        Some(active_player),
                        3.0,
                    );
                    return Some((carrier, MicroCommandKind::CallForPass));
                }
            }
            // 光标球员自己持球时，呼叫最近队友跑位接应
            if owner == Some(active_player) {
                let ap_pos = sim.players[active_player].pos;
                let mut best_idx = None;
                let mut best_d = f32::MAX;
                for s in 1..11 {
                    let idx = base + s;
                    let p = &sim.players[idx];
                    if idx == active_player || !p.is_available() || p.role == PlayerRole::Gk {
                        continue;
                    }
                    let d = p.pos.dist_xz(ap_pos);
                    if d < best_d {
                        best_d = d;
                        best_idx = Some(idx);
                    }
                }
                if let Some(mate) = best_idx {
                    let bu = sim.ball.pos.x * atk;
                    let bv = sim.ball.pos.z * atk;
                    let side = if sim.players[mate].pos.z * atk >= bv { 1.0 } else { -1.0 };
                    let tu = (bu + 6.0).clamp(-PITCH_HALF_X + 8.0, PITCH_HALF_X - 8.0);
                    let tv = (bv + side * 7.5).clamp(-PITCH_HALF_Z + 4.0, PITCH_HALF_Z - 4.0);
                    state.issue_micro(
                        mate,
                        MicroCommandKind::DropSupport,
                        Vec3::new(tu * atk, 0.0, tv * atk),
                        None,
                        3.5,
                    );
                    return Some((mate, MicroCommandKind::DropSupport));
                }
            }
            None
        }
    }
}

/// 单名球员的实时微操指令状态。
#[derive(Clone, Copy, Debug)]
pub struct PlayerCommand {
    pub kind: MicroCommandKind,
    pub target_world: Vec3,
    pub target_player: Option<usize>,
    pub remaining_secs: f32,
    pub duration_secs: f32,
}

impl Default for PlayerCommand {
    fn default() -> Self {
        Self::none()
    }
}

impl PlayerCommand {
    #[inline]
    pub const fn none() -> Self {
        Self {
            kind: MicroCommandKind::None,
            target_world: Vec3::ZERO,
            target_player: None,
            remaining_secs: 0.0,
            duration_secs: 1.0,
        }
    }

    /// 剩余有效期线性衰减值 `decay ∈ [0.0, 1.0]`。
    #[inline]
    pub fn decay(&self) -> f32 {
        if self.kind == MicroCommandKind::None || self.duration_secs <= 1e-6 {
            0.0
        } else {
            (self.remaining_secs / self.duration_secs).clamp(0.0, 1.0)
        }
    }
}

/// 全场 22 名球员的微操指令 + 双队全局战术滑块状态。
#[derive(Clone, Copy, Debug)]
pub struct TeamCommandState {
    pub micro: [PlayerCommand; 22],
    pub sliders: [TacticalSliders; 2],
    pub prev_owner_team: Option<usize>,
    pub turnover_clears: [u32; 2],
}

impl Default for TeamCommandState {
    fn default() -> Self {
        Self {
            micro: [PlayerCommand::none(); 22],
            sliders: [TacticalSliders::default(); 2],
            prev_owner_team: None,
            turnover_clears: [0, 0],
        }
    }
}

impl TeamCommandState {
    /// 是否处于默认无指令且中性滑块状态（此时 `encode_obs_cmds` 恒为全零）。
    #[inline]
    pub fn is_default(&self) -> bool {
        self.sliders[0].is_neutral()
            && self.sliders[1].is_neutral()
            && self.micro.iter().all(|c| c.kind == MicroCommandKind::None)
    }

    /// 向指定球员下发微操指令。
    pub fn issue_micro(
        &mut self,
        player_idx: usize,
        kind: MicroCommandKind,
        target_world: Vec3,
        target_player: Option<usize>,
        duration_secs: f32,
    ) {
        if player_idx >= 22 {
            return;
        }
        if kind == MicroCommandKind::None || !(duration_secs.is_finite() && duration_secs > 0.0) {
            self.micro[player_idx] = PlayerCommand::none();
            return;
        }
        self.micro[player_idx] = PlayerCommand {
            kind,
            target_world,
            target_player: target_player.filter(|&tp| tp < 22),
            remaining_secs: duration_secs,
            duration_secs,
        };
    }

    /// 清空所有球员的微操指令，保留全局战术滑块。
    pub fn clear_micro(&mut self) {
        self.micro = [PlayerCommand::none(); 22];
    }

    /// 清空所有微操指令（别名，语义清晰）。
    pub fn clear_all(&mut self) {
        self.clear_micro();
    }

    /// 重置全部指令、滑块与统计。
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// 推进指令倒计时、刷新追踪目标位置，并执行防盲从球权翻转自动清零。
    pub fn tick(&mut self, sim: &MatchSim, dt: f32) {
        let cur_owner_team = sim.ball.owner.map(|o| o / 11);
        if sim.phase != MatchPhase::Playing {
            self.clear_micro();
            self.prev_owner_team = cur_owner_team;
            return;
        }

        let step_dt = dt.max(0.0);
        for i in 0..22 {
            let cmd = &mut self.micro[i];
            if cmd.kind == MicroCommandKind::None {
                continue;
            }
            cmd.remaining_secs = (cmd.remaining_secs - step_dt).max(0.0);
            if cmd.remaining_secs <= 1e-5 {
                *cmd = PlayerCommand::none();
                continue;
            }
            if let Some(tp) = cmd.target_player {
                if tp < 22 && sim.players[tp].is_available() {
                    cmd.target_world = sim.players[tp].pos;
                }
            }
            let team = i / 11;
            if cmd.kind.is_offensive() {
                if cur_owner_team == Some(1 - team) {
                    // 丢球瞬间自动清零进攻类微操指令
                    *cmd = PlayerCommand::none();
                    self.turnover_clears[team] = self.turnover_clears[team].saturating_add(1);
                } else if matches!(
                    cmd.kind,
                    MicroCommandKind::RunInBehind | MicroCommandKind::DropSupport
                ) && sim.ball.owner == Some(i)
                {
                    *cmd = PlayerCommand::none();
                } else if cmd.kind == MicroCommandKind::CallForPass
                    && sim.ball.owner != Some(i)
                    && cur_owner_team == Some(team)
                {
                    *cmd = PlayerCommand::none();
                }
            } else if cmd.kind.is_defensive() && cur_owner_team == Some(team) {
                // 本方夺回球权，自动清零逼抢指令
                *cmd = PlayerCommand::none();
            }
        }
        self.prev_owner_team = cur_owner_team;
    }

    /// 编码为 22×12 的 `obs_v1` 条件向量（进攻方向统一归一化到 `+u`）。
    pub fn encode_obs_cmds(&self, sim: &MatchSim) -> [[f32; CMD_DIM]; 22] {
        let mut out = [[0.0f32; CMD_DIM]; 22];
        for i in 0..22 {
            let team = i / 11;
            let atk = sim.attack_dir(team);
            let p = &sim.players[i];
            let cmd = &self.micro[i];
            let c = &mut out[i];

            if cmd.kind != MicroCommandKind::None {
                c[0] = 1.0;
                let k = cmd.kind as usize;
                if (1..=4).contains(&k) {
                    c[k] = 1.0;
                }
                c[5] = ((cmd.target_world.x * atk - p.pos.x * atk) / PITCH_HALF_X).clamp(-2.0, 2.0);
                c[6] = ((cmd.target_world.z * atk - p.pos.z * atk) / PITCH_HALF_Z).clamp(-2.0, 2.0);
                c[7] = cmd.decay();
            }

            let sl = self.sliders[team].clamped();
            c[8] = (2.0 * (sl.def_line - 0.5)).clamp(-1.0, 1.0);
            c[9] = (2.0 * (sl.press_intensity - 0.5)).clamp(-1.0, 1.0);
            c[10] = (2.0 * (sl.attack_width - 0.5)).clamp(-1.0, 1.0);
            c[11] = (2.0 * (sl.pass_risk - 0.5)).clamp(-1.0, 1.0);
        }
        out
    }
}

/// 虚拟教练（Synthetic Commander）离线训练注入配置。
#[derive(Clone, Copy, Debug)]
pub struct SyntheticCommanderConfig {
    pub enabled: bool,
    pub inject_prob: f32,
    pub reward_weight: f32,
    pub randomize_sliders: bool,
    pub max_concurrent_per_team: usize,
    pub default_duration_secs: f32,
}

impl Default for SyntheticCommanderConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            inject_prob: 0.18,
            reward_weight: 0.35,
            randomize_sliders: false,
            max_concurrent_per_team: 2,
            default_duration_secs: 3.5,
        }
    }
}

/// 回合重置时随机采样双队全局战术滑块（45% 概率保持中性 `0.5` 以保留默认行为）。
pub fn randomize_team_sliders(state: &mut TeamCommandState, sim: &mut MatchSim) {
    for t in 0..2 {
        if sim.rng.f32() < 0.45 {
            state.sliders[t] = TacticalSliders::default();
        } else {
            state.sliders[t] = TacticalSliders {
                def_line: sim.rng.f32(),
                press_intensity: sim.rng.f32(),
                attack_width: sim.rng.f32(),
                pass_risk: sim.rng.f32(),
            };
        }
    }
}

/// 每步以确定性概率向双方合法球员注入微操指令（使用 `sim.rng`）。
pub fn step_synthetic_commander(
    state: &mut TeamCommandState,
    sim: &mut MatchSim,
    cfg: &SyntheticCommanderConfig,
) {
    if !cfg.enabled || sim.phase != MatchPhase::Playing || cfg.max_concurrent_per_team == 0 {
        return;
    }

    let owner = sim.ball.owner;
    let owner_team = owner.map(|o| o / 11);

    for t in 0..2 {
        let base = t * 11;
        let active_cnt = (0..11)
            .filter(|&s| state.micro[base + s].kind != MicroCommandKind::None)
            .count();
        if active_cnt >= cfg.max_concurrent_per_team || sim.rng.f32() >= cfg.inject_prob {
            continue;
        }

        let atk = sim.attack_dir(t);

        if owner_team == Some(t) {
            let r = sim.rng.f32();
            if r < 0.38 {
                // RunInBehind: 优先从无球 Fwd/Wing/Mid 中挑选
                let mut pref = [0usize; 11];
                let mut pref_len = 0usize;
                let mut all = [0usize; 11];
                let mut all_len = 0usize;
                for s in 1..11 {
                    let idx = base + s;
                    let p = &sim.players[idx];
                    if !p.is_available()
                        || p.role == PlayerRole::Gk
                        || owner == Some(idx)
                        || state.micro[idx].kind != MicroCommandKind::None
                        || !sim.is_external_outfield(idx)
                    {
                        continue;
                    }
                    all[all_len] = idx;
                    all_len += 1;
                    if matches!(p.role, PlayerRole::Fwd | PlayerRole::Wing | PlayerRole::Mid) {
                        pref[pref_len] = idx;
                        pref_len += 1;
                    }
                }
                let idx = if pref_len > 0 {
                    pref[(sim.rng.f32() * pref_len as f32) as usize % pref_len]
                } else if all_len > 0 {
                    all[(sim.rng.f32() * all_len as f32) as usize % all_len]
                } else {
                    continue;
                };

                let pu = sim.players[idx].pos.x * atk;
                let pv = sim.players[idx].pos.z * atk;
                let opp_base = (1 - t) * 11;
                let mut max_opp_u = 10.0f32;
                let mut found_opp = false;
                for s in 1..11 {
                    let op = &sim.players[opp_base + s];
                    if op.is_available() && op.role != PlayerRole::Gk {
                        let ou = op.pos.x * atk;
                        if !found_opp || ou > max_opp_u {
                            max_opp_u = ou;
                            found_opp = true;
                        }
                    }
                }
                let tu = (pu + sim.rng.range(10.0, 22.0))
                    .min(max_opp_u + 1.5)
                    .clamp(-20.0, PITCH_HALF_X - 4.0);
                let tv = (pv + sim.rng.range(-10.0, 10.0))
                    .clamp(-PITCH_HALF_Z + 4.0, PITCH_HALF_Z - 4.0);
                let dur = sim.rng.range(2.8, 4.0);
                state.issue_micro(
                    idx,
                    MicroCommandKind::RunInBehind,
                    Vec3::new(tu * atk, 0.0, tv * atk),
                    None,
                    dur,
                );
            } else if r < 0.68 {
                // DropSupport: 在持球人侧后方空当接应
                let mut cands = [0usize; 11];
                let mut cnt = 0usize;
                for s in 1..11 {
                    let idx = base + s;
                    let p = &sim.players[idx];
                    if p.is_available()
                        && p.role != PlayerRole::Gk
                        && owner != Some(idx)
                        && state.micro[idx].kind == MicroCommandKind::None
                        && sim.is_external_outfield(idx)
                    {
                        cands[cnt] = idx;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue;
                }
                let idx = cands[(sim.rng.f32() * cnt as f32) as usize % cnt];
                let pv = sim.players[idx].pos.z * atk;
                let bu = sim.ball.pos.x * atk;
                let bv = sim.ball.pos.z * atk;
                let side = if pv >= bv { 1.0 } else { -1.0 };
                let tu = (bu - sim.rng.range(4.0, 12.0))
                    .clamp(-PITCH_HALF_X + 8.0, PITCH_HALF_X - 8.0);
                let tv = (bv + side * sim.rng.range(6.0, 14.0))
                    .clamp(-PITCH_HALF_Z + 4.0, PITCH_HALF_Z - 4.0);
                let dur = sim.rng.range(2.8, 4.0);
                state.issue_micro(
                    idx,
                    MicroCommandKind::DropSupport,
                    Vec3::new(tu * atk, 0.0, tv * atk),
                    None,
                    dur,
                );
            } else {
                // CallForPass: 针对持球人，选取距离 6..=32m 内最空位的 3 名队友之一
                let Some(carrier) = owner else { continue };
                if sim.players[carrier].role == PlayerRole::Gk
                    || !sim.is_external_outfield(carrier)
                    || state.micro[carrier].kind != MicroCommandKind::None
                {
                    continue;
                }
                let opp_base = (1 - t) * 11;
                let mut open_cands = [(0usize, -1.0f32); 11];
                let mut cnt = 0usize;
                for s in 1..11 {
                    let mate = base + s;
                    if mate == carrier
                        || !sim.players[mate].is_available()
                        || sim.players[mate].role == PlayerRole::Gk
                    {
                        continue;
                    }
                    let dist = sim.players[carrier].pos.dist_xz(sim.players[mate].pos);
                    if !(6.0..=32.0).contains(&dist) {
                        continue;
                    }
                    let mut min_opp = 999.0f32;
                    for os in 1..11 {
                        let op = &sim.players[opp_base + os];
                        if op.is_available() {
                            let d = sim.players[mate].pos.dist_xz(op.pos);
                            if d < min_opp {
                                min_opp = d;
                            }
                        }
                    }
                    open_cands[cnt] = (mate, min_opp);
                    cnt += 1;
                }
                if cnt == 0 {
                    continue;
                }
                // 按空位度降序取前 3
                open_cands[..cnt].sort_by(|a, b| b.1.total_cmp(&a.1));
                let pick_n = cnt.min(3);
                let mate = open_cands[(sim.rng.f32() * pick_n as f32) as usize % pick_n].0;
                let dur = sim.rng.range(2.2, 3.5);
                state.issue_micro(
                    carrier,
                    MicroCommandKind::CallForPass,
                    sim.players[mate].pos,
                    Some(mate),
                    dur,
                );
            }
        } else if owner_team == Some(1 - t) {
            // PressTarget: 对方持球时，选最近 2 名可用外场球员之一
            let Some(opp_owner) = owner else { continue };
            let mut near_cands = [(0usize, f32::MAX); 11];
            let mut cnt = 0usize;
            for s in 1..11 {
                let idx = base + s;
                let p = &sim.players[idx];
                if !p.is_available()
                    || p.role == PlayerRole::Gk
                    || state.micro[idx].kind != MicroCommandKind::None
                    || !sim.is_external_outfield(idx)
                {
                    continue;
                }
                let d = p.pos.dist_xz(sim.players[opp_owner].pos);
                near_cands[cnt] = (idx, d);
                cnt += 1;
            }
            if cnt == 0 {
                continue;
            }
            near_cands[..cnt].sort_by(|a, b| a.1.total_cmp(&b.1));
            let pick_n = cnt.min(2);
            let idx = near_cands[(sim.rng.f32() * pick_n as f32) as usize % pick_n].0;
            let dur = sim.rng.range(2.5, 3.5);
            state.issue_micro(
                idx,
                MicroCommandKind::PressTarget,
                sim.players[opp_owner].pos,
                Some(opp_owner),
                dur,
            );
        }
    }
}

/// 步前快照（用于防盲从指令遵从奖励与战术滑块严格 PBRS 差分）。
#[derive(Clone, Copy, Debug)]
pub struct CommandRewardSnapshot {
    pub prev_cmds: TeamCommandState,
    pub prev_pos: [Vec3; 22],
    pub prev_ball_owner: Option<usize>,
    pub prev_score: [u32; 2],
    pub prev_passes: [u32; 2],
    pub prev_slider_pot: [f32; 22],
}

impl CommandRewardSnapshot {
    pub fn capture(sim: &MatchSim, cmds: &TeamCommandState) -> Self {
        let mut prev_pos = [Vec3::ZERO; 22];
        for i in 0..22 {
            prev_pos[i] = sim.players[i].pos;
        }
        let prev_slider_pot = slider_potential(sim, &cmds.sliders);
        Self {
            prev_cmds: *cmds,
            prev_pos,
            prev_ball_owner: sim.ball.owner,
            prev_score: sim.score,
            prev_passes: [sim.stats[0].passes, sim.stats[1].passes],
            prev_slider_pot,
        }
    }
}

/// 计算全局战术滑块的轻量有界 `[0, 1]` 势能（两队均中性时直接返回全零）。
fn slider_potential(sim: &MatchSim, sliders: &[TacticalSliders; 2]) -> [f32; 22] {
    let mut pot = [0.0f32; 22];
    if sliders[0].is_neutral() && sliders[1].is_neutral() {
        return pot;
    }
    let owner_team = sim.ball.owner.map(|o| o / 11);

    for t in 0..2 {
        let sl = sliders[t].clamped();
        if sl.is_neutral() {
            continue;
        }
        let dl = 2.0 * (sl.def_line - 0.5);
        let pi = 2.0 * (sl.press_intensity - 0.5);
        let aw = 2.0 * (sl.attack_width - 0.5);
        let atk = sim.attack_dir(t);
        let anchors = ai::compute_team_anchors(sim, t);
        let base = t * 11;

        // 统计本队距球最近的两名外场球员索引（供高压逼抢滑块使用）
        let mut nearest = [(22usize, f32::MAX), (22usize, f32::MAX)];
        if owner_team == Some(1 - t) && pi > 0.1 {
            for s in 1..11 {
                let idx = base + s;
                let p = &sim.players[idx];
                if !p.is_available() || p.role == PlayerRole::Gk {
                    continue;
                }
                let d = p.pos.dist_xz(sim.ball.pos);
                if d < nearest[0].1 {
                    nearest[1] = nearest[0];
                    nearest[0] = (idx, d);
                } else if d < nearest[1].1 {
                    nearest[1] = (idx, d);
                }
            }
        }

        for s in 1..11 {
            let idx = base + s;
            let p = &sim.players[idx];
            if !p.is_available() || p.role == PlayerRole::Gk {
                continue;
            }
            let pu = p.pos.x * atk;
            let pv = p.pos.z * atk;
            let anch_u = anchors[s].x * atk;
            let mut val = 0.0f32;

            if owner_team == Some(1 - t) && matches!(p.role, PlayerRole::Def | PlayerRole::Mid) {
                let target_u = anch_u + dl * 10.0;
                val += dl.abs() * 0.35 * (1.0 - ((pu - target_u).abs() / 16.0).clamp(0.0, 1.0));
            }
            if owner_team == Some(t)
                && sim.ball.owner != Some(idx)
                && matches!(p.role, PlayerRole::Wing | PlayerRole::Fwd | PlayerRole::Mid)
            {
                let target_abs_v = if aw >= 0.0 { 26.0 } else { 8.0 };
                val += aw.abs()
                    * 0.30
                    * (1.0 - ((pv.abs() - target_abs_v).abs() / 16.0).clamp(0.0, 1.0));
            }
            if owner_team == Some(1 - t) {
                if pi > 0.1 && (idx == nearest[0].0 || idx == nearest[1].0) {
                    let d_ball = p.pos.dist_xz(sim.ball.pos);
                    val += 0.30 * pi * (1.0 - (d_ball / 18.0).clamp(0.0, 1.0));
                } else if pi < -0.1 {
                    let d_anch = p.pos.dist_xz(anchors[s]);
                    val += 0.30 * (-pi) * (1.0 - (d_anch / 14.0).clamp(0.0, 1.0));
                }
            }

            pot[idx] = val.clamp(0.0, 1.0);
        }
    }
    pot
}

/// 计算单步防盲从指令遵从奖励（权重严格低于 `goal_reward = 8.0`，并在进球步返回全零）。
///
/// 当 `CallForPass` 成功传出后自动清零该指令，防止重复给奖或催传。
pub fn compute_command_rewards(
    snap: &CommandRewardSnapshot,
    cur_cmds: &mut TeamCommandState,
    sim: &MatchSim,
    reward_weight: f32,
    gamma: f32,
) -> [f32; 22] {
    let mut out = [0.0f32; 22];
    if reward_weight <= 0.0 || sim.score != snap.prev_score {
        return out;
    }
    let w = reward_weight.clamp(0.0, 1.0);
    let has_sliders = !cur_cmds.sliders[0].is_neutral() || !cur_cmds.sliders[1].is_neutral();
    let cur_slider_pot = if has_sliders {
        slider_potential(sim, &cur_cmds.sliders)
    } else {
        [0.0; 22]
    };
    let cur_owner_team = sim.ball.owner.map(|o| o / 11);
    let prev_owner_team = snap.prev_ball_owner.map(|o| o / 11);

    for i in 0..22 {
        let p = &sim.players[i];
        if !p.is_available() || p.role == PlayerRole::Gk {
            continue;
        }
        let team = i / 11;
        let opp_base = (1 - team) * 11;
        let prev_c = snap.prev_cmds.micro[i];
        let cur_c = cur_cmds.micro[i];
        let mut r = 0.0f32;

        match cur_c.kind {
            MicroCommandKind::RunInBehind if sim.ball.owner != Some(i) => {
                let prev_d = snap.prev_pos[i].dist_xz(prev_c.target_world);
                let cur_d = p.pos.dist_xz(cur_c.target_world);
                let decay_w = 0.25 + 0.75 * cur_c.decay();
                let progress = ((prev_d - cur_d) / 1.4).clamp(-0.6, 1.0);
                r += w * 0.16 * decay_w * progress;
                if cur_d < 4.5 {
                    r += w * 0.04 * decay_w;
                    let mut min_opp = 999.0f32;
                    for os in 1..11 {
                        let op = &sim.players[opp_base + os];
                        if op.is_available() {
                            let d = p.pos.dist_xz(op.pos);
                            if d < min_opp {
                                min_opp = d;
                            }
                        }
                    }
                    if min_opp > 3.5 {
                        r += w * 0.02 * decay_w;
                    }
                }
            }
            MicroCommandKind::DropSupport if sim.ball.owner != Some(i) => {
                let prev_d = snap.prev_pos[i].dist_xz(prev_c.target_world);
                let cur_d = p.pos.dist_xz(cur_c.target_world);
                let decay_w = 0.25 + 0.75 * cur_c.decay();
                let progress = ((prev_d - cur_d) / 1.4).clamp(-0.6, 1.0);
                r += w * 0.16 * decay_w * progress;
                if cur_d < 4.5 {
                    r += w * 0.04 * decay_w;
                }
            }
            MicroCommandKind::PressTarget => {
                let prev_d = snap.prev_pos[i].dist_xz(prev_c.target_world);
                let cur_d = p.pos.dist_xz(cur_c.target_world);
                let decay_w = 0.25 + 0.75 * cur_c.decay();
                let progress = ((prev_d - cur_d) / 1.4).clamp(-0.6, 1.0);
                r += w * 0.16 * decay_w * progress;
                if cur_d < 2.8 {
                    r += w * 0.04 * decay_w;
                }
            }
            _ => {}
        }

        // PressTarget 成功迫使对手丢权的一次性抢断/压迫奖励
        if prev_c.kind == MicroCommandKind::PressTarget
            && cur_c.kind != MicroCommandKind::PressTarget
            && prev_owner_team == Some(1 - team)
            && cur_owner_team == Some(team)
            && (sim.ball.owner == Some(i) || p.pos.dist_xz(sim.ball.pos) < 4.5)
        {
            r += w * 0.70;
        }

        // CallForPass: 鼓励持球人向目标队友方向出球，出球后自动清零防重复计分
        if prev_c.kind == MicroCommandKind::CallForPass && snap.prev_ball_owner == Some(i) {
            if sim.ball.owner != Some(i) && sim.stats[team].passes > snap.prev_passes[team] {
                let cos_align = if sim.ball.owner == prev_c.target_player {
                    1.0
                } else {
                    let to_t = prev_c.target_world.sub(snap.prev_pos[i]);
                    let t_len = to_t.xz_len();
                    let v_len = sim.ball.vel.xz_len();
                    if t_len > 1e-4 && v_len > 1e-4 {
                        ((sim.ball.vel.x * to_t.x + sim.ball.vel.z * to_t.z) / (v_len * t_len))
                            .clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                };
                if sim.ball.owner == prev_c.target_player || cos_align > 0.50 {
                    r += w * (0.90 + 0.45 * cos_align.clamp(0.0, 1.0));
                }
                cur_cmds.micro[i] = PlayerCommand::none();
            } else if sim.ball.owner == Some(i) {
                r -= w * 0.025 * (0.25 + 0.75 * prev_c.decay());
            }
        }

        // 全局战术滑块 PBRS + pass_risk 前传激励
        if has_sliders && !cur_cmds.sliders[team].is_neutral() {
            r += w * 0.45 * (gamma * cur_slider_pot[i] - snap.prev_slider_pot[i]);
            if snap.prev_ball_owner == Some(i)
                && sim.ball.owner != Some(i)
                && sim.stats[team].passes > snap.prev_passes[team]
            {
                let pr = 2.0 * (cur_cmds.sliders[team].pass_risk - 0.5);
                let atk = sim.attack_dir(team);
                let forward_dir =
                    (sim.ball.vel.x * atk) / sim.ball.vel.xz_len().max(1.0);
                r += w * 0.15 * pr * forward_dir.clamp(-1.0, 1.0);
            }
        }

        out[i] = r.clamp(-0.5, 0.85);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reward::RewardConfig;
    use crate::sim::MatchConfig;

    fn make_sim(seed: u64) -> MatchSim {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.skip_replays = true;
        cfg.use_chacha_rng = true;
        cfg.external_outfield_ai = [true, true];
        let mut sim = MatchSim::new_chacha(cfg, seed, 0);
        sim.phase = MatchPhase::Playing;
        sim
    }

    #[test]
    fn default_state_encodes_exact_zeros() {
        let sim = make_sim(42);
        let state = TeamCommandState::default();
        assert!(state.is_default());
        let enc = state.encode_obs_cmds(&sim);
        for row in &enc {
            assert_eq!(*row, [0.0; CMD_DIM]);
        }
    }

    #[test]
    fn encode_obs_cmds_attack_dir_symmetry() {
        let mut sim = make_sim(7);
        sim.players[9].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[20].pos = Vec3::new(0.0, 0.0, 0.0);
        let mut state = TeamCommandState::default();
        let atk0 = sim.attack_dir(0);
        let atk1 = sim.attack_dir(1);
        assert_eq!(atk0, -atk1);
        state.issue_micro(
            9,
            MicroCommandKind::RunInBehind,
            Vec3::new(10.0 * atk0, 0.0, 5.0 * atk0),
            None,
            4.0,
        );
        state.issue_micro(
            20,
            MicroCommandKind::RunInBehind,
            Vec3::new(10.0 * atk1, 0.0, 5.0 * atk1),
            None,
            4.0,
        );
        state.sliders[0] = TacticalSliders {
            def_line: 1.0,
            press_intensity: 0.0,
            attack_width: 0.75,
            pass_risk: 0.5,
        };
        state.sliders[1] = state.sliders[0];

        let enc = state.encode_obs_cmds(&sim);
        for k in 0..CMD_DIM {
            assert!((enc[9][k] - enc[20][k]).abs() < 1e-6, "mismatch at {k}");
        }
        assert_eq!(enc[9][0], 1.0);
        assert_eq!(enc[9][1], 1.0);
        assert!((enc[9][7] - 1.0).abs() < 1e-6);
        assert!((enc[9][8] - 1.0).abs() < 1e-6);
        assert!((enc[9][9] + 1.0).abs() < 1e-6);
        assert!((enc[9][10] - 0.5).abs() < 1e-6);
        assert!((enc[9][11]).abs() < 1e-6);
    }

    #[test]
    fn turnover_immediately_clears_offensive_commands_and_gain_clears_press() {
        let mut sim = make_sim(11);
        let mut state = TeamCommandState::default();
        sim.ball.owner = Some(8);
        state.issue_micro(9, MicroCommandKind::RunInBehind, Vec3::new(20.0, 0.0, 0.0), None, 4.0);
        state.issue_micro(10, MicroCommandKind::DropSupport, Vec3::new(5.0, 0.0, 8.0), None, 4.0);
        state.issue_micro(8, MicroCommandKind::CallForPass, Vec3::new(15.0, 0.0, 0.0), Some(9), 3.0);
        state.issue_micro(14, MicroCommandKind::PressTarget, Vec3::new(0.0, 0.0, 0.0), Some(8), 3.0);

        state.tick(&sim, 0.1);
        assert_eq!(state.micro[9].kind, MicroCommandKind::RunInBehind);
        assert_eq!(state.micro[10].kind, MicroCommandKind::DropSupport);
        assert_eq!(state.micro[8].kind, MicroCommandKind::CallForPass);
        assert_eq!(state.micro[14].kind, MicroCommandKind::PressTarget);

        // 球权翻转给客队 14 号：主队进攻指令立刻清零，客队 PressTarget 也立刻清零
        sim.ball.owner = Some(14);
        state.tick(&sim, 0.1);
        assert_eq!(state.micro[9].kind, MicroCommandKind::None);
        assert_eq!(state.micro[10].kind, MicroCommandKind::None);
        assert_eq!(state.micro[8].kind, MicroCommandKind::None);
        assert_eq!(state.micro[14].kind, MicroCommandKind::None);
        assert_eq!(state.turnover_clears[0], 3);
    }

    #[test]
    fn linear_decay_and_expiry_to_none() {
        let mut sim = make_sim(19);
        sim.ball.owner = Some(8);
        let mut state = TeamCommandState::default();
        state.issue_micro(9, MicroCommandKind::RunInBehind, Vec3::new(20.0, 0.0, 0.0), None, 2.0);
        state.tick(&sim, 0.5);
        assert!((state.micro[9].decay() - 0.75).abs() < 1e-5);
        state.tick(&sim, 1.0);
        assert!((state.micro[9].decay() - 0.25).abs() < 1e-5);
        state.tick(&sim, 0.5);
        assert_eq!(state.micro[9].kind, MicroCommandKind::None);
        assert_eq!(state.micro[9].decay(), 0.0);
    }

    #[test]
    fn compliance_rewards_sign_and_strict_bound_below_goal() {
        let mut sim = make_sim(23);
        let goal_r = RewardConfig::default().goal_reward;
        sim.ball.owner = Some(7);
        sim.players[9].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[10].pos = Vec3::new(10.0, 0.0, 0.0);
        sim.players[8].pos = Vec3::new(0.0, 0.0, 10.0);
        sim.players[14].pos = Vec3::new(20.0, 0.0, 0.0);

        let mut state = TeamCommandState::default();
        state.issue_micro(9, MicroCommandKind::RunInBehind, Vec3::new(15.0, 0.0, 0.0), None, 3.0);
        state.issue_micro(10, MicroCommandKind::DropSupport, Vec3::new(0.0, 0.0, 0.0), None, 3.0);
        let snap = CommandRewardSnapshot::capture(&sim, &state);

        // 9 号朝目标前插，10 号远离目标
        sim.players[9].pos = Vec3::new(1.5, 0.0, 0.0);
        sim.players[10].pos = Vec3::new(11.5, 0.0, 0.0);
        state.tick(&sim, 0.1);
        let r = compute_command_rewards(&snap, &mut state, &sim, 0.45, 0.99);
        assert!(r[9] > 0.0 && r[9] < goal_r * 0.15);
        assert!(r[10] < 0.0);

        // CallForPass 释放奖励 & 自动清零
        let mut cstate = TeamCommandState::default();
        sim.ball.owner = Some(7);
        sim.players[7].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.players[8].pos = Vec3::new(10.0, 0.0, 0.0);
        cstate.issue_micro(7, MicroCommandKind::CallForPass, sim.players[8].pos, Some(8), 3.0);
        let csnap = CommandRewardSnapshot::capture(&sim, &cstate);
        sim.stats[0].passes += 1;
        sim.ball.owner = None;
        sim.ball.vel = Vec3::new(18.0, 0.0, 0.0);
        cstate.tick(&sim, 0.1);
        let cr = compute_command_rewards(&csnap, &mut cstate, &sim, 0.45, 0.99);
        assert!(cr[7] > 0.3 && cr[7] < goal_r * 0.15);
        assert_eq!(cstate.micro[7].kind, MicroCommandKind::None);

        // PressTarget 迫使夺权奖励
        let mut pstate = TeamCommandState::default();
        sim.ball.owner = Some(14);
        sim.players[6].pos = Vec3::new(18.0, 0.0, 0.0);
        sim.ball.pos = Vec3::new(19.0, 0.22, 0.0);
        pstate.issue_micro(6, MicroCommandKind::PressTarget, sim.players[14].pos, Some(14), 3.0);
        let psnap = CommandRewardSnapshot::capture(&sim, &pstate);
        sim.ball.owner = Some(6);
        pstate.tick(&sim, 0.1);
        let pr = compute_command_rewards(&psnap, &mut pstate, &sim, 0.45, 0.99);
        assert!(pr[6] > 0.2 && pr[6] < goal_r * 0.15);

        // 进球步奖励必须归零（绝不干扰进球/失球终局权重）
        sim.score[0] += 1;
        let gr = compute_command_rewards(&snap, &mut state, &sim, 1.0, 0.99);
        assert_eq!(gr, [0.0; 22]);

        // 丢球清零后的 RunInBehind 不再产出任何正向奖励
        let mut tstate = TeamCommandState::default();
        sim.ball.owner = Some(7);
        tstate.issue_micro(9, MicroCommandKind::RunInBehind, Vec3::new(20.0, 0.0, 0.0), None, 3.0);
        let tsnap = CommandRewardSnapshot::capture(&sim, &tstate);
        sim.ball.owner = Some(14);
        sim.players[9].pos = Vec3::new(5.0, 0.0, 0.0);
        tstate.tick(&sim, 0.1);
        let tr = compute_command_rewards(&tsnap, &mut tstate, &sim, 1.0, 0.99);
        assert_eq!(tr[9], 0.0);
    }

    #[test]
    fn synthetic_commander_is_deterministic_and_legal() {
        let cfg = SyntheticCommanderConfig {
            enabled: true,
            inject_prob: 1.0,
            reward_weight: 0.35,
            randomize_sliders: true,
            max_concurrent_per_team: 2,
            default_duration_secs: 3.5,
        };
        let mut sim_a = make_sim(999);
        let mut sim_b = make_sim(999);
        sim_a.ball.owner = Some(8);
        sim_b.ball.owner = Some(8);
        let mut st_a = TeamCommandState::default();
        let mut st_b = TeamCommandState::default();
        randomize_team_sliders(&mut st_a, &mut sim_a);
        randomize_team_sliders(&mut st_b, &mut sim_b);
        for _ in 0..5 {
            step_synthetic_commander(&mut st_a, &mut sim_a, &cfg);
            step_synthetic_commander(&mut st_b, &mut sim_b, &cfg);
        }
        assert_eq!(st_a.encode_obs_cmds(&sim_a), st_b.encode_obs_cmds(&sim_b));
        let home_cnt = (0..11)
            .filter(|&s| st_a.micro[s].kind != MicroCommandKind::None)
            .count();
        let away_cnt = (11..22)
            .filter(|&s| st_a.micro[s].kind != MicroCommandKind::None)
            .count();
        assert!(home_cnt >= 1 && home_cnt <= cfg.max_concurrent_per_team);
        assert!(away_cnt >= 1 && away_cnt <= cfg.max_concurrent_per_team);
        assert_eq!(st_a.micro[0].kind, MicroCommandKind::None);
        assert_eq!(st_a.micro[11].kind, MicroCommandKind::None);
    }

    #[test]
    fn issue_player_micro_command_and_sliders_helpers() {
        let mut sim = make_sim(313);
        let mut state = TeamCommandState::default();
        // 1) TacticalSliders helpers
        let def_s = TacticalSliders::from_mentality(Mentality::Defensive);
        assert!(def_s.def_line < 0.5 && def_s.press_intensity < 0.5);
        let mut s = TacticalSliders::default();
        let (lbl, v) = s.adjust_clamped(0, 2);
        assert_eq!(lbl, "防线高度");
        assert!((v - 1.0).abs() < 1e-6);
        let (_, v_wrap) = s.cycle_step(0, 1);
        assert!((v_wrap - 0.0).abs() < 1e-6);

        // 2) RunInBehind / DropSupport while home owns
        sim.ball.owner = Some(5);
        let res_run = issue_player_micro_command(
            &mut state,
            &sim,
            0,
            5,
            MicroCommandKind::RunInBehind,
            Some(Vec2::new(1.0, 0.0)),
        );
        assert!(matches!(res_run, Some((idx, MicroCommandKind::RunInBehind)) if idx > 0 && idx < 11 && idx != 5));
        let res_drop = issue_player_micro_command(
            &mut state,
            &sim,
            0,
            5,
            MicroCommandKind::DropSupport,
            None,
        );
        assert!(matches!(res_drop, Some((idx, MicroCommandKind::DropSupport)) if idx > 0 && idx < 11 && idx != 5));

        // 3) CallForPass when teammate holds -> commands carrier; when self holds -> DropSupport fallback
        sim.ball.owner = Some(6);
        let res_call = issue_player_micro_command(
            &mut state,
            &sim,
            0,
            9,
            MicroCommandKind::CallForPass,
            None,
        );
        assert_eq!(res_call, Some((6, MicroCommandKind::CallForPass)));
        assert_eq!(state.micro[6].target_player, Some(9));

        sim.ball.owner = Some(9);
        let res_call_self = issue_player_micro_command(
            &mut state,
            &sim,
            0,
            9,
            MicroCommandKind::CallForPass,
            None,
        );
        assert!(matches!(res_call_self, Some((idx, MicroCommandKind::DropSupport)) if idx != 9 && idx < 11));

        // 4) PressTarget when away owns -> commands closest non-active home outfielder
        sim.ball.owner = Some(15);
        let res_press = issue_player_micro_command(
            &mut state,
            &sim,
            0,
            9,
            MicroCommandKind::PressTarget,
            None,
        );
        assert!(matches!(res_press, Some((idx, MicroCommandKind::PressTarget)) if idx > 0 && idx < 11 && idx != 9));
        // Offensive command blocked while opponent owns ball
        let res_blocked = issue_player_micro_command(
            &mut state,
            &sim,
            0,
            9,
            MicroCommandKind::RunInBehind,
            None,
        );
        assert_eq!(res_blocked, None);
    }

    #[test]
    fn adapt_params_pack_unpack_and_neutral_identity() {
        let neutral = TacticalAdaptParams::default();
        assert!(neutral.is_neutral());
        let packed0 = neutral.pack_u64(0);
        assert_eq!(packed0, 0);
        let (unp0, g0) = TacticalAdaptParams::unpack_u64(packed0);
        assert!(unp0.is_neutral() && g0 == 0);
        assert!(neutral.to_tactical_sliders().is_neutral());

        let orig = TacticalAdaptParams {
            def_line_offset_m: -4.0,
            compactness_offset_m: -5.0,
            width_bias: 0.20,
            flank_shift_z: 3.5,
            press_radius_offset_m: 4.5,
            slider_press_bias: 0.28,
        };
        let (rt, gen) = TacticalAdaptParams::unpack_u64(orig.pack_u64(7));
        assert_eq!(gen, 7);
        assert!((rt.def_line_offset_m - orig.def_line_offset_m).abs() < 0.15);
        assert!((rt.compactness_offset_m - orig.compactness_offset_m).abs() < 0.15);
        assert!((rt.width_bias - orig.width_bias).abs() < 0.01);
        assert!((rt.flank_shift_z - orig.flank_shift_z).abs() < 0.12);
        assert!((rt.press_radius_offset_m - orig.press_radius_offset_m).abs() < 0.12);
        assert!((rt.slider_press_bias - orig.slider_press_bias).abs() < 0.01);
    }
}
