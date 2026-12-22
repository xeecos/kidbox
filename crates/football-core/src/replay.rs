//! 轻量化确定性二进制录像格式（`.kbrep`，零外部依赖）。
//!
//! 仅记录初始配置、随机种子/流、模型哈希、激活球员掩码与每个决策步的 22 人 `SemanticAction`（88 字节/步），
//! 用于在无头训练端与 3D 客户端之间 100% 逐帧复现比赛。

use crate::action_exec::{apply_semantic_actions, SemanticAction};
use crate::input::FrameInput;
use crate::scenario::{apply_scenario, ScenarioKind};
use crate::sim::{
    Difficulty, MatchConfig, MatchPhase, MatchSim, PassMode, TimeOfDay, FIXED_DT,
};
use crate::teams::Formation;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const KBREP_MAGIC: [u8; 4] = *b"KBRP";
pub const KBREP_VERSION: u16 = 2;
pub const KBREP_RECORD_STRIDE: u16 = 22 * 4;

const FULL_ACTIVE_MASK: u32 = (1u32 << 22) - 1;

const FLAG_OFFSIDE: u16 = 1 << 0;
const FLAG_EXTRA_TIME: u16 = 1 << 1;
const FLAG_PENALTIES: u16 = 1 << 2;
const FLAG_AI_HOME: u16 = 1 << 3;
const FLAG_AUTO_PLAY: u16 = 1 << 4;
const FLAG_LEGACY_BALL: u16 = 1 << 5;
const FLAG_USE_CHACHA: u16 = 1 << 6;
const FLAG_SKIP_REPLAYS: u16 = 1 << 7;
const FLAG_EXT_AI_HOME: u16 = 1 << 8;
const FLAG_EXT_AI_AWAY: u16 = 1 << 9;

#[derive(Clone, Debug)]
pub struct ReplayHeader {
    pub seed: u64,
    pub stream: u64,
    pub model_hash: u64,
    pub cfg: MatchConfig,
    pub active_mask: u32,
    pub scenario: Option<ScenarioKind>,
}

impl PartialEq for ReplayHeader {
    fn eq(&self, other: &Self) -> bool {
        self.seed == other.seed
            && self.stream == other.stream
            && self.model_hash == other.model_hash
            && self.active_mask == other.active_mask
            && self.scenario == other.scenario
            && self.cfg.home_team == other.cfg.home_team
            && self.cfg.away_team == other.cfg.away_team
            && self.cfg.home_formation == other.cfg.home_formation
            && self.cfg.away_formation == other.cfg.away_formation
            && self.cfg.difficulty == other.cfg.difficulty
            && self.cfg.match_mins_real.to_bits() == other.cfg.match_mins_real.to_bits()
            && self.cfg.time_of_day == other.cfg.time_of_day
            && self.cfg.pass_mode == other.cfg.pass_mode
            && self.cfg.offside_enabled == other.cfg.offside_enabled
            && self.cfg.extra_time_enabled == other.cfg.extra_time_enabled
            && self.cfg.penalties_enabled == other.cfg.penalties_enabled
            && self.cfg.ai_home == other.cfg.ai_home
            && self.cfg.auto_play == other.cfg.auto_play
            && self.cfg.legacy_ball_physics == other.cfg.legacy_ball_physics
            && self.cfg.use_chacha_rng == other.cfg.use_chacha_rng
            && self.cfg.skip_replays == other.cfg.skip_replays
            && self.cfg.decision_interval == other.cfg.decision_interval
            && self.cfg.external_outfield_ai == other.cfg.external_outfield_ai
    }
}

impl ReplayHeader {
    pub fn from_sim(sim: &MatchSim, seed: u64, stream: u64, model_hash: u64) -> Self {
        Self::from_sim_with_scenario(sim, seed, stream, model_hash, None)
    }

    pub fn from_sim_with_scenario(
        sim: &MatchSim,
        seed: u64,
        stream: u64,
        model_hash: u64,
        scenario: Option<ScenarioKind>,
    ) -> Self {
        let mut cfg = sim.cfg;
        // 若录制端启用了 fast_headless，则规范化头里强制 skip_replays = true，
        // 保证 3D 客户端回放时不插入回放阶段导致 frame_count 偏移。
        cfg.skip_replays = cfg.skip_replays || cfg.fast_headless;
        cfg.fast_headless = false;
        let mut active_mask = 0u32;
        for (i, p) in sim.players.iter().enumerate() {
            if p.active {
                active_mask |= 1u32 << i;
            }
        }
        Self {
            seed,
            stream,
            model_hash,
            cfg,
            active_mask,
            scenario,
        }
    }

    pub fn build_sim(&self, fast_headless: bool) -> MatchSim {
        let mut cfg = self.cfg;
        cfg.fast_headless = fast_headless;
        let mut sim = MatchSim::new_seeded(cfg, self.seed, self.stream);
        if let Some(sc) = self.scenario {
            apply_scenario(&mut sim, sc);
        } else if (self.active_mask & FULL_ACTIVE_MASK) != FULL_ACTIVE_MASK {
            let mut home_slots = Vec::with_capacity(11);
            let mut away_slots = Vec::with_capacity(11);
            for slot in 0..11 {
                if (self.active_mask & (1u32 << slot)) != 0 {
                    home_slots.push(slot);
                }
                if (self.active_mask & (1u32 << (11 + slot))) != 0 {
                    away_slots.push(slot);
                }
            }
            sim.set_active_slots(&home_slots, &away_slots);
            // 无论 fast_headless 与否均传 show_banner = true，保证 phase_timer 完全一致
            sim.setup_kickoff(0, true);
        }
        sim
    }
}

fn scenario_to_u8(s: Option<ScenarioKind>) -> u8 {
    match s {
        None => 0,
        Some(ScenarioKind::Stage1Shoot1v0) => 1,
        Some(ScenarioKind::Stage2Attack2v1) => 2,
        Some(ScenarioKind::Stage3Small2v2) => 3,
        Some(ScenarioKind::Stage3Small3v3) => 4,
        Some(ScenarioKind::Small5v5) => 5,
        Some(ScenarioKind::Full11v11) => 6,
    }
}

fn u8_to_scenario(v: u8) -> io::Result<Option<ScenarioKind>> {
    match v {
        0 => Ok(None),
        1 => Ok(Some(ScenarioKind::Stage1Shoot1v0)),
        2 => Ok(Some(ScenarioKind::Stage2Attack2v1)),
        3 => Ok(Some(ScenarioKind::Stage3Small2v2)),
        4 => Ok(Some(ScenarioKind::Stage3Small3v3)),
        5 => Ok(Some(ScenarioKind::Small5v5)),
        6 => Ok(Some(ScenarioKind::Full11v11)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid scenario code: {v}"),
        )),
    }
}

fn formation_to_u8(f: Formation) -> u8 {
    match f {
        Formation::F442 => 0,
        Formation::F433 => 1,
        Formation::F352 => 2,
        Formation::F451 => 3,
        Formation::F4231 => 4,
        Formation::F532 => 5,
    }
}

fn u8_to_formation(v: u8) -> io::Result<Formation> {
    match v {
        0 => Ok(Formation::F442),
        1 => Ok(Formation::F433),
        2 => Ok(Formation::F352),
        3 => Ok(Formation::F451),
        4 => Ok(Formation::F4231),
        5 => Ok(Formation::F532),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid formation code: {v}"),
        )),
    }
}

fn difficulty_to_u8(d: Difficulty) -> u8 {
    match d {
        Difficulty::Beginner => 0,
        Difficulty::Amateur => 1,
        Difficulty::Professional => 2,
        Difficulty::TopPlayer => 3,
    }
}

fn u8_to_difficulty(v: u8) -> io::Result<Difficulty> {
    match v {
        0 => Ok(Difficulty::Beginner),
        1 => Ok(Difficulty::Amateur),
        2 => Ok(Difficulty::Professional),
        3 => Ok(Difficulty::TopPlayer),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid difficulty code: {v}"),
        )),
    }
}

fn time_of_day_to_u8(t: TimeOfDay) -> u8 {
    match t {
        TimeOfDay::Day => 0,
        TimeOfDay::Sunset => 1,
        TimeOfDay::Night => 2,
    }
}

fn u8_to_time_of_day(v: u8) -> io::Result<TimeOfDay> {
    match v {
        0 => Ok(TimeOfDay::Day),
        1 => Ok(TimeOfDay::Sunset),
        2 => Ok(TimeOfDay::Night),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid time_of_day code: {v}"),
        )),
    }
}

fn pass_mode_to_u8(p: PassMode) -> u8 {
    match p {
        PassMode::SemiAuto => 0,
        PassMode::Auto => 1,
        PassMode::Manual => 2,
    }
}

fn u8_to_pass_mode(v: u8) -> io::Result<PassMode> {
    match v {
        0 => Ok(PassMode::SemiAuto),
        1 => Ok(PassMode::Auto),
        2 => Ok(PassMode::Manual),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid pass_mode code: {v}"),
        )),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplayData {
    pub header: ReplayHeader,
    pub frames: Vec<[SemanticAction; 22]>,
}

impl ReplayData {
    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let h = &self.header;
        let c = &h.cfg;

        let mut flags = 0u16;
        if c.offside_enabled {
            flags |= FLAG_OFFSIDE;
        }
        if c.extra_time_enabled {
            flags |= FLAG_EXTRA_TIME;
        }
        if c.penalties_enabled {
            flags |= FLAG_PENALTIES;
        }
        if c.ai_home {
            flags |= FLAG_AI_HOME;
        }
        if c.auto_play {
            flags |= FLAG_AUTO_PLAY;
        }
        if c.legacy_ball_physics {
            flags |= FLAG_LEGACY_BALL;
        }
        if c.use_chacha_rng {
            flags |= FLAG_USE_CHACHA;
        }
        if c.skip_replays {
            flags |= FLAG_SKIP_REPLAYS;
        }
        if c.external_outfield_ai[0] {
            flags |= FLAG_EXT_AI_HOME;
        }
        if c.external_outfield_ai[1] {
            flags |= FLAG_EXT_AI_AWAY;
        }

        w.write_all(&KBREP_MAGIC)?;
        w.write_all(&KBREP_VERSION.to_le_bytes())?;
        w.write_all(&KBREP_RECORD_STRIDE.to_le_bytes())?;
        w.write_all(&h.seed.to_le_bytes())?;
        w.write_all(&h.stream.to_le_bytes())?;
        w.write_all(&h.model_hash.to_le_bytes())?;
        w.write_all(&h.active_mask.to_le_bytes())?;
        w.write_all(&[
            c.home_team as u8,
            c.away_team as u8,
            formation_to_u8(c.home_formation),
            formation_to_u8(c.away_formation),
            difficulty_to_u8(c.difficulty),
            time_of_day_to_u8(c.time_of_day),
            pass_mode_to_u8(c.pass_mode),
            c.decision_interval.clamp(1, 12) as u8,
            scenario_to_u8(h.scenario),
        ])?;
        w.write_all(&c.match_mins_real.to_le_bytes())?;
        w.write_all(&flags.to_le_bytes())?;
        w.write_all(&(self.frames.len() as u32).to_le_bytes())?;

        let mut buf = [0u8; 22 * 4];
        for frame in &self.frames {
            for (i, act) in frame.iter().enumerate() {
                let bytes = act.to_bytes();
                buf[i * 4..i * 4 + 4].copy_from_slice(&bytes);
            }
            w.write_all(&buf)?;
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer)?;
        writer.flush()
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != KBREP_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .kbrep magic header",
            ));
        }

        let mut u16_buf = [0u8; 2];
        r.read_exact(&mut u16_buf)?;
        let version = u16::from_le_bytes(u16_buf);
        if version != KBREP_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .kbrep version: {version}"),
            ));
        }

        r.read_exact(&mut u16_buf)?;
        let stride = u16::from_le_bytes(u16_buf);
        if stride != KBREP_RECORD_STRIDE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected .kbrep record stride: {stride}"),
            ));
        }

        let mut u64_buf = [0u8; 8];
        r.read_exact(&mut u64_buf)?;
        let seed = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u64_buf)?;
        let stream = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u64_buf)?;
        let model_hash = u64::from_le_bytes(u64_buf);

        let mut u32_buf = [0u8; 4];
        r.read_exact(&mut u32_buf)?;
        let active_mask = u32::from_le_bytes(u32_buf) & FULL_ACTIVE_MASK;

        let mut b8 = [0u8; 9];
        r.read_exact(&mut b8)?;
        let home_team = b8[0] as usize;
        let away_team = b8[1] as usize;
        let home_formation = u8_to_formation(b8[2])?;
        let away_formation = u8_to_formation(b8[3])?;
        let difficulty = u8_to_difficulty(b8[4])?;
        let time_of_day = u8_to_time_of_day(b8[5])?;
        let pass_mode = u8_to_pass_mode(b8[6])?;
        let decision_interval = (b8[7] as u32).clamp(1, 12);
        let scenario = u8_to_scenario(b8[8])?;

        r.read_exact(&mut u32_buf)?;
        let match_mins_real = f32::from_le_bytes(u32_buf);
        if !match_mins_real.is_finite() || match_mins_real <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid match_mins_real: {match_mins_real}"),
            ));
        }

        r.read_exact(&mut u16_buf)?;
        let flags = u16::from_le_bytes(u16_buf);

        r.read_exact(&mut u32_buf)?;
        let frame_count = u32::from_le_bytes(u32_buf) as usize;
        if frame_count > 10_000_000 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("frame_count too large: {frame_count}"),
            ));
        }

        let mut cfg = MatchConfig::default();
        cfg.home_team = home_team;
        cfg.away_team = away_team;
        cfg.home_formation = home_formation;
        cfg.away_formation = away_formation;
        cfg.difficulty = difficulty;
        cfg.time_of_day = time_of_day;
        cfg.pass_mode = pass_mode;
        cfg.decision_interval = decision_interval;
        cfg.match_mins_real = match_mins_real;
        cfg.offside_enabled = (flags & FLAG_OFFSIDE) != 0;
        cfg.extra_time_enabled = (flags & FLAG_EXTRA_TIME) != 0;
        cfg.penalties_enabled = (flags & FLAG_PENALTIES) != 0;
        cfg.ai_home = (flags & FLAG_AI_HOME) != 0;
        cfg.auto_play = (flags & FLAG_AUTO_PLAY) != 0;
        cfg.legacy_ball_physics = (flags & FLAG_LEGACY_BALL) != 0;
        cfg.use_chacha_rng = (flags & FLAG_USE_CHACHA) != 0;
        cfg.skip_replays = (flags & FLAG_SKIP_REPLAYS) != 0;
        cfg.fast_headless = false;
        cfg.external_outfield_ai = [
            (flags & FLAG_EXT_AI_HOME) != 0,
            (flags & FLAG_EXT_AI_AWAY) != 0,
        ];

        let mut frames = Vec::with_capacity(frame_count);
        let mut fbuf = [0u8; 22 * 4];
        for _ in 0..frame_count {
            r.read_exact(&mut fbuf)?;
            let mut acts = [SemanticAction::idle(); 22];
            for (i, slot) in acts.iter_mut().enumerate() {
                *slot = SemanticAction::from_bytes([
                    fbuf[i * 4],
                    fbuf[i * 4 + 1],
                    fbuf[i * 4 + 2],
                    fbuf[i * 4 + 3],
                ]);
            }
            frames.push(acts);
        }

        Ok(Self {
            header: ReplayHeader {
                seed,
                stream,
                model_hash,
                cfg,
                active_mask,
                scenario,
            },
            frames,
        })
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::read_from(&mut reader)
    }
}

pub struct ReplayRecorder {
    data: ReplayData,
}

impl ReplayRecorder {
    pub fn new(sim: &MatchSim, seed: u64, stream: u64, model_hash: u64) -> Self {
        Self::new_with_scenario(sim, seed, stream, model_hash, None)
    }

    pub fn new_with_scenario(
        sim: &MatchSim,
        seed: u64,
        stream: u64,
        model_hash: u64,
        scenario: Option<ScenarioKind>,
    ) -> Self {
        Self {
            data: ReplayData {
                header: ReplayHeader::from_sim_with_scenario(
                    sim, seed, stream, model_hash, scenario,
                ),
                frames: Vec::new(),
            },
        }
    }

    #[inline]
    pub fn record_decision(&mut self, actions: [SemanticAction; 22]) {
        self.data.frames.push(actions);
    }

    pub fn data(&self) -> &ReplayData {
        &self.data
    }

    pub fn into_data(self) -> ReplayData {
        self.data
    }
}

pub struct ReplayPlayer {
    data: ReplayData,
    frame_idx: usize,
    substep_idx: u32,
    decision_interval: u32,
}

impl ReplayPlayer {
    pub fn new(data: ReplayData, fast_headless: bool) -> (MatchSim, Self) {
        let sim = data.header.build_sim(fast_headless);
        let decision_interval = data.header.cfg.decision_interval.clamp(1, 12);
        let player = Self {
            data,
            frame_idx: 0,
            substep_idx: 0,
            decision_interval,
        };
        (sim, player)
    }

    /// 推进单个 60Hz 物理帧；回放结束或比赛已终场返回 `false`。
    pub fn step_frame(&mut self, sim: &mut MatchSim) -> bool {
        if self.is_finished() || sim.phase == MatchPhase::FullTime {
            return false;
        }
        let actions = self.data.frames[self.frame_idx];
        let k = self.substep_idx;
        let empty = FrameInput::default();
        sim.step_with_hook(FIXED_DT, &empty, |s, dt| {
            apply_semantic_actions(s, &actions, k, dt);
        });
        self.substep_idx += 1;
        if self.substep_idx >= self.decision_interval {
            self.substep_idx = 0;
            self.frame_idx += 1;
        }
        !self.is_finished()
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.frame_idx >= self.data.frames.len()
    }

    #[inline]
    pub fn progress(&self) -> (usize, usize) {
        (
            self.frame_idx.min(self.data.frames.len()),
            self.data.frames.len(),
        )
    }

    #[inline]
    pub fn header(&self) -> &ReplayHeader {
        &self.data.header
    }
}

/// 计算模拟状态确定性 64 位 FNV-1a 校验和（用于无头端 vs 3D 客户端逐帧一致性核验）。
pub fn sim_state_checksum(sim: &MatchSim) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    let mut feed_bytes = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    };

    feed_bytes(&sim.frame_count.to_le_bytes());
    feed_bytes(&sim.score[0].to_le_bytes());
    feed_bytes(&sim.score[1].to_le_bytes());
    for v in [
        sim.ball.pos.x,
        sim.ball.pos.y,
        sim.ball.pos.z,
        sim.ball.vel.x,
        sim.ball.vel.y,
        sim.ball.vel.z,
        sim.ball.spin.x,
        sim.ball.spin.y,
        sim.ball.spin.z,
    ] {
        feed_bytes(&v.to_bits().to_le_bytes());
    }
    for p in &sim.players {
        for v in [
            p.pos.x, p.pos.y, p.pos.z, p.vel.x, p.vel.y, p.vel.z, p.facing,
        ] {
            feed_bytes(&v.to_bits().to_le_bytes());
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::ChaCha8Rng;
    use std::io::Cursor;

    fn random_actions(rng: &mut ChaCha8Rng) -> [SemanticAction; 22] {
        let mut acts = [SemanticAction::idle(); 22];
        for a in acts.iter_mut() {
            let roll = rng.usize(10);
            *a = match roll {
                0..=4 => SemanticAction::move_dir(rng.usize(17) as u8, rng.usize(2) == 1),
                5 => SemanticAction::short_pass(rng.usize(16) as u8, rng.usize(3) as u8),
                6 => SemanticAction::through_pass(rng.usize(16) as u8, rng.usize(3) as u8, rng.usize(2) == 1),
                7 => SemanticAction::shot(rng.usize(16) as u8, rng.usize(3) as u8, rng.usize(2) == 1, rng.usize(2) == 1),
                8 => SemanticAction::press_tackle(rng.usize(17) as u8, true),
                _ => SemanticAction::contain(rng.usize(17) as u8),
            };
        }
        acts
    }

    #[test]
    fn kbrep_roundtrip_serialization_preserves_header_and_frames() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.skip_replays = true;
        cfg.use_chacha_rng = true;
        cfg.decision_interval = 6;
        cfg.external_outfield_ai = [true, true];
        let mut sim = MatchSim::new_chacha(cfg, 0xCAFE_BABE_1234, 9);
        sim.set_active_slots(&[0, 9, 10], &[0, 9, 10]);
        sim.setup_kickoff(0, true);

        let mut rec = ReplayRecorder::new(&sim, 0xCAFE_BABE_1234, 9, 0xABCD_0001);
        let mut rng = ChaCha8Rng::from_seed_stream(123, 456);
        for _ in 0..10 {
            rec.record_decision(random_actions(&mut rng));
        }
        let orig = rec.into_data();

        let mut buf = Vec::new();
        orig.write_to(&mut buf).unwrap();
        let loaded = ReplayData::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(orig, loaded);
    }

    fn verify_parity_for_slots(home_slots: &[usize], away_slots: &[usize], seed: u64, stream: u64) {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.skip_replays = true;
        cfg.use_chacha_rng = true;
        cfg.decision_interval = 6;
        cfg.external_outfield_ai = [true, true];

        let mut rec_sim = MatchSim::new_chacha(cfg, seed, stream);
        let all_eleven = home_slots.len() == 11 && away_slots.len() == 11;
        if !all_eleven {
            rec_sim.set_active_slots(home_slots, away_slots);
            rec_sim.setup_kickoff(0, true);
        }

        let mut rec = ReplayRecorder::new(&rec_sim, seed, stream, 0x0001_0002);
        let mut act_rng = ChaCha8Rng::from_seed_stream(seed ^ 0x55AA, stream);
        let empty = FrameInput::default();
        for _ in 0..150 {
            let acts = random_actions(&mut act_rng);
            rec.record_decision(acts);
            rec_sim.step_semantic_decision(&acts, &empty);
        }
        let expected_sum = sim_state_checksum(&rec_sim);

        let mut bytes = Vec::new();
        rec.into_data().write_to(&mut bytes).unwrap();
        let loaded = ReplayData::read_from(&mut Cursor::new(&bytes)).unwrap();

        // 模拟 3D 客户端回放（fast_headless = false，逐帧 60Hz 步进）
        let (mut play_sim, mut player) = ReplayPlayer::new(loaded, false);
        while player.step_frame(&mut play_sim) {}

        assert_eq!(play_sim.frame_count, rec_sim.frame_count);
        assert_eq!(play_sim.score, rec_sim.score);
        assert_eq!(play_sim.rng, rec_sim.rng);
        assert_eq!(sim_state_checksum(&play_sim), expected_sum);
        assert_eq!(play_sim.ball.pos.x.to_bits(), rec_sim.ball.pos.x.to_bits());
        assert_eq!(play_sim.ball.pos.y.to_bits(), rec_sim.ball.pos.y.to_bits());
        assert_eq!(play_sim.ball.pos.z.to_bits(), rec_sim.ball.pos.z.to_bits());
        for i in 0..22 {
            assert_eq!(play_sim.players[i].pos.x.to_bits(), rec_sim.players[i].pos.x.to_bits());
            assert_eq!(play_sim.players[i].pos.z.to_bits(), rec_sim.players[i].pos.z.to_bits());
        }
    }

    #[test]
    fn headless_recorded_kbrep_matches_client_60hz_playback_bit_for_bit() {
        let full: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        verify_parity_for_slots(&full, &full, 0x2002_0630, 0);
        verify_parity_for_slots(&[0, 9, 10], &[0, 9, 10], 0x2002_0631, 3);
    }
}
