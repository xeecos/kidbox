//! 高吞吐量多核无头足球并行仿真桥接层（PyO3 + rayon + rust-numpy 零拷贝输出）。

use football_core::action_exec::{SemanticAction, NUM_ACTION_KINDS, NUM_MOVE_DIRS};
use football_core::ai::compute_team_anchors;
use football_core::command::{
    compute_command_rewards, randomize_team_sliders, step_synthetic_commander,
    CommandRewardSnapshot, MicroCommandKind, SyntheticCommanderConfig, TacticalSliders,
    TeamCommandState,
};
use football_core::input::FrameInput;
use football_core::math::Vec3;
use football_core::obs::{
    extract_global_state_into, extract_obs_into, CMD_DIM, EGO_OBS_DIM, ENTITY_DIM,
    GLOBAL_STATE_DIM, MAX_ENTITIES,
};
use football_core::replay::{sim_state_checksum, ReplayRecorder};
use football_core::reward::{compute_step_rewards, RewardConfig, RewardSnapshot};
use football_core::scenario::{
    apply_position_randomization, apply_scenario, scenario_early_done,
    set_player_role_and_anchor, swap_outfield_roles, trigger_random_mid_episode_swap,
    PositionRandomizationConfig, ScenarioKind,
};
use football_core::sim::{Difficulty, MatchConfig, MatchSim, TeamStats, BALL_RADIUS, FIXED_DT};
use football_core::teams::PlayerRole;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::path::Path;

const EGO_ENV_LEN: usize = 22 * EGO_OBS_DIM;
const ENT_ENV_LEN: usize = 22 * MAX_ENTITIES * ENTITY_DIM;
const EMASK_ENV_LEN: usize = 22 * MAX_ENTITIES;
const AMASK_ENV_LEN: usize = 22 * NUM_ACTION_KINDS;
const GSTATE_ENV_LEN: usize = 2 * GLOBAL_STATE_DIM;

#[inline]
fn fill_active_outfield_mask(sim: &MatchSim, out_mask: &mut [u8]) {
    for i in 0..22 {
        let p = &sim.players[i];
        out_mask[i] = (sim.is_external_outfield(i) && p.is_available() && p.role != PlayerRole::Gk) as u8;
    }
}

struct MatchEnv {
    sim: MatchSim,
    base_cfg: MatchConfig,
    base_seed: u64,
    env_idx: u64,
    episode_idx: u64,
    episode_steps: u32,
    max_steps: u32,
    home_slots: Option<Vec<usize>>,
    away_slots: Option<Vec<usize>>,
    scenario: Option<ScenarioKind>,
    pos_rand: PositionRandomizationConfig,
    planned_swap_step: Option<u32>,
    cmd_state: TeamCommandState,
    commander_cfg: SyntheticCommanderConfig,
    external_player_mask: Option<[bool; 22]>,
    difficulty_override: Option<Difficulty>,
    recorder: Option<ReplayRecorder>,
    last_stream: u64,
    prev_stats: [TeamStats; 2],
}

/// 每队每步返回的统计增量字段数（顺序与 `TEAM_STAT_NAMES` 对齐）。
pub const TEAM_STATS_DIM: usize = 12;

#[inline]
fn team_stats_delta(cur: &TeamStats, prev: &TeamStats, out: &mut [u32]) {
    debug_assert_eq!(out.len(), TEAM_STATS_DIM);
    out[0] = cur.shots.saturating_sub(prev.shots);
    out[1] = cur.shots_on_target.saturating_sub(prev.shots_on_target);
    out[2] = cur.passes.saturating_sub(prev.passes);
    out[3] = cur.passes_completed.saturating_sub(prev.passes_completed);
    out[4] = cur.through_passes.saturating_sub(prev.through_passes);
    out[5] = cur.long_passes.saturating_sub(prev.long_passes);
    out[6] = cur.back_passes.saturating_sub(prev.back_passes);
    out[7] = cur.tackles.saturating_sub(prev.tackles);
    out[8] = cur.fouls.saturating_sub(prev.fouls);
    out[9] = cur.corners.saturating_sub(prev.corners);
    out[10] = cur.offsides.saturating_sub(prev.offsides);
    out[11] = (cur.possession_ticks - prev.possession_ticks) as u32;
}

impl MatchEnv {
    #[allow(clippy::too_many_arguments)]
    fn new(
        base_cfg: MatchConfig,
        base_seed: u64,
        env_idx: u64,
        max_steps: u32,
        home_slots: Option<Vec<usize>>,
        away_slots: Option<Vec<usize>>,
        scenario: Option<ScenarioKind>,
        pos_rand: PositionRandomizationConfig,
        commander_cfg: SyntheticCommanderConfig,
    ) -> Self {
        let mut env = Self {
            sim: MatchSim::new_chacha(base_cfg, base_seed, env_idx),
            base_cfg,
            base_seed,
            env_idx,
            episode_idx: 0,
            episode_steps: 0,
            max_steps,
            home_slots,
            away_slots,
            scenario,
            pos_rand,
            planned_swap_step: None,
            cmd_state: TeamCommandState::default(),
            commander_cfg,
            external_player_mask: None,
            difficulty_override: None,
            recorder: None,
            last_stream: env_idx,
            prev_stats: [TeamStats::default(), TeamStats::default()],
        };
        env.reset_env(None);
        env
    }

    fn reset_env(&mut self, seed_override: Option<u64>) {
        if let Some(s) = seed_override {
            self.base_seed = s;
            self.episode_idx = 0;
        }
        let stream = self.env_idx | (self.episode_idx << 20);
        self.last_stream = stream;
        let mut cfg = self.base_cfg;
        if let Some(d) = self.difficulty_override {
            cfg.difficulty = d;
        }
        let mut sim = MatchSim::new_chacha(cfg, self.base_seed, stream);
        sim.external_player_mask = self.external_player_mask;
        if let Some(sc) = self.scenario {
            apply_scenario(&mut sim, sc);
        } else if self.home_slots.is_some() || self.away_slots.is_some() {
            let full: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            let hs = self.home_slots.as_deref().unwrap_or(&full);
            let as_ = self.away_slots.as_deref().unwrap_or(&full);
            sim.set_active_slots(hs, as_);
            // 与 ReplayHeader::build_sim 保持一致，保证无头与客户端回放 phase_timer 逐位相同
            sim.setup_kickoff(0, true);
        }
        if self.pos_rand.enabled {
            let reposition = matches!(self.scenario, Some(ScenarioKind::Full11v11) | None);
            apply_position_randomization(&mut sim, &self.pos_rand, [true, true], reposition);
        }
        self.planned_swap_step = if self.pos_rand.mid_swap_prob > 0.0
            && self.max_steps >= 8
            && sim.rng.f32() < self.pos_rand.mid_swap_prob
        {
            let lo = (self.max_steps / 4) as f32;
            let hi = (self.max_steps * 3 / 4) as f32;
            Some(sim.rng.range(lo, hi.max(lo + 1.0)) as u32)
        } else {
            None
        };
        self.cmd_state = TeamCommandState::default();
        if self.commander_cfg.enabled && self.commander_cfg.randomize_sliders {
            randomize_team_sliders(&mut self.cmd_state, &mut sim);
        }
        self.sim = sim;
        self.episode_steps = 0;
        self.recorder = None;
        self.prev_stats = [TeamStats::default(), TeamStats::default()];
    }
}

/// 并行多球场强化学习向量环境（释放 GIL + rayon 多核并行步进）。
#[pyclass]
pub struct VecMatchEnv {
    envs: Vec<MatchEnv>,
    action_scratch: Vec<[SemanticAction; 22]>,
    reward_cfg: RewardConfig,
    pool: Option<rayon::ThreadPool>,
}

impl VecMatchEnv {
    #[allow(clippy::too_many_arguments)]
    fn pack_obs_dict<'py>(
        py: Python<'py>,
        num_envs: usize,
        ego_buf: Vec<f32>,
        ent_buf: Vec<f32>,
        emask_buf: Vec<u8>,
        amask_buf: Vec<u8>,
        gstate_buf: Vec<f32>,
        active_buf: Vec<u8>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item(
            "obs",
            PyArray1::from_vec(py, ego_buf).reshape([num_envs, 22, EGO_OBS_DIM])?,
        )?;
        dict.set_item(
            "entities",
            PyArray1::from_vec(py, ent_buf).reshape([num_envs, 22, MAX_ENTITIES, ENTITY_DIM])?,
        )?;
        dict.set_item(
            "entity_mask",
            PyArray1::from_vec(py, emask_buf).reshape([num_envs, 22, MAX_ENTITIES])?,
        )?;
        dict.set_item(
            "action_mask",
            PyArray1::from_vec(py, amask_buf).reshape([num_envs, 22, NUM_ACTION_KINDS])?,
        )?;
        dict.set_item(
            "global_state",
            PyArray1::from_vec(py, gstate_buf).reshape([num_envs, 2, GLOBAL_STATE_DIM])?,
        )?;
        dict.set_item(
            "active_mask",
            PyArray1::from_vec(py, active_buf).reshape([num_envs, 22])?,
        )?;
        Ok(dict)
    }
}

#[pymethods]
impl VecMatchEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        seed=20020630,
        decision_interval=6,
        max_steps=600,
        match_mins=4.0,
        external_home=true,
        external_away=true,
        home_slots=None,
        away_slots=None,
        num_threads=None,
        scenario=None,
        shaping_scale=1.0,
        team_spirit=0.5,
        gamma=0.99,
        randomize_positions=false,
        attr_jitter=0.0,
        mid_swap_prob=0.0,
        randomize_teams=false,
        synthetic_commander=false,
        cmd_inject_prob=0.18,
        cmd_reward_weight=0.35,
        randomize_sliders=false,
        voronoi_weight=1.2,
        cmd_max_concurrent=2
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        seed: u64,
        decision_interval: u32,
        max_steps: u32,
        match_mins: f32,
        external_home: bool,
        external_away: bool,
        home_slots: Option<Vec<usize>>,
        away_slots: Option<Vec<usize>>,
        num_threads: Option<usize>,
        scenario: Option<&str>,
        shaping_scale: f32,
        team_spirit: f32,
        gamma: f32,
        randomize_positions: bool,
        attr_jitter: f32,
        mid_swap_prob: f32,
        randomize_teams: bool,
        synthetic_commander: bool,
        cmd_inject_prob: f32,
        cmd_reward_weight: f32,
        randomize_sliders: bool,
        voronoi_weight: f32,
        cmd_max_concurrent: usize,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        if !(match_mins.is_finite() && match_mins > 0.0) {
            return Err(PyValueError::new_err("match_mins must be positive finite"));
        }
        let parsed_scenario = match scenario {
            Some(name) => Some(ScenarioKind::from_name(name).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown scenario '{name}' (expected one of: 1v0, 2v1, 2v2, 3v3, 5v5, 11v11)"
                ))
            })?),
            None => None,
        };

        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.skip_replays = true;
        cfg.use_chacha_rng = true;
        cfg.match_mins_real = match_mins;
        cfg.decision_interval = decision_interval.clamp(1, 12);
        cfg.external_outfield_ai = [external_home, external_away];

        let reward_cfg = RewardConfig {
            gamma: gamma.clamp(0.0, 1.0),
            shaping_scale: shaping_scale.clamp(0.0, 1.0),
            team_spirit: team_spirit.clamp(0.0, 1.0),
            voronoi_weight: voronoi_weight.max(0.0),
            ..RewardConfig::default()
        };

        let pool = match num_threads {
            Some(t) if t > 0 => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build()
                    .map_err(|e| {
                        PyRuntimeError::new_err(format!("failed to build thread pool: {e}"))
                    })?,
            ),
            _ => None,
        };

        let pos_rand = PositionRandomizationConfig {
            enabled: randomize_positions,
            attr_jitter: attr_jitter.clamp(0.0, 0.25),
            mid_swap_prob: mid_swap_prob.clamp(0.0, 1.0),
            randomize_teams,
        };

        let commander_cfg = SyntheticCommanderConfig {
            enabled: synthetic_commander,
            inject_prob: cmd_inject_prob.clamp(0.0, 1.0),
            reward_weight: cmd_reward_weight.clamp(0.0, 1.0),
            randomize_sliders,
            max_concurrent_per_team: cmd_max_concurrent.min(10),
            ..SyntheticCommanderConfig::default()
        };

        let envs = (0..num_envs)
            .map(|i| {
                MatchEnv::new(
                    cfg,
                    seed,
                    i as u64,
                    max_steps.max(1),
                    home_slots.clone(),
                    away_slots.clone(),
                    parsed_scenario,
                    pos_rand,
                    commander_cfg,
                )
            })
            .collect();

        Ok(Self {
            envs,
            action_scratch: vec![[SemanticAction::idle(); 22]; num_envs],
            reward_cfg,
            pool,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    fn set_shaping_scale(&mut self, scale: f32) {
        self.reward_cfg.shaping_scale = scale.clamp(0.0, 1.0);
    }

    fn set_team_spirit(&mut self, spirit: f32) {
        self.reward_cfg.team_spirit = spirit.clamp(0.0, 1.0);
    }

    fn set_scenario(&mut self, scenario: &str) -> PyResult<()> {
        let kind = ScenarioKind::from_name(scenario).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown scenario '{scenario}' (expected one of: 1v0, 2v1, 2v2, 3v3, 5v5, 11v11)"
            ))
        })?;
        for env in &mut self.envs {
            env.scenario = Some(kind);
            env.home_slots = None;
            env.away_slots = None;
        }
        Ok(())
    }

    #[pyo3(signature = (seed=None))]
    fn reset<'py>(&mut self, py: Python<'py>, seed: Option<u64>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.envs.len();
        let mut ego_buf = vec![0.0f32; n * EGO_ENV_LEN];
        let mut ent_buf = vec![0.0f32; n * ENT_ENV_LEN];
        let mut emask_buf = vec![0u8; n * EMASK_ENV_LEN];
        let mut amask_buf = vec![0u8; n * AMASK_ENV_LEN];
        let mut gstate_buf = vec![0.0f32; n * GSTATE_ENV_LEN];
        let mut active_buf = vec![0u8; n * 22];

        let envs = &mut self.envs;
        let pool = &self.pool;
        py.allow_threads(|| {
            let mut work = || {
                envs.par_iter_mut()
                    .zip(ego_buf.par_chunks_mut(EGO_ENV_LEN))
                    .zip(ent_buf.par_chunks_mut(ENT_ENV_LEN))
                    .zip(emask_buf.par_chunks_mut(EMASK_ENV_LEN))
                    .zip(amask_buf.par_chunks_mut(AMASK_ENV_LEN))
                    .zip(gstate_buf.par_chunks_mut(GSTATE_ENV_LEN))
                    .zip(active_buf.par_chunks_mut(22))
                    .for_each(|((((((env, ego), ent), em), am), gs), actm)| {
                        env.reset_env(seed);
                        let cmd_arr = if env.cmd_state.is_default() {
                            None
                        } else {
                            Some(env.cmd_state.encode_obs_cmds(&env.sim))
                        };
                        extract_obs_into(&env.sim, cmd_arr.as_ref(), ego, ent, em, am);
                        extract_global_state_into(&env.sim, gs);
                        fill_active_outfield_mask(&env.sim, actm);
                    });
            };
            if let Some(p) = pool {
                p.install(work);
            } else {
                work();
            }
        });

        Self::pack_obs_dict(
            py, n, ego_buf, ent_buf, emask_buf, amask_buf, gstate_buf, active_buf,
        )
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray3<'py, u8>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = self.envs.len();
        let shape = actions.shape();
        if shape != [n, 22, 4] {
            return Err(PyValueError::new_err(format!(
                "expected actions shape ({n}, 22, 4), got ({}, {}, {})",
                shape[0], shape[1], shape[2]
            )));
        }

        if let Ok(slice) = actions.as_slice() {
            for e in 0..n {
                let eb = e * 22 * 4;
                for p in 0..22 {
                    let b = eb + p * 4;
                    self.action_scratch[e][p] = SemanticAction::from_bytes([
                        slice[b],
                        slice[b + 1],
                        slice[b + 2],
                        slice[b + 3],
                    ]);
                }
            }
        } else {
            let view = actions.as_array();
            for e in 0..n {
                for p in 0..22 {
                    self.action_scratch[e][p] = SemanticAction::from_bytes([
                        view[[e, p, 0]],
                        view[[e, p, 1]],
                        view[[e, p, 2]],
                        view[[e, p, 3]],
                    ]);
                }
            }
        }

        let mut ego_buf = vec![0.0f32; n * EGO_ENV_LEN];
        let mut ent_buf = vec![0.0f32; n * ENT_ENV_LEN];
        let mut emask_buf = vec![0u8; n * EMASK_ENV_LEN];
        let mut amask_buf = vec![0u8; n * AMASK_ENV_LEN];
        let mut gstate_buf = vec![0.0f32; n * GSTATE_ENV_LEN];
        let mut active_buf = vec![0u8; n * 22];
        let mut rew_buf = vec![0.0f32; n * 2];
        let mut prew_buf = vec![0.0f32; n * 22];
        let mut done_buf = vec![0u8; n];
        let mut score_buf = vec![0i32; n * 2];
        let mut stats_buf = vec![0u32; n * 2 * TEAM_STATS_DIM];

        let envs = &mut self.envs;
        let acts_slice = &self.action_scratch;
        let reward_cfg = self.reward_cfg;
        let pool = &self.pool;

        py.allow_threads(|| {
            let empty = FrameInput::default();
            let mut work = || {
                envs.par_iter_mut()
                    .zip(acts_slice.par_iter())
                    .zip(ego_buf.par_chunks_mut(EGO_ENV_LEN))
                    .zip(ent_buf.par_chunks_mut(ENT_ENV_LEN))
                    .zip(emask_buf.par_chunks_mut(EMASK_ENV_LEN))
                    .zip(amask_buf.par_chunks_mut(AMASK_ENV_LEN))
                    .zip(gstate_buf.par_chunks_mut(GSTATE_ENV_LEN))
                    .zip(active_buf.par_chunks_mut(22))
                    .zip(rew_buf.par_chunks_mut(2))
                    .zip(prew_buf.par_chunks_mut(22))
                    .zip(done_buf.par_iter_mut())
                    .zip(score_buf.par_chunks_mut(2))
                    .zip(stats_buf.par_chunks_mut(2 * TEAM_STATS_DIM))
                    .for_each(
                        |((((((((((((env, acts), ego), ent), em), am), gs), actm), rew), prew), done), sc), st)| {
                            if let Some(rec) = &mut env.recorder {
                                rec.record_decision(*acts);
                            }
                            let snap = RewardSnapshot::capture(&env.sim);
                            let cmd_active =
                                env.commander_cfg.enabled || !env.cmd_state.is_default();
                            let cmd_snap = if cmd_active {
                                Some(CommandRewardSnapshot::capture(&env.sim, &env.cmd_state))
                            } else {
                                None
                            };
                            let summary = env.sim.step_semantic_decision(acts, &empty);
                            let mut r_players =
                                compute_step_rewards(&snap, &env.sim, &reward_cfg);
                            if let Some(cs) = cmd_snap {
                                let step_dt = env.sim.cfg.decision_interval as f32 * FIXED_DT;
                                env.cmd_state.tick(&env.sim, step_dt);
                                let r_cmd = compute_command_rewards(
                                    &cs,
                                    &mut env.cmd_state,
                                    &env.sim,
                                    env.commander_cfg.reward_weight,
                                    reward_cfg.gamma,
                                );
                                for i in 0..22 {
                                    r_players[i] += r_cmd[i];
                                }
                            }
                            prew.copy_from_slice(&r_players);

                            let cur_stats = [env.sim.stats[0].clone(), env.sim.stats[1].clone()];
                            team_stats_delta(
                                &cur_stats[0],
                                &env.prev_stats[0],
                                &mut st[..TEAM_STATS_DIM],
                            );
                            team_stats_delta(
                                &cur_stats[1],
                                &env.prev_stats[1],
                                &mut st[TEAM_STATS_DIM..],
                            );
                            env.prev_stats = cur_stats;

                            let r_home =
                                summary.score_delta[0] as f32 - summary.score_delta[1] as f32;
                            rew[0] = r_home;
                            rew[1] = -r_home;
                            sc[0] = env.sim.score[0] as i32;
                            sc[1] = env.sim.score[1] as i32;

                            env.episode_steps += 1;
                            let early_done = env
                                .scenario
                                .map(|kind| scenario_early_done(&env.sim, kind))
                                .unwrap_or(false);
                            let is_done = summary.match_ended
                                || early_done
                                || env.episode_steps >= env.max_steps;
                            *done = is_done as u8;
                            if is_done && env.recorder.is_none() {
                                env.episode_idx += 1;
                                env.reset_env(None);
                            } else if !is_done {
                                if Some(env.episode_steps) == env.planned_swap_step {
                                    env.planned_swap_step = None;
                                    if (1..11).any(|s| env.sim.is_external_outfield(s)) {
                                        trigger_random_mid_episode_swap(&mut env.sim, 0);
                                    }
                                    if (12..22).any(|s| env.sim.is_external_outfield(s)) {
                                        trigger_random_mid_episode_swap(&mut env.sim, 1);
                                    }
                                }
                                if env.commander_cfg.enabled {
                                    step_synthetic_commander(
                                        &mut env.cmd_state,
                                        &mut env.sim,
                                        &env.commander_cfg,
                                    );
                                }
                            }
                            let cmd_arr = if env.cmd_state.is_default() {
                                None
                            } else {
                                Some(env.cmd_state.encode_obs_cmds(&env.sim))
                            };
                            extract_obs_into(&env.sim, cmd_arr.as_ref(), ego, ent, em, am);
                            extract_global_state_into(&env.sim, gs);
                            fill_active_outfield_mask(&env.sim, actm);
                        },
                    );
            };
            if let Some(p) = pool {
                p.install(work);
            } else {
                work();
            }
        });

        let dict = Self::pack_obs_dict(
            py, n, ego_buf, ent_buf, emask_buf, amask_buf, gstate_buf, active_buf,
        )?;
        dict.set_item("rewards", PyArray1::from_vec(py, rew_buf).reshape([n, 2])?)?;
        dict.set_item(
            "player_rewards",
            PyArray1::from_vec(py, prew_buf).reshape([n, 22])?,
        )?;
        dict.set_item("dones", PyArray1::from_vec(py, done_buf))?;
        dict.set_item("scores", PyArray1::from_vec(py, score_buf).reshape([n, 2])?)?;
        dict.set_item(
            "stats_delta",
            PyArray1::from_vec(py, stats_buf).reshape([n, 2, TEAM_STATS_DIM])?,
        )?;
        Ok(dict)
    }

    fn start_recording(&mut self, env_idx: usize, model_hash: u64) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        env.recorder = Some(ReplayRecorder::new_with_scenario(
            &env.sim,
            env.base_seed,
            env.last_stream,
            model_hash,
            env.scenario,
        ));
        Ok(())
    }

    fn save_recording(&mut self, env_idx: usize, path: &str) -> PyResult<usize> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let rec = env
            .recorder
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("env is not recording"))?;
        let data = rec.into_data();
        let n_frames = data.frames.len();
        data.save(Path::new(path))
            .map_err(|e| PyRuntimeError::new_err(format!("failed to save .kbrep: {e}")))?;
        Ok(n_frames)
    }

    fn env_checksum(&self, env_idx: usize) -> PyResult<u64> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        Ok(sim_state_checksum(&env.sim))
    }

    fn env_frame_count(&self, env_idx: usize) -> PyResult<u64> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        Ok(env.sim.frame_count)
    }

    fn env_score(&self, env_idx: usize) -> PyResult<(u32, u32)> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        Ok((env.sim.score[0], env.sim.score[1]))
    }

    fn swap_roles(
        &mut self,
        env_idx: usize,
        team: usize,
        slot_a: usize,
        slot_b: usize,
    ) -> PyResult<bool> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        Ok(swap_outfield_roles(&mut env.sim, team, slot_a, slot_b))
    }

    fn set_player_role(
        &mut self,
        env_idx: usize,
        team: usize,
        slot: usize,
        role: &str,
        anchor_x: f32,
        anchor_z: f32,
    ) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let parsed = match role.trim().to_ascii_lowercase().as_str() {
            "def" => PlayerRole::Def,
            "mid" => PlayerRole::Mid,
            "wing" => PlayerRole::Wing,
            "fwd" => PlayerRole::Fwd,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown role '{other}' (expected def/mid/wing/fwd)"
                )));
            }
        };
        if !set_player_role_and_anchor(&mut env.sim, team, slot, parsed, (anchor_x, anchor_z)) {
            return Err(PyValueError::new_err(format!(
                "invalid team={team} slot={slot} or player unavailable"
            )));
        }
        Ok(())
    }

    fn player_anchor_distances(&self, env_idx: usize, team: usize) -> PyResult<Vec<f32>> {
        if team >= 2 {
            return Err(PyValueError::new_err("team must be 0 or 1"));
        }
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let anchors = compute_team_anchors(&env.sim, team);
        let base = team * 11;
        Ok((0..11)
            .map(|s| env.sim.players[base + s].pos.dist_xz(anchors[s]))
            .collect())
    }

    fn player_roles(&self, env_idx: usize, team: usize) -> PyResult<Vec<String>> {
        if team >= 2 {
            return Err(PyValueError::new_err("team must be 0 or 1"));
        }
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let base = team * 11;
        Ok((0..11)
            .map(|s| match env.sim.players[base + s].role {
                PlayerRole::Gk => "gk",
                PlayerRole::Def => "def",
                PlayerRole::Mid => "mid",
                PlayerRole::Wing => "wing",
                PlayerRole::Fwd => "fwd",
            }
            .to_string())
            .collect())
    }

    fn player_positions_u(&self, env_idx: usize, team: usize) -> PyResult<Vec<f32>> {
        if team >= 2 {
            return Err(PyValueError::new_err("team must be 0 or 1"));
        }
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let atk = env.sim.attack_dir(team);
        let base = team * 11;
        Ok((0..11)
            .map(|s| env.sim.players[base + s].pos.x * atk)
            .collect())
    }

    fn set_env_external_mask(&mut self, env_idx: usize, mask: Vec<bool>) -> PyResult<()> {
        if mask.len() != 22 {
            return Err(PyValueError::new_err(format!(
                "external mask length must be 22, got {}",
                mask.len()
            )));
        }
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let mut arr = [false; 22];
        arr.copy_from_slice(&mask);
        env.external_player_mask = Some(arr);
        env.sim.external_player_mask = Some(arr);
        Ok(())
    }

    fn clear_env_external_mask(&mut self, env_idx: usize) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        env.external_player_mask = None;
        env.sim.external_player_mask = None;
        Ok(())
    }

    fn set_env_difficulty(&mut self, env_idx: usize, difficulty: &str) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let parsed = match difficulty.trim().to_ascii_lowercase().as_str() {
            "beginner" | "b" => Difficulty::Beginner,
            "amateur" | "a" => Difficulty::Amateur,
            "professional" | "pro" | "p" => Difficulty::Professional,
            "top" | "topplayer" | "t" => Difficulty::TopPlayer,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown difficulty '{other}' (expected beginner/amateur/professional/top)"
                )));
            }
        };
        env.difficulty_override = Some(parsed);
        env.sim.cfg.difficulty = parsed;
        Ok(())
    }

    fn refresh_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.envs.len();
        let mut ego_buf = vec![0.0f32; n * EGO_ENV_LEN];
        let mut ent_buf = vec![0.0f32; n * ENT_ENV_LEN];
        let mut emask_buf = vec![0u8; n * EMASK_ENV_LEN];
        let mut amask_buf = vec![0u8; n * AMASK_ENV_LEN];
        let mut gstate_buf = vec![0.0f32; n * GSTATE_ENV_LEN];
        let mut active_buf = vec![0u8; n * 22];

        let envs = &self.envs;
        let pool = &self.pool;
        py.allow_threads(|| {
            let mut work = || {
                envs.par_iter()
                    .zip(ego_buf.par_chunks_mut(EGO_ENV_LEN))
                    .zip(ent_buf.par_chunks_mut(ENT_ENV_LEN))
                    .zip(emask_buf.par_chunks_mut(EMASK_ENV_LEN))
                    .zip(amask_buf.par_chunks_mut(AMASK_ENV_LEN))
                    .zip(gstate_buf.par_chunks_mut(GSTATE_ENV_LEN))
                    .zip(active_buf.par_chunks_mut(22))
                    .for_each(|((((((env, ego), ent), em), am), gs), actm)| {
                        let cmd_arr = if env.cmd_state.is_default() {
                            None
                        } else {
                            Some(env.cmd_state.encode_obs_cmds(&env.sim))
                        };
                        extract_obs_into(&env.sim, cmd_arr.as_ref(), ego, ent, em, am);
                        extract_global_state_into(&env.sim, gs);
                        fill_active_outfield_mask(&env.sim, actm);
                    });
            };
            if let Some(p) = pool {
                p.install(work);
            } else {
                work();
            }
        });

        Self::pack_obs_dict(
            py, n, ego_buf, ent_buf, emask_buf, amask_buf, gstate_buf, active_buf,
        )
    }

    #[pyo3(signature = (
        env_idx,
        team,
        slot,
        kind,
        target_x,
        target_z,
        duration_secs=3.5,
        target_player_idx=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn issue_micro_command(
        &mut self,
        env_idx: usize,
        team: usize,
        slot: usize,
        kind: &str,
        target_x: f32,
        target_z: f32,
        duration_secs: f32,
        target_player_idx: Option<usize>,
    ) -> PyResult<()> {
        if team >= 2 || slot >= 11 {
            return Err(PyValueError::new_err("team must be 0..1 and slot must be 0..10"));
        }
        let parsed = MicroCommandKind::from_name(kind).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown micro command '{kind}' (expected none/run_in_behind/drop_support/press_target/call_for_pass)"
            ))
        })?;
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        env.cmd_state.issue_micro(
            team * 11 + slot,
            parsed,
            Vec3::new(target_x, 0.0, target_z),
            target_player_idx,
            duration_secs,
        );
        Ok(())
    }

    fn set_tactical_sliders(
        &mut self,
        env_idx: usize,
        team: usize,
        def_line: f32,
        press_intensity: f32,
        attack_width: f32,
        pass_risk: f32,
    ) -> PyResult<()> {
        if team >= 2 {
            return Err(PyValueError::new_err("team must be 0 or 1"));
        }
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        env.cmd_state.sliders[team] = TacticalSliders {
            def_line,
            press_intensity,
            attack_width,
            pass_risk,
        }
        .clamped();
        Ok(())
    }

    fn clear_commands(&mut self, env_idx: usize) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        env.cmd_state.reset();
        Ok(())
    }

    fn active_commands(&self, env_idx: usize, team: usize) -> PyResult<Vec<(String, f32)>> {
        if team >= 2 {
            return Err(PyValueError::new_err("team must be 0 or 1"));
        }
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let base = team * 11;
        Ok((0..11)
            .map(|s| {
                let c = &env.cmd_state.micro[base + s];
                (c.kind.as_str().to_string(), c.decay())
            })
            .collect())
    }

    fn turnover_clear_counts(&self, env_idx: usize) -> PyResult<(u32, u32)> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        Ok((
            env.cmd_state.turnover_clears[0],
            env.cmd_state.turnover_clears[1],
        ))
    }

    fn player_positions_xz(&self, env_idx: usize, team: usize) -> PyResult<Vec<(f32, f32)>> {
        if team >= 2 {
            return Err(PyValueError::new_err("team must be 0 or 1"));
        }
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        let base = team * 11;
        Ok((0..11)
            .map(|s| {
                let p = env.sim.players[base + s].pos;
                (p.x, p.z)
            })
            .collect())
    }

    fn ball_info(&self, env_idx: usize) -> PyResult<(f32, f32, Option<usize>)> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        Ok((env.sim.ball.pos.x, env.sim.ball.pos.z, env.sim.ball.owner))
    }

    fn force_ball_owner(&mut self, env_idx: usize, player_idx: Option<usize>) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env_idx out of range"))?;
        if let Some(pidx) = player_idx {
            if pidx >= 22 {
                return Err(PyValueError::new_err("player_idx must be 0..21"));
            }
            let ppos = env.sim.players[pidx].pos;
            env.sim.ball.pos = Vec3::new(ppos.x, BALL_RADIUS, ppos.z);
            env.sim.ball.vel = Vec3::ZERO;
            env.sim.ball.spin = Vec3::ZERO;
            env.sim.ball.owner = Some(pidx);
            env.sim.ball.last_touch_team = pidx / 11;
            env.sim.ball.last_touch_player = Some(pidx);
        } else {
            env.sim.ball.owner = None;
        }
        Ok(())
    }
}

#[pymodule]
fn football_gym(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecMatchEnv>()?;
    m.add("EGO_OBS_DIM", EGO_OBS_DIM)?;
    m.add("MAX_ENTITIES", MAX_ENTITIES)?;
    m.add("ENTITY_DIM", ENTITY_DIM)?;
    m.add("CMD_DIM", CMD_DIM)?;
    m.add("GLOBAL_STATE_DIM", GLOBAL_STATE_DIM)?;
    m.add("NUM_ACTION_KINDS", NUM_ACTION_KINDS)?;
    m.add("NUM_MOVE_DIRS", NUM_MOVE_DIRS)?;
    m.add("TEAM_STATS_DIM", TEAM_STATS_DIM)?;
    m.add(
        "TEAM_STAT_NAMES",
        vec![
            "shots",
            "shots_on_target",
            "passes",
            "passes_completed",
            "through_passes",
            "long_passes",
            "back_passes",
            "tackles",
            "fouls",
            "corners",
            "offsides",
            "possession_ticks",
        ],
    )?;
    m.add("SCENARIOS", vec!["1v0", "2v1", "2v2", "3v3", "5v5", "11v11"])?;
    Ok(())
}
