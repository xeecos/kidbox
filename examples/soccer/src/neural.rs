//! 纯 Rust 神经策略接入与端侧局间自学习（M2.4 + 电视棒默认启用持续进化）。
//!
//! - 默认内嵌 M4.3 六套难度/流派权重包（`ROSTER_PROFILES`），每个配置拥有独立基座权重、
//!   独立经验采集器与独立进化文件 `evolved_<profile_id>.kbm`；启动时自动恢复全部兼容代数，
//!   彻底杜绝 `DeepSets` ↔ `AttnGru` 跨架构失配静默跳过进化。
//! - 主队在 `--auto` / 自动比赛下由神经策略接管外场，玩家亲自操作主队时仅客队 AI 使用神经策略
//!   （`--ai-teammates` 可接管无光标队友并响应微操指令）。
//! - 门将始终由 `football-core` 规则逻辑驱动（`external_outfield_ai` 语义）。
//! - 每场正式比赛在中场与终场分阶段在后台线程运行 PPO-Clipped 输出头微调，通过安全门禁后
//!   原子落盘 `evolved_<profile_id>.kbm` 并写入 `evolution.log`，主线程非阻塞热替换，零掉帧。

use football_ai_runtime::{
    default_evolved_model_path, evolve_from_match_opts, find_profile, parse_evolution_meta,
    profile_evolved_model_path, save_evolved_atomic, select_profile, ActorNet, AdaptReport,
    AdaptiveTacticsEngine, CmaEsConfig, ExperienceCollector, KbmFile, LearnOutcome,
    NeuralController, OnlineLearnConfig, Transition, COMMANDER_TEAMMATE_PROFILE_ID,
    ROSTER_PROFILES,
};
use football_core::action_exec::{
    apply_semantic_actions_team, move_dir_to_world, SemanticAction, MOVE_DIR_STAY, NUM_MOVE_DIRS,
};
use football_core::math::Vec3;
use football_core::rng::ChaCha8Rng;
use football_core::sim::{MatchConfig, MatchSim};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// 内嵌默认 11v11 训练权重（兼容旧引用）。
#[allow(dead_code)]
pub const EMBEDDED_DEFAULT_KBM: &[u8] = include_bytes!("../assets/models/m2_11v11.kbm");

/// M4.3 内嵌 6 套轻量化难度/流派权重包（单模型 < 1 MB，总包 1.94 MB）。
fn embedded_roster_bytes(id: &str) -> Option<&'static [u8]> {
    match id {
        "beginner_rookie" => Some(include_bytes!("../assets/models/roster/beginner_rookie.kbm")),
        "amateur_balanced" => Some(include_bytes!("../assets/models/roster/amateur_balanced.kbm")),
        "pro_balanced" => Some(include_bytes!("../assets/models/roster/pro_balanced.kbm")),
        "pro_high_press" => Some(include_bytes!("../assets/models/roster/pro_high_press.kbm")),
        "pro_possession_cmd" => Some(include_bytes!("../assets/models/roster/pro_possession_cmd.kbm")),
        "top_counter" => Some(include_bytes!("../assets/models/roster/top_counter.kbm")),
        _ => None,
    }
}

struct EmbeddedRoster {
    cache: HashMap<String, ActorNet>,
}

impl EmbeddedRoster {
    fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    fn get_or_load(&mut self, id: &str) -> Result<ActorNet, String> {
        if let Some(net) = self.cache.get(id) {
            return Ok(net.clone());
        }
        let bytes = embedded_roster_bytes(id)
            .ok_or_else(|| format!("未知内嵌 roster 配置 ID: '{id}'"))?;
        let file = KbmFile::parse(bytes)
            .map_err(|e| format!("解析内嵌 roster 模型 '{id}' 失败: {e}"))?;
        let net = ActorNet::from_kbm(&file)
            .map_err(|e| format!("加载内嵌 roster Actor '{id}' 失败: {e}"))?;
        self.cache.insert(id.to_string(), net.clone());
        Ok(net)
    }
}

fn make_controller(net: ActorNet, team: usize) -> NeuralController {
    let mut ctrl = NeuralController::new(net, team);
    ctrl.set_tactical_mask(true);
    ctrl
}

fn world_vec_to_move_dir(wx: f32, wz: f32, atk: f32) -> u8 {
    let len = (wx * wx + wz * wz).sqrt();
    if len < 1e-3 {
        return MOVE_DIR_STAY;
    }
    let du = (wx / len) * atk;
    let dv = (wz / len) * atk;
    let mut ang = dv.atan2(du);
    if ang < 0.0 {
        ang += std::f32::consts::TAU;
    }
    let step = std::f32::consts::TAU / (NUM_MOVE_DIRS as f32);
    ((ang / step).round() as u8) % NUM_MOVE_DIRS
}

/// 软 `TeamBlock` 阵型间距护栏：
/// - 持球人、主逼抢人、近球第二协防人以及有玩家微操指令的球员保持 100% 神经策略自主；
/// - 其余无球球员在偏离 `TeamBlock` 锚点过远、队友过密或扎堆球边时平滑融合回归/拉开向量。
fn apply_formation_spacing(sim: &MatchSim, team: usize, merged: &mut [SemanticAction; 22]) {
    let anchors = football_core::ai::compute_team_anchors(sim, team);
    let base = team * 11;
    let atk = sim.attack_dir(team);
    let ball = sim.ball.pos;
    let owner_team = sim.ball.owner.map(|o| o / 11);

    let mut nearest_1: Option<usize> = None;
    let mut nearest_2: Option<usize> = None;
    let mut d1 = f32::MAX;
    let mut d2 = f32::MAX;
    for s in 1..11 {
        let idx = base + s;
        if !sim.players[idx].is_available() {
            continue;
        }
        let d = sim.players[idx].pos.dist_xz(ball);
        if d < d1 {
            d2 = d1;
            nearest_2 = nearest_1;
            d1 = d;
            nearest_1 = Some(idx);
        } else if d < d2 {
            d2 = d;
            nearest_2 = Some(idx);
        }
    }

    for s in 1..11 {
        let idx = base + s;
        if !sim.is_external_outfield(idx)
            || !sim.players[idx].is_available()
            || sim.ball.owner == Some(idx)
            || (sim.cmd_state.micro[idx].kind != football_core::command::MicroCommandKind::None
                && sim.cmd_state.micro[idx].remaining_secs > 0.0)
        {
            continue;
        }
        let pos = sim.players[idx].pos;
        let d_ball = pos.dist_xz(ball);
        if owner_team != Some(team) && Some(idx) == nearest_1 {
            continue;
        }
        if owner_team.is_some()
            && owner_team != Some(team)
            && Some(idx) == nearest_2
            && d_ball <= 11.0
        {
            continue;
        }

        let anchor = anchors[s];
        let d_anchor = pos.dist_xz(anchor);
        let mut repel = Vec3::ZERO;
        let mut d_mate = f32::MAX;
        for os in 1..11 {
            if os == s {
                continue;
            }
            let oi = base + os;
            if !sim.players[oi].is_available() {
                continue;
            }
            let diff = Vec3::new(pos.x - sim.players[oi].pos.x, 0.0, pos.z - sim.players[oi].pos.z);
            let d = diff.xz_len();
            if d < d_mate {
                d_mate = d;
            }
            if d < 9.0 {
                let w = (9.0 - d) / 9.0;
                if d > 1e-3 {
                    repel = repel.add(diff.scale(w / d));
                } else {
                    let ang = (s as f32) * 0.7;
                    repel = repel.add(Vec3::new(ang.cos(), 0.0, ang.sin()).scale(w));
                }
            }
        }

        let crowd_own_ball = owner_team == Some(team) && d_ball < 8.5;
        let crowd_def_ball = owner_team != Some(team) && d_ball < 11.0;
        if !(d_anchor > 8.5 || d_mate < 8.5 || crowd_own_ball || crowd_def_ball) {
            continue;
        }

        let pull_dir = Vec3::new(anchor.x - pos.x, 0.0, anchor.z - pos.z).normalize_or_zero();
        let pull_w = (d_anchor / 10.0).clamp(0.55, 1.50);
        let mut steer = pull_dir.scale(pull_w).add(repel.scale(1.25));
        if crowd_own_ball || crowd_def_ball {
            let away_ball = Vec3::new(pos.x - ball.x, 0.0, pos.z - ball.z).normalize_or_zero();
            let rad = if crowd_own_ball { 8.5 } else { 11.0 };
            let bw = ((rad - d_ball) / rad).clamp(0.25, 1.2);
            steer = steer.add(away_ball.scale(bw));
        }
        let steer_unit = steer.normalize_or_zero();
        let n2 = move_dir_to_world(merged[idx].move_dir, atk);
        let w_steer = if d_anchor > 12.0 || d_mate < 6.5 {
            0.85
        } else {
            0.72
        };
        let blend_x = w_steer * steer_unit.x + (1.0 - w_steer) * n2.x;
        let blend_z = w_steer * steer_unit.z + (1.0 - w_steer) * n2.y;
        let dir = world_vec_to_move_dir(blend_x, blend_z, atk);
        merged[idx] = SemanticAction::move_dir(dir, d_anchor > 10.5);
    }
}

#[inline]
fn nets_compatible(a: &ActorNet, b: &ActorNet) -> bool {
    a.arch_name() == b.arch_name()
        && a.ego_dim == b.ego_dim
        && a.entity_dim == b.entity_dim
        && a.hidden_dim == b.hidden_dim
        && a.out_dim() == b.out_dim()
}

fn with_profile_meta(meta: &str, profile_id: &str) -> String {
    if meta
        .lines()
        .any(|l| l.split_once('=').map(|(k, _)| k.trim()) == Some("profile"))
    {
        meta.to_string()
    } else if meta.trim().is_empty() {
        format!("profile={profile_id}")
    } else {
        format!("{}\nprofile={profile_id}", meta.trim_end())
    }
}

fn profile_label_zh(profile_id: &str) -> String {
    find_profile(profile_id)
        .map(|s| s.style.label_zh().to_string())
        .unwrap_or_else(|| profile_id.to_string())
}

fn format_profile_display(profile_id: &str, gen: u64) -> String {
    let base = match find_profile(profile_id) {
        Some(spec) => format!("{}({})", spec.style.label_zh(), spec.id),
        None => profile_id.to_string(),
    };
    if gen > 0 {
        format!("{base}+G{gen}")
    } else {
        base
    }
}

struct LearningJob {
    profile_id: String,
    cur_net: ActorNet,
    base_net: Arc<ActorNet>,
    transitions: Vec<Transition>,
    save_path: Option<PathBuf>,
}

pub struct NeuralHub {
    home: Option<NeuralController>,
    away: Option<NeuralController>,
    home_name: Option<String>,
    away_name: Option<String>,
    home_profile_id: Option<String>,
    away_profile_id: Option<String>,
    roster: EmbeddedRoster,
    explicit_home_cli: bool,
    explicit_away_cli: bool,
    evolved_by_profile: HashMap<String, ActorNet>,
    base_by_profile: HashMap<String, Arc<ActorNet>>,
    merged: [SemanticAction; 22],
    ticks: u32,
    need_decide: bool,

    // 端侧持续自学习状态（分队独立采集、分配置独立锚定与落盘）
    learn_cfg: OnlineLearnConfig,
    self_learn_enabled: bool,
    match_learning_active: bool,
    halftime_learning_triggered: bool,
    learning_triggered: bool,
    /// M4.2: 玩家控球/防守时是否由神经策略接管主队无光标队友（`--ai-teammates`）
    human_teammates: bool,
    /// M4.4: 后台纯 Rust CMA-ES 局内自适应防守参数演化引擎（`adapt` = 客队，`adapt_home` = 自动比赛主队）
    adapt: AdaptiveTacticsEngine,
    adapt_home: AdaptiveTacticsEngine,
    cmaes_enabled: bool,
    evolved_path: Option<PathBuf>,
    use_per_profile_paths: bool,
    home_collector: ExperienceCollector,
    away_collector: ExperienceCollector,
    rng: ChaCha8Rng,
    generation: u64,
    matches_learned: u64,
    total_steps_learned: u64,
    pending_rx: Option<Receiver<Vec<(String, ActorNet, LearnOutcome)>>>,
    last_learn_summary: Option<String>,

    /// 推理次数 / 累计耗时（微秒）/ 单次最大耗时（微秒）
    pub inferences: u64,
    pub total_us: u128,
    pub max_us: f32,
}

impl NeuralHub {
    /// 默认或命令行模式加载：
    /// - `scripted_only` 为 true（`--ai-scripted`）时返回 `Ok(None)` 回退规则 AI；
    /// - 未显式指定 `--ai-model` / `--ai-model-away` / `--ai-roster` 时启用 M4.3 内嵌 6 套
    ///   难度/流派权重包（按 `team_idx × difficulty` 动态切换），若存在兼容 `evolved.kbm`
    ///   则在同架构配置上自动断点续进化。
    #[cfg(test)]
    pub fn load_default_or_cli(
        home: Option<&Path>,
        away: Option<&Path>,
        scripted_only: bool,
        self_learn: bool,
        evolved_path: Option<PathBuf>,
    ) -> Result<Option<Self>, String> {
        Self::load_with_roster(home, away, None, scripted_only, self_learn, evolved_path)
    }

    pub fn load_with_roster(
        home: Option<&Path>,
        away: Option<&Path>,
        roster_override: Option<&str>,
        scripted_only: bool,
        self_learn: bool,
        evolved_path: Option<PathBuf>,
    ) -> Result<Option<Self>, String> {
        if scripted_only {
            return Ok(None);
        }
        let learn_cfg = OnlineLearnConfig::default();
        let seed_now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x2002_2026);
        let explicit_evolved_path = evolved_path.is_some();
        let save_path = evolved_path.or_else(|| Some(default_evolved_model_path()));
        let mut roster = EmbeddedRoster::new();

        let load_from_path = |p: &Path, label: &str| -> Result<(ActorNet, String), String> {
            let file = KbmFile::read_file(p)
                .map_err(|e| format!("加载 .kbm 权重失败 ({label}) {}: {e}", p.display()))?;
            let name = file
                .meta_value("name")
                .map(|s| s.to_string())
                .or_else(|| p.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()))
                .unwrap_or_else(|| label.to_string());
            let net = ActorNet::from_kbm(&file)
                .map_err(|e| format!("解析 .kbm Actor 权重失败 ({label}) {}: {e}", p.display()))?;
            Ok((net, name))
        };

        let explicit_roster_id = roster_override.filter(|s| !s.eq_ignore_ascii_case("auto"));
        let explicit_file_cli = home.is_some() || away.is_some();
        let use_per_profile_paths = !explicit_file_cli && explicit_roster_id.is_none();
        let explicit_home_cli = home.is_some() || explicit_roster_id.is_some();
        let explicit_away_cli =
            away.is_some() || explicit_roster_id.is_some() || (home.is_some() && away.is_none());

        let (base_net, base_profile_id, base_name) = if let Some(p) = home {
            let (n, nm) = load_from_path(p, "home")?;
            (n, "custom".to_string(), nm)
        } else if let Some(rid) = explicit_roster_id {
            if find_profile(rid).is_none() {
                return Err(format!(
                    "未知 roster ID '{rid}'（可选：auto / beginner_rookie / amateur_balanced / pro_balanced / pro_high_press / pro_possession_cmd / top_counter）"
                ));
            }
            (roster.get_or_load(rid)?, rid.to_string(), rid.to_string())
        } else {
            let default_id = COMMANDER_TEAMMATE_PROFILE_ID;
            (
                roster.get_or_load(default_id)?,
                default_id.to_string(),
                default_id.to_string(),
            )
        };

        let mut base_by_profile: HashMap<String, Arc<ActorNet>> = HashMap::new();
        let mut evolved_by_profile: HashMap<String, ActorNet> = HashMap::new();
        base_by_profile.insert(base_profile_id.clone(), Arc::new(base_net.clone()));

        let mut active_home_net = base_net.clone();
        let mut active_home_name = base_name.clone();
        let mut active_away_net = if let Some(p) = away {
            let (n, nm) = load_from_path(p, "away")?;
            (Some(n), Some(nm))
        } else if let Some(rid) = explicit_roster_id {
            (Some(roster.get_or_load(rid)?), Some(rid.to_string()))
        } else if explicit_file_cli {
            // 仅显式传了 --ai-model 时，客队保持规则 AI（兼容旧 CLI 行为）
            (None, None)
        } else {
            // 默认模式：主客双队均启用 M4.3 权重包
            (Some(base_net.clone()), Some(base_name.clone()))
        };

        let mut generation = 0u64;
        let mut matches_learned = 0u64;
        let mut total_steps_learned = 0u64;

        if use_per_profile_paths {
            // 权重包模式：逐个恢复兼容的 evolved_<profile_id>.kbm（不再读取旧的单文件 evolved.kbm）
            if let Some(sp) = save_path.as_deref() {
                for spec in &ROSTER_PROFILES {
                    let p = profile_evolved_model_path(sp, spec.id);
                    if !p.is_file() {
                        continue;
                    }
                    let Ok(base) = roster.get_or_load(spec.id) else {
                        continue;
                    };
                    base_by_profile
                        .entry(spec.id.to_string())
                        .or_insert_with(|| Arc::new(base.clone()));
                    match load_from_path(&p, spec.id) {
                        Ok((ev_net, _)) if nets_compatible(&ev_net, &base) => {
                            let (g, m, st) = parse_evolution_meta(&ev_net.meta);
                            eprintln!(
                                "[soccer] 已恢复进化权重 {} (第 {g} 代 / 已学 {m} 场 / {st} 步)",
                                p.display()
                            );
                            generation = generation.max(g);
                            matches_learned += m;
                            total_steps_learned += st;
                            evolved_by_profile.insert(spec.id.to_string(), ev_net);
                        }
                        Ok(_) => eprintln!(
                            "[soccer] 忽略结构不匹配的进化权重: {}",
                            p.display()
                        ),
                        Err(e) => eprintln!(
                            "[soccer] 读取进化权重 {} 失败，回退内嵌权重包: {e}",
                            p.display()
                        ),
                    }
                }
            }
            if let Some(ev) = evolved_by_profile.get(&base_profile_id) {
                let (g, _, _) = parse_evolution_meta(&ev.meta);
                active_home_net = ev.clone();
                active_home_name = format_profile_display(&base_profile_id, g);
                if active_away_net.0.is_some() {
                    active_away_net = (Some(ev.clone()), Some(active_home_name.clone()));
                }
            }
        } else if explicit_evolved_path {
            // 显式单模型模式：仅在用户明确传 --evolved-path 时读写该单文件
            if let Some(ep) = save_path.as_deref() {
                if ep.is_file() {
                    match load_from_path(ep, "evolved") {
                        Ok((ev_net, _)) if nets_compatible(&ev_net, &base_net) => {
                            let (g, m, st) = parse_evolution_meta(&ev_net.meta);
                            eprintln!(
                                "[soccer] 已恢复进化权重 {} (第 {g} 代 / 已学 {m} 场 / {st} 步)",
                                ep.display()
                            );
                            generation = g;
                            matches_learned = m;
                            total_steps_learned = st;
                            evolved_by_profile.insert(base_profile_id.clone(), ev_net.clone());
                            active_home_net = ev_net.clone();
                            active_home_name = format!("{base_name}+G{g}");
                            if active_away_net.0.is_some() {
                                active_away_net = (Some(ev_net), Some(active_home_name.clone()));
                            }
                        }
                        Ok(_) => eprintln!(
                            "[soccer] 忽略结构不匹配的 evolved.kbm: {}",
                            ep.display()
                        ),
                        Err(e) => eprintln!("[soccer] 读取 evolved.kbm 失败，回退基座权重: {e}"),
                    }
                }
            }
        }

        let has_home = home.is_some() || explicit_roster_id.is_some() || !explicit_file_cli;
        let home_ctrl = if has_home {
            Some(make_controller(active_home_net, 0))
        } else {
            None
        };
        let (away_net, away_name) = active_away_net;
        let has_away = away_net.is_some();
        let away_ctrl = away_net.map(|n| make_controller(n, 1));

        Ok(Some(Self {
            home: home_ctrl,
            away: away_ctrl,
            home_name: if has_home { Some(active_home_name) } else { None },
            away_name,
            home_profile_id: if has_home {
                Some(base_profile_id.clone())
            } else {
                None
            },
            away_profile_id: if has_away {
                Some(if away.is_some() && !use_per_profile_paths {
                    "custom_away".to_string()
                } else {
                    base_profile_id
                })
            } else {
                None
            },
            roster,
            explicit_home_cli,
            explicit_away_cli,
            evolved_by_profile,
            base_by_profile,
            merged: [SemanticAction::idle(); 22],
            ticks: 0,
            need_decide: true,
            learn_cfg,
            self_learn_enabled: self_learn,
            match_learning_active: self_learn,
            halftime_learning_triggered: false,
            learning_triggered: false,
            human_teammates: false,
            adapt: AdaptiveTacticsEngine::new(1, CmaEsConfig::default()),
            adapt_home: AdaptiveTacticsEngine::new(0, CmaEsConfig::default()),
            cmaes_enabled: true,
            evolved_path: save_path,
            use_per_profile_paths,
            home_collector: ExperienceCollector::new(learn_cfg.max_buffer),
            away_collector: ExperienceCollector::new(learn_cfg.max_buffer),
            rng: ChaCha8Rng::from_seed_stream(seed_now, 0xA1_E701),
            generation,
            matches_learned,
            total_steps_learned,
            pending_rx: None,
            last_learn_summary: None,
            inferences: 0,
            total_us: 0,
            max_us: 0.0,
        }))
    }

    #[cfg(test)]
    pub fn load(home: Option<&Path>, away: Option<&Path>) -> Result<Option<Self>, String> {
        if home.is_none() && away.is_none() {
            return Ok(None);
        }
        Self::load_default_or_cli(home, away, false, false, None)
    }

    pub fn has_home(&self) -> bool {
        self.home.is_some()
    }

    #[cfg(test)]
    pub fn has_away(&self) -> bool {
        self.away.is_some()
    }

    #[allow(dead_code)]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[allow(dead_code)]
    pub fn matches_learned(&self) -> u64 {
        self.matches_learned
    }

    pub fn set_match_learning(&mut self, active: bool) {
        self.match_learning_active = self.self_learn_enabled && active;
    }

    pub fn set_human_teammates(&mut self, enabled: bool) {
        self.human_teammates = enabled;
    }

    pub fn set_cmaes_enabled(&mut self, enabled: bool) {
        self.cmaes_enabled = enabled;
        self.adapt.cfg.enabled = enabled;
        self.adapt_home.cfg.enabled = enabled;
    }

    /// 供 `--headless --cmaes` 确定性验证：基于当前热区同步运行一次 CMA-ES 演化并立即原子发布。
    pub fn trigger_cmaes_sync_if_ready(&mut self, sim: &mut MatchSim) -> Option<AdaptReport> {
        if !self.cmaes_enabled {
            return None;
        }
        let rep = self.adapt.evolve_sync()?;
        let ap = self.adapt.current_params();
        sim.adapt_params[1] = ap;
        if !ap.is_neutral() {
            sim.cmd_state.sliders[1] = ap.to_tactical_sliders();
        }
        Some(rep)
    }

    /// 当开启 `--ai-teammates` 且玩家操控主队时，同步单人级掩码：仅主队无光标外场队友由神经策略接管。
    pub fn sync_human_teammate_mask(&self, sim: &mut MatchSim) {
        if !self.human_teammates || self.home.is_none() || sim.cfg.ai_home || sim.cfg.practice_mode {
            return;
        }
        let mut mask = [false; 22];
        for s in 1..11 {
            mask[s] = s != sim.active_home;
        }
        if sim.cfg.external_outfield_ai[1] {
            for s in 12..22 {
                mask[s] = true;
            }
        }
        sim.external_player_mask = Some(mask);
    }

    pub fn is_learning_busy(&self) -> bool {
        self.pending_rx.is_some()
    }

    #[allow(dead_code)]
    pub fn self_learn_enabled(&self) -> bool {
        self.self_learn_enabled
    }

    pub fn status_badge(&self) -> String {
        let h_lbl = self.home_profile_id.as_deref().map(profile_label_zh);
        let a_lbl = self.away_profile_id.as_deref().map(profile_label_zh);
        let style_str = match (h_lbl.as_deref(), a_lbl.as_deref()) {
            (Some(h), Some(a)) if h != a => format!(" · {h}/{a}"),
            (Some(h), _) => format!(" · {h}"),
            (None, Some(a)) => format!(" · {a}"),
            (None, None) => String::new(),
        };
        let adapt_tag = match (self.adapt.generation(), self.adapt.last_report) {
            (g, Some(r)) if g > 0 => format!(" · 适应#{g}({})", r.tag_zh),
            _ => match (self.adapt_home.generation(), self.adapt_home.last_report) {
                (g, Some(r)) if g > 0 => format!(" · 适应#{g}({})", r.tag_zh),
                _ => String::new(),
            },
        };
        if self.pending_rx.is_some() {
            return format!(
                "神经AI 第{}代{style_str}{adapt_tag} · 进化中…",
                self.generation
            );
        }
        if self.self_learn_enabled {
            format!(
                "神经AI 第{}代{style_str}{adapt_tag} · 自学习({}场)",
                self.generation, self.matches_learned
            )
        } else {
            format!("神经AI 第{}代{style_str}{adapt_tag}", self.generation)
        }
    }

    fn load_profile_for_match(&mut self, profile_id: &str) -> Result<(ActorNet, String), String> {
        let base = self.roster.get_or_load(profile_id)?;
        self.base_by_profile
            .entry(profile_id.to_string())
            .or_insert_with(|| Arc::new(base.clone()));
        let mut net = base;
        let mut gen = 0u64;
        if self.self_learn_enabled {
            if let Some(ev) = self.evolved_by_profile.get(profile_id) {
                if nets_compatible(ev, &net) {
                    net = ev.clone();
                    gen = parse_evolution_meta(&ev.meta).0;
                }
            }
        }
        Ok((net, format_profile_display(profile_id, gen)))
    }

    /// 新建 `MatchSim` 前调用：按「球队流派 × 难度」自动切换 M4.3 权重包，
    /// 优先加载对应配置的最新进化权重，并为本场比赛配置打开对应队伍的外场接管标志。
    ///
    /// `auto_mode` 为 false（玩家亲自操控主队）时，仅客队接管；若开启 `--ai-teammates`
    /// 则主队无光标队友加载指令响应专精 `pro_possession_cmd`。
    pub fn configure_match(&mut self, cfg: &mut MatchConfig, auto_mode: bool) {
        if !self.explicit_away_cli {
            let spec = select_profile(cfg.away_team, cfg.difficulty);
            if let Ok((net, nm)) = self.load_profile_for_match(spec.id) {
                self.away = Some(make_controller(net, 1));
                self.away_name = Some(nm);
                self.away_profile_id = Some(spec.id.to_string());
            }
        }
        if !self.explicit_home_cli {
            if auto_mode {
                let spec = select_profile(cfg.home_team, cfg.difficulty);
                if let Ok((net, nm)) = self.load_profile_for_match(spec.id) {
                    self.home = Some(make_controller(net, 0));
                    self.home_name = Some(nm);
                    self.home_profile_id = Some(spec.id.to_string());
                }
            } else if self.human_teammates {
                if let Ok((net, nm)) = self.load_profile_for_match(COMMANDER_TEAMMATE_PROFILE_ID) {
                    self.home = Some(make_controller(net, 0));
                    self.home_name = Some(nm);
                    self.home_profile_id = Some(COMMANDER_TEAMMATE_PROFILE_ID.to_string());
                }
            }
        }
        let active_gen = [
            self.home_profile_id.as_deref(),
            self.away_profile_id.as_deref(),
        ]
        .into_iter()
        .flatten()
        .filter_map(|pid| self.evolved_by_profile.get(pid))
        .map(|n| parse_evolution_meta(&n.meta).0)
        .max()
        .unwrap_or(0);
        self.generation = self.generation.max(active_gen);
        if auto_mode && self.home.is_some() {
            cfg.external_outfield_ai[0] = true;
            cfg.ai_home = true;
        }
        if self.away.is_some() {
            cfg.external_outfield_ai[1] = true;
        }
    }

    /// 当前对局是否真的由神经控制器接管至少一队（含 `--ai-teammates` 主队队友）。
    pub fn controls(&self, sim: &MatchSim) -> bool {
        (self.home.is_some()
            && (sim.cfg.external_outfield_ai[0]
                || (self.human_teammates && !sim.cfg.ai_home && !sim.cfg.practice_mode)
                || (1..11).any(|i| sim.is_external_outfield(i))))
            || (self.away.is_some() && sim.cfg.external_outfield_ai[1])
    }

    /// 新比赛/重开时重置决策相位与单场经验缓冲（保留已进化代数）。
    pub fn reset(&mut self) {
        self.merged = [SemanticAction::idle(); 22];
        self.ticks = 0;
        self.need_decide = true;
        self.halftime_learning_triggered = false;
        self.learning_triggered = false;
        self.home_collector.reset();
        self.away_collector.reset();
        self.adapt.reset();
        self.adapt_home.reset();
        if let Some(h) = &mut self.home {
            h.reset_actions();
        }
        if let Some(a) = &mut self.away {
            a.reset_actions();
        }
    }

    fn resolve_save_path(&self, profile_id: &str) -> Option<PathBuf> {
        let base = self.evolved_path.as_deref()?;
        if self.use_per_profile_paths {
            Some(profile_evolved_model_path(base, profile_id))
        } else {
            Some(base.to_path_buf())
        }
    }

    fn make_job(
        &self,
        profile_id: &str,
        cur_net: ActorNet,
        transitions: Vec<Transition>,
    ) -> Option<LearningJob> {
        if transitions.len() < self.learn_cfg.min_transitions {
            return None;
        }
        let base_net = self.base_by_profile.get(profile_id)?.clone();
        if !nets_compatible(&cur_net, &base_net) {
            eprintln!(
                "[soccer] 跳过自学习({profile_id}): 当前架构 {} 与基座 {} 不匹配",
                cur_net.arch_name(),
                base_net.arch_name()
            );
            return None;
        }
        let mut tagged = cur_net;
        tagged.meta = with_profile_meta(&tagged.meta, profile_id);
        Some(LearningJob {
            profile_id: profile_id.to_string(),
            cur_net: tagged,
            base_net,
            transitions,
            save_path: self.resolve_save_path(profile_id),
        })
    }

    fn build_learning_jobs(&mut self, sim: &MatchSim) -> Vec<LearningJob> {
        let mut home_tr = self.home_collector.finish_match(sim);
        let away_tr = self.away_collector.finish_match(sim);
        let mut jobs = Vec::new();

        if self.home_profile_id.is_some() && self.home_profile_id == self.away_profile_id {
            let pid = self.home_profile_id.clone().unwrap();
            home_tr.extend(away_tr);
            let cur = self
                .home
                .as_ref()
                .map(|c| c.net().clone())
                .or_else(|| self.away.as_ref().map(|c| c.net().clone()));
            if let Some(net) = cur {
                if let Some(job) = self.make_job(&pid, net, home_tr) {
                    jobs.push(job);
                }
            }
        } else {
            if let (Some(pid), Some(h)) = (self.home_profile_id.clone(), self.home.as_ref()) {
                if let Some(job) = self.make_job(&pid, h.net().clone(), home_tr) {
                    jobs.push(job);
                }
            }
            if let (Some(pid), Some(a)) = (self.away_profile_id.clone(), self.away.as_ref()) {
                if let Some(job) = self.make_job(&pid, a.net().clone(), away_tr) {
                    jobs.push(job);
                }
            }
        }
        jobs
    }

    fn apply_evolved_profile(&mut self, profile_id: &str, net: ActorNet, outcome: &LearnOutcome) {
        let (_, old_m, old_st) = self
            .evolved_by_profile
            .get(profile_id)
            .map(|n| parse_evolution_meta(&n.meta))
            .unwrap_or((0, 0, 0));
        self.matches_learned += outcome.matches_learned.saturating_sub(old_m);
        self.total_steps_learned += outcome.total_steps.saturating_sub(old_st);
        self.generation = self.generation.max(outcome.generation);
        self.evolved_by_profile
            .insert(profile_id.to_string(), net.clone());

        let disp = format_profile_display(profile_id, outcome.generation);
        if self.home_profile_id.as_deref() == Some(profile_id) {
            if let Some(h) = &mut self.home {
                if nets_compatible(h.net(), &net) {
                    h.swap_net(net.clone());
                } else {
                    *h = make_controller(net.clone(), 0);
                }
                self.home_name = Some(disp.clone());
            }
        }
        if self.away_profile_id.as_deref() == Some(profile_id) {
            if let Some(a) = &mut self.away {
                if nets_compatible(a.net(), &net) {
                    a.swap_net(net);
                } else {
                    *a = make_controller(net, 1);
                }
                self.away_name = Some(disp);
            }
        }
        self.last_learn_summary = Some(format!(
            "{} G{} (n={}, r={:+.3}, ent={:.2}, drift={:.3}, {:.1}ms)",
            profile_label_zh(profile_id),
            outcome.generation,
            outcome.transitions_used,
            outcome.mean_reward,
            outcome.avg_entropy,
            outcome.max_drift,
            outcome.elapsed_ms
        ));
    }

    fn spawn_learning_jobs(&mut self, jobs: Vec<LearningJob>, count_match: bool) {
        if jobs.is_empty() {
            return;
        }
        let cfg = self.learn_cfg;
        let (tx, rx) = mpsc::channel();
        self.pending_rx = Some(rx);

        thread::spawn(move || {
            let mut results = Vec::new();
            for job in jobs {
                match evolve_from_match_opts(
                    &job.cur_net,
                    &job.base_net,
                    &job.transitions,
                    &cfg,
                    count_match,
                ) {
                    Some((new_net, outcome)) => {
                        if let Some(ref p) = job.save_path {
                            if let Err(e) = save_evolved_atomic(&new_net, p, &outcome) {
                                eprintln!(
                                    "[soccer] 保存进化权重失败 ({} / {}): {e}",
                                    job.profile_id,
                                    p.display()
                                );
                            }
                        }
                        eprintln!(
                            "[soccer] 自学习完成 profile={} gen={} matches={} steps={} n={} r={:+.4} ent={:.3} drift={:.4} ({:.1}ms)",
                            job.profile_id,
                            outcome.generation,
                            outcome.matches_learned,
                            outcome.total_steps,
                            outcome.transitions_used,
                            outcome.mean_reward,
                            outcome.avg_entropy,
                            outcome.max_drift,
                            outcome.elapsed_ms
                        );
                        results.push((job.profile_id, new_net, outcome));
                    }
                    None => {
                        eprintln!(
                            "[soccer] 自学习门禁跳过 profile={} (n={}, count_match={count_match})",
                            job.profile_id,
                            job.transitions.len()
                        );
                    }
                }
            }
            let _ = tx.send(results);
        });
    }

    /// 中场休息异步触发阶段自学习（不计入完赛场次，仅递增 `generation`）。
    pub fn trigger_halftime_learning(&mut self, sim: &MatchSim) {
        if !self.match_learning_active
            || self.halftime_learning_triggered
            || self.pending_rx.is_some()
        {
            return;
        }
        self.halftime_learning_triggered = true;
        let jobs = self.build_learning_jobs(sim);
        self.spawn_learning_jobs(jobs, false);
    }

    /// 终场或离场时异步触发后台自学习线程（若中场任务仍在计算，下帧自动重试）。
    pub fn trigger_match_learning(&mut self, sim: &MatchSim) {
        if !self.match_learning_active || self.learning_triggered || self.pending_rx.is_some() {
            return;
        }
        self.learning_triggered = true;
        let jobs = self.build_learning_jobs(sim);
        self.spawn_learning_jobs(jobs, true);
    }

    /// 同步触发中场自学习（供 `--headless --auto --self-learn` CLI 回归）。
    pub fn trigger_halftime_learning_sync(&mut self, sim: &MatchSim) -> Vec<(String, LearnOutcome)> {
        if !self.match_learning_active || self.halftime_learning_triggered {
            return Vec::new();
        }
        self.halftime_learning_triggered = true;
        self.run_jobs_sync(sim, false)
    }

    /// 同步触发单场终场自学习（供 `--headless --auto --self-learn` CLI 回归）。
    pub fn trigger_match_learning_sync(&mut self, sim: &MatchSim) -> Option<LearnOutcome> {
        if !self.match_learning_active || self.learning_triggered {
            return None;
        }
        self.learning_triggered = true;
        self.run_jobs_sync(sim, true)
            .into_iter()
            .max_by_key(|(_, o)| o.generation)
            .map(|(_, o)| o)
    }

    fn run_jobs_sync(&mut self, sim: &MatchSim, count_match: bool) -> Vec<(String, LearnOutcome)> {
        let jobs = self.build_learning_jobs(sim);
        let mut applied = Vec::new();
        for job in jobs {
            if let Some((new_net, outcome)) = evolve_from_match_opts(
                &job.cur_net,
                &job.base_net,
                &job.transitions,
                &self.learn_cfg,
                count_match,
            ) {
                if let Some(ref p) = job.save_path {
                    if let Err(e) = save_evolved_atomic(&new_net, p, &outcome) {
                        eprintln!(
                            "[soccer] 保存进化权重失败 ({} / {}): {e}",
                            job.profile_id,
                            p.display()
                        );
                    }
                }
                self.apply_evolved_profile(&job.profile_id, new_net, &outcome);
                applied.push((job.profile_id, outcome));
            }
        }
        applied
    }

    /// 非阻塞轮询后台进化结果，就绪时热替换对应配置控制器权重并返回 `(标签, 结果)`。
    pub fn poll_learning_result(&mut self) -> Option<(String, LearnOutcome)> {
        let results = match &self.pending_rx {
            Some(rx) => match rx.try_recv() {
                Ok(v) => v,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_rx = None;
                    return None;
                }
            },
            None => return None,
        };
        self.pending_rx = None;
        if results.is_empty() {
            return None;
        }
        let mut labels = Vec::with_capacity(results.len());
        let mut primary: Option<LearnOutcome> = None;
        for (pid, new_net, outcome) in results {
            labels.push(profile_label_zh(&pid));
            self.apply_evolved_profile(&pid, new_net, &outcome);
            if primary
                .as_ref()
                .map(|p| outcome.generation >= p.generation)
                .unwrap_or(true)
            {
                primary = Some(outcome);
            }
        }
        primary.map(|out| (labels.join("+"), out))
    }

    pub fn avg_us(&self) -> f32 {
        if self.inferences == 0 {
            0.0
        } else {
            self.total_us as f32 / self.inferences as f32
        }
    }

    pub fn summary(&self) -> String {
        let learn_note = self
            .last_learn_summary
            .as_deref()
            .unwrap_or("无");
        format!(
            "home={} away={} gen={} learned_matches={} steps={} decisions={} avg={:.1}us max={:.1}us last_learn={}",
            self.home_name.as_deref().unwrap_or("-"),
            self.away_name.as_deref().unwrap_or("-"),
            self.generation,
            self.matches_learned,
            self.total_steps_learned,
            self.inferences,
            self.avg_us(),
            self.max_us,
            learn_note
        )
    }

    /// 每个 60Hz 物理帧由 `MatchSim::step_with_hook` 调用（仅 `Playing` 阶段触发）。
    pub fn on_frame(&mut self, sim: &mut MatchSim, dt: f32) {
        if !self.controls(sim) {
            return;
        }
        if self.cmaes_enabled && !sim.title_demo && !sim.cfg.practice_mode {
            self.adapt.observe_frame(sim, dt);
            let ap = self.adapt.current_params();
            sim.adapt_params[1] = ap;
            if !ap.is_neutral() {
                sim.cmd_state.sliders[1] = ap.to_tactical_sliders();
            }
            if !sim.cfg.fast_headless {
                self.adapt.maybe_trigger_evolve(sim);
            }
            let _ = self.adapt.poll_report();

            if sim.cfg.auto_play {
                self.adapt_home.observe_frame(sim, dt);
                let hp = self.adapt_home.current_params();
                sim.adapt_params[0] = hp;
                if !hp.is_neutral() {
                    sim.cmd_state.sliders[0] = hp.to_tactical_sliders();
                }
                if !sim.cfg.fast_headless && !self.adapt.is_busy() {
                    self.adapt_home.maybe_trigger_evolve(sim);
                }
                let _ = self.adapt_home.poll_report();
            }
        }
        self.sync_human_teammate_mask(sim);
        let interval = sim.cfg.decision_interval.clamp(1, 12);
        let half = (interval / 2).max(1);
        let first_tick = self.need_decide;
        if first_tick {
            self.need_decide = false;
            self.ticks = 0;
        } else if self.ticks >= interval {
            self.ticks = 0;
        }
        let drive_home = sim.cfg.external_outfield_ai[0]
            || (self.human_teammates && !sim.cfg.ai_home && !sim.cfg.practice_mode);
        let drive_away = sim.cfg.external_outfield_ai[1];
        if !drive_home {
            self.merged[..11].fill(SemanticAction::idle());
        }
        if !drive_away {
            self.merged[11..].fill(SemanticAction::idle());
        }
        // 主客两队错峰半个决策周期推理（默认间隔 6 帧：第 0 帧主队、第 3 帧客队），消除双队同帧 CPU 峰值
        let run_home = drive_home && (first_tick || self.ticks == 0);
        let run_away = drive_away && (first_tick || interval == 1 || self.ticks == half);
        if run_home || run_away {
            let t0 = Instant::now();
            let collecting = self.match_learning_active && !self.learning_triggered;
            let temp = if collecting {
                self.learn_cfg.sample_temp
            } else {
                0.0
            };
            let mut home_traces = Vec::new();
            let mut away_traces = Vec::new();
            let cmds_opt = if sim.cmd_state.is_default() {
                None
            } else {
                Some(sim.cmd_state.encode_obs_cmds(sim))
            };

            if run_home {
                if let Some(h) = &mut self.home {
                    let rng_opt = if collecting { Some(&mut self.rng) } else { None };
                    let (a, tr) = h.decide_with_trace_and_cmds(sim, cmds_opt.as_ref(), temp, rng_opt);
                    self.merged[..11].copy_from_slice(&a[..11]);
                    if self.human_teammates && !sim.cfg.ai_home && sim.active_home < 11 {
                        self.merged[sim.active_home] = SemanticAction::idle();
                    }
                    if collecting {
                        home_traces.extend_from_slice(tr);
                    }
                }
                apply_formation_spacing(sim, 0, &mut self.merged);
            }
            if run_away {
                if let Some(aw) = &mut self.away {
                    let rng_opt = if collecting { Some(&mut self.rng) } else { None };
                    let (a, tr) = aw.decide_with_trace_and_cmds(sim, cmds_opt.as_ref(), temp, rng_opt);
                    self.merged[11..].copy_from_slice(&a[11..]);
                    if collecting {
                        away_traces.extend_from_slice(tr);
                    }
                }
                apply_formation_spacing(sim, 1, &mut self.merged);
            }
            if collecting {
                if run_home {
                    self.home_collector.record_step(sim, &home_traces);
                }
                if run_away {
                    self.away_collector.record_step(sim, &away_traces);
                }
            }

            let us = t0.elapsed().as_secs_f32() * 1e6;
            self.inferences += 1;
            self.total_us += us as u128;
            if us > self.max_us {
                self.max_us = us;
            }
        }
        let home_sub = if run_home { 0 } else { self.ticks };
        let away_sub = if run_away {
            0
        } else {
            (self.ticks + interval - half) % interval
        };
        if drive_home {
            apply_semantic_actions_team(sim, &self.merged, 0, home_sub, dt);
        }
        if drive_away {
            apply_semantic_actions_team(sim, &self.merged, 1, away_sub, dt);
        }
        self.ticks += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use football_core::input::FrameInput;
    use football_core::sim::{MatchPhase, FIXED_DT};

    const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/models/m2_3v3.kbm");

    #[test]
    fn hub_runs_neural_actions_on_playing_frames() {
        let mut hub = NeuralHub::load(Some(Path::new(MODEL)), None).unwrap().unwrap();
        assert!(hub.has_home() && !hub.has_away());

        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        cfg.use_chacha_rng = true;
        cfg.auto_play = true;
        hub.configure_match(&mut cfg, true);
        assert!(cfg.external_outfield_ai[0]);
        assert!(cfg.ai_home);
        assert!(!cfg.external_outfield_ai[1]);

        let mut sim = MatchSim::new_chacha(cfg, 7, 0);
        sim.phase = MatchPhase::Playing;
        let mut hub = hub;
        hub.reset();
        let empty = FrameInput::default();
        for _ in 0..60 {
            sim.step_with_hook(FIXED_DT, &empty, |s, dt| hub.on_frame(s, dt));
        }
        assert!(
            (9..=11).contains(&hub.inferences),
            "expected ~10 decisions in 60 frames, got {}",
            hub.inferences
        );
        assert!(hub.avg_us() > 0.0);
        assert!(sim.score[0] + sim.score[1] < 100);
    }

    #[test]
    fn human_mode_only_uses_away_model() {
        let mut hub = NeuralHub::load(Some(Path::new(MODEL)), Some(Path::new(MODEL)))
            .unwrap()
            .unwrap();
        let mut cfg = MatchConfig::default();
        cfg.external_outfield_ai = [false, false];
        hub.configure_match(&mut cfg, false);
        assert!(!cfg.external_outfield_ai[0], "human home must not be taken over");
        assert!(cfg.external_outfield_ai[1]);
    }

    #[test]
    fn roster_switches_profiles_across_difficulties_and_teams() {
        use football_core::sim::Difficulty;

        let mut hub = NeuralHub::load_with_roster(None, None, Some("auto"), false, false, None)
            .unwrap()
            .unwrap();

        // Amateur (DeepSets 35,774 params) -> Professional (AttnGru 94,046 params) -> Beginner -> TopPlayer
        let cases = [
            (0, 1, Difficulty::Beginner, "beginner_rookie", "beginner_rookie", "attn_gru"),
            (0, 1, Difficulty::Amateur, "amateur_balanced", "amateur_balanced", "deepsets"),
            (0, 3, Difficulty::Professional, "pro_possession_cmd", "top_counter", "attn_gru"),
            (5, 8, Difficulty::Professional, "pro_high_press", "pro_balanced", "attn_gru"),
            (11, 14, Difficulty::TopPlayer, "top_counter", "top_counter", "attn_gru"),
        ];
        for (ht, at, diff, exp_h, exp_a, exp_home_arch) in cases {
            let mut cfg = MatchConfig::default();
            cfg.home_team = ht;
            cfg.away_team = at;
            cfg.difficulty = diff;
            hub.configure_match(&mut cfg, true);
            assert!(
                hub.home_name.as_deref().unwrap_or("").contains(exp_h),
                "expected home {exp_h}, got {:?}",
                hub.home_name
            );
            assert!(
                hub.away_name.as_deref().unwrap_or("").contains(exp_a),
                "expected away {exp_a}, got {:?}",
                hub.away_name
            );
            assert_eq!(hub.home.as_ref().unwrap().net().arch_name(), exp_home_arch);
        }
    }

    #[test]
    fn cmaes_adapts_away_team_in_match_without_blocking() {
        let mut hub = NeuralHub::load_with_roster(None, None, Some("auto"), false, false, None)
            .unwrap()
            .unwrap();
        hub.adapt.cfg.generations_per_cycle = 2;
        hub.adapt.cfg.eval_frames = 36;
        hub.adapt.cfg.min_samples = 5;

        let mut cfg = MatchConfig::default();
        cfg.fast_headless = false;
        cfg.use_chacha_rng = true;
        hub.configure_match(&mut cfg, true);
        hub.reset();

        let mut sim = MatchSim::new_chacha(cfg, 19, 0);
        sim.phase = MatchPhase::Playing;
        // 模拟主队持续从右路发动进攻
        for _ in 0..8 {
            hub.adapt.heatmap.record_uv(24.0, 22.0);
        }
        let rep = hub.trigger_cmaes_sync_if_ready(&mut sim).expect("cmaes report");
        assert!(rep.best_fitness.is_finite() && rep.base_fitness.is_finite());
        assert_eq!(rep.tag_zh, "封右路");
        let empty = FrameInput::default();
        for _ in 0..12 {
            sim.step_with_hook(FIXED_DT, &empty, |s, dt| hub.on_frame(s, dt));
        }
        assert!(sim.ball.pos.is_finite());
    }

    #[test]
    fn human_teammates_mode_drives_off_cursor_with_commands() {
        let mut hub = NeuralHub::load(Some(Path::new(MODEL)), Some(Path::new(MODEL)))
            .unwrap()
            .unwrap();
        hub.set_human_teammates(true);
        let mut cfg = MatchConfig::default();
        cfg.ai_home = false;
        cfg.fast_headless = false;
        cfg.use_chacha_rng = true;
        hub.configure_match(&mut cfg, false);

        let mut sim = MatchSim::new_chacha(cfg, 77, 0);
        sim.phase = MatchPhase::Playing;
        sim.active_home = 9;
        sim.ball.owner = Some(9);
        sim.cmd_state.issue_micro(
            10,
            football_core::command::MicroCommandKind::RunInBehind,
            football_core::math::Vec3::new(35.0, 0.0, 0.0),
            None,
            3.5,
        );
        assert!(hub.controls(&sim));
        hub.reset();
        let empty = FrameInput::default();
        for _ in 0..12 {
            sim.step_with_hook(FIXED_DT, &empty, |s, dt| hub.on_frame(s, dt));
        }
        assert!(!sim.is_external_outfield(sim.active_home));
        assert!(sim.is_external_outfield(10));
        assert!(hub.inferences >= 2);
    }

    #[test]
    fn per_profile_self_learn_evolves_amateur_deepsets_and_pro_attngru_independently() {
        use football_core::sim::Difficulty;

        let dir = std::env::temp_dir().join(format!(
            "kidbox_per_profile_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(1)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let evolved_hint = dir.join("evolved.kbm");

        let run_match = |hub: &mut NeuralHub, ht: usize, at: usize, diff: Difficulty| {
            let mut cfg = MatchConfig::default();
            cfg.home_team = ht;
            cfg.away_team = at;
            cfg.difficulty = diff;
            cfg.fast_headless = true;
            cfg.use_chacha_rng = true;
            hub.configure_match(&mut cfg, true);
            hub.set_match_learning(true);
            hub.reset();
            let mut sim = MatchSim::new_chacha(cfg, 31, 0);
            sim.phase = MatchPhase::Playing;
            let empty = FrameInput::default();
            for _ in 0..120 {
                sim.step_with_hook(FIXED_DT, &empty, |s, dt| hub.on_frame(s, dt));
            }
            hub.trigger_match_learning_sync(&sim)
                .expect("expected evolution outcome")
        };

        {
            let mut hub =
                NeuralHub::load_with_roster(None, None, None, false, true, Some(evolved_hint.clone()))
                    .unwrap()
                    .unwrap();
            hub.set_cmaes_enabled(false);
            hub.learn_cfg.min_transitions = 64;

            // 1) Amateur (DeepSets) 独立进化
            let out_am = run_match(&mut hub, 0, 1, Difficulty::Amateur);
            assert_eq!(out_am.generation, 1);
            assert_eq!(out_am.matches_learned, 1);
            assert!(dir.join("evolved_amateur_balanced.kbm").is_file());

            // 2) Professional BRA (pro_possession_cmd) vs FRA (top_counter) 双配置各自独立进化
            let out_pro = run_match(&mut hub, 0, 1, Difficulty::Professional);
            assert_eq!(out_pro.generation, 1);
            assert!(dir.join("evolved_pro_possession_cmd.kbm").is_file());
            assert!(dir.join("evolved_top_counter.kbm").is_file());
        }

        // 3) 重启后应恢复全部 3 份独立进化权重
        let reloaded =
            NeuralHub::load_with_roster(None, None, None, false, true, Some(evolved_hint))
                .unwrap()
                .unwrap();
        assert_eq!(reloaded.evolved_by_profile.len(), 3);
        assert_eq!(reloaded.matches_learned(), 3);
        assert_eq!(reloaded.generation(), 1);
        assert_eq!(
            reloaded
                .evolved_by_profile
                .get("amateur_balanced")
                .unwrap()
                .arch_name(),
            "deepsets"
        );
        assert_eq!(
            reloaded
                .evolved_by_profile
                .get("pro_possession_cmd")
                .unwrap()
                .arch_name(),
            "attn_gru"
        );
        assert_eq!(
            reloaded
                .evolved_by_profile
                .get("top_counter")
                .unwrap()
                .arch_name(),
            "attn_gru"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn formation_spacing_keeps_offball_players_spread_and_prevents_ball_clumping() {
        use football_core::sim::Difficulty;

        let mut hub = NeuralHub::load_with_roster(None, None, Some("auto"), false, false, None)
            .unwrap()
            .unwrap();
        hub.set_cmaes_enabled(false);
        let mut cfg = MatchConfig::default();
        cfg.difficulty = Difficulty::TopPlayer;
        cfg.fast_headless = true;
        cfg.use_chacha_rng = true;
        hub.configure_match(&mut cfg, true);
        hub.reset();

        let mut sim = MatchSim::new_chacha(cfg, 55, 0);
        sim.phase = MatchPhase::Playing;
        sim.ball.pos = Vec3::new(0.0, 0.11, 0.0);
        sim.ball.owner = Some(15);
        // 强制将主队全部 10 名外场球员挤在球周围 3m 内
        for s in 1..11 {
            let ang = (s as f32) * 0.628;
            sim.players[s].pos = Vec3::new(ang.cos() * 2.5, 0.0, ang.sin() * 2.5);
            sim.players[s].vel = Vec3::ZERO;
        }
        let measure_metrics = |s: &MatchSim| -> (f32, f32, f32) {
            let anchors = football_core::ai::compute_team_anchors(s, 0);
            let mut sum_nn = 0.0f32;
            let mut sum_anc = 0.0f32;
            let mut sum_pair = 0.0f32;
            let mut pair_cnt = 0u32;
            for i in 1..11 {
                let mut best = f32::MAX;
                for j in 1..11 {
                    if i != j {
                        let d = s.players[i].pos.dist_xz(s.players[j].pos);
                        best = best.min(d);
                        if j > i {
                            sum_pair += d;
                            pair_cnt += 1;
                        }
                    }
                }
                sum_nn += best;
                sum_anc += s.players[i].pos.dist_xz(anchors[i]);
            }
            (sum_nn / 10.0, sum_pair / pair_cnt.max(1) as f32, sum_anc / 10.0)
        };
        let (nn_before, _pair_before, anc_before) = measure_metrics(&sim);
        let empty = FrameInput::default();
        // 固定客队在球场中央稳态控球，验证主队 10 名外场球员在真实神经策略下迅速分散回归 TeamBlock 锚点
        for _ in 0..300 {
            sim.ball.pos = Vec3::new(0.0, 0.11, 0.0);
            sim.ball.vel = Vec3::ZERO;
            sim.ball.owner = Some(15);
            sim.players[15].pos = Vec3::new(0.0, 0.0, 0.0);
            sim.step_with_hook(FIXED_DT, &empty, |s, dt| hub.on_frame(s, dt));
            assert!(sim.ball.pos.is_finite());
        }
        let (nn_after, pair_after, anc_after) = measure_metrics(&sim);
        assert!(
            nn_after > 7.5 && nn_after > nn_before * 4.0,
            "expected spacing > 7.5m after 300 frames: before={nn_before:.2}m after={nn_after:.2}m"
        );
        assert!(
            pair_after > 18.0,
            "expected mean pairwise spacing > 18.0m after 300 frames: pair_after={pair_after:.2}m"
        );
        assert!(
            anc_after < anc_before * 0.70,
            "expected anchor distance to shrink >=30%: before={anc_before:.2}m after={anc_after:.2}m"
        );
    }
}
