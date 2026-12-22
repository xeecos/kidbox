//! 可选的纯 Rust 神经策略接入（M2.4）：`.kbm` 权重 → `NeuralController` → 60Hz 物理帧钩子。
//!
//! - 主队（`--ai-model`）在 `--auto` / `--headless` 下接管外场球员；
//! - 客队（`--ai-model-away`）在任意模式（含玩家对战）下接管外场球员；
//! - 门将始终由 `football-core` 规则逻辑驱动（`external_outfield_ai` 语义）；
//! - 决策节奏与训练端一致：每 `cfg.decision_interval` 帧（默认 6 帧 = 10Hz）推理一次，
//!   期间逐帧复用同一动作并传入子步编号（仅在子步 0 触发传射/铲球）。

use football_ai_runtime::{ActorNet, KbmFile, NeuralController};
use football_core::action_exec::{apply_semantic_actions, SemanticAction};
use football_core::sim::{MatchConfig, MatchSim};
use std::path::Path;
use std::time::Instant;

pub struct NeuralHub {
    home: Option<NeuralController>,
    away: Option<NeuralController>,
    home_name: Option<String>,
    away_name: Option<String>,
    merged: [SemanticAction; 22],
    ticks: u32,
    need_decide: bool,
    /// 推理次数 / 累计耗时（微秒）/ 单次最大耗时（微秒）
    pub inferences: u64,
    pub total_us: u128,
    pub max_us: f32,
}

impl NeuralHub {
    /// 按路径加载主/客队 `.kbm`（均为 `None` 时返回 `Ok(None)`）。
    pub fn load(home: Option<&Path>, away: Option<&Path>) -> Result<Option<Self>, String> {
        if home.is_none() && away.is_none() {
            return Ok(None);
        }
        let load_one = |p: &Path, team: usize| -> Result<(NeuralController, String), String> {
            let file = KbmFile::read_file(p)
                .map_err(|e| format!("加载 .kbm 权重失败 {}: {e}", p.display()))?;
            let name = file
                .meta_value("name")
                .map(|s| s.to_string())
                .or_else(|| p.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()))
                .unwrap_or_else(|| format!("team{team}"));
            let net = ActorNet::from_kbm(&file)
                .map_err(|e| format!("解析 .kbm Actor 权重失败 {}: {e}", p.display()))?;
            Ok((NeuralController::new(net, team), name))
        };
        let (home, home_name) = match home {
            Some(p) => {
                let (c, n) = load_one(p, 0)?;
                (Some(c), Some(n))
            }
            None => (None, None),
        };
        let (away, away_name) = match away {
            Some(p) => {
                let (c, n) = load_one(p, 1)?;
                (Some(c), Some(n))
            }
            None => (None, None),
        };
        Ok(Some(Self {
            home,
            away,
            home_name,
            away_name,
            merged: [SemanticAction::idle(); 22],
            ticks: 0,
            need_decide: true,
            inferences: 0,
            total_us: 0,
            max_us: 0.0,
        }))
    }

    pub fn has_home(&self) -> bool {
        self.home.is_some()
    }

    #[cfg(test)]
    pub fn has_away(&self) -> bool {
        self.away.is_some()
    }

    /// 新建 `MatchSim` 前调用：为本场比赛配置打开对应队伍的外场接管标志。
    ///
    /// `auto_mode` 为 false（玩家亲自操控主队）时，主队 `.kbm` 不接管，仅客队模型生效。
    pub fn configure_match(&self, cfg: &mut MatchConfig, auto_mode: bool) {
        if auto_mode && self.home.is_some() {
            cfg.external_outfield_ai[0] = true;
            cfg.ai_home = true;
        }
        if self.away.is_some() {
            cfg.external_outfield_ai[1] = true;
        }
    }

    /// 当前对局是否真的由神经控制器接管至少一队。
    pub fn controls(&self, sim: &MatchSim) -> bool {
        (self.home.is_some() && sim.cfg.external_outfield_ai[0])
            || (self.away.is_some() && sim.cfg.external_outfield_ai[1])
    }

    /// 新比赛/重开时重置决策相位（不清空累计统计）。
    pub fn reset(&mut self) {
        self.merged = [SemanticAction::idle(); 22];
        self.ticks = 0;
        self.need_decide = true;
        if let Some(h) = &mut self.home {
            h.reset_actions();
        }
        if let Some(a) = &mut self.away {
            a.reset_actions();
        }
    }

    pub fn avg_us(&self) -> f32 {
        if self.inferences == 0 {
            0.0
        } else {
            self.total_us as f32 / self.inferences as f32
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "home={} away={} decisions={} avg={:.1}us max={:.1}us",
            self.home_name.as_deref().unwrap_or("-"),
            self.away_name.as_deref().unwrap_or("-"),
            self.inferences,
            self.avg_us(),
            self.max_us
        )
    }

    /// 每个 60Hz 物理帧由 `MatchSim::step_with_hook` 调用（仅 `Playing` 阶段触发）。
    pub fn on_frame(&mut self, sim: &mut MatchSim, dt: f32) {
        if !self.controls(sim) {
            return;
        }
        let interval = sim.cfg.decision_interval.clamp(1, 12);
        if self.need_decide || self.ticks >= interval {
            self.need_decide = false;
            self.ticks = 0;
            let t0 = Instant::now();
            self.merged = [SemanticAction::idle(); 22];
            if sim.cfg.external_outfield_ai[0] {
                if let Some(h) = &mut self.home {
                    h.decide(sim);
                    let a = h.actions();
                    self.merged[..11].copy_from_slice(&a[..11]);
                }
            }
            if sim.cfg.external_outfield_ai[1] {
                if let Some(aw) = &mut self.away {
                    aw.decide(sim);
                    let a = aw.actions();
                    self.merged[11..].copy_from_slice(&a[11..]);
                }
            }
            let us = t0.elapsed().as_secs_f32() * 1e6;
            self.inferences += 1;
            self.total_us += us as u128;
            if us > self.max_us {
                self.max_us = us;
            }
        }
        let substep = self.ticks;
        apply_semantic_actions(sim, &self.merged, substep, dt);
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
        let hub = NeuralHub::load(Some(Path::new(MODEL)), None).unwrap().unwrap();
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
        // 60 帧 ≈ 10 次决策（10Hz）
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
        let hub = NeuralHub::load(Some(Path::new(MODEL)), Some(Path::new(MODEL)))
            .unwrap()
            .unwrap();
        let mut cfg = MatchConfig::default();
        cfg.external_outfield_ai = [false, false];
        hub.configure_match(&mut cfg, false);
        assert!(!cfg.external_outfield_ai[0], "human home must not be taken over");
        assert!(cfg.external_outfield_ai[1]);
    }
}
