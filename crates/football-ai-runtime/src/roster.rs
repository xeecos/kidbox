//! `.kbm` 模型资产清单与 M4.3 多难度/多流派 6 套权重打包映射（16 支经典球队）。

use crate::nn::ActorNet;
use crate::weights::{KbmFile, WeightError};
use football_core::sim::Difficulty;
use std::fs;
use std::path::{Path, PathBuf};

/// AI 战术流派标签。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AiStyle {
    Rookie,
    Balanced,
    Possession,
    HighPress,
    Counter,
}

impl AiStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rookie => "rookie",
            Self::Balanced => "balanced",
            Self::Possession => "possession",
            Self::HighPress => "high_press",
            Self::Counter => "counter",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Rookie => "新秀",
            Self::Balanced => "均衡",
            Self::Possession => "传控",
            Self::HighPress => "高压",
            Self::Counter => "防反",
        }
    }
}

/// 打包发布的 `.kbm` 难度/流派配置规格。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RosterProfileSpec {
    pub id: &'static str,
    pub file_name: &'static str,
    pub style: AiStyle,
    pub elo: u32,
    pub label_zh: &'static str,
    pub min_difficulty: Difficulty,
}

/// 人类开启 `--ai-teammates` 时默认选用的主队无光标队友权重（支持四项指令与滑块）。
pub const COMMANDER_TEAMMATE_PROFILE_ID: &str = "pro_possession_cmd";

/// M4.3 打包发布的 6 套轻量化 `.kbm` 模型规格（单模型 < 1 MB，总包 ~1.9 MB < 6 MB）。
pub const ROSTER_PROFILES: [RosterProfileSpec; 6] = [
    RosterProfileSpec {
        id: "beginner_rookie",
        file_name: "beginner_rookie.kbm",
        style: AiStyle::Rookie,
        elo: 980,
        label_zh: "入门 · 新秀",
        min_difficulty: Difficulty::Beginner,
    },
    RosterProfileSpec {
        id: "amateur_balanced",
        file_name: "amateur_balanced.kbm",
        style: AiStyle::Balanced,
        elo: 1015,
        label_zh: "业余 · 均衡",
        min_difficulty: Difficulty::Amateur,
    },
    RosterProfileSpec {
        id: "pro_balanced",
        file_name: "pro_balanced.kbm",
        style: AiStyle::Balanced,
        elo: 1050,
        label_zh: "职业 · 均衡宽阵",
        min_difficulty: Difficulty::Professional,
    },
    RosterProfileSpec {
        id: "pro_high_press",
        file_name: "pro_high_press.kbm",
        style: AiStyle::HighPress,
        elo: 1058,
        label_zh: "职业 · 高位逼抢",
        min_difficulty: Difficulty::Professional,
    },
    RosterProfileSpec {
        id: "pro_possession_cmd",
        file_name: "pro_possession_cmd.kbm",
        style: AiStyle::Possession,
        elo: 1051,
        label_zh: "职业 · 传控指挥",
        min_difficulty: Difficulty::Professional,
    },
    RosterProfileSpec {
        id: "top_counter",
        file_name: "top_counter.kbm",
        style: AiStyle::Counter,
        elo: 1073,
        label_zh: "顶尖 · 防守反击",
        min_difficulty: Difficulty::TopPlayer,
    },
];

/// WE2002 经典 16 支球队对应的战术流派（顺序与 `football_core::teams::TEAMS` 严格对齐）。
pub const TEAM_STYLES: [AiStyle; 16] = [
    AiStyle::Possession, // 0 BRA 巴西
    AiStyle::Counter,    // 1 FRA 法国
    AiStyle::Possession, // 2 ARG 阿根廷
    AiStyle::Counter,    // 3 ITA 意大利
    AiStyle::HighPress,  // 4 ENG 英格兰
    AiStyle::HighPress,  // 5 GER 德国
    AiStyle::Possession, // 6 ESP 西班牙
    AiStyle::Possession, // 7 NED 荷兰
    AiStyle::Balanced,   // 8 POR 葡萄牙
    AiStyle::Possession, // 9 JPN 日本
    AiStyle::HighPress,  // 10 KOR 韩国
    AiStyle::Balanced,   // 11 CHN 中国
    AiStyle::Counter,    // 12 CZE 捷克
    AiStyle::HighPress,  // 13 SWE 瑞典
    AiStyle::Balanced,   // 14 WXI 世界明星队
    AiStyle::Counter,    // 15 EXI 欧洲明星队
];

/// 查询指定球队的默认战术流派。
/// 0..16 为经典国家队映射；>=16 为五大联赛俱乐部，读取 `league_data::CLUB_SEEDS` 中按现实风格标注的流派码。
#[inline]
pub fn team_style(team_idx: usize) -> AiStyle {
    if team_idx < TEAM_STYLES.len() {
        return TEAM_STYLES[team_idx];
    }
    let base = football_core::league_data::CLUB_TEAM_BASE;
    let count = football_core::league_data::CLUB_COUNT;
    let style = football_core::league_data::CLUB_SEEDS[(team_idx - base) % count].style;
    match style {
        0 => AiStyle::Rookie,
        2 => AiStyle::Possession,
        3 => AiStyle::HighPress,
        4 => AiStyle::Counter,
        _ => AiStyle::Balanced,
    }
}

/// 按 ID 查找打包规格。
pub fn find_profile(id: &str) -> Option<&'static RosterProfileSpec> {
    ROSTER_PROFILES.iter().find(|p| p.id == id)
}

/// 按「球队流派 × 比赛难度」选择对应的 `.kbm` 配置 ID。
pub fn select_profile_id(team_idx: usize, difficulty: Difficulty) -> &'static str {
    match difficulty {
        Difficulty::Beginner => "beginner_rookie",
        Difficulty::Amateur => "amateur_balanced",
        Difficulty::Professional => match team_style(team_idx) {
            AiStyle::Possession => "pro_possession_cmd",
            AiStyle::HighPress => "pro_high_press",
            AiStyle::Counter => "top_counter",
            AiStyle::Balanced | AiStyle::Rookie => "pro_balanced",
        },
        Difficulty::TopPlayer => "top_counter",
    }
}

/// 按「球队流派 × 比赛难度」选择对应的 `.kbm` 规格引用。
pub fn select_profile(team_idx: usize, difficulty: Difficulty) -> &'static RosterProfileSpec {
    let id = select_profile_id(team_idx, difficulty);
    find_profile(id).expect("selected roster profile must exist")
}

/// `.kbm` 资产摘要信息（来自文件头元数据 + 参数统计）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub name: String,
    pub arch: String,
    pub scenario: String,
    pub description: String,
    pub style: String,
    pub elo: Option<u32>,
    pub params: usize,
    pub meta: String,
}

/// 读取 `.kbm` 摘要（解析并校验全部张量）。
pub fn inspect_kbm(path: impl AsRef<Path>) -> Result<ModelInfo, WeightError> {
    let path = path.as_ref();
    let file = KbmFile::read_file(path)?;
    Ok(info_from_file(path, &file))
}

fn info_from_file(path: &Path, file: &KbmFile) -> ModelInfo {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    let stem = path
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    let elo = file.meta_value("elo").and_then(|s| s.parse::<u32>().ok());
    ModelInfo {
        path: path.to_path_buf(),
        file_name,
        name: file.meta_value("name").unwrap_or(&stem).to_string(),
        arch: file.meta_value("arch").unwrap_or("deepsets").to_string(),
        scenario: file.meta_value("scenario").unwrap_or("").to_string(),
        description: file.meta_value("description").unwrap_or("").to_string(),
        style: file.meta_value("style").unwrap_or("").to_string(),
        elo,
        params: file.param_count(),
        meta: file.meta.clone(),
    }
}

/// 列出目录下所有有效 `.kbm` 模型，按 `name` 排序（无法解析的文件忽略）。
pub fn list_models(dir: impl AsRef<Path>) -> Vec<ModelInfo> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        let is_kbm = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("kbm"))
            .unwrap_or(false);
        if !is_kbm {
            continue;
        }
        if let Ok(info) = inspect_kbm(&path) {
            out.push(info);
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.file_name.cmp(&b.file_name)));
    out
}

/// 按「直接路径 → 目录下 `<query>.kbm` → 目录内模型 `name` 元数据」解析模型路径。
pub fn resolve_model(dir: impl AsRef<Path>, query: &str) -> Option<PathBuf> {
    let dir = dir.as_ref();
    let direct = PathBuf::from(query);
    if direct.is_file() {
        return Some(direct);
    }
    let as_file = dir.join(format!("{query}.kbm"));
    if as_file.is_file() {
        return Some(as_file);
    }
    list_models(dir)
        .into_iter()
        .find(|m| m.name == query || m.file_name == query)
        .map(|m| m.path)
}

/// 解析并加载模型为可执行 `ActorNet`。
pub fn load_model(path: impl AsRef<Path>) -> Result<ActorNet, WeightError> {
    ActorNet::from_path(path)
}
