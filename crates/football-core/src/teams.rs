//! WE2002 经典 16 支国家队/明星队数据库、五大联赛 96 家俱乐部扩展、球衣配色防撞色逻辑、状态箭头与 6 大阵型定义。

use crate::math::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KitPattern {
    Solid,
    VerticalStripes,
    Hoops,
    ChestBand,
    Sleeves,
}

#[derive(Clone, Copy, Debug)]
pub struct Kit {
    pub primary: [f32; 3],
    pub secondary: [f32; 3],
    pub shorts: [f32; 3],
    pub socks: [f32; 3],
    pub pattern: KitPattern,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerRole {
    Gk,
    Def,
    Mid,
    Wing,
    Fwd,
}

/// 实况经典五色状态箭头。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Condition {
    TopRed,      // ↑ 红箭头 绝佳
    GoodOrange,  // ↗ 橙箭头 良好
    NormalGreen, // → 绿箭头 普通
    PoorBlue,    // ↘ 蓝箭头 较差
    BadPurple,   // ↓ 紫箭头 低迷
}

impl Condition {
    pub fn random(rng: &mut Rng) -> Self {
        match rng.next_u32() % 100 {
            0..=14 => Self::TopRed,
            15..=37 => Self::GoodOrange,
            38..=72 => Self::NormalGreen,
            73..=90 => Self::PoorBlue,
            _ => Self::BadPurple,
        }
    }

    pub fn stat_mult(self) -> f32 {
        match self {
            Self::TopRed => 1.12,
            Self::GoodOrange => 1.06,
            Self::NormalGreen => 1.00,
            Self::PoorBlue => 0.94,
            Self::BadPurple => 0.87,
        }
    }

    pub fn arrow_char(self) -> &'static str {
        match self {
            Self::TopRed => "↑",
            Self::GoodOrange => "↗",
            Self::NormalGreen => "→",
            Self::PoorBlue => "↘",
            Self::BadPurple => "↓",
        }
    }

    pub fn color_rgb(self) -> [u8; 3] {
        match self {
            Self::TopRed => [255, 68, 68],
            Self::GoodOrange => [255, 168, 48],
            Self::NormalGreen => [96, 224, 108],
            Self::PoorBlue => [90, 168, 255],
            Self::BadPurple => [176, 108, 240],
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct PlayerTemplate {
    pub name: &'static str,
    pub number: u8,
    pub role: PlayerRole,
    pub speed: u8,
    pub accel: u8,
    pub shoot_power: u8,
    pub shoot_acc: u8,
    pub pass: u8,
    pub dribble: u8,
    pub defense: u8,
    pub header: u8,
    pub gk: u8,
    pub stamina: u8,
    pub skin: [f32; 3],
    pub hair: [f32; 3],
}

impl PlayerTemplate {
    /// 国家队 / 未配置替补席的占位条目（仅保证 `[PlayerTemplate; 7]` 固定布局）。
    pub const PLACEHOLDER: Self = Self {
        name: "SUB",
        number: 0,
        role: PlayerRole::Mid,
        speed: 40,
        accel: 40,
        shoot_power: 40,
        shoot_acc: 40,
        pass: 40,
        dribble: 40,
        defense: 40,
        header: 40,
        gk: 40,
        stamina: 40,
        skin: [0.8, 0.6, 0.44],
        hair: [0.09, 0.08, 0.08],
    };

    /// 占位替补（用于区分国家队未配置的替补席）。
    #[inline]
    pub fn is_placeholder(&self) -> bool {
        self.number == 0 && self.name == "SUB"
    }

    /// 由属性估算的综合能力（0..100，用于界面星级与名单强度提示）。
    pub fn overall_rating(&self) -> u8 {
        let a = |v: u8| v as f32;
        let score = match self.role {
            PlayerRole::Gk => 0.72 * a(self.gk) + 0.10 * a(self.pass) + 0.09 * a(self.speed) + 0.09 * a(self.header),
            PlayerRole::Def => {
                0.32 * a(self.defense)
                    + 0.22 * a(self.header)
                    + 0.16 * a(self.speed)
                    + 0.12 * a(self.pass)
                    + 0.06 * a(self.dribble)
                    + 0.04 * a(self.shoot_acc)
                    + 0.03 * a(self.shoot_power)
                    + 0.05 * a(self.stamina)
            }
            PlayerRole::Mid => {
                0.26 * a(self.pass)
                    + 0.20 * a(self.dribble)
                    + 0.14 * a(self.defense)
                    + 0.12 * a(self.speed)
                    + 0.10 * a(self.shoot_acc)
                    + 0.06 * a(self.shoot_power)
                    + 0.06 * a(self.header)
                    + 0.06 * a(self.stamina)
            }
            PlayerRole::Wing => {
                0.22 * a(self.speed)
                    + 0.22 * a(self.dribble)
                    + 0.16 * a(self.pass)
                    + 0.14 * a(self.shoot_acc)
                    + 0.10 * a(self.shoot_power)
                    + 0.10 * a(self.accel)
                    + 0.03 * a(self.defense)
                    + 0.03 * a(self.header)
            }
            PlayerRole::Fwd => {
                0.30 * a(self.shoot_acc)
                    + 0.18 * a(self.shoot_power)
                    + 0.16 * a(self.speed)
                    + 0.12 * a(self.dribble)
                    + 0.12 * a(self.header)
                    + 0.06 * a(self.pass)
                    + 0.06 * a(self.accel)
            }
        };
        score.round().clamp(1.0, 99.0) as u8
    }
}

impl PlayerRole {
    pub fn label_zh(self) -> &'static str {
        match self {
            PlayerRole::Gk => "门将",
            PlayerRole::Def => "后卫",
            PlayerRole::Mid => "中场",
            PlayerRole::Wing => "边翼",
            PlayerRole::Fwd => "前锋",
        }
    }

    pub fn short_label_zh(self) -> &'static str {
        match self {
            PlayerRole::Gk => "门",
            PlayerRole::Def => "后",
            PlayerRole::Mid => "中",
            PlayerRole::Wing => "翼",
            PlayerRole::Fwd => "锋",
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct TeamDef {
    pub code: &'static str,
    pub name_zh: &'static str,
    pub name_en: &'static str,
    pub rating: u8,
    pub attack: u8,
    pub midfield: u8,
    pub defense: u8,
    pub default_formation: Formation,
    pub home_kit: Kit,
    pub away_kit: Kit,
    pub gk_kit: Kit,
    pub flag_colors: [[u8; 3]; 3],
    pub players: [PlayerTemplate; 11],
    /// 7 人替补席（与 `players` 合并为 18 人比赛名单；国家队为占位条目）。
    pub bench: [PlayerTemplate; 7],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Formation {
    F442,
    F433,
    F352,
    F451,
    F4231,
    F532,
}

impl Formation {
    #[allow(dead_code)]
    pub const ALL: [Formation; 6] = [
        Formation::F442,
        Formation::F433,
        Formation::F352,
        Formation::F451,
        Formation::F4231,
        Formation::F532,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Formation::F442 => "4-4-2",
            Formation::F433 => "4-3-3",
            Formation::F352 => "3-5-2",
            Formation::F451 => "4-5-1",
            Formation::F4231 => "4-2-3-1",
            Formation::F532 => "5-3-2",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Formation::F442 => Formation::F433,
            Formation::F433 => Formation::F352,
            Formation::F352 => Formation::F451,
            Formation::F451 => Formation::F4231,
            Formation::F4231 => Formation::F532,
            Formation::F532 => Formation::F442,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Formation::F442 => Formation::F532,
            Formation::F433 => Formation::F442,
            Formation::F352 => Formation::F433,
            Formation::F451 => Formation::F352,
            Formation::F4231 => Formation::F451,
            Formation::F532 => Formation::F4231,
        }
    }

    /// 存档/命令行使用的稳定编号（0..6）。
    pub fn code(self) -> u8 {
        match self {
            Formation::F442 => 0,
            Formation::F433 => 1,
            Formation::F352 => 2,
            Formation::F451 => 3,
            Formation::F4231 => 4,
            Formation::F532 => 5,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Formation::F442),
            1 => Some(Formation::F433),
            2 => Some(Formation::F352),
            3 => Some(Formation::F451),
            4 => Some(Formation::F4231),
            5 => Some(Formation::F532),
            _ => None,
        }
    }

    /// 返回 11 个位置的标准锚点（归一化球场坐标：x ∈ [-1, 1] 为己方底线→对方底线，z ∈ [-1, 1] 为左→右）。
    pub fn anchors(self) -> [(f32, f32, PlayerRole); 11] {
        use PlayerRole::*;
        match self {
            Formation::F442 => [
                (-0.96, 0.00, Gk),
                (-0.62, -0.66, Def),
                (-0.66, -0.22, Def),
                (-0.66, 0.22, Def),
                (-0.62, 0.66, Def),
                (-0.22, -0.68, Wing),
                (-0.28, -0.22, Mid),
                (-0.28, 0.22, Mid),
                (-0.22, 0.68, Wing),
                (0.24, -0.22, Fwd),
                (0.24, 0.22, Fwd),
            ],
            Formation::F433 => [
                (-0.96, 0.00, Gk),
                (-0.62, -0.66, Def),
                (-0.66, -0.22, Def),
                (-0.66, 0.22, Def),
                (-0.62, 0.66, Def),
                (-0.32, 0.00, Mid),
                (-0.18, -0.34, Mid),
                (-0.18, 0.34, Mid),
                (0.24, -0.62, Wing),
                (0.32, 0.00, Fwd),
                (0.24, 0.62, Wing),
            ],
            Formation::F352 => [
                (-0.96, 0.00, Gk),
                (-0.66, -0.44, Def),
                (-0.70, 0.00, Def),
                (-0.66, 0.44, Def),
                (-0.26, -0.74, Wing),
                (-0.32, -0.26, Mid),
                (-0.32, 0.26, Mid),
                (-0.10, 0.00, Mid),
                (-0.26, 0.74, Wing),
                (0.26, -0.22, Fwd),
                (0.26, 0.22, Fwd),
            ],
            Formation::F451 => [
                (-0.96, 0.00, Gk),
                (-0.62, -0.66, Def),
                (-0.66, -0.22, Def),
                (-0.66, 0.22, Def),
                (-0.62, 0.66, Def),
                (-0.36, -0.24, Mid),
                (-0.36, 0.24, Mid),
                (-0.12, -0.68, Wing),
                (-0.08, 0.00, Mid),
                (-0.12, 0.68, Wing),
                (0.30, 0.00, Fwd),
            ],
            Formation::F4231 => [
                (-0.96, 0.00, Gk),
                (-0.62, -0.66, Def),
                (-0.66, -0.22, Def),
                (-0.66, 0.22, Def),
                (-0.62, 0.66, Def),
                (-0.36, -0.24, Mid),
                (-0.36, 0.24, Mid),
                (-0.04, -0.60, Wing),
                (-0.02, 0.00, Mid),
                (-0.04, 0.60, Wing),
                (0.32, 0.00, Fwd),
            ],
            Formation::F532 => [
                (-0.96, 0.00, Gk),
                (-0.56, -0.74, Def),
                (-0.68, -0.34, Def),
                (-0.72, 0.00, Def),
                (-0.68, 0.34, Def),
                (-0.56, 0.74, Def),
                (-0.24, -0.38, Mid),
                (-0.30, 0.00, Mid),
                (-0.24, 0.38, Mid),
                (0.24, -0.24, Fwd),
                (0.24, 0.24, Fwd),
            ],
        }
    }
}

pub fn color_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr * 0.30 + dg * dg * 0.59 + db * db * 0.11).sqrt()
}

/// 球衣防撞色选择：若客队主场球衣与主队颜色过近，自动切换客场球衣。
pub fn resolve_away_kit(home: &TeamDef, away: &TeamDef) -> Kit {
    let d_home = color_dist(home.home_kit.primary, away.home_kit.primary);
    if d_home < 0.28 {
        let d_away = color_dist(home.home_kit.primary, away.away_kit.primary);
        if d_away >= d_home {
            return away.away_kit;
        }
    }
    away.home_kit
}

// 常用肤色 / 发色
const SKIN_LIGHT: [f32; 3] = [0.92, 0.74, 0.60];
const SKIN_TAN: [f32; 3] = [0.80, 0.60, 0.44];
const SKIN_ASIA: [f32; 3] = [0.90, 0.74, 0.56];
const SKIN_BROWN: [f32; 3] = [0.58, 0.39, 0.27];
const SKIN_DARK: [f32; 3] = [0.34, 0.22, 0.15];

const HAIR_BLACK: [f32; 3] = [0.09, 0.08, 0.08];
const HAIR_BROWN: [f32; 3] = [0.28, 0.18, 0.10];
const HAIR_BLOND: [f32; 3] = [0.78, 0.64, 0.32];
const HAIR_GINGER: [f32; 3] = [0.64, 0.30, 0.14];
const HAIR_BALD: [f32; 3] = [0.46, 0.34, 0.26];

#[allow(clippy::too_many_arguments)]
const fn p(
    name: &'static str,
    number: u8,
    role: PlayerRole,
    speed: u8,
    accel: u8,
    shoot_power: u8,
    shoot_acc: u8,
    pass: u8,
    dribble: u8,
    defense: u8,
    header: u8,
    gk: u8,
    stamina: u8,
    skin: [f32; 3],
    hair: [f32; 3],
) -> PlayerTemplate {
    PlayerTemplate {
        name,
        number,
        role,
        speed,
        accel,
        shoot_power,
        shoot_acc,
        pass,
        dribble,
        defense,
        header,
        gk,
        stamina,
        skin,
        hair,
    }
}

/// 解析全局球队编号：`0..CLUB_TEAM_BASE` 为 `TEAMS` 中的国家队/明星队，
/// `CLUB_TEAM_BASE..` 为 `league_data::CLUB_TEAMS` 中的五大联赛俱乐部（越界按俱乐部数回绕）。
#[inline]
pub fn team_def(idx: usize) -> &'static TeamDef {
    let base = crate::league_data::CLUB_TEAM_BASE;
    if idx < base {
        &TEAMS[idx.min(TEAMS.len() - 1)]
    } else {
        &crate::league_data::CLUB_TEAMS[(idx - base) % crate::league_data::CLUB_TEAMS.len()]
    }
}

pub const TEAMS: [TeamDef; 16] = [
    // 0: 巴西 BRA
    TeamDef {
        code: "BRA",
        name_zh: "巴西",
        name_en: "BRAZIL",
        rating: 94,
        attack: 96,
        midfield: 93,
        defense: 89,
        default_formation: Formation::F352,
        home_kit: Kit {
            primary: [0.96, 0.80, 0.10],
            secondary: [0.08, 0.56, 0.22],
            shorts: [0.08, 0.24, 0.68],
            socks: [0.95, 0.95, 0.92],
            pattern: KitPattern::Sleeves,
        },
        away_kit: Kit {
            primary: [0.08, 0.24, 0.68],
            secondary: [0.96, 0.82, 0.14],
            shorts: [0.95, 0.95, 0.95],
            socks: [0.08, 0.24, 0.68],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.16, 0.18, 0.22],
            secondary: [0.95, 0.80, 0.12],
            shorts: [0.12, 0.12, 0.14],
            socks: [0.16, 0.18, 0.22],
            pattern: KitPattern::Sleeves,
        },
        flag_colors: [[0, 156, 59], [255, 223, 0], [0, 39, 118]],
        players: [
            p("MARCOS", 1, PlayerRole::Gk, 66, 68, 70, 52, 68, 56, 60, 72, 88, 78, SKIN_LIGHT, HAIR_BLACK),
            p("LUCIO", 3, PlayerRole::Def, 82, 80, 84, 64, 76, 72, 88, 86, 50, 86, SKIN_TAN, HAIR_BLACK),
            p("EDMILSON", 5, PlayerRole::Def, 76, 75, 78, 66, 82, 74, 86, 84, 50, 85, SKIN_TAN, HAIR_BLACK),
            p("ROQUE JR", 4, PlayerRole::Def, 79, 77, 75, 58, 72, 66, 84, 85, 50, 83, SKIN_DARK, HAIR_BLACK),
            p("R.CARLOS", 6, PlayerRole::Wing, 96, 95, 98, 78, 84, 86, 82, 70, 50, 94, SKIN_BROWN, HAIR_BALD),
            p("GILBERTO", 8, PlayerRole::Mid, 78, 76, 74, 64, 82, 74, 87, 79, 50, 92, SKIN_DARK, HAIR_BLACK),
            p("KLEBERSON", 15, PlayerRole::Mid, 82, 81, 80, 72, 83, 80, 80, 74, 50, 88, SKIN_BROWN, HAIR_BLACK),
            p("RONALDINHO", 11, PlayerRole::Mid, 89, 91, 86, 88, 92, 97, 56, 70, 50, 85, SKIN_BROWN, HAIR_BLACK),
            p("CAFU", 2, PlayerRole::Wing, 91, 90, 76, 68, 84, 84, 80, 74, 50, 96, SKIN_BROWN, HAIR_BLACK),
            p("RIVALDO", 10, PlayerRole::Fwd, 84, 85, 94, 93, 90, 94, 55, 84, 50, 84, SKIN_TAN, HAIR_BLACK),
            p("RONALDO", 9, PlayerRole::Fwd, 96, 97, 94, 96, 82, 96, 48, 84, 50, 82, SKIN_BROWN, HAIR_BALD),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 1: 法国 FRA
    TeamDef {
        code: "FRA",
        name_zh: "法国",
        name_en: "FRANCE",
        rating: 93,
        attack: 93,
        midfield: 95,
        defense: 92,
        default_formation: Formation::F4231,
        home_kit: Kit {
            primary: [0.06, 0.20, 0.62],
            secondary: [0.92, 0.94, 0.98],
            shorts: [0.94, 0.95, 0.97],
            socks: [0.84, 0.14, 0.18],
            pattern: KitPattern::ChestBand,
        },
        away_kit: Kit {
            primary: [0.94, 0.95, 0.97],
            secondary: [0.06, 0.20, 0.62],
            shorts: [0.06, 0.20, 0.62],
            socks: [0.94, 0.95, 0.97],
            pattern: KitPattern::ChestBand,
        },
        gk_kit: Kit {
            primary: [0.16, 0.56, 0.34],
            secondary: [0.10, 0.10, 0.12],
            shorts: [0.12, 0.12, 0.14],
            socks: [0.16, 0.56, 0.34],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[0, 35, 149], [240, 240, 245], [237, 41, 57]],
        players: [
            p("BARTHEZ", 16, PlayerRole::Gk, 68, 70, 74, 54, 72, 62, 62, 70, 91, 78, SKIN_LIGHT, HAIR_BALD),
            p("LIZARAZU", 3, PlayerRole::Def, 88, 88, 78, 68, 82, 82, 84, 72, 50, 92, SKIN_LIGHT, HAIR_BROWN),
            p("DESAILLY", 8, PlayerRole::Def, 80, 78, 82, 60, 74, 68, 92, 90, 50, 86, SKIN_DARK, HAIR_BLACK),
            p("THURAM", 15, PlayerRole::Def, 86, 84, 78, 62, 78, 76, 93, 86, 50, 90, SKIN_DARK, HAIR_BLACK),
            p("SAGNOL", 19, PlayerRole::Def, 82, 81, 76, 66, 84, 78, 83, 76, 50, 87, SKIN_LIGHT, HAIR_BROWN),
            p("MAKELELE", 6, PlayerRole::Mid, 82, 83, 70, 62, 84, 80, 91, 70, 50, 95, SKIN_DARK, HAIR_BLACK),
            p("VIEIRA", 4, PlayerRole::Mid, 84, 82, 84, 74, 87, 84, 90, 88, 50, 95, SKIN_DARK, HAIR_BLACK),
            p("PIRES", 7, PlayerRole::Wing, 87, 88, 82, 84, 88, 90, 58, 72, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("ZIDANE", 10, PlayerRole::Mid, 80, 82, 88, 90, 97, 97, 64, 82, 50, 84, SKIN_LIGHT, HAIR_BALD),
            p("WILTORD", 11, PlayerRole::Wing, 90, 90, 82, 82, 80, 86, 60, 74, 50, 88, SKIN_DARK, HAIR_BLACK),
            p("HENRY", 12, PlayerRole::Fwd, 96, 96, 89, 94, 84, 93, 52, 78, 50, 89, SKIN_DARK, HAIR_BLACK),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 2: 阿根廷 ARG
    TeamDef {
        code: "ARG",
        name_zh: "阿根廷",
        name_en: "ARGENTINA",
        rating: 91,
        attack: 93,
        midfield: 91,
        defense: 88,
        default_formation: Formation::F352,
        home_kit: Kit {
            primary: [0.42, 0.72, 0.96],
            secondary: [0.96, 0.97, 0.98],
            shorts: [0.10, 0.12, 0.16],
            socks: [0.96, 0.97, 0.98],
            pattern: KitPattern::VerticalStripes,
        },
        away_kit: Kit {
            primary: [0.06, 0.12, 0.34],
            secondary: [0.42, 0.72, 0.96],
            shorts: [0.96, 0.97, 0.98],
            socks: [0.06, 0.12, 0.34],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.22, 0.24, 0.28],
            secondary: [0.42, 0.72, 0.96],
            shorts: [0.10, 0.10, 0.12],
            socks: [0.22, 0.24, 0.28],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[116, 172, 223], [250, 250, 255], [116, 172, 223]],
        players: [
            p("CAVALLERO", 12, PlayerRole::Gk, 64, 66, 68, 50, 68, 56, 58, 70, 86, 78, SKIN_LIGHT, HAIR_BROWN),
            p("SAMUEL", 6, PlayerRole::Def, 78, 76, 80, 60, 74, 68, 92, 90, 50, 86, SKIN_LIGHT, HAIR_BLACK),
            p("AYALA", 2, PlayerRole::Def, 81, 80, 76, 58, 76, 70, 91, 89, 50, 86, SKIN_TAN, HAIR_BLACK),
            p("POCHETTINO", 4, PlayerRole::Def, 76, 74, 76, 58, 74, 68, 86, 86, 50, 84, SKIN_LIGHT, HAIR_BROWN),
            p("SORIN", 3, PlayerRole::Wing, 87, 86, 80, 72, 82, 83, 80, 78, 50, 94, SKIN_LIGHT, HAIR_BROWN),
            p("SIMEONE", 14, PlayerRole::Mid, 78, 77, 82, 70, 82, 76, 87, 84, 50, 94, SKIN_LIGHT, HAIR_BLACK),
            p("VERON", 11, PlayerRole::Mid, 79, 78, 90, 84, 96, 88, 72, 78, 50, 86, SKIN_LIGHT, HAIR_BALD),
            p("ORTEGA", 10, PlayerRole::Mid, 88, 90, 82, 84, 86, 95, 52, 66, 50, 82, SKIN_TAN, HAIR_BLACK),
            p("ZANETTI", 8, PlayerRole::Wing, 88, 87, 78, 68, 84, 86, 85, 76, 50, 96, SKIN_LIGHT, HAIR_BLACK),
            p("C.LOPEZ", 7, PlayerRole::Fwd, 94, 93, 88, 86, 78, 87, 48, 74, 50, 85, SKIN_LIGHT, HAIR_BROWN),
            p("BATISTUTA", 9, PlayerRole::Fwd, 84, 82, 98, 95, 76, 84, 52, 93, 50, 84, SKIN_LIGHT, HAIR_BROWN),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 3: 意大利 ITA
    TeamDef {
        code: "ITA",
        name_zh: "意大利",
        name_en: "ITALY",
        rating: 92,
        attack: 90,
        midfield: 89,
        defense: 96,
        default_formation: Formation::F442,
        home_kit: Kit {
            primary: [0.08, 0.34, 0.80],
            secondary: [0.96, 0.97, 0.98],
            shorts: [0.96, 0.97, 0.98],
            socks: [0.08, 0.34, 0.80],
            pattern: KitPattern::Solid,
        },
        away_kit: Kit {
            primary: [0.96, 0.97, 0.98],
            secondary: [0.08, 0.34, 0.80],
            shorts: [0.08, 0.34, 0.80],
            socks: [0.96, 0.97, 0.98],
            pattern: KitPattern::Sleeves,
        },
        gk_kit: Kit {
            primary: [0.84, 0.86, 0.90],
            secondary: [0.12, 0.14, 0.18],
            shorts: [0.12, 0.14, 0.18],
            socks: [0.84, 0.86, 0.90],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[0, 146, 70], [245, 245, 245], [206, 43, 55]],
        players: [
            p("BUFFON", 1, PlayerRole::Gk, 68, 70, 72, 52, 70, 58, 62, 76, 95, 80, SKIN_LIGHT, HAIR_BROWN),
            p("MALDINI", 3, PlayerRole::Def, 84, 82, 78, 64, 82, 78, 97, 89, 50, 90, SKIN_LIGHT, HAIR_BLACK),
            p("NESTA", 13, PlayerRole::Def, 84, 82, 76, 60, 80, 76, 96, 88, 50, 88, SKIN_LIGHT, HAIR_BROWN),
            p("CANNAVARO", 5, PlayerRole::Def, 85, 84, 78, 58, 76, 72, 96, 91, 50, 90, SKIN_LIGHT, HAIR_BROWN),
            p("PANUCCI", 2, PlayerRole::Def, 80, 79, 76, 66, 79, 74, 86, 84, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("ZAMBROTTA", 19, PlayerRole::Wing, 89, 88, 80, 72, 84, 85, 82, 76, 50, 94, SKIN_LIGHT, HAIR_BLACK),
            p("TOMMASI", 17, PlayerRole::Mid, 80, 79, 78, 68, 82, 78, 84, 78, 50, 93, SKIN_LIGHT, HAIR_BROWN),
            p("ALBERTINI", 4, PlayerRole::Mid, 76, 74, 86, 78, 91, 80, 80, 74, 50, 85, SKIN_LIGHT, HAIR_BROWN),
            p("TOTTI", 10, PlayerRole::Wing, 84, 85, 92, 92, 94, 92, 54, 80, 50, 84, SKIN_LIGHT, HAIR_BROWN),
            p("DEL PIERO", 7, PlayerRole::Fwd, 85, 86, 86, 93, 90, 93, 50, 74, 50, 82, SKIN_LIGHT, HAIR_BLACK),
            p("VIERI", 21, PlayerRole::Fwd, 84, 82, 94, 90, 76, 82, 55, 96, 50, 84, SKIN_LIGHT, HAIR_BLACK),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 4: 英格兰 ENG
    TeamDef {
        code: "ENG",
        name_zh: "英格兰",
        name_en: "ENGLAND",
        rating: 90,
        attack: 91,
        midfield: 91,
        defense: 90,
        default_formation: Formation::F442,
        home_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.80, 0.10, 0.16],
            shorts: [0.06, 0.16, 0.42],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::Sleeves,
        },
        away_kit: Kit {
            primary: [0.82, 0.10, 0.16],
            secondary: [0.96, 0.96, 0.98],
            shorts: [0.96, 0.96, 0.98],
            socks: [0.82, 0.10, 0.16],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.16, 0.56, 0.30],
            secondary: [0.08, 0.10, 0.12],
            shorts: [0.10, 0.12, 0.14],
            socks: [0.16, 0.56, 0.30],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[245, 245, 248], [206, 17, 36], [245, 245, 248]],
        players: [
            p("SEAMAN", 1, PlayerRole::Gk, 60, 62, 70, 50, 68, 52, 58, 72, 87, 76, SKIN_LIGHT, HAIR_BROWN),
            p("A.COLE", 3, PlayerRole::Def, 91, 90, 74, 64, 80, 82, 84, 72, 50, 92, SKIN_DARK, HAIR_BLACK),
            p("FERDINAND", 5, PlayerRole::Def, 84, 82, 76, 58, 82, 76, 90, 89, 50, 87, SKIN_BROWN, HAIR_BLACK),
            p("CAMPBELL", 6, PlayerRole::Def, 82, 80, 80, 58, 72, 66, 92, 91, 50, 87, SKIN_DARK, HAIR_BLACK),
            p("G.NEVILLE", 2, PlayerRole::Def, 80, 79, 72, 62, 80, 72, 85, 78, 50, 90, SKIN_LIGHT, HAIR_BROWN),
            p("BECKHAM", 7, PlayerRole::Wing, 80, 78, 90, 91, 98, 85, 70, 76, 50, 94, SKIN_LIGHT, HAIR_BLOND),
            p("SCHOLES", 8, PlayerRole::Mid, 79, 80, 92, 88, 93, 86, 74, 74, 50, 88, SKIN_LIGHT, HAIR_GINGER),
            p("GERRARD", 4, PlayerRole::Mid, 83, 82, 94, 84, 89, 82, 82, 80, 50, 93, SKIN_LIGHT, HAIR_BROWN),
            p("DYER", 23, PlayerRole::Wing, 92, 92, 78, 76, 80, 86, 62, 70, 50, 88, SKIN_BROWN, HAIR_BLACK),
            p("HESKEY", 11, PlayerRole::Fwd, 84, 82, 88, 76, 74, 76, 58, 90, 50, 88, SKIN_DARK, HAIR_BLACK),
            p("OWEN", 10, PlayerRole::Fwd, 96, 96, 85, 93, 78, 90, 48, 76, 50, 86, SKIN_LIGHT, HAIR_BROWN),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 5: 德国 GER
    TeamDef {
        code: "GER",
        name_zh: "德国",
        name_en: "GERMANY",
        rating: 89,
        attack: 87,
        midfield: 88,
        defense: 91,
        default_formation: Formation::F352,
        home_kit: Kit {
            primary: [0.96, 0.96, 0.97],
            secondary: [0.10, 0.10, 0.12],
            shorts: [0.10, 0.10, 0.12],
            socks: [0.96, 0.96, 0.97],
            pattern: KitPattern::ChestBand,
        },
        away_kit: Kit {
            primary: [0.12, 0.14, 0.18],
            secondary: [0.94, 0.94, 0.96],
            shorts: [0.94, 0.94, 0.96],
            socks: [0.12, 0.14, 0.18],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.94, 0.72, 0.14],
            secondary: [0.12, 0.12, 0.14],
            shorts: [0.12, 0.12, 0.14],
            socks: [0.94, 0.72, 0.14],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[20, 20, 20], [221, 0, 0], [255, 206, 0]],
        players: [
            p("KAHN", 1, PlayerRole::Gk, 64, 66, 74, 52, 68, 54, 64, 78, 96, 82, SKIN_LIGHT, HAIR_BLOND),
            p("METZELDER", 21, PlayerRole::Def, 79, 77, 76, 56, 74, 68, 86, 88, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("RAMELOW", 5, PlayerRole::Def, 76, 75, 78, 60, 76, 68, 85, 84, 50, 88, SKIN_LIGHT, HAIR_BLOND),
            p("LINKE", 2, PlayerRole::Def, 75, 74, 78, 56, 74, 66, 86, 86, 50, 85, SKIN_LIGHT, HAIR_BROWN),
            p("ZIEGE", 6, PlayerRole::Wing, 82, 80, 88, 78, 85, 78, 78, 80, 50, 88, SKIN_LIGHT, HAIR_BROWN),
            p("HAMANN", 8, PlayerRole::Mid, 74, 72, 88, 72, 86, 76, 86, 82, 50, 90, SKIN_LIGHT, HAIR_BROWN),
            p("FRINGS", 22, PlayerRole::Mid, 82, 80, 86, 74, 84, 78, 84, 82, 50, 92, SKIN_LIGHT, HAIR_BLOND),
            p("BALLACK", 13, PlayerRole::Mid, 81, 80, 92, 88, 88, 84, 78, 91, 50, 93, SKIN_LIGHT, HAIR_BROWN),
            p("SCHNEIDER", 19, PlayerRole::Wing, 84, 84, 82, 78, 88, 87, 74, 72, 50, 92, SKIN_LIGHT, HAIR_BLOND),
            p("NEUVILLE", 7, PlayerRole::Fwd, 88, 88, 84, 83, 78, 84, 52, 72, 50, 85, SKIN_LIGHT, HAIR_BROWN),
            p("KLOSE", 11, PlayerRole::Fwd, 85, 84, 86, 88, 78, 82, 58, 95, 50, 89, SKIN_LIGHT, HAIR_BLOND),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 6: 西班牙 ESP
    TeamDef {
        code: "ESP",
        name_zh: "西班牙",
        name_en: "SPAIN",
        rating: 90,
        attack: 91,
        midfield: 91,
        defense: 88,
        default_formation: Formation::F442,
        home_kit: Kit {
            primary: [0.84, 0.12, 0.16],
            secondary: [0.96, 0.80, 0.14],
            shorts: [0.06, 0.18, 0.52],
            socks: [0.06, 0.18, 0.52],
            pattern: KitPattern::Solid,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.84, 0.12, 0.16],
            shorts: [0.06, 0.18, 0.52],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.16, 0.22, 0.30],
            secondary: [0.96, 0.80, 0.14],
            shorts: [0.12, 0.14, 0.18],
            socks: [0.16, 0.22, 0.30],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[198, 11, 30], [255, 196, 0], [198, 11, 30]],
        players: [
            p("CASILLAS", 1, PlayerRole::Gk, 72, 74, 70, 50, 72, 58, 60, 72, 91, 80, SKIN_LIGHT, HAIR_BROWN),
            p("JUANFRAN", 15, PlayerRole::Def, 84, 83, 74, 64, 78, 78, 82, 74, 50, 86, SKIN_LIGHT, HAIR_BLACK),
            p("HIERRO", 6, PlayerRole::Def, 72, 70, 88, 74, 88, 74, 90, 91, 50, 84, SKIN_LIGHT, HAIR_BROWN),
            p("PUYOL", 5, PlayerRole::Def, 84, 84, 76, 58, 76, 72, 90, 88, 50, 94, SKIN_LIGHT, HAIR_BROWN),
            p("ROMERO", 3, PlayerRole::Def, 82, 81, 76, 66, 80, 76, 83, 76, 50, 87, SKIN_LIGHT, HAIR_BROWN),
            p("JOAQUIN", 22, PlayerRole::Wing, 91, 92, 80, 78, 86, 92, 56, 70, 50, 88, SKIN_LIGHT, HAIR_BROWN),
            p("BARAJA", 8, PlayerRole::Mid, 78, 77, 84, 76, 86, 80, 82, 82, 50, 90, SKIN_LIGHT, HAIR_BLACK),
            p("VALERON", 17, PlayerRole::Mid, 79, 80, 76, 78, 93, 90, 58, 72, 50, 82, SKIN_LIGHT, HAIR_BLACK),
            p("L.ENRIQUE", 21, PlayerRole::Wing, 86, 85, 84, 82, 86, 86, 74, 82, 50, 92, SKIN_LIGHT, HAIR_BROWN),
            p("MORIENTES", 9, PlayerRole::Fwd, 80, 78, 88, 87, 76, 80, 54, 94, 50, 84, SKIN_LIGHT, HAIR_BLACK),
            p("RAUL", 7, PlayerRole::Fwd, 86, 86, 86, 94, 88, 92, 56, 85, 50, 90, SKIN_LIGHT, HAIR_BROWN),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 7: 荷兰 NED
    TeamDef {
        code: "NED",
        name_zh: "荷兰",
        name_en: "NETHERLANDS",
        rating: 90,
        attack: 92,
        midfield: 91,
        defense: 89,
        default_formation: Formation::F433,
        home_kit: Kit {
            primary: [0.96, 0.42, 0.06],
            secondary: [0.10, 0.12, 0.16],
            shorts: [0.96, 0.96, 0.98],
            socks: [0.96, 0.42, 0.06],
            pattern: KitPattern::Solid,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.96, 0.42, 0.06],
            shorts: [0.96, 0.42, 0.06],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::ChestBand,
        },
        gk_kit: Kit {
            primary: [0.20, 0.24, 0.30],
            secondary: [0.96, 0.42, 0.06],
            shorts: [0.12, 0.14, 0.16],
            socks: [0.20, 0.24, 0.30],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[174, 28, 40], [245, 245, 248], [33, 70, 139]],
        players: [
            p("VAN DER SAR", 1, PlayerRole::Gk, 64, 65, 74, 52, 76, 60, 62, 78, 91, 80, SKIN_LIGHT, HAIR_BLOND),
            p("REIZIGER", 2, PlayerRole::Def, 84, 83, 74, 60, 78, 76, 84, 76, 50, 88, SKIN_DARK, HAIR_BLACK),
            p("STAM", 3, PlayerRole::Def, 82, 79, 86, 60, 76, 70, 94, 92, 50, 88, SKIN_LIGHT, HAIR_BALD),
            p("F.DE BOER", 4, PlayerRole::Def, 76, 74, 86, 72, 90, 78, 88, 84, 50, 84, SKIN_LIGHT, HAIR_BLOND),
            p("V.BRONCKHORST", 5, PlayerRole::Def, 84, 82, 82, 72, 84, 80, 82, 76, 50, 90, SKIN_TAN, HAIR_BLACK),
            p("DAVIDS", 8, PlayerRole::Mid, 87, 89, 86, 72, 84, 88, 89, 72, 50, 96, SKIN_DARK, HAIR_BLACK),
            p("COCU", 6, PlayerRole::Mid, 78, 77, 84, 78, 88, 80, 84, 82, 50, 90, SKIN_LIGHT, HAIR_BROWN),
            p("SEEDORF", 10, PlayerRole::Mid, 83, 82, 94, 82, 90, 89, 74, 78, 50, 91, SKIN_DARK, HAIR_BLACK),
            p("OVERMARS", 11, PlayerRole::Wing, 96, 97, 80, 82, 84, 92, 54, 66, 50, 87, SKIN_LIGHT, HAIR_BROWN),
            p("V.NISTELROOY", 9, PlayerRole::Fwd, 84, 84, 90, 95, 76, 85, 48, 92, 50, 85, SKIN_LIGHT, HAIR_BROWN),
            p("KLUIVERT", 19, PlayerRole::Wing, 85, 84, 88, 89, 84, 86, 52, 93, 50, 85, SKIN_DARK, HAIR_BLACK),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 8: 葡萄牙 POR
    TeamDef {
        code: "POR",
        name_zh: "葡萄牙",
        name_en: "PORTUGAL",
        rating: 89,
        attack: 88,
        midfield: 94,
        defense: 86,
        default_formation: Formation::F4231,
        home_kit: Kit {
            primary: [0.68, 0.10, 0.16],
            secondary: [0.08, 0.44, 0.22],
            shorts: [0.08, 0.44, 0.22],
            socks: [0.68, 0.10, 0.16],
            pattern: KitPattern::Sleeves,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.68, 0.10, 0.16],
            shorts: [0.68, 0.10, 0.16],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.16, 0.20, 0.26],
            secondary: [0.94, 0.78, 0.16],
            shorts: [0.12, 0.12, 0.14],
            socks: [0.16, 0.20, 0.26],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[0, 102, 0], [255, 0, 0], [255, 215, 0]],
        players: [
            p("VITOR BAIA", 1, PlayerRole::Gk, 66, 68, 70, 50, 72, 56, 58, 72, 89, 78, SKIN_LIGHT, HAIR_BROWN),
            p("RUI JORGE", 23, PlayerRole::Def, 82, 80, 78, 66, 80, 78, 82, 74, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("F.COUTO", 5, PlayerRole::Def, 76, 74, 80, 58, 74, 68, 88, 88, 50, 85, SKIN_LIGHT, HAIR_BLACK),
            p("J.COSTA", 2, PlayerRole::Def, 75, 74, 82, 56, 72, 66, 87, 89, 50, 84, SKIN_LIGHT, HAIR_BROWN),
            p("BETO", 22, PlayerRole::Def, 80, 79, 78, 60, 76, 72, 84, 82, 50, 86, SKIN_LIGHT, HAIR_BLACK),
            p("PETIT", 6, PlayerRole::Mid, 78, 79, 82, 68, 82, 76, 85, 76, 50, 92, SKIN_LIGHT, HAIR_BROWN),
            p("P.BENTO", 17, PlayerRole::Mid, 76, 75, 80, 68, 84, 78, 84, 78, 50, 90, SKIN_LIGHT, HAIR_BROWN),
            p("CONCEICAO", 11, PlayerRole::Wing, 88, 88, 84, 80, 86, 87, 62, 76, 50, 88, SKIN_LIGHT, HAIR_BLACK),
            p("RUI COSTA", 10, PlayerRole::Mid, 81, 82, 86, 86, 95, 93, 56, 74, 50, 84, SKIN_LIGHT, HAIR_BLACK),
            p("FIGO", 7, PlayerRole::Wing, 86, 86, 86, 86, 95, 96, 58, 78, 50, 89, SKIN_LIGHT, HAIR_BROWN),
            p("PAULETA", 9, PlayerRole::Fwd, 84, 84, 86, 90, 78, 84, 50, 88, 50, 84, SKIN_LIGHT, HAIR_BROWN),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 9: 日本 JPN
    TeamDef {
        code: "JPN",
        name_zh: "日本",
        name_en: "JAPAN",
        rating: 83,
        attack: 82,
        midfield: 86,
        defense: 81,
        default_formation: Formation::F352,
        home_kit: Kit {
            primary: [0.06, 0.22, 0.66],
            secondary: [0.96, 0.96, 0.98],
            shorts: [0.96, 0.96, 0.98],
            socks: [0.06, 0.22, 0.66],
            pattern: KitPattern::Sleeves,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.06, 0.22, 0.66],
            shorts: [0.06, 0.22, 0.66],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.90, 0.78, 0.16],
            secondary: [0.12, 0.14, 0.18],
            shorts: [0.12, 0.14, 0.18],
            socks: [0.90, 0.78, 0.16],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[245, 245, 248], [188, 0, 45], [245, 245, 248]],
        players: [
            p("NARAZAKI", 12, PlayerRole::Gk, 64, 65, 68, 50, 68, 54, 58, 70, 82, 78, SKIN_ASIA, HAIR_BLACK),
            p("MATSUDA", 3, PlayerRole::Def, 79, 78, 76, 58, 76, 70, 82, 82, 50, 86, SKIN_ASIA, HAIR_BLACK),
            p("MIYAMOTO", 17, PlayerRole::Def, 80, 79, 74, 58, 78, 72, 82, 78, 50, 86, SKIN_ASIA, HAIR_BLACK),
            p("NAKATA K", 16, PlayerRole::Def, 78, 77, 76, 60, 78, 72, 80, 80, 50, 85, SKIN_ASIA, HAIR_BLACK),
            p("ALEX", 14, PlayerRole::Wing, 88, 88, 80, 74, 84, 86, 70, 68, 50, 88, SKIN_TAN, HAIR_BLACK),
            p("INAMOTO", 5, PlayerRole::Mid, 80, 79, 82, 74, 80, 78, 80, 78, 50, 90, SKIN_ASIA, HAIR_BLACK),
            p("TODA", 21, PlayerRole::Mid, 80, 79, 74, 64, 78, 74, 82, 74, 50, 92, SKIN_ASIA, HAIR_GINGER),
            p("NAKATA H", 7, PlayerRole::Mid, 83, 83, 88, 82, 91, 88, 66, 74, 50, 90, SKIN_ASIA, HAIR_BLOND),
            p("ONO", 18, PlayerRole::Wing, 82, 83, 82, 80, 92, 88, 62, 70, 50, 86, SKIN_ASIA, HAIR_BALD),
            p("SUZUKI", 11, PlayerRole::Fwd, 84, 84, 82, 79, 76, 80, 58, 82, 50, 90, SKIN_ASIA, HAIR_BLACK),
            p("YANAGISAWA", 13, PlayerRole::Fwd, 86, 86, 79, 82, 80, 84, 52, 76, 50, 86, SKIN_ASIA, HAIR_BROWN),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 10: 韩国 KOR
    TeamDef {
        code: "KOR",
        name_zh: "韩国",
        name_en: "KOREA",
        rating: 83,
        attack: 82,
        midfield: 83,
        defense: 82,
        default_formation: Formation::F352,
        home_kit: Kit {
            primary: [0.88, 0.10, 0.18],
            secondary: [0.08, 0.22, 0.56],
            shorts: [0.96, 0.96, 0.98],
            socks: [0.88, 0.10, 0.18],
            pattern: KitPattern::Solid,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.88, 0.10, 0.18],
            shorts: [0.08, 0.22, 0.56],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.16, 0.58, 0.34],
            secondary: [0.12, 0.12, 0.14],
            shorts: [0.12, 0.12, 0.14],
            socks: [0.16, 0.58, 0.34],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[245, 245, 248], [205, 46, 58], [0, 71, 160]],
        players: [
            p("LEE W.J", 1, PlayerRole::Gk, 62, 63, 68, 50, 68, 52, 58, 72, 84, 78, SKIN_ASIA, HAIR_BLACK),
            p("KIM T.Y", 7, PlayerRole::Def, 80, 79, 74, 58, 76, 70, 82, 78, 50, 90, SKIN_ASIA, HAIR_BLACK),
            p("HONG M.B", 20, PlayerRole::Def, 76, 74, 84, 70, 84, 76, 86, 82, 50, 88, SKIN_ASIA, HAIR_BLACK),
            p("CHOI J.C", 4, PlayerRole::Def, 78, 77, 78, 58, 72, 68, 82, 84, 50, 88, SKIN_ASIA, HAIR_BLACK),
            p("LEE Y.P", 10, PlayerRole::Wing, 88, 88, 76, 68, 82, 86, 74, 68, 50, 95, SKIN_ASIA, HAIR_BLACK),
            p("YOO S.C", 6, PlayerRole::Mid, 82, 81, 84, 74, 80, 78, 80, 82, 50, 93, SKIN_ASIA, HAIR_BLACK),
            p("KIM N.I", 5, PlayerRole::Mid, 80, 80, 78, 66, 78, 74, 84, 78, 50, 94, SKIN_ASIA, HAIR_BLACK),
            p("PARK J.S", 21, PlayerRole::Mid, 88, 88, 82, 78, 84, 86, 76, 74, 50, 98, SKIN_ASIA, HAIR_BLACK),
            p("SONG C.G", 22, PlayerRole::Wing, 86, 85, 80, 72, 82, 82, 78, 72, 50, 94, SKIN_ASIA, HAIR_BLACK),
            p("AHN J.H", 19, PlayerRole::Fwd, 84, 84, 84, 84, 82, 86, 52, 82, 50, 86, SKIN_ASIA, HAIR_BROWN),
            p("SEOL K.H", 9, PlayerRole::Fwd, 85, 84, 84, 80, 78, 80, 56, 85, 50, 90, SKIN_ASIA, HAIR_BLACK),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 11: 中国 CHN (2002 经典阵容)
    TeamDef {
        code: "CHN",
        name_zh: "中国",
        name_en: "CHINA PR",
        rating: 79,
        attack: 80,
        midfield: 79,
        defense: 79,
        default_formation: Formation::F442,
        home_kit: Kit {
            primary: [0.84, 0.10, 0.14],
            secondary: [0.96, 0.84, 0.18],
            shorts: [0.96, 0.96, 0.98],
            socks: [0.84, 0.10, 0.14],
            pattern: KitPattern::Solid,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.84, 0.10, 0.14],
            shorts: [0.84, 0.10, 0.14],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::ChestBand,
        },
        gk_kit: Kit {
            primary: [0.16, 0.34, 0.72],
            secondary: [0.96, 0.84, 0.18],
            shorts: [0.12, 0.14, 0.18],
            socks: [0.16, 0.34, 0.72],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[222, 41, 16], [255, 222, 0], [222, 41, 16]],
        players: [
            p("JIANG JIN", 22, PlayerRole::Gk, 62, 62, 70, 48, 66, 52, 56, 76, 80, 76, SKIN_ASIA, HAIR_BLACK),
            p("WU CHENGYING", 4, PlayerRole::Def, 81, 80, 74, 62, 76, 74, 78, 74, 50, 86, SKIN_ASIA, HAIR_BLACK),
            p("FAN ZHIYI", 5, PlayerRole::Def, 82, 81, 86, 68, 76, 72, 84, 86, 50, 86, SKIN_ASIA, HAIR_BLACK),
            p("LI WEIFENG", 14, PlayerRole::Def, 80, 79, 76, 58, 72, 66, 82, 85, 50, 86, SKIN_ASIA, HAIR_BLACK),
            p("SUN JIHAI", 7, PlayerRole::Def, 86, 86, 78, 68, 82, 80, 81, 76, 50, 92, SKIN_ASIA, HAIR_BLACK),
            p("MA MINGYU", 9, PlayerRole::Wing, 78, 77, 82, 74, 82, 78, 70, 72, 50, 84, SKIN_ASIA, HAIR_BLACK),
            p("LI TIE", 8, PlayerRole::Mid, 80, 79, 74, 64, 78, 74, 82, 74, 50, 96, SKIN_ASIA, HAIR_BLACK),
            p("SHAO JIAYI", 6, PlayerRole::Mid, 79, 79, 86, 82, 84, 82, 60, 78, 50, 84, SKIN_ASIA, HAIR_BLACK),
            p("ZHAO JUNZHE", 15, PlayerRole::Wing, 81, 80, 84, 78, 82, 78, 68, 72, 50, 88, SKIN_ASIA, HAIR_BLACK),
            p("HAO HAIDONG", 10, PlayerRole::Fwd, 88, 89, 84, 86, 78, 86, 50, 76, 50, 82, SKIN_ASIA, HAIR_BLACK),
            p("YANG CHEN", 20, PlayerRole::Fwd, 86, 85, 86, 82, 76, 82, 54, 84, 50, 86, SKIN_ASIA, HAIR_BLACK),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 12: 捷克 CZE
    TeamDef {
        code: "CZE",
        name_zh: "捷克",
        name_en: "CZECH REP",
        rating: 86,
        attack: 87,
        midfield: 89,
        defense: 83,
        default_formation: Formation::F442,
        home_kit: Kit {
            primary: [0.80, 0.12, 0.18],
            secondary: [0.96, 0.96, 0.98],
            shorts: [0.06, 0.22, 0.56],
            socks: [0.80, 0.12, 0.18],
            pattern: KitPattern::Sleeves,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.80, 0.12, 0.18],
            shorts: [0.06, 0.22, 0.56],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.16, 0.50, 0.34],
            secondary: [0.10, 0.12, 0.14],
            shorts: [0.10, 0.12, 0.14],
            socks: [0.16, 0.50, 0.34],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[17, 69, 126], [245, 245, 248], [215, 20, 26]],
        players: [
            p("CECH", 1, PlayerRole::Gk, 66, 68, 72, 52, 70, 56, 60, 78, 90, 80, SKIN_LIGHT, HAIR_BROWN),
            p("JANKULOVSKI", 6, PlayerRole::Def, 86, 85, 82, 70, 82, 82, 82, 76, 50, 90, SKIN_LIGHT, HAIR_BROWN),
            p("UJFALUSI", 21, PlayerRole::Def, 82, 80, 78, 60, 76, 72, 85, 84, 50, 87, SKIN_LIGHT, HAIR_BLOND),
            p("BOLF", 5, PlayerRole::Def, 76, 74, 78, 56, 72, 66, 83, 86, 50, 84, SKIN_LIGHT, HAIR_BROWN),
            p("GRYGERA", 2, PlayerRole::Def, 81, 80, 76, 64, 78, 74, 82, 78, 50, 87, SKIN_LIGHT, HAIR_BROWN),
            p("POBORSKY", 8, PlayerRole::Wing, 88, 88, 80, 78, 87, 87, 60, 70, 50, 88, SKIN_LIGHT, HAIR_BLOND),
            p("GALASEK", 4, PlayerRole::Mid, 76, 75, 80, 68, 84, 76, 84, 78, 50, 88, SKIN_LIGHT, HAIR_BROWN),
            p("ROSICKY", 10, PlayerRole::Mid, 85, 86, 82, 84, 93, 92, 60, 68, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("NEDVED", 11, PlayerRole::Wing, 87, 87, 94, 88, 90, 90, 72, 78, 50, 96, SKIN_LIGHT, HAIR_BLOND),
            p("BAROS", 15, PlayerRole::Fwd, 92, 91, 84, 86, 76, 85, 48, 78, 50, 86, SKIN_LIGHT, HAIR_BLACK),
            p("KOLLER", 9, PlayerRole::Fwd, 74, 70, 92, 84, 74, 74, 56, 98, 50, 82, SKIN_LIGHT, HAIR_BALD),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 13: 瑞典 SWE
    TeamDef {
        code: "SWE",
        name_zh: "瑞典",
        name_en: "SWEDEN",
        rating: 85,
        attack: 87,
        midfield: 84,
        defense: 84,
        default_formation: Formation::F442,
        home_kit: Kit {
            primary: [0.96, 0.82, 0.08],
            secondary: [0.06, 0.34, 0.70],
            shorts: [0.06, 0.34, 0.70],
            socks: [0.96, 0.82, 0.08],
            pattern: KitPattern::Sleeves,
        },
        away_kit: Kit {
            primary: [0.06, 0.34, 0.70],
            secondary: [0.96, 0.82, 0.08],
            shorts: [0.96, 0.82, 0.08],
            socks: [0.06, 0.34, 0.70],
            pattern: KitPattern::Solid,
        },
        gk_kit: Kit {
            primary: [0.16, 0.18, 0.22],
            secondary: [0.96, 0.82, 0.08],
            shorts: [0.12, 0.12, 0.14],
            socks: [0.16, 0.18, 0.22],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[0, 106, 167], [254, 204, 0], [0, 106, 167]],
        players: [
            p("HEDMAN", 1, PlayerRole::Gk, 64, 65, 70, 50, 68, 54, 58, 72, 83, 78, SKIN_LIGHT, HAIR_BLOND),
            p("LUCIC", 16, PlayerRole::Def, 80, 79, 76, 60, 76, 72, 82, 80, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("MELLBERG", 3, PlayerRole::Def, 79, 77, 80, 58, 74, 68, 86, 88, 50, 88, SKIN_LIGHT, HAIR_BLOND),
            p("MJALLBY", 4, PlayerRole::Def, 76, 75, 82, 58, 72, 66, 84, 88, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("JAKOBSSON", 15, PlayerRole::Def, 80, 79, 76, 60, 76, 72, 82, 78, 50, 86, SKIN_LIGHT, HAIR_BLOND),
            p("LJUNGBERG", 9, PlayerRole::Wing, 90, 91, 84, 86, 84, 89, 62, 76, 50, 92, SKIN_LIGHT, HAIR_GINGER),
            p("A.SVENSSON", 8, PlayerRole::Mid, 78, 77, 84, 78, 86, 80, 74, 74, 50, 88, SKIN_LIGHT, HAIR_BLOND),
            p("LINDEROTH", 6, PlayerRole::Mid, 78, 77, 78, 66, 80, 74, 84, 76, 50, 93, SKIN_LIGHT, HAIR_BLOND),
            p("ALEXANDERSSON", 7, PlayerRole::Wing, 82, 81, 82, 74, 83, 80, 72, 74, 50, 90, SKIN_LIGHT, HAIR_BLOND),
            p("LARSSON", 11, PlayerRole::Fwd, 88, 88, 86, 92, 84, 89, 54, 88, 50, 88, SKIN_TAN, HAIR_BLACK),
            p("IBRAHIMOVIC", 21, PlayerRole::Fwd, 84, 82, 92, 86, 80, 92, 48, 88, 50, 84, SKIN_LIGHT, HAIR_BROWN),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 14: 世界明星队 WXI
    TeamDef {
        code: "WXI",
        name_zh: "世界明星队",
        name_en: "WORLD XI",
        rating: 97,
        attack: 98,
        midfield: 97,
        defense: 95,
        default_formation: Formation::F352,
        home_kit: Kit {
            primary: [0.10, 0.12, 0.16],
            secondary: [0.96, 0.80, 0.22],
            shorts: [0.10, 0.12, 0.16],
            socks: [0.96, 0.80, 0.22],
            pattern: KitPattern::Hoops,
        },
        away_kit: Kit {
            primary: [0.96, 0.80, 0.22],
            secondary: [0.10, 0.12, 0.16],
            shorts: [0.10, 0.12, 0.16],
            socks: [0.96, 0.80, 0.22],
            pattern: KitPattern::Hoops,
        },
        gk_kit: Kit {
            primary: [0.58, 0.14, 0.72],
            secondary: [0.96, 0.80, 0.22],
            shorts: [0.10, 0.10, 0.12],
            socks: [0.58, 0.14, 0.72],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[25, 25, 32], [245, 200, 48], [25, 25, 32]],
        players: [
            p("CHILAVERT", 1, PlayerRole::Gk, 66, 66, 94, 82, 82, 68, 66, 80, 93, 82, SKIN_TAN, HAIR_BLACK),
            p("R.CARLOS", 6, PlayerRole::Def, 96, 95, 98, 80, 86, 88, 84, 72, 50, 95, SKIN_BROWN, HAIR_BALD),
            p("SAMUEL", 4, PlayerRole::Def, 80, 78, 82, 62, 76, 70, 94, 92, 50, 88, SKIN_LIGHT, HAIR_BLACK),
            p("AYALA", 2, PlayerRole::Def, 83, 82, 78, 60, 78, 72, 93, 91, 50, 88, SKIN_TAN, HAIR_BLACK),
            p("CAFU", 3, PlayerRole::Wing, 92, 91, 78, 70, 86, 86, 82, 76, 50, 96, SKIN_BROWN, HAIR_BLACK),
            p("VERON", 8, PlayerRole::Mid, 81, 80, 92, 86, 97, 90, 74, 80, 50, 88, SKIN_LIGHT, HAIR_BALD),
            p("RONALDINHO", 11, PlayerRole::Mid, 91, 93, 88, 90, 94, 98, 56, 72, 50, 88, SKIN_BROWN, HAIR_BLACK),
            p("RIVALDO", 10, PlayerRole::Mid, 86, 87, 95, 95, 92, 96, 58, 86, 50, 86, SKIN_TAN, HAIR_BLACK),
            p("ZANETTI", 5, PlayerRole::Wing, 89, 88, 80, 70, 86, 88, 87, 78, 50, 97, SKIN_LIGHT, HAIR_BLACK),
            p("BATISTUTA", 7, PlayerRole::Fwd, 86, 84, 99, 96, 78, 86, 54, 94, 50, 86, SKIN_LIGHT, HAIR_BROWN),
            p("RONALDO", 9, PlayerRole::Fwd, 97, 98, 95, 97, 84, 97, 50, 86, 50, 86, SKIN_BROWN, HAIR_BALD),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
    // 15: 欧洲明星队 EXI
    TeamDef {
        code: "EXI",
        name_zh: "欧洲明星队",
        name_en: "EUROPE XI",
        rating: 97,
        attack: 97,
        midfield: 98,
        defense: 97,
        default_formation: Formation::F433,
        home_kit: Kit {
            primary: [0.06, 0.24, 0.62],
            secondary: [0.96, 0.84, 0.20],
            shorts: [0.06, 0.24, 0.62],
            socks: [0.96, 0.84, 0.20],
            pattern: KitPattern::Hoops,
        },
        away_kit: Kit {
            primary: [0.96, 0.96, 0.98],
            secondary: [0.06, 0.24, 0.62],
            shorts: [0.06, 0.24, 0.62],
            socks: [0.96, 0.96, 0.98],
            pattern: KitPattern::ChestBand,
        },
        gk_kit: Kit {
            primary: [0.92, 0.44, 0.10],
            secondary: [0.10, 0.12, 0.16],
            shorts: [0.10, 0.12, 0.16],
            socks: [0.92, 0.44, 0.10],
            pattern: KitPattern::Solid,
        },
        flag_colors: [[16, 62, 158], [245, 212, 50], [16, 62, 158]],
        players: [
            p("BUFFON", 1, PlayerRole::Gk, 70, 72, 74, 54, 72, 60, 64, 78, 97, 82, SKIN_LIGHT, HAIR_BROWN),
            p("MALDINI", 3, PlayerRole::Def, 86, 84, 80, 66, 84, 80, 98, 91, 50, 92, SKIN_LIGHT, HAIR_BLACK),
            p("NESTA", 13, PlayerRole::Def, 86, 84, 78, 62, 82, 78, 97, 90, 50, 90, SKIN_LIGHT, HAIR_BROWN),
            p("STAM", 4, PlayerRole::Def, 84, 81, 88, 62, 78, 72, 95, 93, 50, 90, SKIN_LIGHT, HAIR_BALD),
            p("THURAM", 2, PlayerRole::Def, 88, 86, 80, 64, 80, 78, 95, 88, 50, 92, SKIN_DARK, HAIR_BLACK),
            p("VIEIRA", 6, PlayerRole::Mid, 86, 84, 86, 76, 89, 86, 92, 90, 50, 96, SKIN_DARK, HAIR_BLACK),
            p("ZIDANE", 10, PlayerRole::Mid, 82, 84, 90, 92, 98, 98, 66, 84, 50, 88, SKIN_LIGHT, HAIR_BALD),
            p("NEDVED", 11, PlayerRole::Mid, 89, 89, 95, 90, 92, 92, 74, 80, 50, 97, SKIN_LIGHT, HAIR_BLOND),
            p("BECKHAM", 7, PlayerRole::Wing, 82, 80, 92, 93, 99, 87, 72, 78, 50, 95, SKIN_LIGHT, HAIR_BLOND),
            p("HENRY", 12, PlayerRole::Fwd, 97, 97, 91, 96, 86, 95, 54, 80, 50, 91, SKIN_DARK, HAIR_BLACK),
            p("FIGO", 8, PlayerRole::Wing, 88, 88, 88, 88, 96, 97, 60, 80, 50, 91, SKIN_LIGHT, HAIR_BROWN),
        ],
        bench: [PlayerTemplate::PLACEHOLDER; 7],
    },
];
