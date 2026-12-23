# 五大联赛模式（League Mode）规划与实现记录

> 目标：在 `examples/soccer`（实况足球 3D）中新增「联赛模式」——接入 **2026-27 赛季五大联赛最新现实数据**（积分榜、俱乐部、球员、剩余赛程），玩家从现实下一轮接手，实踢或模拟完成整个赛季。
> 状态：**M1 已完成并落地**（数据管线 + 引擎 + 客户端三大界面 + 实踢结算闭环）；后续扩展见文末路线图。

## 1. 数据快照（截至 2026-12-23）

| 联赛 | 球队数 | 现实已赛 | 接手轮次 | 剩余轮次 / 场次 | 现实榜首 | 现实垫底 |
|---|---|---|---|---|---|---|
| 英超 Premier League | 20 | 16 轮 | 第 17 轮 | 22 轮 / 220 场 | 阿森纳 37 分 | 曼联 11 分 |
| 西甲 La Liga | 20 | 16–18 轮（补赛） | 第 19 轮 | 20 轮 / 200 场 | 巴塞罗那 51 分 | 马拉加 5 分 |
| 意甲 Serie A | 20 | 16 轮 | 第 17 轮 | 22 轮 / 220 场 | 拉齐奥 42 分 | 帕尔马 / 威尼斯 11 分 |
| 德甲 Bundesliga | 18 | 14 轮 | 第 15 轮 | 20 轮 / 180 场 | 勒沃库森 31 分 | 门兴 6 分 |
| 法甲 Ligue 1 | 18 | 14 轮 | 第 15 轮 | 20 轮 / 180 场 | 巴黎圣日耳曼 35 分 | 勒阿弗尔 8 分 |

合计 **5 个联赛 / 96 家俱乐部 / 1000 场剩余真实赛程**。

### 数据来源

1. **现实积分榜快照（2026-12-23）**：人工交叉核对并固化在 `tools/league_data/clubs.json`（含 `pld/w/d/l/gf/ga/pts`）：
   - 英超：懂球帝 2026-27 英超积分榜（2026-12-23 更新）、Premier League 官网积分榜；
   - 西甲：LALIGA 官网积分榜、goal.red（2026-12-23 17:07 更新）；
   - 意甲：雷速体育 2026-27 意甲积分榜（2026-12-23）、Lega Serie A；
   - 德甲：Bundesliga 官方积分榜（2026-12-21）、footballprof；
   - 法甲：Ligue 1 官方、hornfootball（2026-12-23 13:41 UTC）。
2. **真实赛程**：`openfootball/football.json` 仓库 `2026-27/{en,es,it,de,fr}.1.json` 完整 380/306 场赛程。脚本按 `first_round = max(已赛场次) + 1` 截取真实剩余轮次与日期（如英超第 17 轮首场 2026-12-26）。
3. **真实球员**：`ismailoksuz/EAFC26-DataHub` 的 FC26 球员数据（18,405 名球员 / 663 家俱乐部）——每个俱乐部按默认阵型挑选 11 人首发，真实姓名、球衣号码、国籍、位置与属性（速度/加速/射门力量/射术/传球/盘带/防守/头球/门将/体能）直接映射为 `PlayerTemplate`。
4. **俱乐部展示信息**：中文名、3 字母代码、球衣主/客/门将配色与花纹、默认阵型、战术流派为人工整理（`clubs.json`）。

> 西甲说明：现实中各队已赛场次为 16/17/18 场不等（补赛），接手轮次取最大已赛 18 轮后的第 19 轮，因此各队总场次最终可能为 36–38 场，属真实补赛的体现。

### 重新生成

```bash
python tools/league_data/build_league_data.py --cache training/out/league_cache
# 仅校验生成物是否与数据源一致：
python tools/league_data/build_league_data.py --check
```

脚本会按需下载 openfootball 赛程与 FC26 CSV 到缓存目录（`training/out/` 已被 gitignore），并生成
`crates/football-core/src/league_data.rs`（**AUTO-GENERATED，勿手改**，约 3,445 行 / 303 KB）：

- `LEAGUES: [LeagueDef; 5]`：联赛名、旗帜色、接手轮次、降级/欧冠名额、来源、剩余赛程切片；
- `CLUB_TEAMS: [TeamDef; 96]`：96 家俱乐部完整 `TeamDef`；
- `CLUB_SEEDS: [ClubSeed; 96]`：现实积分榜种子（含风格码与推导评分）；
- 每联赛独立 `LEAGUE_FIXTURES_n` 静态赛程表（`FixtureDef { round, home, away, date }`）。

### 评分推导（展示 + CPU 模拟用）

```
ppg = 积分 / 已赛；gpg = 进球 / 已赛；cpg = 失球 / 已赛
rating   = clamp(70 + ppg * 9.5, 63, 95)
attack   = clamp(66 + gpg * 7.5, 63, 95)
midfield = clamp(66 + ppg * 9.0, 63, 95)
defense  = clamp(96 - cpg * 10.0, 63, 95)
```

## 2. 架构设计

```
tools/league_data/clubs.json ──┐
openfootball 2026-27 赛程 ─────┼─► build_league_data.py ─► football-core/src/league_data.rs
EA FC 26 players.csv ─────────┘
                                                       │
                              football-core/src/league.rs（引擎：积分榜/赛程/模拟/结算）
                                                       │
             football-core/src/teams.rs::team_def(idx)  │  全局球队编号：0..16 国家队，16..112 俱乐部
                                                       │
   examples/soccer：title → LeagueSelect → LeagueClubSelect → LeagueHub → InMatch（实踢）→ 结算回 Hub
```

### 核心层（`crates/football-core`）

- **`teams::team_def(idx)`**：`0..16` 仍为 WE2002 国家队；`>=16` 解析为 `CLUB_TEAMS`（共 96 家，越界回绕）。`sim.rs` 的 `home_def()/away_def()` 与建队逻辑改为调用该函数，因此赛事模拟、渲染、HUD、回放、神经 AI 全部无缝支持俱乐部球队。
- **`league::LeagueState`**：
  - `new(league, player_club)`：以 `CLUB_SEEDS` 初始化积分榜，以真实剩余赛程初始化 `fixtures`，`round = first_round`；
  - `table_order()` / `player_rank()`：积分 → 净胜球 → 进球排序；
  - `player_next_opponent()`：当前轮玩家的对手与主客场；
  - `record_player_result(player_goals, opp_goals, seed)`：按真实主客场换算录入玩家实踢比分，随后模拟同轮其余比赛并推进；
  - `simulate_round(seed)`：CPU 完整模拟当前轮（含玩家球队）；
  - 最后一轮后自动结算 `champion`，`is_finished()` 为真；
  - `simulate_fixture()`：`expected_goals` = `1.28*(attack/opp_defense)^1.55 + 0.24`（主） / `1.15*(attack/opp_defense)^1.55`（客），再用 Knuth 泊松采样，零外部依赖、确定性可复现。
- **`football-ai-runtime::roster::team_style(idx)`**：俱乐部按 `CLUB_SEEDS.style` 码映射到控球/高位逼抢/防守反击/均衡流派，复用现有难度 × 流派 `.kbm` 权重包。

### 客户端（`examples/soccer`）

- 主菜单新增「联赛模式 (五大联赛)」入口（8 项菜单）。
- **联赛选择** `ScreenState::LeagueSelect`：五大联赛卡片（旗帜色、已赛/剩余轮次、现实榜首）。
- **俱乐部选择** `ScreenState::LeagueClubSelect`：当前联赛全部俱乐部（现实排名、代码、中文名、★评分、战绩、球衣色条）。
- **联赛中心** `ScreenState::LeagueHub`：左侧完整积分榜（欧冠区绿条 / 降级区红条 / 玩家球队金框），右侧玩家球队卡片、当前轮次真实对阵（玩家比赛高亮，显示开赛日期）、操作菜单：
  - **开始本轮比赛**：以俱乐部球队进入 11v11 实踢（关闭加时/点球，平局保留），玩家始终操控模拟主队；终场后 `record_player_result` 按真实主客场换算回写，同轮其余比赛自动模拟；
  - **模拟本轮**：CPU 完成整轮并推进；
  - **返回主菜单**。
- 模拟/实踢后联赛中心底部显示上轮结果 toast，积分榜、排名、下一场对手与下一轮赛程即时刷新；赛季结束后显示冠军与最终积分榜/末轮赛果。
- 演示/冒烟直达参数：
  - `--league <pl|ll|sa|bl|l1|0..4>` 直接进入联赛中心（可加 `--league-club <0..19>`）；
  - `--league-screen <select|clubs|hub>` 直达三个界面；
  - `--league-sim <n>` 进入前用固定种子快进 n 轮（用于预览中后期/赛季结束画面）。

## 3. 验证记录

- 单元测试：`football-core` 73 项（含 6 项联赛测试：数据完整性、球队解析、种子积分榜、主客场视角录入、模拟确定性、整季结算一致性）+ `football-ai-runtime` 14 + `kidbox-soccer` 93 全绿。
- 数据校验（生成脚本内置断言）：96 队均 ≥11 名 FC26 球员；积分榜 `W+D+L=Pld、3W+D=Pts` 且按积分/净胜球/进球降序；每联赛剩余轮次连续且每轮每队恰好一场。
- GUI 实机验证（Windows Desktop GL 1280×720 录像抽帧）：
  - 联赛选择 / 俱乐部选择 / 联赛中心（英超第 17 轮）界面截图；
  - `--league-sim 22` 赛季结束画面（阿森纳冠军 65 分，全队 38 场）；
  - **完整实踢闭环**：MUN 曼联 0-0 NFO 诺丁汉森林 → 结算日志 `下一轮 18 · 玩家当前第 18 名` → 联赛中心积分榜（曼联 17 赛 12 分升至第 18）、下一轮对阵（曼联 vs 桑德兰 12-30）与 toast 全部正确更新。

## 4. 后续路线图

| 阶段 | 内容 | 状态 |
|---|---|---|
| M1 | 2026-27 快照数据管线 + 96 俱乐部 + 联赛引擎 + 联赛选择/球队选择/联赛中心 + 实踢/模拟/整季结算 | ✅ 本次完成 |
| M2 | 射手榜/助攻榜（真实榜单 + 玩家比赛由 `sim.goals` 累加）、赛季奖项、欧冠/降级动画 | ⏳ 规划 |
| M3 | 联赛存档（`LeagueState` 序列化到本地，跨会话续玩）、多赛季（升降级/欧战名额、赛季更新脚本） | ⏳ 规划 |
| M4 | 俱乐部经营要素：状态箭头/疲劳/伤停、转会窗、阵型与战术设置独立于友谊赛 | ⏳ 规划 |
| M5 | 电视棒 RK3528 交叉编译部署与真机帧率验证（96 队数据对二进制体积/内存的影响评估） | ⏳ 规划 |
