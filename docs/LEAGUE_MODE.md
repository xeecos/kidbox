# 五大联赛模式（League Mode）规划与实现记录

> 目标：在 `examples/soccer`（实况足球 3D）中新增「联赛模式」——接入 **2026-27 赛季五大联赛最新现实数据**（积分榜、俱乐部、球员、剩余赛程），玩家从现实下一轮接手，实踢或模拟完成整个赛季。
> 状态：**M1 + M1.5（存档）+ M2（射手榜/助攻榜/赛季奖项）+ M3（多存档槽/多赛季）已完成并落地**（数据管线 + 引擎 + 客户端界面 + 实踢结算闭环 + 自动存档 + 多赛季续玩）；升降级待二线联赛数据，见文末路线图。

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
5. **现实射手榜/助攻榜种子（2026-12-23）**：固化在 `tools/league_data/scorers.json`（5 联赛共 154 条），来源为懂球帝 2026-27 射手榜/助攻榜、Balonario、Tactix、Footyntel、LALIGA 官网榜单交叉整理。生成脚本把种子球员按「精确姓名 → 唯一姓氏 → 模糊匹配 ≥0.82」匹配到俱乐部 11 人首发：匹配成功的种子（共 64 条）会与后续模拟进球合并继续累加；未匹配到的球员（FC26 名单之后的转会/新星）以 `slot=255` 独立行保存，只展示种子数据。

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
  - `--league-sim <n>` 进入前用固定种子快进 n 轮（用于预览中后期/赛季结束画面）；
  - `--league-save <path>` 覆盖存档路径（默认 `$KIDBOX_SOCCER_DATA_DIR/league_save.txt` → `$HOME/kidbox_data/soccer/league_save.txt` → `./kidbox_data/soccer/league_save.txt`）。

### 联赛存档（M1.5 → M2/M3 升级为 KBSL3）

- **存档内容**：只保存可变状态——`league / player_club / round / champion`、积分榜各行（`played won drawn lost gf ga points`）与已完赛比赛的 `fixture_idx home_goals away_goals`；俱乐部与赛程为静态数据，读档时从 `league_data.rs` 重建。单档约 0.4 KB。
- **文本格式 `KBSL3`**（零外部依赖，见 `league.rs::encode_save/decode_save`；同时兼容读取 `KBSL2` 与 `KBSL1`）：

```text
KBSL3
<league> <player_club> <round> <champion|-1> <season_no>
<row_count>
<played> <won> <drawn> <lost> <gf> <ga> <points>   × row_count
<score_count>
<fixture_idx> <home_goals> <away_goals>            × score_count
<scorer_count>
<club> <slot> <goals> <assists> <name...>          × scorer_count
```

  - `season_no=1`：真实 2026-27 赛季（赛程从 `league_data.rs` 取）；`season_no>=2`：游戏内生成的后续赛季（赛程用 `generate_fixtures(club_count, season_no)` 确定性重建，存档只存比分与积分）。
  - 解码忽略空行与 `#` 注释行；严格校验版本、联赛/俱乐部/轮次/冠军/赛季号范围、积分榜 `W+D+L=Pld` 与 `3W+D=Pts`、比分数量与下标严格递增、已进行轮次必须全有比分/未进行轮次不得有比分、赛季结束态与冠军一致性、射手榜俱乐部/首发/数值范围与重复 `(club, slot<11)`；任何异常返回 `Err`，不产生半初始化状态。
  - 兼容：`KBSL2`（4 字段头 + 射手榜段落）按 `season_no=1` 读入；`KBSL1`（无射手榜段落）按现实种子初始化射手榜。
- **落盘**：`LeagueState::save_to_path` 先写 `<path>.tmp` 再替换目标（Windows 下自动先删旧档再重命名）；`load_from_path` 读取校验，损坏存档只打印日志并忽略。
- **自动保存时机**：创建新联赛、玩家实踢终场结算、CPU 模拟本轮之后；「返回主菜单 / Esc 中途退出」保留最近一次存档（当前未完成的那一场不计入，下次从该轮重开）。
- **继续入口（M3 改为多存档槽）**：主菜单进入「联赛模式」先进入 `LeagueSlots` 存档槽界面（默认 3 个存档槽，`--league-save` 单槽覆盖时为 1 个）：

| 槽位 | 文件（默认目录） | 说明 |
|---|---|---|
| 槽 1 | `league_save.txt` | 兼容旧单档文件 |
| 槽 2 | `league_save_2.txt` | 空槽可在此开始新联赛 |
| 槽 3 | `league_save_3.txt` | 同上 |

  - 每个槽显示：联赛 + 赛季、俱乐部、进行中（当前轮次 / 排名 / 积分 / 下一场）或赛季结束（冠军 / 最终排名）；空槽显示「按 ×/Enter 在此槽开始新联赛」。
  - `×/Enter`：占用槽读取进入联赛中心；空槽进入联赛选择，新联赛创建后保存到该槽。`□`（A 键）删除当前槽存档，需在同一槽位**连续按两次**确认（第一次变红提示，第二次真正删除）；`↑↓` 切换槽位会解除确认态；`○/Esc` 返回主菜单。
  - 损坏/版本不符的存档槽按空槽处理（打印日志，不崩溃）。

### 数据榜与赛季奖项（M2）

- **射手榜/助攻榜**：`LeagueState.scorers: Vec<ScorerRow { name, club, slot, goals, assists }>`；开局由 `def.scorer_seeds` 初始化；`top_scorers(n)` / `top_assists(n)` 按进球/助攻降序（并列比另一项再比姓名）排序；`season_awards()` 返回 `(金靴, 助攻王)`。
- **CPU 模拟比赛记账**：每个进球按位置×射术权重挑选进球者（Fwd 6.5 / Wing 4.0 / Mid 2.4 / Def 0.7 / GK 0.02，再乘 `0.4+shoot_acc/100`），并按 72% 概率为进球分配助攻（按位置×传球权重，排除进球者本人）；同一 `(club, slot)` 合并到同一行。整季不变量：**射手榜总进球 = 种子总进球 + 所有已完赛比赛进球**（单测覆盖）。
- **玩家实踢比赛**：客户端把 `MatchSim.goals`（含对手进球与乌龙标记）转成 `RealGoalEvent { team, scorer_name, scorer_num, own_goal }` 传给 `record_player_result_with_events`；非乌龙球按姓名（其次号码）记到真实进球者名下，乌龙球/未匹配事件与缺失事件按权重模拟兜底；助攻为游戏内模拟归属（每球 72% 概率）。
- **数据榜界面** `ScreenState::LeagueStats`（联赛中心菜单「数据榜」进入，`--league-screen stats` 可直达）：左射手榜 TOP15（金色/银色/铜色名次、球员、俱乐部代码+中文名、进球/助攻），右助攻榜 TOP12（助攻/进球）；玩家球队球员整行高亮；赛季结束后顶部显示赛季奖项条（冠军 / 金靴 / 助攻王）。
- **赛季结束表现**：赛季结束后积分榜欧战区/降级区色条与冠军行金框按时间呼吸脉动（`ui.input(|i| i.time)` 驱动）；赛季结束 toast 追加金靴与助攻王。
- **存档**：`KBSL2` 起把射手榜完整写入存档；读档后榜单继续累加。

### 多赛季（M3）

- `LeagueState.season_no`：1 = 真实 2026-27；赛季结束后联赛中心菜单变为 `[查看数据榜 / 赛季奖项, 开启下一赛季, 返回主菜单]`，选择「开启下一赛季」调用 `LeagueState::next_season()`：
  - 保留同一俱乐部与同一批球队（同级别封闭联赛），`season_no+1`（显示 2027-28、2028-29 …），积分榜清零，射手榜清空，`round=1`；
  - 用圆圈法 `generate_fixtures(club_count, season_no)` 生成新的双循环赛程（`2*(n-1)` 轮、每轮每队一场、每对球队主客各一次、初始签位按赛季号轮转，与上季不完全相同），日期为空（界面显示 `—`）；
  - 新赛季继续支持实踢、模拟本轮、数据榜、赛季奖项、自动存档与读档（`KBSL3` 按 `season_no` 重建赛程）。
- **范围说明**：升降级需要真实的二线联赛（英冠/西乙/意乙/德乙/法乙）俱乐部与球员数据，当前 96 队数据集中不含这些球队，因此多赛季暂为**同级别联赛**（界面与文档均注明「升降级待二线联赛数据」）；欧战名额以积分榜头部绿色标记与赛季奖项展示，未做跨联赛欧战模拟。

## 3. 验证记录

- 单元测试：`football-core` 84 项（含 17 项联赛测试：数据完整性、球队解析、种子积分榜、主客场视角录入、模拟确定性、整季结算一致性、存档往返/注释与 CRLF/损坏与不一致拒绝/文件原子覆盖/旧版 KBSL1+KBSL2 兼容、射手榜种子与整季进球守恒、真实进球事件归属、双循环赛程完整性、下一赛季重置/踢完/存档往返与赛季 3 续接、非法赛季号拒绝）+ `football-ai-runtime` 14 + `kidbox-soccer` 94 全绿。
- 数据校验（生成脚本内置断言）：96 队均 ≥11 名 FC26 球员；积分榜 `W+D+L=Pld、3W+D=Pts` 且按积分/净胜球/进球降序；每联赛剩余轮次连续且每轮每队恰好一场。
- GUI 实机验证（Windows Desktop GL 1280×720 录像抽帧）：
  - 联赛选择 / 俱乐部选择 / 联赛中心（英超第 17 轮）界面截图；
  - `--league-sim 22` 赛季结束画面（阿森纳冠军 65 分，全队 38 场）；
  - **完整实踢闭环**：MUN 曼联 0-0 NFO 诺丁汉森林 → 结算日志 `下一轮 18 · 玩家当前第 18 名` → 联赛中心积分榜（曼联 17 赛 12 分升至第 18）、下一轮对阵（曼联 vs 桑德兰 12-30）与 toast 全部正确更新；
  - **存档闭环**：西甲贝蒂斯「模拟本轮」→ 自动生成 `league_save.txt`（445 B，round=20）→ 重启应用在主菜单按「联赛模式」进入存档槽界面（读取旧档后显示西甲 · 贝蒂斯 · 第 20/38 轮 · 第 4 名 · 32 分 · 下一场 vs 拉科鲁尼亚 01-17）→ 回车继续进入联赛中心并提示「已读取存档：西甲 · 皇家贝蒂斯 · 第 20 轮」；
  - **M2 数据榜**：`--league pl --league-screen stats` 进行中视图（哈兰德 15 球榜首、曼赞比 7 助榜首，阿森纳 3 名球员高亮）；`--league-sim 22` 赛季结束视图（奖项条：阿森纳冠军 81 分 · 金靴 E.HAALAND 27 球 · 助攻王 D.RICE 10 助；动态进球/助攻已累加至榜首）；
  - **M3 多存档槽 + 多赛季**：3 槽界面（槽 1 旧版 KBSL1 西甲贝蒂斯进行中 / 槽 2 空 / 槽 3 KBSL3 英超阿森纳赛季结束冠军）；赛季结束 hub 按 ↓ 回车「开启下一赛季」→ 标题变为 `英超 2027-28 LEAGUE`（第 2 季 · 第 1/38 轮、积分清零、生成双循环赛程日期 `—`），自动写盘 `KBSL3` 头部 `0 0 1 -1 2`。

### RK3528 真机部署（2026-12-23）

- 交叉编译产物 `examples/soccer/bin/soccer` **10,652,408 B（10.2 MiB，aarch64）**；`boxctl push` 至 `192.168.31.164:8765` 部署成功并运行（`pid=2152096`），日志确认 OpenGL ES 2.0 初始化、中文字体 `/home/indream/kidbox_data/font.ttf` 加载、5 份进化权重恢复。
- 真机联赛存档槽位于 `/home/indream/kidbox_data/soccer/league_save*.txt`（`$HOME=/home/indream`）；电视棒默认启动无启动参数，需在主菜单进入「联赛模式」。

## 4. 后续路线图

| 阶段 | 内容 | 状态 |
|---|---|---|
| M1 | 2026-27 快照数据管线 + 96 俱乐部 + 联赛引擎 + 联赛选择/球队选择/联赛中心 + 实踢/模拟/整季结算 | ✅ 已完成 |
| M1.5 | `KBSL1` 文本存档编解码 + 原子写盘 + 自动保存 + 继续入口 + 损坏存档容错 | ✅ 已完成 |
| M2 | 现实射手榜/助攻榜种子 + CPU 模拟与玩家实踢 `sim.goals` 记账 + 数据榜界面 + 赛季奖项 + 欧战/降级脉动动画 + `KBSL2` | ✅ 已完成 |
| M3 | 3 存档槽（`LeagueSlots` / 删除二次确认 / `KBSL3` 兼容旧档）+ 多赛季（`next_season` / 圆圈法双循环赛程 / 积分与射手榜清零 / 赛季标签） | ✅ 已完成（同级别联赛） |
| M3.5 | 升降级与真实二线联赛数据（英冠/西乙/意乙/德乙/法乙俱乐部与球员生成、赛季更新脚本拉取新季快照） | ⏳ 待数据 |
| M4 | 俱乐部经营要素：状态箭头/疲劳/伤停、转会窗、阵型与战术设置独立于友谊赛 | ⏳ 规划 |
| M5 | 电视棒 RK3528 交叉编译部署（10.2 MiB，较上版 +341 KB）+ 实机启动/GLES2/中文字体/进化权重恢复验证；联赛界面 60 FPS 真机目测待确认 | ✅ 已部署（帧率待目测） |
