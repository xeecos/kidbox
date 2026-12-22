# 离线多智能体训练环境（Windows 本机 GPU）

- 目标硬件：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB VRAM）
- Python 环境：独立虚拟环境 `training/.venv`（Python 3.12 + `torch 2.11.0+cu128`）
- Rust 桥接层：`crates/football-gym-pyo3`（已从根 workspace `exclude`，通过 `maturin develop --release` 构建安装至 `training/.venv`）

## 环境构建

```powershell
# 1. 创建虚拟环境并安装依赖
uv venv training/.venv --python 3.12
uv pip install --python training/.venv/Scripts/python.exe numpy maturin tensorboard pyyaml
uv pip install --python training/.venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128

# 2. 编译安装 football_gym 原生扩展（release）
$env:VIRTUAL_ENV = "$PWD\training\.venv"
training\.venv\Scripts\maturin.exe develop --release -m crates/football-gym-pyo3/Cargo.toml

# 3. 吞吐/一致性基线校验（M1.4）、M2.1 场景与 PBRS 校验
training\.venv\Scripts\python.exe training\envs\bench_and_verify.py
training\.venv\Scripts\python.exe training\envs\verify_m2_1.py
```

## M2.3 三阶段课程（1v0 → 2v1 → 3v3 自博弈）

奖励（`crates/football-core/src/reward.rs`，v5 无刷分版）：

- 球队势能 `Φ_team = 0.20 持球溢价 + xT(球位)`；松球固定 `0.5 × 0.20`（不含场地推进项，堵住「大脚捅前场丢权」刷分），严格 PBRS。
- 射门按到球门的距离给 xG 近似奖励 `2.2·exp(-(dist-8)/7)`（远射惩罚、近距离高奖励），进球 +8 / 失球 −8。
- 无球位置势能（逐球员 PBRS，权重 2.0）：本方持球时奖励「前插 + 空当 − 扎堆球边」；对方持球时仅最近者上抢、其余保持球门侧保护（避免全员追球）。
- 抢断只按真实球权转换计分（不读会被「起铲即 +1」刷数的 `stats.tackles`）。

课程与预热：

- Stage 1（1v0，从零训练）：自动晋级阈值 `goals/ep ≥ 0.85`（连续 2 次评测）。
- Stage 2（2v1，前场单次进攻演练，被夺回球权/门将没收即结束）：自动晋级阈值 `goals/ep ≥ 0.40`（脚本 AI 基线 0.109）。
- Stage 3（3v3 前场压缩自博弈，定期同场评测 vs Scripted；指标 = vs_scripted 净胜球，用于 best.pt 选择）。
- 2v1 / 3v3 对抗脚本门将（扑救率约 94%）时冷启动 PPO 会塌缩到局部最优，因此先用
  `envs/collect_demos.py` 的语义级启发式教师做行为克隆（BC）预热 actor，再由 MAPPO 微调；
  `train_curriculum.py` 会自动读取 `training/out/bc/bc_2v1.pt`、`bc_3v3.pt`，缺失时回退到上一阶段权重。

```powershell
# 0) 收集启发式示范（BEHAVIOR CLONING 预热，约 1–2 分钟）
training\.venv\Scripts\python.exe training\envs\collect_demos.py --scenario 2v1 --num-envs 48 --steps 1000
training\.venv\Scripts\python.exe training\envs\collect_demos.py --scenario 3v3 --num-envs 48 --steps 1100 --noise-owner 0.0 --noise-offball 0.02 --seed 9101

# 1) 预训练共享 actor（输出 training/out/bc/bc_2v1.pt、bc_3v3.pt）
training\.venv\Scripts\python.exe training\pretrain_bc.py --scenario 2v1 --epochs 25
training\.venv\Scripts\python.exe training\pretrain_bc.py --scenario 3v3 --epochs 25

# 2) 完整课程训练（输出 training/out/m2_curriculum/stage*/best.pt 与 summary.json）
training\.venv\Scripts\python.exe training\train_curriculum.py
# 快速冒烟：加 --fast；续跑某一阶段：--start-stage 3
```

> 注意：BC 预热需要 torch 已安装；若 `bc_*.pt` 缺失，脚本仍可运行但 2v1/3v3 冷启动很难收敛。

## 3v3 行为审计 + `.kbrep` 回放验证

> 课程输出 `latest.pt`（最后一轮权重）与 `best.pt`（32 局单种子评测指标最高）。`best.pt` 受小样本评测噪声影响，展示与审计统一使用 `latest.pt`。

`training/eval/eval_policy.py` 从 `obs_v1` 的 `global_state` 与每步 `stats_delta` 统计：
进球/射门/射正/传球（成功、向前、受压下、直塞、长传、回传）、逐对间距、球边追抢人数与扎堆步占比、控球率、后场控球占比、无球前插次数、动作分布；并可导出 `.kbrep` 后调用
`cargo run -p kidbox-soccer -- --headless 0 --replay <path>` 做确定性回放校验（比对第 0 局比分一致性）。

```powershell
# 自博弈审计（双方都使用该权重）+ .kbrep 回放
training\.venv\Scripts\python.exe training\eval\eval_policy.py `
  --ckpt training\out\m2_curriculum\stage3_3v3_selfplay\latest.pt `
  --scenario 3v3 --episodes 64 --max-steps 400 --seed 77777 `
  --save-kbrep training\out\m2_curriculum\audit_3v3_selfplay.kbrep `
  --json-out training\out\m2_curriculum\audit_3v3_selfplay.json

# 对脚本 AI 审计（我方神经策略 vs 客队 Scripted）+ .kbrep 回放
training\.venv\Scripts\python.exe training\eval\eval_policy.py `
  --ckpt training\out\m2_curriculum\stage3_3v3_selfplay\latest.pt `
  --scenario 3v3 --vs-scripted --episodes 64 --max-steps 400 --seed 77777 `
  --save-kbrep training\out\m2_curriculum\audit_3v3_vs_scripted.kbrep `
  --json-out training\out\m2_curriculum\audit_3v3_vs_scripted.json

# 脚本 AI 基线（不看模型；均为脚本时同场对照）
training\.venv\Scripts\python.exe training\eval\eval_policy.py --scripted `
  --scenario 3v3 --episodes 64 --max-steps 400 --seed 77777 `
  --json-out training\out\m2_curriculum\audit_3v3_scripted_baseline.json
```

## M2.4 `.kbm` 权重导出与 Golden 校验

`training/export/export_kbm.py` 把 checkpoint 的 actor 权重导出为纯 Rust `football-ai-runtime` 可读的扁平 `.kbm`（`KBM1`），
并可选生成 Golden 二进制（`KBG1`：确定性输入 + PyTorch logits + 贪心动作）供 Rust 侧做 `< 1e-5` 数值对齐回归。

```bash
# 导出 3v3 模型到客户端资产目录（同时生成 Golden 测试数据）
training/.venv/Scripts/python.exe training/export/export_kbm.py \
  --ckpt training/out/m2_curriculum/stage3_3v3_selfplay/latest.pt \
  --out examples/soccer/assets/models/m2_3v3.kbm \
  --name m2_3v3 --scenario 3v3 --description "M2.3 stage3 3v3 self-play final actor (100 updates)" \
  --golden-out crates/football-ai-runtime/tests/data/golden_m2_3v3.bin
cp examples/soccer/assets/models/m2_3v3.kbm crates/football-ai-runtime/tests/data/actor_m2_3v3.kbm

# 1v0 / 2v1 同理（已提交在 examples/soccer/assets/models/）
training/.venv/Scripts/python.exe training/export/export_kbm.py \
  --ckpt training/out/m2_curriculum/stage2_2v1/best.pt \
  --out examples/soccer/assets/models/m2_2v1.kbm --name m2_2v1 --scenario 2v1
```

```bash
# Golden 数值对齐（max abs err < 1e-5 + 贪心动作逐字节一致）
cargo test -p football-ai-runtime -- --nocapture

# 22 人批量推理 / 真实对局控制器吞吐基准
cargo run --release -p football-ai-runtime --example bench -- examples/soccer/assets/models/m2_3v3.kbm 50000
```

实测（主机 RTX 4060 Laptop，release）：Golden max abs err `3.34e-6`（SIMD）/ `4.77e-6`（标量）；22 人批量 `98.9 µs/次`（SIMD）/ `238.9 µs/次`（标量）；11v11 单队 `NeuralController::decide` `49.7 µs/次`。

## 常用单测

```bash
training/.venv/Scripts/python.exe training/tests/test_mappo.py
cargo test -p football-core -p football-ai-runtime -p kidbox-soccer
```

```powershell
training\.venv\Scripts\python.exe training\tests\test_mappo.py
cargo test -p football-core -p kidbox-soccer
```
