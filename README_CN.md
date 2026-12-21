<p><strong>中文</strong> · <a href="https://github.com/Admire-ljb/VoLN-UAV">English</a></p>

<div align="center">

# [ICLR 2027] VoLN：纯视觉长程导航——范式、基准与方法

<p align="center">
  <a href="https://admire-ljb.github.io/VoLN-UAV/"><img src="docs/assets/iclr2027/project.svg" alt="Project Page" height="30"></a>
  <a href="https://openreview.net/pdf?id=zExAi2JK6f"><img src="docs/assets/iclr2027/paper.svg" alt="Paper" height="30"></a>
</p>
<p align="center">
  <a href="https://openreview.net/forum?id=zExAi2JK6f">OpenReview</a>  &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2607.21400">arXiv</a>  &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/Louj/VoLN-UAV-dataset">数据集</a>  &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/Louj/VoLN-UAV-ENV">仿真环境</a>
</p>

</div>

## 摘要

视觉语言导航（VLN）通过语言指令引导智能体沿路线前进，但编写这些指令通常需要预先了解环境和预定路线。图像目标导航可以直接用图像指定目的地，无需描述路线。然而，在户外长距离无人机导航中，目标可能在大部分飞行时间里都处于视野之外。智能体既没有明确的路线指令，也无法直接看到目的地，仍需连续作出导航决策。因此，我们尝试从沿途遇到的视觉线索中获取引导。

我们提出纯视觉长程导航（VoLN）范式，保留以图像指定目标的方式，要求智能体在长程导航中发现、解读并整合嵌入场景的语义信标。我们据此构建了 VoLN-UAV 基准，涵盖 17 个仿真环境中的 7,210 个导航回合，支持连续三维导航，包含大幅视角变化，并在留出的未见环境中进行评测。主动信标提供局部路线引导，被动信标则引入相互竞争的线索。

我们还提出参考方法 VoLN-MLLM，将航点规划与视觉目标确认分开。借助视觉与语义对齐，基于 Vicuna 的规划器根据近期观测、检索到的概念和机体坐标系下的运动状态预测三维航点。独立的目标确认分支从目标图像中提取目标区域作为视觉提示，检测到指定目标后终止当前回合。

在 Test-Unseen 测试集上，VoLN-MLLM 在简单、普通和困难回合中的成功率分别为 16.4%、14.1% 和 11.5%。这些结果表明，如何有效整合历史观测、实现可靠的长程导航，仍是有待解决的难题。 代码见 [VoLN-UAV 公开仓库](https://github.com/Admire-ljb/VoLN-UAV)。

## ICLR 2027 实验结果

**Test-Unseen** 评测覆盖 5 个未见环境的 1,081 个回合。VoLN-MLLM 的总体成功率为 **15.0%**。相比 TravelUAV-VG，成功率的优势从简单路线上的 5.5 个百分点扩大到困难路线上的 8.4 个百分点。

![VoLN-MLLM 与 TravelUAV-VG 在三种难度上的成功率和 nDTW 对比](docs/assets/iclr2027/test-unseen.svg)

**表 1 · Test-Unseen**　每格依次为 **简单 / 普通 / 困难**。各方法共用控制器、视觉目标确认流程和半径 40 米的目标区域。各项结果取 5 次不同随机种子运行的平均值。

| 方法 | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Random | 276.9 / 318.5 / 408.7 | 0.7 / 0.0 / 0.0 | 1.8 / 0.8 / 0.8 | 27.8 / 21.5 / 14.2 | 0.5 / 0.0 / 0.0 |
| Seq2Seq-VG | 215.4 / 263.7 / 323.8 | 1.8 / 0.8 / 0.0 | 5.9 / 3.1 / 1.5 | 27.4 / 20.2 / 13.8 | 1.3 / 0.5 / 0.0 |
| CMA-VG | 180.6 / 225.3 / 277.9 | 2.5 / 1.3 / 0.8 | 8.0 / 4.9 / 2.3 | 31.8 / 25.1 / 17.6 | 1.7 / 0.9 / 0.4 |
| LAG-VG | 127.2 / 165.4 / 216.3 | 3.7 / 2.1 / 0.8 | 7.8 / 4.6 / 2.3 | 26.9 / 19.4 / 13.6 | 2.4 / 1.2 / 0.5 |
| TravelUAV-VG | 102.0 / 146.8 / 202.0 | 10.9 / 7.7 / 3.1 | 13.2 / 9.8 / 4.6 | 48.7 / 32.6 / 15.9 | 7.4 / 4.6 / 1.6 |
| **VoLN-MLLM** | **79.6 / 101.8 / 138.2** | **16.4 / 14.1 / 11.5** | **18.5 / 15.9 / 13.1** | **55.4 / 46.1 / 37.2** | **12.1 / 9.9 / 7.1** |

导航误差（NE）为终点到目标中心的距离。成功率（SR）要求正确确认目标并在目标区域内终止，目标区域进入率（OSR）只要求曾进入该区域。nDTW 衡量轨迹相似度，SPL 按路径效率对成功率加权。

<details>
<summary><strong>Validation-Seen · 表 1</strong></summary>

来自 5 个训练环境的 1,082 条独立轨迹。每格依次为简单、普通、困难。

| 方法 | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Random | 274.2 / 315.6 / 406.3 | 1.1 / 0.0 / 0.0 | 2.1 / 1.0 / 0.8 | 27.5 / 19.1 / 11.4 | 0.7 / 0.0 / 0.0 |
| Seq2Seq-VG | 211.3 / 258.4 / 319.2 | 2.1 / 0.8 / 0.8 | 6.6 / 3.6 / 1.5 | 28.6 / 19.7 / 11.2 | 1.5 / 0.5 / 0.4 |
| CMA-VG | 175.8 / 219.3 / 270.6 | 3.0 / 1.5 / 0.8 | 9.1 / 5.4 / 2.3 | 33.1 / 24.0 / 15.3 | 2.0 / 1.0 / 0.4 |
| LAG-VG | 123.1 / 161.2 / 212.4 | 4.6 / 2.3 / 0.8 | 9.4 / 5.7 / 2.3 | 28.3 / 19.2 / 12.0 | 3.0 / 1.6 / 0.5 |
| TravelUAV-VG | 97.6 / 138.8 / 198.2 | 11.0 / 8.0 / 3.8 | 13.5 / 10.0 / 5.4 | 50.8 / 32.5 / 13.7 | 8.2 / 5.2 / 2.1 |
| **VoLN-MLLM** | **74.8 / 95.3 / 130.7** | **18.1 / 15.7 / 13.1** | **19.7 / 17.5 / 14.6** | **56.9 / 47.1 / 36.8** | **13.6 / 10.8 / 8.5** |

</details>

<details>
<summary><strong>模型消融 · 表 2</strong></summary>

各变体在 Test-Unseen 上使用相同的视觉目标确认流程。仅使用当前观测时，单次决策耗时从 1.25 秒降至 1.05 秒，成功率从 15.0% 降至 7.8%。

| 变体 | CT (s) ↓ | EER (%) ↓ | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VoLN-MLLM** | **1.25** | **0.5** | **94.6** | **15.0** | **16.9** | **49.9** | **10.7** |
| No-Align | 1.22 | 0.9 | 138.4 | 6.5 | 10.4 | 32.3 | 3.4 |
| No-LoRA | 1.35 | 5.3 | 152.5 | 7.2 | 11.3 | 29.7 | 3.6 |
| CLIP-Input | 1.87 | 1.2 | 121.6 | 10.0 | 13.0 | 39.8 | 6.1 |
| Current-only | 1.05 | 0.9 | 134.8 | 7.8 | 10.2 | 43.8 | 5.3 |
| No-Semantic | 1.40 | 1.1 | 128.9 | 8.7 | 12.7 | 35.5 | 5.0 |

</details>

<details>
<summary><strong>信标对照实验 · 表 3</strong></summary>

固定同一模型检查点，在 1,081 个 Test-Unseen 回合上使用 5 个相同的随机种子配对评测。遮挡第一枚主动信标使成功率降至 8.5%，移除被动信标则使其升至 16.1%。

| 配置 | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Standard** | **94.6** | **15.0** | **16.9** | **49.9** | **10.7** |
| Left-only | 98.2 | 14.2 | 16.1 | 48.7 | 10.0 |
| No-Passive | 91.8 | 16.1 | 18.0 | 51.2 | 11.4 |
| One-Active-Masked | 126.6 | 8.5 | 9.7 | 39.6 | 5.9 |

</details>

<details>
<summary><strong>决策耗时与执行错误 · 表 8</strong></summary>

单次决策耗时（CT）从接收已准备好的输入算到输出可执行指令。执行错误率（EER）统计耗时超过 2 秒或输出无效的决策占比，两者重叠时只计一次。

| 变体 | CT (s) ↓ | 超时 (%) | 无效输出 (%) | 两者重叠 (%) | EER (%) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full** | **1.25** | **0.20** | **0.40** | **0.10** | **0.5** |
| No-Align | 1.22 | 0.27 | 0.78 | 0.13 | 0.9 |
| No-LoRA | 1.35 | 0.73 | 4.89 | 0.29 | 5.3 |
| CLIP-Input | 1.87 | 1.08 | 0.31 | 0.16 | 1.2 |
| Current-only | 1.05 | 0.20 | 0.80 | 0.10 | 0.9 |
| No-Semantic | 1.40 | 0.32 | 0.87 | 0.11 | 1.1 |

</details>

<details>
<summary><strong>五次运行的成功统计 · 表 9</strong></summary>

按环境和难度分别统计同一批测试回合。SR 为五次运行的平均成功率，± 后为样本标准差，单位是百分点。

| 子集 | 回合数 | 第 1–5 次成功回合数 | SR (%) ± SD |
| :--- | ---: | ---: | ---: |
| Campus | 187 | 22 / 25 / 23 / 24 / 26 | 12.8 ± 0.85 |
| Park | 203 | 27 / 28 / 29 / 27 / 30 | 13.9 ± 0.64 |
| Night Urban | 219 | 32 / 30 / 34 / 33 / 32 | 14.7 ± 0.68 |
| Ruins | 231 | 37 / 38 / 37 / 36 / 37 | 16.0 ± 0.31 |
| Industrial Corridor | 241 | 42 / 41 / 40 / 42 / 38 | 16.8 ± 0.69 |
| Easy | 562 | 91 / 93 / 93 / 92 / 92 | 16.4 ± 0.15 |
| Normal | 389 | 55 / 54 / 55 / 55 / 55 | 14.1 ± 0.11 |
| Hard | 130 | 14 / 15 / 15 / 15 / 16 | 11.5 ± 0.54 |
| **Test-Unseen** | **1,081** | **160 / 162 / 163 / 162 / 163** | **15.0 ± 0.11** |

</details>

<details>
<summary><strong>失败分析 · 第 6.2 节</strong></summary>

VoLN-MLLM 在五轮 Test-Unseen 评测中共执行 5,405 个回合，成功 810 次。下表以 4,595 次失败为分母。

| 失败类型 | 占比 (%) |
| :--- | ---: |
| 进入目标区域前耗尽预算 | 85.81 |
| 碰撞 | 7.12 |
| 目标检测过早触发终止 | 2.46 |
| 已进入目标区域但未成功终止 | 2.24 |
| 其他执行错误 | 2.37 |

</details>

[下载六份实验结果（CSV）](results/iclr2027/) · [查看项目主页](https://admire-ljb.github.io/VoLN-UAV/#results)

## 可视化演示

<table>
  <tr>
    <th width="50%">仿真第一视角</th>
    <th width="50%">真机第一视角</th>
  </tr>
  <tr>
    <td><img src="assets/readme/demos/simulation_demo.gif" alt="VoLN 仿真第一视角演示" width="100%"></td>
    <td><img src="assets/readme/demos/physical_flight_demo.gif" alt="VoLN 真机第一视角演示" width="100%"></td>
  </tr>
</table>

## 已发布代码与复现范围

上方结果来自 ICLR 2027 录用稿。下方训练和评测命令对应[早期 arXiv 版本](https://arxiv.org/abs/2607.21400)。该版本使用学习到的停止信号，评测协议和录用稿不同。

本仓库包含：

- VoLN-MLLM 视觉适配器与规划器训练；
- 适配 VoLN 任务的 Seq2Seq-VG、CMA-VG 和 LAG-VG 基线；
- AirSim 闭环基准评估；
- No-Align、No-LoRA 和 CLIP-Input 消融实验；
- NE、SR、OSR、nDTW、SPL、CT 和 EER 指标统计。

[导航数据集](https://huggingface.co/datasets/Louj/VoLN-UAV-dataset)和[仿真环境](https://huggingface.co/datasets/Louj/VoLN-UAV-ENV)独立发布，不在本仓库中重复存储。

## VoLN-UAV 基准

### 数据划分

VoLN-UAV 包含 **7,210 个导航回合**。Validation-Seen 包含来自训练环境池中 5 个环境、且与训练轨迹不重叠的轨迹；Test-Unseen 包含 5 个未见环境：

| 数据划分 | Episodes | 比例 | 评估名称 |
|---|---:|---:|---|
| Train | 5,047 | 70% | Train |
| Validation-Seen | 1,082 | 15% | Validation-Seen |
| Test-Unseen | 1,081 | 15% | Test-Unseen |

难度按照参考轨迹长度划分：

- **Easy：** 小于 300 m
- **Normal：** 300 m 至不足 450 m
- **Hard：** 不小于 450 m

### 录用版方法与评测协议

1. **视觉与语义对齐。** 适配器将冻结的 DINOv3 特征映射到 CLIP 图像特征空间。每次观测从 64 个描述词中选择余弦相似度最高的一项。
2. **航点规划。** 经 LoRA 适配的 Vicuna-7B-v1.5 规划器整合最近 8 次观测、语义线索和机体坐标系下的运动状态，预测未来 8 个三维航点。
3. **目标确认。** 冻结的 YOLOE 从三张目标图像中提取视觉提示，每 2 秒检查一次机载图像。确认指定目标后，系统中断航点执行并终止回合。

每回合最多进行 128 次规划。各方法采用同一目标确认流程，必须在预算耗尽前正确确认目标并在距目标中心 40 米以内终止，才计为成功。

### 早期版本配置索引

| 实验 | 配置或启动脚本 |
|---|---|
| 适配器训练 | `configs/train_adapter_dataset_release.yaml` |
| 规划器训练 | `configs/train_planner_dataset_release.yaml` |
| AirSim 评估 | `configs/eval_airsim_dataset_release.yaml` |
| 消融实验 | `scripts/run_ablation_experiments.py` |
| 基准评估套件 | `scripts/run_benchmark_evaluation.py` |
| 基准协议审计 | `scripts/validate_benchmark_protocol.py` |
| 实验表格与图表 | `scripts/compile_experiment_results.py` |
| Seq2Seq-VG / CMA-VG / LAG-VG | [基线文档](docs/voln_adapted_baselines.md) |

## 安装

~~~bash
conda create -n voln-uav python=3.10 -y
conda activate voln-uav
pip install -e .
~~~

如果默认 PyTorch wheel 与本机 CUDA 不匹配，请先安装对应 CUDA 版本的 PyTorch。默认安装包含发布脚本所需的训练、AirSim、真机和绘图依赖。

## 数据集发布计划

- ✅ **首版发布：** 共 4 个环境、1,786 个 episodes：Brushify、BrushifyCountryRoads、BrushifyUrban 和 BrushifyForestPack。
  - Train：1,067 个 episodes（59.7%）
  - Validation-Seen：319 个 episodes（17.9%）
  - Test-Unseen：400 个 episodes（22.4%）
  - 难度分布：Easy 917（51.3%）、Normal 627（35.1%）、Hard 242（13.5%）
- ✅ **仿真环境发布：** AirSim 环境与导航数据集分别提供下载。
- ⏳ **完整版本：** 计划扩展至全部 17 个环境、7,210 个 episodes。

## 真值轨迹回放

在线评估前必须打开与轨迹对应的 AirSim/Unreal 场景。将单独下载的仿真环境解压到 `simulator_environments/` 后，可用以下脚本启动默认 Urban 场景：

~~~powershell
cd VoLN-UAV
.\scripts\launch_simulator.cmd --scene BrushifyUrban --env-root simulator_environments
~~~

启动脚本会根据 `configs/airsim_scene_mapping_dataset_release.json` 定位场景程序，并等待 AirSim RPC 端口就绪。评估期间请保持仿真器运行；如果环境位于其他目录，通过 `--env-root` 指定。

下面两个命令运行 **Ground-Truth Trajectory Replay（真值轨迹回放）**。它直接使用数据集中记录的真值 waypoint，属于 reference oracle，仅用于验证 AirSim 坐标对齐、beacon/target 放置、episode 切换和指标记录。它不是学习式导航基线，不应作为参评方法写入基准对比表。脚本默认读取 `data/benchmark/episodes.jsonl` 中已发布的 `BrushifyUrban` 训练轨迹；可通过 `EPISODES_FILE` 或 `SCENE` 覆盖，通过 `EVAL_MODE` 选择执行模式。

<details open>
<summary><strong>真值轨迹回放——正常速度</strong></summary>

~~~powershell
cd VoLN-UAV

$env:BASELINE="reference"
$env:TRIALS="10"
$env:EVAL_MODE="normal"
$env:EPISODES_FILE="episodes.jsonl"
$env:SCENE="BrushifyUrban"

.\scripts\run_online_baseline.cmd `
  --episode-index 0 `
  --episode-stride 1 `
  --reference-stride 1 `
  --work-dir runs/reference_test_10_normal
~~~

该模式先将无人机瞬移至 episode 的精确起点、清除残余运动并进入悬停，再使用 AirSim `move_to_position` 指令沿轨迹正常运动。路线提示仅使用方向图标资产，不使用文字标签 beacon；到达最后一个 waypoint 后，无人机会制动至零速度并持续悬停。

</details>

<details>
<summary><strong>真值轨迹回放——快速诊断</strong></summary>

~~~powershell
cd VoLN-UAV

$env:BASELINE="reference"
$env:TRIALS="10"
$env:EVAL_MODE="fast"
$env:EPISODES_FILE="episodes.jsonl"
$env:SCENE="BrushifyUrban"

.\scripts\run_online_baseline.cmd `
  --episode-index 0 `
  --episode-stride 1 `
  --reference-stride 1 `
  --work-dir runs/reference_test_10_fast
~~~

该模式使用 `setVehiclePose` 瞬移、仅位姿复位、零等待时间，并将单次最大瞬移距离设为 10 m。

</details>

使用 <code>scripts\report_metrics.cmd</code> 汇总运行目录中的评估指标。

## 训练

运行完整的真实数据训练流程：

~~~bash
python scripts/run_dataset_release_pipeline.py --device cuda
~~~

恢复训练或调试时可选择运行部分阶段：

~~~bash
python scripts/run_dataset_release_pipeline.py --stages build train-adapter train-planner --device cuda
~~~

VoLN 基线使用各自独立的训练入口与 checkpoint。Seq2Seq-VG、CMA-VG 和 LAG-VG 的详细说明见[基线文档](docs/voln_adapted_baselines.md)。

运行已发布的 No-Align、No-LoRA 和 CLIP-Input 三组消融实验：

~~~bash
python scripts/run_ablation_experiments.py --stages train airsim --device cuda
~~~

`No-Align` 使用未经 CLIP 教师监督训练的维度适配器；`No-LoRA` 冻结 Vicuna 且不插入 LoRA 分支；`CLIP-Input` 将冻结的 CLIP ViT-B/16 图像特征直接输入规划器。

## 评估

AirSim 预检查与闭环评估：

~~~bash
python -m voln_uav.cli.eval_airsim --config configs/eval_airsim_dataset_release.yaml --preflight
python -m voln_uav.cli.eval_airsim --config configs/eval_airsim_dataset_release.yaml --device cuda
~~~

默认控制器为 `random`，无需 checkpoint，适合先检查评估链路。评估 VoLN-MLLM 时需要显式选择学习式策略：

~~~bash
python -m voln_uav.cli.eval_airsim \
  --config configs/eval_airsim_dataset_release.yaml \
  --controller policy \
  --device cuda
~~~

在 Validation-Seen 和 Test-Unseen 上运行已发布代码中的各个方法：

~~~bash
python scripts/run_benchmark_evaluation.py \
  --methods random seq2seq_vg cma lag voln_mllm \
  --splits validation_seen test_unseen \
  --device cuda
~~~

评估入口会在运行前检查完整数据划分。对部分发布数据进行指定场景诊断时，可运行：

~~~bash
python -m voln_uav.cli.eval_airsim \
  --config configs/eval_airsim_dataset_release.yaml \
  --split test_unseen \
  --scenes Campus Park Tunnel Ruins \
  --allow-partial-diagnostic \
  --device cuda
~~~

每次运行都会生成 `scene_coverage.json`。使用 `--strict-scenes` 可以在请求的场景缺失时直接终止。

## 早期 arXiv 版本的结果与一致性检查

`configs/experiment_results.yaml` 保存 arXiv 预印本中的实验数据。闭环运行日志与该表格分开对比，并汇总到 `run_coverage.json`。

仓库中的实验结果不仅包含 YAML，还包括规范化 JSON、长表与宽表 CSV、Markdown 表格、PNG/PDF 图表、运行覆盖率以及逐指标对比文件：

~~~text
results/experiments/
  experiment_results.json
  experiment_results.md
  experiment_results_long.csv
  run_coverage.json
  intermediate/
    README.md
    main_results_wide.csv
    ablation_results.csv
    run_comparison.csv
    result_manifest.json
  figures/
    test_unseen_sr.{png,pdf}
    test_unseen_ndtw.{png,pdf}
~~~

导出实验表格与图表：

~~~bash
python scripts/compile_experiment_results.py \
  --results configs/experiment_results.yaml \
  --output-dir results/experiments
~~~

对比已有闭环运行结果和预印本表格：

~~~bash
python scripts/compile_experiment_results.py \
  --results configs/experiment_results.yaml \
  --output-dir results/experiments \
  --runs-root runs \
  --backend airsim
~~~

缺失的运行目录会在 `run_coverage.json` 中标记为 `skipped_missing`。发布验证时可使用 `--strict-runs`，要求所有方法与数据划分的运行结果完整存在。

## 仓库结构

~~~text
src/voln_uav/
  benchmark/      基准构建、视觉目标与 beacon 增强
  data/           数据集加载与发布打包
  models/         DINO–CLIP 适配器、语义库、规划器与 LoRA 模块
  training/       适配器/规划器训练与 DAgger 风格数据收集
  evaluation/     离线与在线评估指标
  simulators/     路径回放与 AirSim 接口
  cli/            命令行入口
configs/          数据、训练与评估配置
scripts/          可复现训练与评估脚本
airsim_plugin/    Unreal/AirSim 场景工具
docs/             项目主页、演示与基线文档
~~~

## 引用

如果本工作对你有所帮助，欢迎引用我们的论文：

~~~bibtex
@inproceedings{lou2027voln,
  title     = {{VoLN}: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method},
  author    = {Lou, Jiabin and Wang, Haopeng and Wang, Yuanshuai and Liu, Xinyu and Lv, Xuxin and Guo, Yuxin and Huang, Lei and Shi, Rongye and Wu, Wenjun},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=zExAi2JK6f}
}
~~~

## 致谢

感谢 TravelUAV 和 AirVLN 作者开源代码，为无人机导航研究提供了有价值的工程参考。
