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

下方训练和评测命令对应[早期 arXiv 版本](https://arxiv.org/abs/2607.21400)。该版本使用学习到的停止信号，评测协议和录用稿不同。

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
