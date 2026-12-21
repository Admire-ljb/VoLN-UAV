<p><a href="./README_CN.md">中文</a> · <strong>English</strong></p>

<div align="center">

# [ICLR 2027] VoLN: Vision-Only Long-Horizon Navigation—Paradigm, Benchmark, and Method

<p align="center">
  <a href="https://admire-ljb.github.io/VoLN-UAV/"><img src="docs/assets/iclr2027/project.svg" alt="Project Page" height="30"></a>
  <a href="https://openreview.net/pdf?id=zExAi2JK6f"><img src="docs/assets/iclr2027/paper.svg" alt="Paper" height="30"></a>
</p>
<p align="center">
  <a href="https://openreview.net/forum?id=zExAi2JK6f">OpenReview</a>  &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2607.21400">arXiv</a>  &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/Louj/VoLN-UAV-dataset">Dataset</a>  &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/Louj/VoLN-UAV-ENV">Simulator Environments</a>
</p>

</div>

## Abstract

Vision-and-Language Navigation (VLN) provides route-level guidance through language instructions, but preparing such instructions typically requires prior knowledge of the environment and intended route. Image-goal navigation specifies destinations without route descriptions; however, in long-range outdoor UAV navigation, the target may remain outside the current field of view for much of the flight. Agents must therefore make successive navigation decisions without explicit route instructions or direct visual access to the destination. This motivates acquiring guidance from visual cues encountered along the way.

We propose Vision-Only Long-Horizon Navigation (VoLN), a paradigm that retains image-based goal specification while requiring agents to discover, interpret, and integrate scene-embedded semantic beacons for long-horizon navigation. We instantiate VoLN through VoLN-UAV, a benchmark comprising 7,210 episodes across 17 simulated environments, with continuous 3D navigation, substantial viewpoint variation, and held-out environment evaluation. Active beacons provide local route guidance, while passive beacons introduce competing cues.

We further present VoLN-MLLM, a reference method that separates waypoint planning from visual target confirmation. Visual–semantic alignment supports a Vicuna-based planner that predicts 3D waypoints from recent observations, retrieved concepts, and body-frame motion states. A separate target-confirmation branch uses target regions extracted from goal images as visual prompts to terminate the episode upon target detection.

On Test-Unseen, VoLN-MLLM achieves success rates of 16.4%, 14.1%, and 11.5% on Easy, Normal, and Hard episodes, respectively. These results highlight the remaining challenges in effectively integrating observation history and achieving reliable long-horizon navigation. Code is available at [https://github.com/Admire-ljb/VoLN-UAV](https://github.com/Admire-ljb/VoLN-UAV).

## Visual Demonstrations

<table>
  <tr>
    <th width="50%">Simulation — First-Person View</th>
    <th width="50%">Physical Flight — First-Person View</th>
  </tr>
  <tr>
    <td><img src="assets/readme/demos/simulation_demo.gif" alt="VoLN first-person simulation demonstration" width="100%"></td>
    <td><img src="assets/readme/demos/physical_flight_demo.gif" alt="VoLN first-person physical-flight demonstration" width="100%"></td>
  </tr>
</table>

## Code release and reproduction

The training and evaluation commands below cover the [earlier arXiv release](https://arxiv.org/abs/2607.21400), which uses a learned stop signal and a different evaluation protocol.

The repository covers:

- VoLN-MLLM adapter and planner training;
- VoLN-adapted Seq2Seq-VG, CMA-VG, and LAG-VG baselines;
- AirSim closed-loop benchmark evaluation;
- the No-Align, No-LoRA, and CLIP-Input ablations;
- metric reporting for NE, SR, OSR, nDTW, SPL, CT, and EER.

The [navigation dataset](https://huggingface.co/datasets/Louj/VoLN-UAV-dataset) and [simulator environments](https://huggingface.co/datasets/Louj/VoLN-UAV-ENV) are released separately and are not duplicated in this repository.

## VoLN-UAV benchmark

### Dataset splits

VoLN-UAV contains **7,210 episodes**. Validation-Seen contains disjoint
trajectories from five environments represented in the training pool, while
Test-Unseen contains five held-out environments:

| Split | Episodes | Ratio | Evaluation name |
|---|---:|---:|---|
| Train | 5,047 | 70% | Train |
| Validation-Seen | 1,082 | 15% | Validation-Seen |
| Test-Unseen | 1,081 | 15% | Test-Unseen |

Difficulty is defined by reference path length:

- **Easy:** less than 300 m
- **Normal:** 300 m to under 450 m
- **Hard:** at least 450 m

### ICLR 2027 method and evaluation

1. **Visual–semantic alignment.** An adapter maps frozen DINOv3 features into CLIP image space. Each observation retrieves the closest of 64 descriptors by cosine similarity.
2. **Waypoint planning.** A LoRA-adapted Vicuna-7B-v1.5 planner combines the last eight observations, semantic cues and body-frame motion states to predict eight 3D waypoints.
3. **Target confirmation.** A frozen YOLOE detector extracts visual prompts from the three goal views and checks onboard images every two seconds. A confirmed detection interrupts waypoint execution and ends the episode.

Each episode allows up to 128 planning decisions. All methods use the same target-confirmation procedure. Success requires correct confirmation and termination within 40 m of the target center before the budget runs out.

### Earlier release configuration index

| Experiment | Configuration or launcher |
|---|---|
| Adapter training | `configs/train_adapter_dataset_release.yaml` |
| Planner training | `configs/train_planner_dataset_release.yaml` |
| AirSim evaluation | `configs/eval_airsim_dataset_release.yaml` |
| Ablation experiments | `scripts/run_ablation_experiments.py` |
| Benchmark evaluation suite | `scripts/run_benchmark_evaluation.py` |
| Benchmark protocol audit | `scripts/validate_benchmark_protocol.py` |
| Experiment tables and figures | `scripts/compile_experiment_results.py` |
| Seq2Seq-VG / CMA-VG / LAG-VG | [Baseline documentation](docs/voln_adapted_baselines.md) |

## Installation

~~~bash
conda create -n voln-uav python=3.10 -y
conda activate voln-uav
pip install -e .
~~~

Install the CUDA-specific PyTorch build first if the default wheel does not match your system. The default package installation includes the training, AirSim, real-world, and plotting dependencies used by the released scripts.

### Ubuntu quick start

~~~bash
chmod +x scripts/*.sh
DEVICE=cuda ./scripts/train_planner.sh
DEVICE=cuda ./scripts/eval_offline.sh
~~~

For online evaluation, start a Linux Unreal/AirSim build and run the same
baseline wrapper:

~~~bash
./scripts/launch_simulator.sh --scene BrushifyUrban --executable /path/to/VolnEnv.sh
BASELINE=reference TRIALS=10 EVAL_MODE=normal \
  ./scripts/run_online_baseline.sh --work-dir runs/reference_test_10_normal
~~~

To use AirSim on another machine, additionally set `AIRSIM_IP` and
`AIRSIM_PORT`.

## Dataset Release Plan

- ✅ **Initial release:** 1,786 episodes across four environments: Brushify,
  BrushifyCountryRoads, BrushifyUrban, and BrushifyForestPack.
  - Train: 1,067 episodes (59.7%)
  - Validation-Seen: 319 episodes (17.9%)
  - Test-Unseen: 400 episodes (22.4%)
  - Difficulty: 917 Easy (51.3%), 627 Normal (35.1%), and 242 Hard (13.5%)
- ✅ **Simulator release:** AirSim environments are available separately from
  the navigation dataset.
- ⏳ **Full release:** expand the public benchmark to all 7,210 episodes across
  17 environments.

## Ground-Truth Trajectory Replay

Online evaluation requires the matching AirSim/Unreal scene to be running. After extracting the separately downloaded simulator package into `simulator_environments/`, launch the default Urban scene with:

~~~powershell
cd VoLN-UAV
.\scripts\launch_simulator.cmd --scene BrushifyUrban --env-root simulator_environments
~~~

The launcher resolves the scene executable from `configs/airsim_scene_mapping_dataset_release.json` and waits until the AirSim RPC port is ready. Keep the simulator open while evaluation is running. Use `--env-root` when the simulator package is stored elsewhere.

The following commands run **Ground-Truth Trajectory Replay** (a reference oracle) using the recorded ground-truth waypoint sequence. This diagnostic validates AirSim coordinate alignment, beacon/target placement, episode transitions, and metric logging. It is not a learned navigation baseline and should not be included as a competing method in benchmark tables. The wrapper reads `data/benchmark/episodes.jsonl` and selects the released `BrushifyUrban` training trajectories by default; set `EPISODES_FILE` or `SCENE` to override either choice. Select the execution mode with `EVAL_MODE`.

For online evaluation, active beacons are placed from the reference-route
motion using the original fixed-count selector. The release configuration uses
three active beacons, with deterministic candidate sampling, spacing checks,
and route-based fallback positions. The target is placed separately and is not
counted as an active beacon.

<details open>
<summary><strong>Ground-truth trajectory replay — normal speed</strong></summary>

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

This mode teleports the vehicle to the exact episode start, clears residual motion, enters hover, and then follows the route with AirSim `move_to_position` commands. Route cues use direction-icon assets rather than text-label beacons. After the final waypoint, the vehicle brakes to zero velocity and remains hovering.

</details>

<details>
<summary><strong>Ground-truth trajectory replay — fast diagnostic</strong></summary>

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

This mode uses `setVehiclePose` teleportation, pose-only reset, zero settling time, and a 10 m maximum teleport step.

</details>

Use `scripts\report_metrics.cmd` on Windows or
`./scripts/report_metrics.sh RUN_DIR` on Ubuntu to summarize a run directory.

## Training

Run the complete real-data pipeline:

~~~bash
python scripts/run_dataset_release_pipeline.py --device cuda
~~~

Run selected stages when resuming or debugging:

~~~bash
python scripts/run_dataset_release_pipeline.py --stages build train-adapter train-planner --device cuda
~~~

The VoLN-adapted baselines have separate training entry points and checkpoints. See [baseline documentation](docs/voln_adapted_baselines.md) for Seq2Seq-VG, CMA-VG, and LAG-VG.

Run the three released ablations (`No-Align`, `No-LoRA`, and `CLIP-Input`) with their independent checkpoints:

~~~bash
python scripts/run_ablation_experiments.py --stages train airsim --device cuda
~~~

`No-Align` saves an untrained dimensional adapter without CLIP-teacher supervision, `No-LoRA` freezes Vicuna without inserting LoRA branches, and `CLIP-Input` feeds frozen CLIP ViT-B/16 image features directly to the planner.

## Evaluation

AirSim preflight and closed-loop evaluation:

~~~bash
python -m voln_uav.cli.eval_airsim --config configs/eval_airsim_dataset_release.yaml --preflight
python -m voln_uav.cli.eval_airsim --config configs/eval_airsim_dataset_release.yaml --device cuda
~~~

For a one-episode AirSim health check, run `scripts/run_airsim_eval_smoke.cmd` on Windows or `bash scripts/run_airsim_eval_smoke.sh` on Ubuntu.

The default evaluation controller is the checkpoint-free `random` baseline. To evaluate VoLN-MLLM, select the learned policy explicitly:

~~~bash
python -m voln_uav.cli.eval_airsim \
  --config configs/eval_airsim_dataset_release.yaml \
  --controller policy \
  --device cuda
~~~

Run the released methods on Validation-Seen and Test-Unseen:

~~~bash
python scripts/run_benchmark_evaluation.py \
  --methods random seq2seq_vg cma lag voln_mllm \
  --splits validation_seen test_unseen \
  --device cuda
~~~

The evaluation launcher verifies the complete split before evaluation. For a
selected-scene diagnostic on a partial release, run:

~~~bash
python -m voln_uav.cli.eval_airsim \
  --config configs/eval_airsim_dataset_release.yaml \
  --split test_unseen \
  --scenes Campus Park Tunnel Ruins \
  --allow-partial-diagnostic \
  --device cuda
~~~

Each run writes `scene_coverage.json`. Add `--strict-scenes` to reject a missing
requested scene.

## Earlier arXiv results and consistency checks

`configs/experiment_results.yaml` is the machine-readable source for the numbers
reported in the arXiv preprint. Generated closed-loop logs are compared with this table
and summarized separately in `run_coverage.json`.

The committed result package is not limited to YAML. It includes normalized
JSON, long-form and wide-form CSV files, rendered Markdown tables, PNG/PDF
figures, run coverage, and per-metric comparison intermediates:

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

Export the experiment tables and plots:

~~~bash
python scripts/compile_experiment_results.py \
  --results configs/experiment_results.yaml \
  --output-dir results/experiments
~~~

Compare available closed-loop runs against the reported table:

~~~bash
python scripts/compile_experiment_results.py \
  --results configs/experiment_results.yaml \
  --output-dir results/experiments \
  --runs-root runs \
  --backend airsim
~~~

Missing run directories are listed as `skipped_missing` in
`run_coverage.json`. Use `--strict-runs` for release verification that must
include every method and split.

## Repository Structure

~~~text
src/voln_uav/
  benchmark/      Benchmark construction, visual goals, and beacon augmentation
  data/           Dataset loaders and release packaging
  models/         DINO–CLIP adapter, semantic bank, planners, and LoRA modules
  training/       Adapter/planner training and DAgger-style collection
  evaluation/     Offline and online metrics
  simulators/     Route replay and AirSim interfaces
  cli/            Command-line entry points
configs/          Dataset, training, and evaluation configurations
scripts/          Reproducible training and evaluation launchers
airsim_plugin/    Unreal/AirSim scene utilities
docs/             Project page, demonstrations, and baseline documentation
~~~

## Citation

If you find this work helpful, please consider citing our paper:

~~~bibtex
@inproceedings{lou2027voln,
  title     = {{VoLN}: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method},
  author    = {Lou, Jiabin and Wang, Haopeng and Wang, Yuanshuai and Liu, Xinyu and Lv, Xuxin and Guo, Yuxin and Huang, Lei and Shi, Rongye and Wu, Wenjun},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=zExAi2JK6f}
}
~~~

## Acknowledgement

We thank the authors of TravelUAV and AirVLN for releasing their codebases and providing useful engineering references for UAV navigation research.
