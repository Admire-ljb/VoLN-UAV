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

## ICLR 2027 results

**Test-Unseen.** VoLN-MLLM achieves **15.0%** success across 1,081 episodes in five held-out environments. Its lead over TravelUAV-VG grows from 5.5 percentage points on Easy routes to 8.4 on Hard routes.

![Test-Unseen success rate and nDTW for VoLN-MLLM and TravelUAV-VG by difficulty](docs/assets/iclr2027/test-unseen.svg)

**Table 1 · Test-Unseen.** Values in each cell follow **Easy / Normal / Hard** order. All methods use the same controller, visual target confirmation and 40 m goal region. Results are means over five runtime seeds.

| Method | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Random | 276.9 / 318.5 / 408.7 | 0.7 / 0.0 / 0.0 | 1.8 / 0.8 / 0.8 | 27.8 / 21.5 / 14.2 | 0.5 / 0.0 / 0.0 |
| Seq2Seq-VG | 215.4 / 263.7 / 323.8 | 1.8 / 0.8 / 0.0 | 5.9 / 3.1 / 1.5 | 27.4 / 20.2 / 13.8 | 1.3 / 0.5 / 0.0 |
| CMA-VG | 180.6 / 225.3 / 277.9 | 2.5 / 1.3 / 0.8 | 8.0 / 4.9 / 2.3 | 31.8 / 25.1 / 17.6 | 1.7 / 0.9 / 0.4 |
| LAG-VG | 127.2 / 165.4 / 216.3 | 3.7 / 2.1 / 0.8 | 7.8 / 4.6 / 2.3 | 26.9 / 19.4 / 13.6 | 2.4 / 1.2 / 0.5 |
| TravelUAV-VG | 102.0 / 146.8 / 202.0 | 10.9 / 7.7 / 3.1 | 13.2 / 9.8 / 4.6 | 48.7 / 32.6 / 15.9 | 7.4 / 4.6 / 1.6 |
| **VoLN-MLLM** | **79.6 / 101.8 / 138.2** | **16.4 / 14.1 / 11.5** | **18.5 / 15.9 / 13.1** | **55.4 / 46.1 / 37.2** | **12.1 / 9.9 / 7.1** |

Navigation error (NE) measures the final distance to the target center. Success rate (SR) requires correct target confirmation and termination inside the goal region. Oracle success rate (OSR) counts any entry into the region. nDTW measures trajectory similarity and SPL weights success by path efficiency.

<details>
<summary><strong>Validation-Seen · Table 1</strong></summary>

1,082 held-out routes in five training environments. Values follow the same Easy / Normal / Hard order.

| Method | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Random | 274.2 / 315.6 / 406.3 | 1.1 / 0.0 / 0.0 | 2.1 / 1.0 / 0.8 | 27.5 / 19.1 / 11.4 | 0.7 / 0.0 / 0.0 |
| Seq2Seq-VG | 211.3 / 258.4 / 319.2 | 2.1 / 0.8 / 0.8 | 6.6 / 3.6 / 1.5 | 28.6 / 19.7 / 11.2 | 1.5 / 0.5 / 0.4 |
| CMA-VG | 175.8 / 219.3 / 270.6 | 3.0 / 1.5 / 0.8 | 9.1 / 5.4 / 2.3 | 33.1 / 24.0 / 15.3 | 2.0 / 1.0 / 0.4 |
| LAG-VG | 123.1 / 161.2 / 212.4 | 4.6 / 2.3 / 0.8 | 9.4 / 5.7 / 2.3 | 28.3 / 19.2 / 12.0 | 3.0 / 1.6 / 0.5 |
| TravelUAV-VG | 97.6 / 138.8 / 198.2 | 11.0 / 8.0 / 3.8 | 13.5 / 10.0 / 5.4 | 50.8 / 32.5 / 13.7 | 8.2 / 5.2 / 2.1 |
| **VoLN-MLLM** | **74.8 / 95.3 / 130.7** | **18.1 / 15.7 / 13.1** | **19.7 / 17.5 / 14.6** | **56.9 / 47.1 / 36.8** | **13.6 / 10.8 / 8.5** |

</details>

<details>
<summary><strong>Model ablations · Table 2</strong></summary>

All variants share the same visual target confirmation on Test-Unseen. Using only the current observation reduces cycle time from 1.25 to 1.05 s and lowers success from 15.0% to 7.8%.

| Variant | CT (s) ↓ | EER (%) ↓ | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VoLN-MLLM** | **1.25** | **0.5** | **94.6** | **15.0** | **16.9** | **49.9** | **10.7** |
| No-Align | 1.22 | 0.9 | 138.4 | 6.5 | 10.4 | 32.3 | 3.4 |
| No-LoRA | 1.35 | 5.3 | 152.5 | 7.2 | 11.3 | 29.7 | 3.6 |
| CLIP-Input | 1.87 | 1.2 | 121.6 | 10.0 | 13.0 | 39.8 | 6.1 |
| Current-only | 1.05 | 0.9 | 134.8 | 7.8 | 10.2 | 43.8 | 5.3 |
| No-Semantic | 1.40 | 1.1 | 128.9 | 8.7 | 12.7 | 35.5 | 5.0 |

</details>

<details>
<summary><strong>Beacon configurations · Table 3</strong></summary>

The same checkpoint runs on 1,081 paired Test-Unseen episodes with five matched seeds. Masking the first active beacon reduces success to 8.5%. Removing passive beacons raises it to 16.1%.

| Configuration | NE (m) ↓ | SR (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | SPL (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Standard** | **94.6** | **15.0** | **16.9** | **49.9** | **10.7** |
| Left-only | 98.2 | 14.2 | 16.1 | 48.7 | 10.0 |
| No-Passive | 91.8 | 16.1 | 18.0 | 51.2 | 11.4 |
| One-Active-Masked | 126.6 | 8.5 | 9.7 | 39.6 | 5.9 |

</details>

<details>
<summary><strong>Runtime and execution errors · Table 8</strong></summary>

Cycle time (CT) runs from prepared input to controller-ready output. The execution error rate (EER) counts decisions exceeding two seconds or producing invalid output, with overlapping errors counted once.

| Variant | CT (s) ↓ | Timeout (%) | Invalid (%) | Both (%) | EER (%) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full** | **1.25** | **0.20** | **0.40** | **0.10** | **0.5** |
| No-Align | 1.22 | 0.27 | 0.78 | 0.13 | 0.9 |
| No-LoRA | 1.35 | 0.73 | 4.89 | 0.29 | 5.3 |
| CLIP-Input | 1.87 | 1.08 | 0.31 | 0.16 | 1.2 |
| Current-only | 1.05 | 0.20 | 0.80 | 0.10 | 0.9 |
| No-Semantic | 1.40 | 0.32 | 0.87 | 0.11 | 1.1 |

</details>

<details>
<summary><strong>Success across five runs · Table 9</strong></summary>

Environment and difficulty are two groupings of the same Test-Unseen episodes. SR is the mean over five runs, with the sample standard deviation in percentage points.

| Subset | Episodes | Successes in runs 1–5 | SR (%) ± SD |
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
<summary><strong>Failure analysis · Section 6.2</strong></summary>

VoLN-MLLM completed 810 of 5,405 Test-Unseen executions successfully. The percentages below use the 4,595 failures as the denominator.

| Failure category | Share (%) |
| :--- | ---: |
| Budget exhausted before goal-region entry | 85.81 |
| Collision | 7.12 |
| Premature target-triggered termination | 2.46 |
| Goal-region entry without successful termination | 2.24 |
| Other execution errors | 2.37 |

</details>

[Download the six result tables (CSV)](results/iclr2027/) · [View the project page](https://admire-ljb.github.io/VoLN-UAV/#results)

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

The results above come from the accepted ICLR 2027 paper. The training and evaluation commands below cover the [earlier arXiv release](https://arxiv.org/abs/2607.21400), which uses a learned stop signal and a different evaluation protocol.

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
