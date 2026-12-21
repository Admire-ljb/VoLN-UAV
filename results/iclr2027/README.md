# VoLN at ICLR 2027

[Paper](https://openreview.net/pdf?id=zExAi2JK6f) · [Project page](https://admire-ljb.github.io/VoLN-UAV/#results)

These tables reproduce the values reported in the accepted manuscript. Each trained checkpoint was evaluated with five runtime seeds (7, 17, 27, 37, 47). Every episode has equal weight within each run. Success requires correct visual confirmation and termination within 40 m of the target center before the planning budget runs out.

| Source | CSV | Contents |
|---|---|---|
| Table 1 | [Navigation](navigation.csv) | Validation-Seen and Test-Unseen, six methods, three difficulty levels |
| Table 2 | [Ablations](ablations.csv) | Full model and five variants on Test-Unseen |
| Table 3 | [Beacon configurations](beacons.csv) | Paired episodes and runtime seeds with the same checkpoint |
| Table 8 | [Runtime](runtime.csv) | Decision latency, timeouts, invalid outputs and their overlap |
| Table 9 | [Repeated runs](repeated-runs.csv) | Successful episodes per run, mean SR and sample standard deviation |
| Section 6.2 | [Failures](failures.csv) | Share of the 4,595 failed executions across five runs |

**Units.** NE is navigation error in meters. CT is cycle time in seconds. SR, OSR, nDTW, SPL and EER are percentages. OSR counts entry into the goal region regardless of termination. EER counts a planning decision once if it exceeds two seconds, produces an invalid output, or both.

**Repeated runs.** The environment and difficulty rows group the same 1,081 episodes in two ways. Each run uses a fixed checkpoint and layout. The SR standard deviation is in percentage points. The tables preserve the paper’s rounding and report aggregate results only.
