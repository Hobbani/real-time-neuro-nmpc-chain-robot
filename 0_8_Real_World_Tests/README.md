# Horizon XIX field recordings

The three campaigns use the same controller codes. `ctrl3` denotes Terminal-NMPC, `ctrl4` Nested-NMPC and `ctrl5` the Nested-trained neural student. A few March paths use the older name `TubeNMPC` for mode 3. Directory indices start at zero, so `sc0` is Scenario 1 in the paper. All positions are in metres.

| Campaign | Data | Design and purpose |
| --- | --- | --- |
| 1 · 28 March | [12 bags](2026-03-28) · [metrics](Real-World_AllScenarios_Metrics.csv) | One run per controller on Scenarios 1–4. These are the single runs in §4.3, Figure 15 and Table 10. |
| 2 · 29 November | [60 runs](2026-11-29/runs.csv) · [summary](Sec44_2026-11-29/Sec44_summary.csv) | Five repeats per controller on Scenarios 1–4. The neural controller used saturation and the waypoint stop. These runs supply the field states for Figure 4 and the baseline in §§4.4–4.5. |
| 3 · 5 December | [90 runs](2026-12-05/runs.csv) · [summary](Sec44_2026-12-05/Sec44_summary.csv) | Six repeats per controller on Scenarios 1–5. The neural controller used the waypoint segmenter, heading monitor and sliding-mode fallback. Figures 16–17 and 19 and Tables 11–12 and 16 use this campaign. |

Each `runs.csv` indexes the original bag directories and gives the paper scenario number, controller mode, repeat, session, within-session repeat, recorder status and SHA-256 digest of the `.db3` file. The bag name ends with the start date and time. The manifests preserve session assignments from the recording logs with portable bag names. December consisted of two sessions of three repeats each, with a battery recharge in between. The analysis numbers repeats chronologically within each scenario and controller across the two sessions. In each block the robot drove Scenarios 1 through 5 in order, with Terminal, Nested and Neuro in that order per scenario.

### Routes and measurements

The robot started at (0, 0). The table lists successive targets after the start. Repeated copies of the final stop in the firmware are collapsed.

| Scenario | Waypoints (x, y) |
| --- | --- |
| 1 | (8, 1), (7, 4), (−3, 5), (−6, 1), (−4, −4), (0, 0) |
| 2 | (7, 3), (0, 3), (7, 0), (0, 0) |
| 3 | (4, 2), (8, −1), (12, 3), (16, 0), (12, −4), (6, −2), (0, 0) |
| 4 | (10, 6), (22, 8), (28, −2), (18, −10), (4, −12), (−8, −4), (0, 0) |
| 5 | (27, 2), (22, 7), (0, −6), (−6, 0), (4, 7), (25, 7), (0, 0) |

Only Scenario 5 contains legs longer than 20 m. Four such legs, ranging from 21.0 to 27.1 m, each led to one intermediate target for Neuro-NMPC. The longest distance to an active network target in that scenario was 13.8 m.

The sampling period was 0.1 s, the waypoint radius 0.3 m and the dwell time 10 s. The robot drove autonomously on flat grass. Positions come from the onboard EKF and reflect the chain odometry. There was no external position reference. Slip that the odometry misses is therefore absent from the reported errors.

### Reproduce the results

Run the following from the repository root with the [Python dependencies](../requirements.txt) installed. The verification reads the original bags in read-only mode. The two replay scripts regenerate the CSV inputs to Figure 16.

```sh
python 0_8_Real_World_Tests/verify_campaigns.py
python 0_8_Real_World_Tests/wp08_field_replay.py
python 0_11_Supervision/wp09_field.py
```

For MATLAB R2024b with ROS Toolbox, start in this directory. The first call processes Campaign 1. Each of the next two functions accepts either date and defaults to December. The full run reads every repeated bag twice because the timing and teacher analyses synchronize different topic sets.

```matlab
Auto_Nav_Mode_Analysis_Neuro_All_Scenarios
for day = ["2026-11-29", "2026-12-05"]
    Auto_Nav_Repeat_Campaign_Sec44(day)
    Auto_Nav_Teacher_Preservation_WP03(day)
end
Check_Field_Fallback
Plot_Field_Fallback_WP08
```

The functions reuse synchronized MAT files in the respective `Sec44_<date>/cache` and `WP03_<date>/cache` directories. Remove the corresponding generated cache before changing the bag data or synchronization settings. Keep the November WP03 cache for the [generalisation analyses](../0_9_Generalisation). Figure 16 can also be plotted directly from the supplied CSVs.

### Tracking and timing

[November per-run data](Sec44_2026-11-29/Sec44_per_run.csv) · [December per-run data](Sec44_2026-12-05/Sec44_per_run.csv) · [November timing](Sec44_2026-11-29/Sec44_runtime_pooled.csv) · [December timing](Sec44_2026-12-05/Sec44_runtime_pooled.csv)

- Each run contributes one observation to the mean and sample standard deviation in Table 11. Trajectory R² and RMSE compare the position with the waypoint reference over autonomous operation. Cross-track error measures distance to the straight segment from the previous to the active base waypoint while driving. Completion time ends on first entry into the final acceptance circle.
- Table 12 pools individual controller evaluations. At each `/ctrl_runtime` timestamp, hold the most recent `/do_auto_nav` and `/goal_reached` states. Keep automatic operation outside dwell and discard zero boundary timings. The two solvers use `/ctrl_runtime` directly. In December, Neuro-NMPC adds the nearest `/segmenter_runtime` and `/fallback_runtime` measurements to each network evaluation before computing percentiles.
- Timers exclude state estimation, waypoint management and ROS communication. The separate [neuron-count benchmark](../0_5_Runtime_Analysis) measures isolated inference. Its times are in seconds. The field timing tables use milliseconds.

| December controller | Timed steps | Mean (ms) | P99 (ms) | Maximum (ms) | Above 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Terminal | 52,656 | 0.507 | 1.63 | 8.83 | 0 |
| Nested | 52,017 | 15.46 | 33.13 | 40.76 | 0 |
| Neuro including supervision | 55,596 | 0.0141 | 0.0198 | 1.96 | 0 |

The [three component means](Sec44_2026-12-05/Sec44_runtime_parts.csv) are 9.56 µs for the network, 1.16 µs for segmentation and 3.40 µs for the monitor and fallback. Mean Nested/Neuro evaluation time is about 1,095 to 1.

### Supervisor and command replay

![Executed fallback in December, offline monitor in November, input coverage and the segmented fifth route](Field_WP08_2026-12-05/Fig_Field_Fallback_WP08.png)

| Scenario | November offline rejection | December executed fallback, mean ± SD | November Neuro cross-track RMS | December Neuro cross-track RMS |
| --- | ---: | ---: | ---: | ---: |
| 1 | 28.20% | 29.3 ± 0.6% | 0.084 m | 0.119 m |
| 2 | 26.67% | 29.3 ± 0.5% | 0.127 m | 0.109 m |
| 3 | 61.80% | 27.7 ± 0.5% | 0.215 m | 0.088 m |
| 4 | 25.91% | 14.9 ± 0.2% | 0.299 m | 0.106 m |
| 5 | — | 11.5 ± 0.2% | — | 0.129 m |

The [November monitor replay](monitor_replay.csv) estimates the commands the monitor would reject. The fallback was absent from that firmware. The [December analysis](../0_11_Supervision/field_supervision.csv) uses the recorded `/smc_fallback_active` flag on Neuro-NMPC runs. The campaigns took place on different days, so their comparison cannot isolate the effect of the supervisor.

Figure 16 uses the [55,759 network-output samples](../0_11_Supervision/WP09_field_steps.csv) during autonomous motion outside the goal circles. It aligns signals to `/v_left_nn_raw` by nearest timestamp and checks distance to `/wp_segmenter_x` and `/wp_segmenter_y`. This yields a different sample set from the 55,596 positive timed steps used for [timing-aligned fallback statistics](Sec44_2026-12-05/Sec44_fallback.csv). An input is covered when at least ten training samples lie within ±0.5 m, ±0.05 rad and ±0.025 m/s on each chain. This leaves 32.5% of the field inputs uncovered.

The [November](WP03_2026-11-29/WP03_HW_summary.csv) and [December](WP03_2026-12-05/WP03_HW_summary.csv) teacher analyses replay the deployed student on both teachers' recorded states. November uses a one-sample input lag. December uses the same cycle for the raw network output. The path comparison averages all run pairs, including 36 pairs per controller comparison in December. The supervised student turned more like Terminal-NMPC because the fallback handled the departures.

**Replay detail for §4.4.** The [sliding-mode replay](WP03_2026-12-05/fallback_replay.csv) uses the separate 0.1 s WP03 grid. It compares a flagged decision at sample k with the published controller setpoints at k + 1 and retains flagged transitions at dwell boundaries. On this grid, 49 of 549 episodes last one or two steps. The replay agrees within 0.01 m/s on both chains for 10,233 of 10,541 flagged samples (97.1%). The manuscript reports 96% of 10,538. The original filter for that count has not been recovered. The Figure 16 fractions above use the raw-message procedure.
