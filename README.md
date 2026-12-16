# Real-time Neuro-NMPC for a tracked mobile robot

Reproducibility package for the revised *Robotica* submission **Learning Nested Nonlinear Model Predictive Controller Policies: A Real-Time Neuro-Controller for Mobile Robots** by Hamza Hobbani, Fernando Perez-Peña and Karsten Schmidt.

The experiments compare a Terminal-NMPC controller, a Nested-NMPC teacher and a neural network trained to imitate that teacher on the Horizon XIX robot. The network predicts left and right chain commands. The study measures how closely it reproduces the teacher's commands, how it follows waypoints and how much time the control law takes on a Raspberry Pi 4.

## Field experiments

The [field guide](0_8_Real_World_Tests/README.md) connects the recordings to Figures 4, 15–17 and 19 and Tables 10–12 and 16. The two repeated campaigns add 150 ROS 2 bags, about 1 GB before Git compression. Each bag includes its SQLite database and ROS 2 metadata.

| Campaign | Date | Scenarios × controllers × repeats | Neuro-NMPC configuration |
| --- | --- | --- | --- |
| [1](0_8_Real_World_Tests/2026-03-28) | 28 March 2026 | 4 × 3 × 1 = 12 | Network with command saturation and waypoint stop |
| [2](0_8_Real_World_Tests/2026-11-29/runs.csv) | 29 November 2026 | 4 × 3 × 5 = 60 | Same firmware as Campaign 1. The monitor is evaluated offline. |
| [3](0_8_Real_World_Tests/2026-12-05/runs.csv) | 5 December 2026 | 5 × 3 × 6 = 90 | Waypoint segmentation, heading monitor and sliding-mode fallback active |

In Campaign 3 the mean evaluation time fell from 15.46 ms for Nested-NMPC to 0.0141 ms for supervised Neuro-NMPC. The student completed each route more slowly than its teacher. It stayed closer to the straight segments between waypoints in four of five scenarios. [Tracking results](0_8_Real_World_Tests/Sec44_2026-12-05/Sec44_summary.csv) · [Pooled timing](0_8_Real_World_Tests/Sec44_2026-12-05/Sec44_runtime_pooled.csv) · [Timing by component](0_8_Real_World_Tests/Sec44_2026-12-05/Sec44_runtime_parts.csv)

![Controller evaluation times and cross-track RMS error in the 90 runs of Campaign 3](0_8_Real_World_Tests/Sec44_2026-12-05/Fig_Sec44_Repeatability_Runtime.png)

## Verify a checkout

From the repository root, use Python 3.10 or later in an environment with NumPy and SciPy. The first check needs only NumPy. It reads the recordings directly with Python's SQLite module, validates the SHA-256 digests, trial assignments and message counts, then compares per-run and pooled controller timings with the archived CSVs. It requires no ROS installation, MATLAB licence or robot.

```sh
python -m pip install -r requirements.txt
python 0_8_Real_World_Tests/verify_campaigns.py
```

Expect 60 verified recordings for November and 90 for December. The following commands reproduce the supervisor analyses. The last two write the data for Figure 16.

```sh
python 0_11_Supervision/wp08_stats.py
python 0_11_Supervision/wp09_ood.py
python 0_8_Real_World_Tests/wp08_field_replay.py
python 0_11_Supervision/wp09_field.py
```

## Reproduce the paper

The MATLAB analyses use R2024b. Run each entry point from its own directory. Start a fresh MATLAB session when switching between Simulink experiments because the two stability models and several network functions share names. Avoid adding the entire tree to the MATLAB path. Some scripts overwrite saved results. Use a separate checkout for retraining if you want to retain the supplied checkpoints.

| Manuscript | Directory and entry point | Result |
| --- | --- | --- |
| §3.2, Figure 2 | [Nested measurements](0_1_Measurements_Nested) and [Terminal measurements](0_2_Measurements_Terminal) · `Get_ROS2_Bags`, then `Prepare_XY_NN` | Teacher samples and normalization parameters |
| §3.3, Table 3 | Same two directories · `Train_NN_1L`, `Analyze_AIC_BIC`, `Train_NN_1L_Optim` | Architecture sweep, information criteria and optimizer comparison |
| Figure 3 | [Residual analysis](0_3_Residual_Analysis/Residual_Analysis.m) | Validation residuals of the sweep model |
| Figures 4 and 5, Table 4 | [Generalisation](0_9_Generalisation) · `WP06_Residuals_InfoCriteria`, `Figure4_Deployed_WP05`, `WP05_Split_Normalisation_Retrain` | Residual map, deployed model and split comparison. Generate the Campaign 2 teacher replay cache first. |
| §4.1, Figure 7 | [Runtime analysis](0_5_Runtime_Analysis/Analyze_NN_Runtime_Neurons.m) | [Isolated inference times](0_5_Runtime_Analysis/nn_runtime_neurons_summary.csv) in seconds, including P95 and P99 |
| §4.2, Figures 8–10, Tables 6–7 | [Nominal simulation](0_6_Simulation_Results/Run_Nominal_H6_WP10.m) | Three trajectories, saturation and wrapped heading differences at control horizon 6 |
| Figure 11, Table 8 | [Disturbances](0_7_Disturbance_Rejection) · `Neuro_NMPC_Disturbance` for saved signals or `Disturbance_Rejection_Neuro` to simulate | Responses to slip, velocity bias and yaw disturbance |
| Figures 12–13, Table 9 | [Supervision](0_11_Supervision) · `Run_Chain_Model_Neuro_NMPC_Stability`, `Run_Chain_Model_Neuro_NMPC_Stability_Fallback` | Extrapolation and the four segmentation/fallback combinations. `Plot_Fallback_Ablation_WP08` redraws Figure 13 from archived signals. |
| §§4.3–4.4, Figures 15–17, Tables 10–12 | [Field workflow](0_8_Real_World_Tests/README.md) | Single runs, repeated runs, monitor replay, executed fallback and closed-loop timing |
| §4.5, Figure 18, Tables 13–14 | [Teacher comparison](0_4_Stability_Terminal_Neuro) · `Combine_Figures`, `Run_Teacher_Student_Preservation_WP03` | Two teachers and their respective students in simulation. [Closed-loop metrics](0_4_Stability_Terminal_Neuro/WP03_sim/WP03_sim_closed_loop.csv) |
| Table 15 | [Matched students](0_9_Generalisation/Run_Teacher_Student_Matched_WP05.m) | [Matched simulation](0_9_Generalisation/WP05_sim_out/WP05_sim_closed_loop.csv) using the supplied matched networks and teacher traces |
| Figure 19, Table 16 | [Field replay](0_8_Real_World_Tests/Auto_Nav_Teacher_Preservation_WP03.m) | Command errors, turn metrics and pairwise path distances |
| §§3.5 and 4.5, Figure 20 | [Error propagation](0_10_Error_Propagation) · `Plot_Error_Propagation_WP07` for saved results or `Run_Error_Propagation_WP07` for a new simulation | [Segments paired by active goal](0_10_Error_Propagation/WP07_out/WP07_segments.csv) and error budget |

Figures 1, 6 and 14 show the hardware, architecture and test setup. The remaining tables describe related work, settings and definitions. The `WP` suffixes identify analysis scripts. Figure and table references above follow the revised manuscript.

### Dependencies

- ROS Toolbox reads ROS 2 bags. The robot ran ROS 2 Humble on Ubuntu Server on a Raspberry Pi 4 Model B with 8 GB RAM.
- Deep Learning Toolbox provides `fitnet` and the saved network objects. GPU training uses Parallel Computing Toolbox and a compatible GPU. The reported training used a Quadro P2000, with `trainlm` and `trainbr` on the CPU.
- Simulink and Optimization Toolbox are needed for simulation with the predictive controllers. Statistics and Machine Learning Toolbox supplies statistics such as Spearman correlation. Saved signals and CSVs allow inspection without repeating training or simulation.

### Model and training protocol

The Nested-NMPC teacher uses a 0.1 s sampling period, control horizon 6, nested prediction horizon 12, componentwise input limits of ±0.4 m/s and a control-gradient penalty of 0.05. It warm-starts the SQP solver in `fmincon` from the last sequence and allows up to 50 iterations. The waypoint acceptance radius is 0.3 m. The [earlier Nested-NMPC package](https://github.com/Hobbani/real-time-nested-nmpc-chain-robot) documents the underlying controller.

The deployed [network](0_1_Measurements_Nested/nn1layer_best_trainlm.m) takes distance and wrapped heading error to the active target plus the two filtered measured chain velocities. Apply the stored [input scaling](0_1_Measurements_Nested/nested_nmpc_training_norm.mat) before inference. The single hidden layer has 50 `radbas` units. The generated function includes the inverse of the network's internal `mapminmax` output processing and returns chain commands in m/s.

The deployed training used global min–max scaling and a 70/15/15 samplewise split. The `trainscg` sweep used `rng(42)`. The optimizer comparison used ten repetitions per optimizer with seed `1000 + 13*rep + io`. The deployed `trainlm` network has seed 1027. Nearby samples of the same trajectory can fall into different subsets and global scaling uses the full feature range. The [additional evaluation](0_9_Generalisation/WP05_out/WP05_summary.csv) keeps trajectory segments together and fits scaling on training samples only. The matched students use the same architecture and optimizer for both teachers. Only the Nested-trained student ran on the robot.

The error analysis is conditional on the model and observed trajectories. The campaigns used onboard odometry on a flat grass field without obstacles. They do not establish a general stability guarantee or measure obstacle avoidance.

## Citation

Hamza Hobbani, Fernando Perez-Peña and Karsten Schmidt. *Learning Nested Nonlinear Model Predictive Controller Policies: A Real-Time Neuro-Controller for Mobile Robots*. Revised manuscript submitted to *Robotica*.

Related work includes the [Horizon XIX modelling and identification study](https://link.springer.com/article/10.1007/s12555-025-0388-8) and the [real-time waypoint-following NMPC study](https://link.springer.com/article/10.1007/s12555-026-00076-9).
