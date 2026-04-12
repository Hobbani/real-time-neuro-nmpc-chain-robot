# Reproducibility Package
## Learning Nested NMPC Policies: A Real-Time Neuro-Controller for Mobile Robots

This repository provides the datasets, scripts, trained models, simulation results, runtime benchmarks, and real-world experiment evaluations used in the paper:

**“Learning Nested NMPC Policies: A Real-Time Neuro-Controller for Mobile Robots”**  
H. Hobbani, F. Perez-Peña, K. Schmidt (IJCAS, 2026)

The purpose of this repository is to enable reproducibility of the teacher–student policy compression pipeline in which a nested NMPC controller is approximated by a compact neural surrogate suitable for embedded execution on the Horizon XIX tracked mobile robot platform.

The repository includes:

- ROS2 bag recordings from real-world experiments
- synthetic training datasets generated from NMPC teacher policies
- MATLAB scripts for neural-network training and architecture selection
- runtime benchmarking datasets
- simulation validation experiments
- disturbance-rejection experiments
- residual analysis supporting information-criterion model selection
- extrapolation experiments beyond the nominal training region
- constraint-consistency and fallback-controller evaluations

## Relation to Previous Work

This repository extends a sequence of earlier publications on modeling and nonlinear predictive control of the Horizon XIX tracked mobile robot platform:

Hobbani, H., Perez-Peña, F., Schmidt, K.  
Modeling and Identification of a Chain-Based Mobile Robot: A Nonlinear Approach Using Particle Swarm Optimization and Information Criteria  
International Journal of Control, Automation and Systems (2025)  
https://link.springer.com/article/10.1007/s12555-025-0388-8

Hobbani, H., Perez-Peña, F., Schmidt, K.  
Real-Time Feasible Nonlinear Model Predictive Control for Waypoint Following of a Chain-Based Mobile Robot  
International Journal of Control, Automation and Systems (2026)  
https://link.springer.com/article/10.1007/s12555-026-00076-9

The present repository builds directly on these results.  
In particular:

• the nonlinear rover model originates from the identification study  
• the Terminal-NMPC and Nested-NMPC teacher controllers follow the predictive-control framework developed previously  
• the ROS2 deployment architecture corresponds to the real-time navigation stack introduced in the NMPC implementation paper

The contribution of the present work is the compression of the Nested-NMPC teacher policy into a lightweight neural surrogate suitable for embedded deployment.

# Scope and Limitations

This repository reproduces the experiments reported in the paper for the considered Horizon XIX platform, waypoint-following tasks, and nominal sensing setup. It does not claim formal closed-loop guarantees for the neural surrogate beyond the supervisory mechanisms implemented here.

# Repository Structure

The repository is organized according to the experimental pipeline described in the manuscript:

0_1_Measurements_Nested  
0_2_Measurements_Terminal  
0_3_Residual_Analysis  
0_4_Stability_Terminal_Neuro  
0_5_Runtime_Analysis  
0_6_Simulation_Results  
0_7_Disturbance_Rejection  
0_8_Real_World_Tests

Each directory corresponds to one evaluation block reported in the paper.

# Reproduction Workflow

A minimal reproduction path is:

1. Prepare the training data from the Nested-NMPC and Terminal-NMPC measurements: 0_1_Measurements_Nested/Prepare_XY_NN.m
2. Run the architecture sweep: 0_1_Measurements_Nested/Train_NN_1L.m
3. Run the optimizer comparison: 0_1_Measurements_Nested/Train_NN_1L_Optim.m
4. Reproduce the residual analysis: 0_3_Residual_Analysis/Residual_Analysis.m
5. Reproduce the runtime analysis: 0_5_Runtime_Analysis/Analyze_NN_Runtime_Neurons.m
6. Reproduce the simulation results: 0_6_Simulation_Results/Neuro_NMPC_Simulation.m
7. Reproduce the disturbance-rejection experiments: 0_7_Disturbance_Rejection/Neuro_NMPC_Disturbance.m
8. Reproduce the real-world post-processing results: 0_8_Real_World_Tests/Auto_Nav_Mode_Analysis_Neuro_All_Scenarios.m

# Software and Hardware Environment

The reported results were generated using:

- MATLAB R2024b for post-processing, training, and evaluation
- Simulink for model-based simulation components
- ROS 2 Foxy for robot-side deployment and bag recording
- Ubuntu Server on Raspberry Pi 4 Model B (8 GB)
- NVIDIA Quadro P2000 GPU for neural-network training

# Controller Overview

Three controllers are evaluated throughout the experiments:

| Controller | Description |
|-----------|-------------|
| Terminal-NMPC | Standard nonlinear MPC with terminal penalty |
| Nested-NMPC | Teacher controller using nested horizon weighting |
| Neuro-NMPC | Neural surrogate approximating the Nested-NMPC policy |

The Neuro-NMPC controller replaces the online SQP optimization stage with a static mapping learned from teacher-generated state–action trajectories.

# Prediction Model Used by the Teacher Controller

The Nested-NMPC teacher policy uses the discrete-time chain-velocity state-space model introduced in the Horizon XIX identification study.

The model includes:

• kinematic pose propagation  
• motor PI dynamics  
• encoder-based velocity feedback structure  

No additional state constraints are imposed during optimization.

# Nested NMPC Teacher Configuration

The dataset-generation controller uses the following configuration:

| Parameter | Value |
|-----------|-------|
Sampling time | 0.1 s
Control horizon | 6
Nested prediction horizon | 12
Solver | MATLAB fmincon (SQP)
Warm start | previous optimal control sequence
Input bounds | ±0.4 m/s
Control penalty | λ = 0.05
State constraints | none explicit
Maximum SQP iterations | 50
Waypoint switching tolerance | 0.3 m

These parameters correspond exactly to the teacher policy used for dataset generation.

# Neural Policy Input Features

The neural surrogate controller does not operate on absolute workspace coordinates.

Instead, the policy is trained using relative goal-error features extracted from the NMPC state representation:

• distance-to-goal
• heading error
• previous left chain velocity
• previous right chain velocity

This representation ensures translational invariance of the learned policy and enables generalization across the workspace.

# Dataset Generation

Training samples were extracted only during:

• automatic navigation mode
• active Nested-NMPC execution
• waypoint-tracking segments

Manual operation intervals were excluded.

Waypoints:

• 80 Sobol-distributed positions
• workspace: [0, 20] × [0, 20] m
• sampling time: 0.1 s

Datasets originate from:
0_1_Measurements_Nested/bags
0_2_Measurements_Terminal/bags

# Waypoint Segmentation Strategy

To prevent extrapolation outside the training region, waypoint transitions are automatically segmented such that

‖p(k+1) − p(k)‖ ≤ 20 m

Intermediate targets are generated along the straight-line connection between the robot position and the final waypoint.

Segment switching tolerance:

0.3 m

# Neural Network Training Configuration

The neural surrogate controller is obtained using a structured three-stage training pipeline:

1. architecture sweep
2. information-criterion-based ranking
3. optimizer retraining

Training setup:

| Parameter | Value |
|-----------|-------|
Input normalization | min–max scaling to [-1, 1]
Output normalization | not applied
Dataset split | 70% training / 15% validation / 15% testing
Loss function | mean squared error
Early stopping | max_fail = 12
Maximum epochs | 2000
Minimum gradient threshold | 1e-9
Architecture sweep optimizer | trainscg
Final optimizer | trainlm
Hidden layer size | 50 neurons
Activation function | radbas

Achieved regression accuracy:

R² ≈ 0.985  
RMSE ≈ 0.023 m/s

# Random Seed Configuration

Architecture sweep experiments were performed using a fixed initialization seed:

rng(42)

Optimizer comparison experiments used deterministic seed sequences defined as

s(io,rep) = 1000 + 13·rep + io

# Residual Analysis Supporting Information Criteria

Residual analysis of the validation errors supports the Gaussian approximation underlying likelihood-based information criteria.

Observed residual statistics:

mean ≈ 0  
standard deviation ≈ 2.3 × 10⁻²

Deviations occur primarily in the outer quantiles and do not affect ranking consistency across candidate architectures.

Validation residual distributions used for AICc/BIC architecture ranking:

![Residual analysis](0_3_Residual_Analysis/residual_analysis_aicc_bic.png)

# Runtime Analysis on Embedded Hardware

Runtime measurements were performed on a Raspberry Pi 4.

| Hidden neurons | Runtime |
|---------------|---------|
10 | 4.7 µs
50 | 12.9 µs
100 | 18.5 µs

The nested NMPC teacher controller requires approximately:

20 ms per control step

This corresponds to an acceleration factor of approximately:

1500×

relative to the optimization-based controller implementation.

Measured neural-controller inference time versus network size:

![Runtime scaling](0_5_Runtime_Analysis/runtime_vs_neurons_us.png)

# Supervisory Feasibility Structure

The Neuro-NMPC deployment architecture includes three execution-level safety layers:

1. waypoint segmentation
2. actuator saturation
3. heading-consistency feasibility test

If the neural command violates feasibility conditions, control authority switches temporarily to the sliding-mode fallback controller.

# Constraint Consistency Analysis

The neural surrogate controller is evaluated with respect to actuator feasibility and supervisory fallback activation.  
The following figures compare saturation behaviour and recovery mechanisms between Terminal-NMPC, Nested-NMPC, and Neuro-NMPC controllers.

### Saturation behaviour (Nested NMPC teacher)

![Nested saturation behaviour](0_4_Stability_Terminal_Neuro/nested_saturation_simulation.png)

### Fallback activation behaviour

![Fallback activation](0_4_Stability_Terminal_Neuro/nested_fallback_simulation.png)

### Combined saturation and fallback comparison

![Saturation fallback comparison](0_4_Stability_Terminal_Neuro/nested_terminal_saturation_fallback_simulation.png)

Temporary bound violations appear mainly during long waypoint transitions.  
The supervisory saturation layer guarantees actuator feasibility, while the fallback controller ensures convergence when neural commands temporarily violate heading-consistency conditions.

# Teacher-Policy Ablation Study

The repository includes a comparative ablation in which two neural policies are trained under identical preprocessing and optimizer-selection conditions:

- Neuro policy distilled from a Nested-NMPC teacher
- Neuro policy distilled from a Terminal-NMPC teacher

This comparison isolates the effect of the teacher formulation from the approximation capability of the neural network itself.

![Controller comparison](0_4_Stability_Terminal_Neuro/comparison_terminal_neuro_nmpc.png)

# Simulation Results

Simulation experiments compare Terminal-NMPC, Nested-NMPC, and Neuro-NMPC controllers.

| Metric | Terminal | Nested | Neuro |
|-------|----------|--------|-------|
R² | 66.73 | 68.19 | 64.67
RMSE | 3.14 | 3.08 | 3.24
ISE | 1.03e4 | 9.84e3 | 1.09e4
IAE | 1.04e3 | 1.003e3 | 1.06e3
ITAE | 4.48e5 | 4.26e5 | 4.52e5
ITSE | 4.29e6 | 4.08e6 | 4.55e6

The neural surrogate preserves the dominant closed-loop behaviour of the teacher policy while remaining computationally lightweight.

Comparison of Terminal-NMPC, Nested-NMPC, and Neuro-NMPC:

![Simulation comparison](0_6_Simulation_Results/simulation_results.png)

# Disturbance Rejection Experiments

Closed-loop disturbance responses were evaluated under the following perturbations:

- asymmetric track slip
- additive velocity bias
- yaw-rate disturbance

Recovery behaviour remains comparable to the Nested-NMPC baseline across all tested scenarios.

Closed-loop behaviour under slip, velocity bias, and yaw disturbances:

![Disturbance rejection](0_7_Disturbance_Rejection/disturbance_results.png)

# Real-World Experiments

The directory `0_8_Real_World_Tests/2026-03-28/` contains the raw ROS2 bag recordings and per-scenario post-processing figures for the four real-world waypoint experiments reported in the paper.

Experiments were conducted on the Horizon XIX tracked mobile robot across four waypoint scenarios.

Observed tracking performance:

RMSE ≈ 2.3 – 5.1 m  
R² ≈ 62 – 70 %

These results indicate that the dominant waypoint-following behaviour of the Nested-NMPC teacher is largely preserved under embedded deployment conditions.

Tracking performance across four waypoint scenarios:

![Real-world experiments](0_8_Real_World_Tests/real_world_results.png)

# Runtime Dataset (ROS2 Bags)

Runtime benchmarking datasets are located in:

0_5_Runtime_Analysis/runtime_bags_neurons/

Each ROS2 bag contains:

/nn_runtime  
/neuron_num

Sampling frequency:

10 Hz

Recording duration per configuration:

120 s


# Stability Supervision Layer

Deployment architecture includes the following supervisory mechanisms:

- waypoint segmentation
- actuator saturation
- heading feasibility test
- sliding-mode fallback controller
- VFH+ obstacle-avoidance filtering

These components ensure bounded closed-loop behaviour outside the nominal training region.


# MATLAB Requirements

Required toolboxes:

Robotics System Toolbox  
Deep Learning Toolbox  
Optimization Toolbox  
Simulink


# Citation

If this repository contributes to your work, please cite:

Hobbani, H., Perez-Peña, F., Schmidt, K.  
Learning Nested NMPC Policies: A Real-Time Neuro-Controller for Mobile Robots