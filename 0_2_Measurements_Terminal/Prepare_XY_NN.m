%% Load data for NN training
% Author: Hobbani
% Date: 01.04.2026
clear; clc;

% Load MAT file
load("terminal_nmpc_training.mat", "train_table", "meta");

% Select inputs and outputs
input_keys = ["dist_to_goal","e_theta","v_L","v_R"];

% input_keys  = meta.feature_keys;
target_keys = meta.target_keys;

fprintf("Inputs:  %s\n", strjoin(input_keys, ", "));
fprintf("Outputs: %s\n", strjoin(target_keys, ", "));

% Build input (X) and output (Y) matrices
X = table2array(train_table(:, input_keys));  
Y = table2array(train_table(:, target_keys)); 

% Display sizes
fprintf("X size: %d x %d\n", size(X,1), size(X,2));
fprintf("Y size: %d x %d\n", size(Y,1), size(Y,2));

%% Normalize inputs for NN training to [-1, 1]
Xmin = min(X,[],1); 
Xmax = max(X,[],1);  

Xn = 2*(X - Xmin) ./ (Xmax - Xmin) - 1;   % scale to [-1,1]

% Save normalization parameters
scaler.Xmin = Xmin;
scaler.Xmax = Xmax;
XminT = Xmin;
XmaxT = Xmax;

save("terminal_nmpc_training_norm.mat","Xn","Y","scaler","input_keys",...
    "target_keys", "Xmin", "Xmax", "XminT", "XmaxT");
fprintf("Normalized data saved to terminal_nmpc_training_norm.mat\n");

