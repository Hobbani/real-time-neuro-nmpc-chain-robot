%% Export Nested-NMPC (ctrl4) data to a single MAT for NN training
% Author: Hobbani
% Date: 01.04.2026

clear; clc; close all;

%% ========= PARAMS =========
load('Horizion_Chain_Model.mat');
dT              = 0.1;
Wheel_Kp_l      = 0.093191;
Wheel_Ki_l      = 1.8638;
Wheel_Kp_r      = 0.074915;
Wheel_Ki_r      = 1.4983; 
v_threshold     = 0.005;
v0t_threshold   = 1.0;
Q0              = 0.001;
R0              = 0.5;
mdl_name        = 'LKF.slx';
goal_tolerance  = 0.30; 

% Display the discrete state-space matrices
A_pi_l              = 1;
B_pi_l              = dT;
C_pi_l              = Wheel_Ki_l;
D_pi_l              = Wheel_Kp_l;
A_pi_r              = 1;
B_pi_r              = dT;
C_pi_r              = Wheel_Ki_r;
D_pi_r              = Wheel_Kp_r;

% Calculate cloosed loop state space model
A_l_clsd            = [Al-Bl*D_pi_l*Cl Bl*C_pi_l; -B_pi_l*Cl A_pi_l];
B_l_clsd            = [Bl*D_pi_l; B_pi_l];
C_l_clsd            = [Cl 0]; 
D_l_clsd            = 0;
A_r_clsd            = [Ar-Br*D_pi_r*Cr Br*C_pi_r; -B_pi_r*Cr A_pi_r];
B_r_clsd            = [Br*D_pi_r; B_pi_r];
C_r_clsd            = [Cr 0]; 
D_r_clsd            = 0;

%% ========= CONFIG  =========
data_root = ".";                      
bag_glob  = "bags/sc*_auto_nav_ctrl3_*";   
out_mat   = "terminal_nmpc_training.mat";
verbose_time_units = false;
max_samples_safety = 5e6;

% Topics to read 
topicSpecs = [ ...
    struct("key","ctrl_mode",          "name","/ctrl_mode",            "type","float"); ...
    struct("key","do_auto_nav",        "name","/do_auto_nav",          "type","bool" ); ...
    struct("key","driven_dist",        "name","/driven_dist",          "type","float"); ...
    struct("key","left_ctrl_vel_set",  "name","/left_ctrl_vel_set",    "type","float"); ...
    struct("key","right_ctrl_vel_set", "name","/right_ctrl_vel_set",   "type","float"); ...
    struct("key","left_vel_ekf",       "name","/left_vel_ekf",         "type","float"); ...
    struct("key","right_vel_ekf",      "name","/right_vel_ekf",        "type","float"); ...
    struct("key","left_motor_vel",     "name","/left_motor_vel",       "type","float"); ...
    struct("key","left_motor_vel_f",   "name","/left_motor_vel_f",     "type","float"); ...
    struct("key","right_motor_vel",    "name","/right_motor_vel",      "type","float"); ...
    struct("key","right_motor_vel_f",  "name","/right_motor_vel_f",    "type","float"); ...
    struct("key","odom_x",             "name","/odom_x",               "type","float"); ...
    struct("key","odom_y",             "name","/odom_y",               "type","float"); ...
    struct("key","odom_theta",         "name","/odom_theta",           "type","float"); ...
    struct("key","odom_x_ekf",         "name","/odom_x_ekf",           "type","float"); ...
    struct("key","odom_y_ekf",         "name","/odom_y_ekf",           "type","float"); ...
    struct("key","odom_theta_ekf",     "name","/odom_theta_ekf",       "type","float"); ...
    struct("key","x_set",              "name","/x_set",                "type","float"); ...
    struct("key","y_set",              "name","/y_set",                "type","float"); ...
    struct("key","ctrl_runtime",       "name","/ctrl_runtime",         "type","float"); ...
    struct("key","ctrl_optim_iter",    "name","/ctrl_optim_iter",      "type","float"); ...
    struct("key","goal_reached",       "name","/goal_reached",         "type","bool" ) ...
];

% Base features that come directly from ROS topics 
base_feature_keys = [ ...
    "odom_x","odom_y","odom_theta", ...
    "x_set","y_set", ...
    "left_vel_ekf","right_vel_ekf", ...
    "left_motor_vel","right_motor_vel" ...
];

% Running union 
feature_keys_all = base_feature_keys;

target_keys = [ "left_ctrl_vel_set","right_ctrl_vel_set" ];

%% ========= DISCOVER BAG FOLDERS ONLY =========
cand = dir(fullfile(data_root, bag_glob));
cand = cand([cand.isdir]);                     
cand = cand(~ismember({cand.name},{'.','..'}));    
bagItems = string(fullfile({cand.folder},{cand.name}))';
if isempty(bagItems)
    error("No bag folders discovered under %s with pattern %s", data_root, bag_glob);
end
fprintf("Found %d bag folders to scan.\n", numel(bagItems));

%% ========= PROCESS EACH BAG FOLDER =========
bagsync = struct([]);     % per-bag synchronized results 
row_blocks = {};          % table blocks per bag

for i = 1:numel(bagItems)
    item = bagItems(i);

    % Open ROS 2 bag 
    bag = [];
    try
        bag = ros2bagreader(item);
    catch
        fprintf("Skipping %s (not a valid bag folder).\n", item);
        continue;
    end

    % --- Read topics as ABSOLUTE seconds
    T_abs = struct();  Y = struct(); present = false(1,numel(topicSpecs));
    for k = 1:numel(topicSpecs)
        spec = topicSpecs(k);
        [tsec, y, unit_str] = readTopicAsSecondsRobust(bag, spec.name, spec.type);
        if ~isempty(tsec)
            [tsec, idx] = unique(tsec(:), 'stable');
            y = y(idx);
            present(k) = true;
        end
        if verbose_time_units && ~isempty(tsec)
            fprintf("  %-24s : %s  [%d]\n", spec.name, unit_str, numel(tsec));
        end
        T_abs.(spec.key) = tsec;
        Y.(spec.key)     = y;
    end
    if ~any(present)
        fprintf("No requested topics in %s. Skipping.\n", item);
        continue;
    end

    % --- Reference & RELATIVE seconds
    firsts = []; for k = find(present)
        t0k = T_abs.(topicSpecs(k).key)(1);
        firsts(end+1) = t0k;
    end
    bag_abs_t0 = min(firsts);

    T = struct();
    for k = 1:numel(topicSpecs)
        key = topicSpecs(k).key; t = T_abs.(key);
        if isempty(t), T.(key) = []; else, T.(key) = t - bag_abs_t0; end
    end

    % --- Overlap window
    starts = []; ends = [];
    for k = find(present)
        t = T.(topicSpecs(k).key);
        starts(end+1) = t(1); 
        ends(end+1)   = t(end);
    end
    t0 = max(starts); t1 = min(ends);
    if ~(isfinite(t0)&&isfinite(t1)) || t1<=t0
        fprintf("No overlap in %s. Skipping.\n", item); continue;
    end

    % --- Uniform grid
    t_grid = t0:dT:t1;
    if numel(t_grid) > max_samples_safety
        dT_adj = max(dT, (t1 - t0)/max_samples_safety);
        warning("Grid huge (%d). Increasing dT to %.4g", numel(t_grid), dT_adj);
        t_grid = t0:dT_adj:t1;
    end
    t_grid_abs = bag_abs_t0 + t_grid;

    % --- Resample each topic
    S = struct();
    for k = 1:numel(topicSpecs)
        key = topicSpecs(k).key; typ = topicSpecs(k).type;
        t = T.(key); y = Y.(key);
        if isempty(t) || isempty(y)
            S.(key) = nan(numel(t_grid),1);
            continue;
        end
        if strcmp(typ,"bool")
            yi = interp1(t, double(y), t_grid, 'previous', 'extrap');
            S.(key) = double(yi~=0);
        else
            yi = interp1(t, y, t_grid, 'linear', 'extrap');
            S.(key) = yi;
        end
        S.(key) = S.(key)(:);
    end

    % --- Keep only Nested-NMPC (ctrl_mode==4) and do_auto_nav==1
    keep = true(numel(t_grid),1);
    if isfield(S,'ctrl_mode'),   keep = keep & (round(S.ctrl_mode)==3); end
    if isfield(S,'do_auto_nav'), keep = keep & (S.do_auto_nav==1);      end
    if ~any(keep)
        fprintf("No ctrl_mode==3 & do_auto_nav==1 samples in %s. Skipping.\n", item);
        continue;
    end

    % --- Time vectors 
    t_keep     = t_grid(keep);
    t_keep_abs = t_grid_abs(keep);

    % --- Store per-bag struct (filtered)
    bagsync(end+1).source  = char(item); 
    bagsync(end).dT        = mean(diff(t_keep));
    bagsync(end).t         = (t_keep - t_keep(1)).';   
    bagsync(end).t_abs     = t_keep_abs.';           

    keys = string({topicSpecs.key});
    for k = 1:numel(keys)
        kk = keys(k);
        v = S.(kk);
        bagsync(end).(kk) = v(keep);
    end
    
    %% --- Call simulink model to calculate the system's states with LKF ---
    
    t_keep_rel   = bagsync(end).t(:);         
    t_sim        = t_keep_rel(end);
    
    left_vel_set   = [t_keep_rel, bagsync(end).left_ctrl_vel_set(:)];
    left_vel_act   = [t_keep_rel, bagsync(end).left_motor_vel_f(:)];
    right_vel_set  = [t_keep_rel, bagsync(end).right_ctrl_vel_set(:)];
    right_vel_act  = [t_keep_rel, bagsync(end).right_motor_vel_f(:)];
    
    sim(mdl_name, [0 t_sim]);   % run model
    
    % ===== Store states in bagsync for this measurement =====
    % Left chain states
    bagsync(end).x_l1 = x_l(:,1);
    bagsync(end).x_l2 = x_l(:,2);
    bagsync(end).x_l3 = x_l(:,3);
    bagsync(end).x_l4 = x_l(:,4);

    % Right chain states
    bagsync(end).x_r1 = x_r(:,1);
    bagsync(end).x_r2 = x_r(:,2);
    bagsync(end).x_r3 = x_r(:,3);
    bagsync(end).x_r4 = x_r(:,4);

    %% --------- Engineered features for NN ---------
    vL = bagsync(end).left_motor_vel_f(:);
    vR = bagsync(end).right_motor_vel_f(:);
    if all(~isfinite(vL)) || all(~isfinite(vR))
        vL = bagsync(end).left_motor_vel_f(:);
        vR = bagsync(end).right_motor_vel_f(:);
    end

    % preallocate
    n = numel(t_keep);
    e_x      = zeros(n,1);
    e_y      = zeros(n,1);
    e_theta  = zeros(n,1);
    dist_g   = zeros(n,1);
    uL_prev  = zeros(n,1);
    uR_prev  = zeros(n,1);

    x  = bagsync(end).odom_x(:);
    y  = bagsync(end).odom_y(:);
    th = bagsync(end).odom_theta(:);
    xg = bagsync(end).x_set(:);
    yg = bagsync(end).y_set(:);

    for k = 1:n
        dx = xg(k) - x(k);
        dy = yg(k) - y(k);
        % transform error to robot frame
        e_x(k)     =  cos(th(k))*dx + sin(th(k))*dy;
        e_y(k)     = -sin(th(k))*dx + cos(th(k))*dy;
        e_theta(k) = wrapToPi(atan2(dy,dx) - th(k));
        dist_g(k)  = hypot(e_x(k), e_y(k));

        if k==1
            uL_prev(k) = 0;
            uR_prev(k) = 0;
        else
            uL_prev(k) = bagsync(end).left_ctrl_vel_set(k-1);
            uR_prev(k) = bagsync(end).right_ctrl_vel_set(k-1);
        end
    end

    goal_tol_col = repmat(goal_tolerance, n, 1); 

    % --------- Build Tblock with original + engineered + dynamics states ---------
    Tblock = table();

    % Base ROS features from S (kept)
    for kf = 1:numel(base_feature_keys)
        Tblock.(base_feature_keys(kf)) = S.(base_feature_keys(kf))(keep);
    end
    for kt = 1:numel(target_keys)
        Tblock.(target_keys(kt)) = S.(target_keys(kt))(keep);
    end

    % Engineered features
    Tblock.e_x          = e_x;
    Tblock.e_y          = e_y;
    Tblock.e_theta      = e_theta;
    Tblock.dist_to_goal = dist_g;
    Tblock.v_L          = vL;
    Tblock.v_R          = vR;
    Tblock.uL_prev      = uL_prev;
    Tblock.uR_prev      = uR_prev;
    Tblock.goal_tol     = goal_tol_col;

    % Dynamics states from Simulink 
    Tblock.x_l1 = bagsync(end).x_l1(:);
    Tblock.x_l2 = bagsync(end).x_l2(:);
    Tblock.x_l3 = bagsync(end).x_l3(:);
    Tblock.x_l4 = bagsync(end).x_l4(:);
    Tblock.x_r1 = bagsync(end).x_r1(:);
    Tblock.x_r2 = bagsync(end).x_r2(:);
    Tblock.x_r3 = bagsync(end).x_r3(:);
    Tblock.x_r4 = bagsync(end).x_r4(:);

    % meta
    Tblock.t          = t_keep(:) - t_keep(1);
    Tblock.ctrl_mode  = iff(isfield(S,'ctrl_mode'), S.ctrl_mode(keep), nan(sum(keep),1));
    Tblock.source_idx = repmat(numel(bagsync), sum(keep), 1);

    % --------- Update feature_keys so they’re saved in meta ---------
    engineered_feature_keys = ["e_x","e_y","e_theta","dist_to_goal","v_L","v_R","uL_prev","uR_prev","goal_tol", ...
                           "x_l1","x_l2","x_l3","x_l4","x_r1","x_r2","x_r3","x_r4"];
    feature_keys_all = unique([feature_keys_all, engineered_feature_keys], 'stable');

    row_blocks{end+1} = Tblock; 

    fprintf("(%2d/%2d) %-44s | kept: %6d | dT=%.3f s\n", ...
        i, numel(bagItems), shorten(item,44), sum(keep), bagsync(end).dT);
end

if isempty(bagsync)
    error("No Terminal-NMPC samples gathered. Check folder/pattern.");
end

%% ========= CONCAT, CLEAN, SAVE =========
train_table = vertcat(row_blocks{:});

% Drop rows with NaNs in features/targets
all_cols = [feature_keys_all, target_keys];
nanmask = any(ismissing(train_table(:, all_cols)) | ...
              varfun(@(x) any(~isfinite(x)), train_table(:, all_cols), 'OutputFormat','uniform'), 2);
if any(nanmask)
    train_table = train_table(~nanmask, :);
end

% Sort by source_idx then time
train_table = sortrows(train_table, {'source_idx','t'});

meta = struct();
meta.generated_on = string(datetime('now'));
meta.dT           = dT;
meta.data_root    = data_root;
meta.feature_keys = feature_keys_all;
meta.target_keys  = target_keys;

save(out_mat, 'train_table', 'bagsync', 'meta', '-v7.3');
fprintf("\nSaved: %s\nRows: %d (from %d bags)\n", out_mat, height(train_table), numel(bagsync));

%% ========= VISUALIZATION =========
figure('Name','Terminal-NMPC Bag Visualization','Position',[100 100 1400 900]);

cols = {'r','g','b','m','c','k','y'};  
nBags = numel(bagsync);

% Control Velocity Setpoints
subplot(2,3,1); hold on; grid minor;
for i = 1:nBags
    scatter(bagsync(i).right_ctrl_vel_set, bagsync(i).left_ctrl_vel_set, ...
        8, cols{1+mod(i-1,numel(cols))}, 'filled', ...
        'DisplayName',sprintf('Measurement %d',i));
end
xlabel('Right Ctrl Vel Set [m/s]'); ylabel('Left Ctrl Vel Set [m/s]');
title('Control Velocity Setpoints'); legend('show','Location','best');

% Filtered Motor Velocities
subplot(2,3,2); hold on; grid minor;
for i = 1:nBags
    scatter(bagsync(i).right_motor_vel_f, bagsync(i).left_motor_vel_f, ...
        8, cols{1+mod(i-1,numel(cols))}, 'filled', ...
        'DisplayName',sprintf('Measurement %d',i));
end
xlabel('Right Motor Vel f [m/s]'); ylabel('Left Motor Vel f [m/s]');
title('Filtered Motor Velocities'); legend('show','Location','best');

% Odometry Trajectory
subplot(2,3,3); hold on; grid minor; axis equal;
for i = 1:nBags
    scatter(bagsync(i).odom_x, bagsync(i).odom_y, ...
        6, cols{1+mod(i-1,numel(cols))}, 'filled', ...
        'DisplayName',sprintf('Measurement %d',i));
end
xlabel('X [m]'); ylabel('Y [m]');
title('Odometry Trajectory'); legend('show','Location','best');

% Heading
subplot(2,3,4); hold on; grid minor;
for i = 1:nBags
    scatter(1:numel(bagsync(i).odom_theta), bagsync(i).odom_theta, ...
        6, cols{1+mod(i-1,numel(cols))}, 'filled', ...
        'DisplayName',sprintf('Measurement %d',i));
end
xlabel('Sample idx'); ylabel('\theta [rad]');
title('Odometry Heading'); legend('show','Location','best');

% Setpoint Trajectory
subplot(2,3,5); hold on; grid minor; axis equal;
for i = 1:nBags
    scatter(bagsync(i).x_set, bagsync(i).y_set, ...
        8, cols{1+mod(i-1,numel(cols))}, 'filled', ...
        'DisplayName',sprintf('Measurement %d',i));
end
xlabel('X set [m]'); ylabel('Y set [m]');
title('Reference Trajectory (Setpoints)'); legend('show','Location','best');

sgtitle('Terminal-NMPC Data Overview (per bag)','FontSize',14,'FontWeight','bold');
savefig(gcf,"bag_data.fig")

%% ========= Experimental vs Synthetic =========
% Cosmetics
title_fntsz  = 18; 
legend_fntsz = 14; 
label_fntsz  = 16; 
ticks_fntsz  = 14;

exp_color = [0 0.4470 0.7410];     
syn_color = [0.8500 0.3250 0.0980]; 
% syn_color = [0.4660 0.6740 0.1880]; 
% exp_color = 'b';      
% syn_color = 'r';

% Grouping
nBags  = numel(bagsync);
exp_idx = 1:min(5, max(0, nBags-1)); 
syn_idx = nBags;                    
nExp    = numel(exp_idx);

% Masks on the combined table
is_exp = ismember(train_table.source_idx, exp_idx(:));
is_syn = (train_table.source_idx == syn_idx);

% Marker style for scatters
msize = 30;         
medge = 'k';       
mline = 0.6;         

figure('Name','Experimental vs Synthetic – Overview','Position',[50 50 1750 950]);

% Odometry trajectories (X vs Y)
subplot(2,2,1); hold on; grid minor;
if syn_idx >= 1 && syn_idx <= nBags
    plot(bagsync(syn_idx).odom_x, bagsync(syn_idx).odom_y, '-', 'Color', syn_color, 'LineWidth', 3);
end
for i = exp_idx
    if i<=0 || i>nBags, continue; end
    plot(bagsync(i).odom_x, bagsync(i).odom_y, '-', 'Color', exp_color, 'LineWidth', 3);
end
xlabel('X [m]', 'FontSize', label_fntsz); 
ylabel('Y [m]', 'FontSize', label_fntsz); axis([-0.2 20 -0.2 20]);
title('Odometry trajectories', 'FontSize', title_fntsz);
hE = plot(nan,nan,'-','Color',exp_color,'LineWidth',1.4);
hS = plot(nan,nan,'-','Color',syn_color,'LineWidth',1.4);
legend([hS hE], {'Synthetic', sprintf('Experimental (%d runs)', nExp)}, ...
    'Location','best','FontSize',legend_fntsz);
set(gca,'FontSize',ticks_fntsz);

% Distance error vs orientation error
subplot(2,2,2); hold on; grid minor;
sS = scatter(train_table.dist_to_goal(is_syn), train_table.e_theta(is_syn), ...
    msize, syn_color, 'filled', 'MarkerEdgeColor', medge, 'LineWidth', mline);
sE = scatter(train_table.dist_to_goal(is_exp), train_table.e_theta(is_exp), ...
    msize, exp_color, 'filled', 'MarkerEdgeColor', medge, 'LineWidth', mline);
xlabel('Distance to goal [m]', 'FontSize', label_fntsz);
ylabel('Orientation error  e_\theta  [rad]', 'FontSize', label_fntsz, 'Interpreter','tex');
title('Error scatter: distance vs orientation', 'FontSize', title_fntsz);
legend([sS sE], {'Synthetic', sprintf('Experimental (%d runs)', nExp)}, ...
    'Location','best','FontSize',legend_fntsz); axis([0 25.5 -pi pi]);
set(gca,'FontSize',ticks_fntsz);

% Left vs right chain velocities (measured/engineered)
subplot(2,2,3); hold on; grid minor;
sS = scatter(train_table.v_L(is_syn), train_table.v_R(is_syn), ...
    msize, syn_color, 'filled', 'MarkerEdgeColor', medge, 'LineWidth', mline);
sE = scatter(train_table.v_L(is_exp), train_table.v_R(is_exp), ...
    msize, exp_color, 'filled', 'MarkerEdgeColor', medge, 'LineWidth', mline);
xlabel('Left chain velocity [m/s]', 'FontSize', label_fntsz);
ylabel('Right chain velocity [m/s]', 'FontSize', label_fntsz);
title('Chain velocities', 'FontSize', title_fntsz);
legend([sS sE], {'Synthetic', sprintf('Experimental (%d runs)', nExp)}, ...
    'Location','best','FontSize',legend_fntsz); axis([-0.5 0.6 -0.4 0.6]);
set(gca,'FontSize',ticks_fntsz);

% Left vs right SET chain velocities (targets)
subplot(2,2,4); hold on; grid minor;
sS = scatter(train_table.left_ctrl_vel_set(is_syn), train_table.right_ctrl_vel_set(is_syn), ...
    msize, syn_color, 'filled', 'MarkerEdgeColor', medge, 'LineWidth', mline);
sE = scatter(train_table.left_ctrl_vel_set(is_exp), train_table.right_ctrl_vel_set(is_exp), ...
    msize, exp_color, 'filled', 'MarkerEdgeColor', medge, 'LineWidth', mline);
xlabel('Left set velocity [m/s]', 'FontSize', label_fntsz, 'Interpreter','tex');
ylabel('Right set velocity [m/s]', 'FontSize', label_fntsz, 'Interpreter','tex');
title('Set chain velocities', 'FontSize', title_fntsz);
legend([sS sE], {'Synthetic', sprintf('Experimental (%d runs)', nExp)}, ...
    'Location','best','FontSize',legend_fntsz); axis([-0.4 0.4 -0.4 0.4]);
set(gca,'FontSize',ticks_fntsz);

savefig(gcf,"terminal_experimental_sysnthetic_data.fig")
exportgraphics(gcf, 'terminal_experimental_sysnthetic_data.png', 'Resolution', 600);

%% =================== HELPERS ===================
function y = iff(cond, a, b)
    if cond, y = a; else, y = b; end
end

function s = shorten(str, n)
    str = char(str);
    if numel(str) <= n, s = str; return; end
    s = [str(1:round(n/2)-1) '…' str(end-round(n/2)+1:end)];
end

function [tsec, y, unit_str] = readTopicAsSecondsRobust(bag, topicName, kind)
    tsec = []; y = []; unit_str = "";
    try
        sel = bag.select(topicName);
    catch
        try, sel = select(bag,"Topic",topicName); catch, return; end
    end
    if height(sel.MessageList) == 0, return; end

    tcol = sel.MessageList.Time;
    if isdatetime(tcol)
        tsec = posixtime(tcol); unit_str = "datetime→sec";
    elseif isduration(tcol)
        tsec = seconds(tcol);   unit_str = "duration→sec";
    else
        tnum = double(tcol);
        [tsec, unit_str] = scaleTimeNumericToSeconds(tnum);
    end

    try, msgs = readMessages(sel,"DataFormat","struct"); catch, msgs = readMessages(sel); end
    y = zeros(numel(msgs),1);
    for k = 1:numel(msgs)
        m = msgs{k}; v = getField(m,'data','Data');
        if strcmp(kind,"bool"), y(k) = double(logical(v)); else, y(k) = double(v); end
    end
end

function [tsec, unit_str] = scaleTimeNumericToSeconds(tnum)
    tmax = max(tnum);
    d = diff(tnum); dmed = median(d(isfinite(d) & d~=0));
    if tmax > 1e16 || dmed > 1e7
        tsec = tnum / 1e9; unit_str = "numeric ns→sec";
    elseif tmax > 1e13 || dmed > 1e4
        tsec = tnum / 1e6; unit_str = "numeric µs→sec";
    elseif tmax > 1e10 || dmed > 10
        tsec = tnum / 1e3; unit_str = "numeric ms→sec";
    else
        tsec = tnum;       unit_str = "numeric sec";
    end
end

function v = getField(s, lowerName, upperName)
    if isfield(s, lowerName), v = s.(lowerName); return; end
    if isfield(s, upperName), v = s.(upperName); return; end
    if isfield(s, 'value')
        if isfield(s.value, lowerName), v = s.value.(lowerName); return; end
        if isfield(s.value, upperName), v = s.value.(upperName); return; end
    end
    error("Message struct missing '%s'/'%s'.", lowerName, upperName);
end
