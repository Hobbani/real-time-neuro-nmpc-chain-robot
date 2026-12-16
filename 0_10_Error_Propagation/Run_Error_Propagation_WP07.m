%% WP07: closed-loop propagation of the policy approximation error (simulation)
% Author: Hobbani
% Checks the conditional bound of Sec. 3.5 on the nominal prediction model of the
% Nested-NMPC (chain dynamics with PI loops + kinematic pose, Ts = 0.1 s, no noise).
% No Simulink: the teacher (opt_control of the "Nested OPT Controller" block, fmincon
% SQP, H = 6, P = 12, 50 iterations, warm start) and the deployed student
% (nn1layer_best_trainlm, min-max scaling with clamping, saturation to +-0.4 m/s) are
% called in one MATLAB loop, so that the teacher can be evaluated in SHADOW on the
% states that the student itself visits.
%
% Setting (as in Table 13 / Fig. 18 bottom row): waypoint segmentation on (treated as a
% common reference generator for teacher and student), sliding-mode fallback off,
% 10 s hold at every base waypoint, goal tolerance 0.3 m, scenarios 1-3.
%
% Outputs (folder WP07_out):
%   WP07_closed_loop.csv   distance, CTE, completion per scenario and controller
%   WP07_eps.csv           approximation error eps_k = u_student - u_teacher:
%                          on-policy (student states, teacher in shadow) and
%                          off-policy (student replayed on teacher states)
%   WP07_kernel.csv        response of the teacher loop to a one-step command error
%                          (impulse delta) and to an initial pose offset
%   WP07_segments.csv      per segment: initial deviation, accumulated on-policy error,
%                          largest student-teacher deviation, error budget of Eq. (bound)
%   WP07_solver.csv        SQP iterations, objective evaluations and solve time of the teacher
%   WP07_results.mat       all signals
%   Fig_WP07_ErrorPropagation.{fig,png,pdf}
%
% Run from this folder (needs Optimization Toolbox):
%   matlab -batch "Run_Error_Propagation_WP07"
% Runtime on a desktop PC: roughly 15-30 min (about 60,000 SQP solves).

clear; close all; clc;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
src  = fullfile(here, '..', '0_4_Stability_Terminal_Neuro');
addpath(src);
out_folder = fullfile(here, 'WP07_out'); if ~exist(out_folder, 'dir'), mkdir(out_folder); end
rng(2026);

%% Model and parameters (copied from Run_Teacher_Student_Preservation_WP03.m)
S = load(fullfile(src, 'Horizion_Chain_Model.mat'));   % Al Bl Cl Ar Br Cr dT
Kp_l = 0.093191; Ki_l = 1.8638; Kp_r = 0.074915; Ki_r = 1.4983;
dT = S.dT;
P.Al = [S.Al - S.Bl*Kp_l*S.Cl, S.Bl*Ki_l; -dT*S.Cl, 1];  P.Bl = [S.Bl*Kp_l; dT];
P.Ar = [S.Ar - S.Br*Kp_r*S.Cr, S.Br*Ki_r; -dT*S.Cr, 1];  P.Br = [S.Br*Kp_r; dT];
P.dT = dT; P.H = 6; P.Np = 12; P.iter = 50; P.tol = 0.3; P.vmax = 0.4; P.b = 0.785;
P.hold_steps = round(10/dT); P.max_seg = 20;
N = load(fullfile(src, 'nested_nmpc_training_norm.mat'), 'Xmin', 'Xmax');
P.Xmin = N.Xmin(:).'; P.Xmax = N.Xmax(:).';
P.opts = optimoptions('fmincon', 'Algorithm', 'sqp', 'Display', 'off', ...
    'SpecifyObjectiveGradient', false, 'MaxIterations', P.iter);

W = {[0 0; 4 6; 10 15; 17 18; 19 10; 13 4; 6 2], ...
     [0 0; 10 22; 22 22; 28 10; 32 -6; 18 -12; 5 -8], ...
     [0 0; -10 -10; 30 -10; 30 30; -10 30; 0 0]};
Kmax = [4000 6000 9000];

%% 1) Closed loops: teacher, and student with the teacher in shadow
R = struct();
for s = 1:3
    fprintf('Scenario %d: teacher ...\n', s);
    R(s).T = runLoop(W{s}, 'teacher', false, Kmax(s), P);
    fprintf('Scenario %d: student with shadow teacher ...\n', s);
    R(s).S = runLoop(W{s}, 'student', true,  Kmax(s), P);
end
save(fullfile(out_folder, 'WP07_results.mat'), 'R', 'W', 'P', '-v7.3');

%% 2) Closed-loop summary and solver statistics
CL = table(); SV = table();
for s = 1:3
    for c = ["T","S"]
        L = R(s).(c);
        [cte, ~] = crossTrackBase(L, W{s});
        CL = [CL; table(s, c, sum(hypot(diff(L.x(:,9)), diff(L.x(:,10)))), L.finished, ...
            sqrt(mean(cte(isfinite(cte)).^2)), max(cte), ...
            'VariableNames', ["scenario","controller","distance","finished","cte_rms","cte_max"])]; %#ok<AGROW>
    end
    a = R(s).T.active & R(s).T.solved;
    SV = [SV; table(s, sum(a), mean(R(s).T.iters(a)), prctile(R(s).T.iters(a), 99), ...
        mean(R(s).T.fevals(a)), mean(R(s).T.fevals(a))*P.H*P.Np, 1e3*mean(R(s).T.tsolve(a)), ...
        'VariableNames', ["scenario","n","iter_mean","iter_p99","fevals_mean","model_steps_mean","t_solve_ms"])]; %#ok<AGROW>
end
writetable(CL, fullfile(out_folder, 'WP07_closed_loop.csv'));
writetable(SV, fullfile(out_folder, 'WP07_solver.csv'));
disp(CL); disp(SV);

%% 3) Approximation error on- and off-policy
EP = table();
for s = 1:3
    S_ = R(s).S; T_ = R(s).T;
    m  = S_.active & all(isfinite(S_.uT), 2);
    eOn = S_.u(m,:) - S_.uT(m,:);
    mT = T_.active & T_.solved;
    uS = studentPolicy(T_.z(mT,:), P);         % student replayed on teacher states
    eOff = uS - T_.u(mT,:);
    tseg = S_.tseg(m); eth = S_.z(m,2); n1 = vecnorm(eOn, 2, 2);
    EP = [EP; epsRow(s, "on-policy",  eOn, tseg, eth, n1)];  %#ok<AGROW>
    EP = [EP; epsRow(s, "off-policy", eOff, T_.tseg(mT), T_.z(mT,2), vecnorm(eOff,2,2))]; %#ok<AGROW>
end
writetable(EP, fullfile(out_folder, 'WP07_eps.csv'));
disp(EP);

%% 4) Teacher-loop response to a one-step command error and to an initial offset
% Impulse: at a random active teacher state, u_j and u_j + delta (|delta| = 0.05 m/s,
% random direction) are applied once, then both copies run under the teacher for up to
% M steps or until one of them reaches the goal. g(m) = |p - p'| / |delta|.
M = 100; nImp = 15; delta_mag = 0.05;
KI = []; KX = [];
for s = 1:3
    T_ = R(s).T;
    idx = find(T_.active & T_.solved & T_.tseg > 0);
    idx = idx(randperm(numel(idx), min(nImp, numel(idx))));
    for j = idx(:).'
        a = 2*pi*rand; d = delta_mag*[cos(a) sin(a)];
        x  = T_.x(j,:).'; g = T_.g(j,:); u = T_.u(j,:); lu = T_.u(j,:); sq = T_.seq(j,:);
        x1 = plantStep(u, x, P);  x2 = plantStep(min(max(u + d, -P.vmax), P.vmax), x, P);
        A  = teacherRollout(x1, g, lu, sq, M, P);
        B  = teacherRollout(x2, g, min(max(u + d, -P.vmax), P.vmax), sq, M, P);
        n  = min(size(A,1), size(B,1));
        gm = nan(1, M+1); gm(1:n) = hypot(A(1:n,9)-B(1:n,9), A(1:n,10)-B(1:n,10))/delta_mag;
        KI = [KI; gm]; %#ok<AGROW>
    end
    % initial offset at every segment start (robot at rest): 0.1 m along x, along y, 0.1 rad
    st = find(T_.active & T_.tseg == 0);
    for j = st(:).'
        for dd = [0.1 0 0; 0 0.1 0; 0 0 0.1].'
            x = T_.x(j,:).'; x2 = x; x2(9:11) = x2(9:11) + dd;
            g = T_.g(j,:); lu = T_.ulast(j,:); sq = T_.seq0(j,:);
            A = teacherRollout(x,  g, lu, sq, M, P);
            B = teacherRollout(x2, g, lu, sq, M, P);
            n = min(size(A,1), size(B,1));
            gm = nan(1, M+1); gm(1:n) = vecnorm(A(1:n,9:11) - B(1:n,9:11), 2, 2).'/0.1;
            KX = [KX; gm]; %#ok<AGROW>
        end
    end
end
ms = [1 2 5 10 20 50 100];
KT = table();
for m = ms
    ci = KI(:, m+1); ci = ci(isfinite(ci)); cx = KX(:, m+1); cx = cx(isfinite(cx));
    KT = [KT; table(m, numel(ci), median(ci), prctile(ci, 90), max(ci), ...
        numel(cx), median(cx), prctile(cx, 90), max(cx), 'VariableNames', ...
        ["m","n_imp","imp_median","imp_p90","imp_max","n_ic","ic_median","ic_p90","ic_max"])]; %#ok<AGROW>
end
writetable(KT, fullfile(out_folder, 'WP07_kernel.csv'));
disp(KT);
% constants used in the budget: P90 envelopes over the horizon (no contraction assumed)
g_hat = max(prctile(KI, 90, 1), [], 'omitnan');
c_hat = max(prctile(KX, 90, 1), [], 'omitnan');
fprintf('g_hat (P90 impulse gain, sup over m) = %.3f m per m/s\n', g_hat);
fprintf('c_hat (P90 initial-offset gain, sup over m) = %.3f\n', c_hat);

%% Match teacher and student segments by their active goal
Plot_Error_Propagation_WP07;

%% ===================== LOCAL FUNCTIONS =====================
function L = runLoop(Wp, mode, shadow, Kmax, P)
% One closed-loop run on the nominal model. mode = 'teacher' or 'student'.
    x = zeros(11,1); x(9:10) = Wp(1,:).';
    base = 2;                     % first base waypoint after the start
    [sub, ns] = segmentWaypoint(x(9:10).', Wp(base,:), P); si = 1; seg = 1;
    last_u = [0 0]; seq = zeros(1, 2*P.H); sh_seq = zeros(1, 2*P.H); mgc = 0; mgc_sh = 0;
    hold = 0; tseg = 0; finished = false;
    F = {'x','u','uT','g','z','seg','tseg','active','solved','iters','fevals','tsolve','seq','seq0','ulast'};
    for f = F, L.(f{1}) = []; end
    X = zeros(Kmax, 11); U = zeros(Kmax, 2); UT = nan(Kmax, 2); G = zeros(Kmax, 2); Z = zeros(Kmax, 4);
    SEG = zeros(Kmax,1); TS = zeros(Kmax,1); ACT = false(Kmax,1); SOL = false(Kmax,1);
    IT = zeros(Kmax,1); FE = zeros(Kmax,1); TSV = zeros(Kmax,1); SEQ = zeros(Kmax, 2*P.H);
    SEQ0 = zeros(Kmax, 2*P.H); UL = zeros(Kmax, 2);
    k = 0;
    while k < Kmax
        k = k + 1;
        g = sub(si,:);
        if hold == 0 && hypot(g(1) - x(9), g(2) - x(10)) < P.tol
            if si < ns
                si = si + 1; seg = seg + 1; tseg = 0;                   % intermediate sub-goal
            elseif base < size(Wp,1)
                hold = P.hold_steps; base = base + 1;                   % base waypoint: 10 s hold
            else
                finished = true; k = k - 1; break;
            end
        end
        if hold > 0
            u = [0 0]; uT = [NaN NaN]; hold = hold - 1; act = false; sol = false;
            it = 0; fe = 0; ts = 0;
            if hold == 0
                [sub, ns] = segmentWaypoint(x(9:10).', Wp(base,:), P); si = 1; seg = seg + 1; tseg = 0;
            end
            g = sub(si,:); z = features(x, g); seq0 = seq;
        else
            z = features(x, g); seq0 = seq; act = true;
            if strcmp(mode, 'teacher')
                [u, seq, mgc, it, fe, ts] = teacherPolicy(x, g, last_u, seq, mgc, P);
                uT = u; sol = true;
            else
                u = studentPolicy(z, P); sol = false; it = 0; fe = 0; ts = 0;
                if shadow
                    [uT, sh_seq, mgc_sh] = teacherPolicy(x, g, last_u, sh_seq, mgc_sh, P);
                else
                    uT = [NaN NaN];
                end
            end
        end
        X(k,:) = x.'; U(k,:) = u; UT(k,:) = uT; G(k,:) = g; Z(k,:) = z; SEG(k) = seg;
        TS(k) = tseg; ACT(k) = act; SOL(k) = sol; IT(k) = it; FE(k) = fe; TSV(k) = ts;
        SEQ(k,:) = seq; SEQ0(k,:) = seq0; UL(k,:) = last_u;
        if act, tseg = tseg + 1; end
        last_u = u;
        x = plantStep(u, x, P);
    end
    L.x = X(1:k,:); L.u = U(1:k,:); L.uT = UT(1:k,:); L.g = G(1:k,:); L.z = Z(1:k,:);
    L.seg = SEG(1:k); L.tseg = TS(1:k); L.active = ACT(1:k); L.solved = SOL(1:k);
    L.iters = IT(1:k); L.fevals = FE(1:k); L.tsolve = TSV(1:k); L.seq = SEQ(1:k,:);
    L.seq0 = SEQ0(1:k,:); L.ulast = UL(1:k,:); L.finished = finished;
end

function [sub, ns] = segmentWaypoint(p, goal, P)
% waypoint_segmenter_autoreset: equal sub-legs of at most 20 m from the current position
    d = norm(goal - p);
    if d <= P.max_seg, sub = goal; ns = 1; return; end
    ns = ceil(d/P.max_seg);
    sub = p + ((1:ns).'/ns).*(goal - p);
end

function z = features(x, g)
% [dist_to_goal, e_theta, v_l, v_r] as in calc_pose_error + chain-velocity outputs
    dx = g(1) - x(9); dy = g(2) - x(10);
    a = atan2(dy, dx) - x(11);
    z = [hypot(dx, dy), atan2(sin(a), cos(a)), x(1), x(5)];
end

function u = studentPolicy(Z, P)
% deployed network: min-max scaling with clamping, forward pass, saturation
    Xn = max(min(2*(Z - P.Xmin)./(P.Xmax - P.Xmin) - 1, 1), -1);
    u  = nn1layer_best_trainlm(Xn.').';
    u  = min(max(u, -P.vmax), P.vmax);
end

function [u, seq, mgc, it, fe, ts] = teacherPolicy(x, g, last_u, seq, mgc, P)
% opt_control of the Nested OPT Controller block (terminal weight Qf = 0)
    t0 = tic;
    lb = -P.vmax*ones(1, 2*P.H); ub = -lb;
    obj = @(c) nestedCost(c, last_u, x, g, P);
    [c, ~, ~, outp] = fmincon(obj, seq, [], [], [], [], lb, ub, [], P.opts);
    it = outp.iterations; fe = outp.funcCount;
    if c(1) == 0 && c(P.H+1) == 0
        mgc = mgc + 1;
        if mgc > 10, u = mgControl(x, g, P); else, u = [0 0]; end
    else
        u = [c(1) c(P.H+1)]; mgc = 0;
    end
    seq = c; ts = toc(t0);
end

function J = nestedCost(c, last_u, x0, g, P)
    J = 0; x = x0; lu = last_u(:);
    for i = 1:P.H
        u = [c(i); c(P.H+i)];
        for j = 1:P.Np
            x  = plantStep(u.', x, P);
            ex = g(1) - x(9); ey = g(2) - x(10); pe = sqrt(ex^2 + ey^2);
            oe = atan2(sin(atan2(ey, ex) - x(11)), cos(atan2(ey, ex) - x(11)));
            Kpos = 0.1 + 1/(1 + exp(-5*(pe - 1)));
            Kth  = 0.1 + 1/(1 + exp(-15*(pe + abs(oe) - 1)));
            J = J + Kpos*pe + Kth*abs(oe) + 0.05*sum((u - lu).^2);
        end
        lu = u;
    end
end

function xn = plantStep(u, x, P)
% RobotStateFunction of the teacher (also used as the nominal plant)
    xn = zeros(11,1);
    if u(1) ~= 0, xn(1:4) = P.Al*x(1:4) + P.Bl*u(1); end
    if u(2) ~= 0, xn(5:8) = P.Ar*x(5:8) + P.Br*u(2); end
    v = (xn(1) + xn(5))/2; w = (xn(5) - xn(1))/P.b;
    xn(9)  = x(9)  + v*cos(x(11))*P.dT;
    xn(10) = x(10) + v*sin(x(11))*P.dT;
    xn(11) = x(11) + w*P.dT;
end

function u = mgControl(x, g, P)
    ex = g(1) - x(9); ey = g(2) - x(10); pe = hypot(ex, ey);
    oe = atan2(sin(atan2(ey, ex) - x(11)), cos(atan2(ey, ex) - x(11)));
    Kpos = 0.1 + 1/(1 + exp(-5*(pe - 1))); Kth = 0.1 + 1/(1 + exp(-15*(pe + abs(oe) - 1)));
    v = pe*Kpos; w = oe*Kth;
    u = min(max([v - w*P.b, v + w*P.b], -P.vmax), P.vmax);
end

function X = teacherRollout(x, g, last_u, seq, M, P)
    X = x.'; mgc = 0;
    for k = 1:M
        if hypot(g(1) - x(9), g(2) - x(10)) < P.tol, break; end
        [u, seq, mgc] = teacherPolicy(x, g, last_u, seq, mgc, P);
        last_u = u; x = plantStep(u, x, P); X = [X; x.']; %#ok<AGROW>
    end
end

function row = epsRow(s, kind, E, tseg, eth, n1)
    n2 = sum(E.^2, 2);
    early = tseg < 20;                      % first 2 s of a segment
    big   = abs(eth) > 0.6;
    row = table(s, kind, size(E,1), sqrt(mean(E(:,1).^2)), sqrt(mean(E(:,2).^2)), ...
        mean(n1), prctile(n1, 99), max(n1), 100*mean(early), 100*sum(n2(early))/sum(n2), ...
        100*sum(n1(early))/sum(n1), 100*mean(big), 100*sum(n2(big))/sum(n2), ...
        'VariableNames', ["scenario","kind","n","rmse_L","rmse_R","mean_norm","p99_norm", ...
        "max_norm","early_pct_samples","early_pct_SSE","early_pct_L1","eth06_pct_samples","eth06_pct_SSE"]);
end

function [cte, idx] = crossTrackBase(L, Wp)
% distance to the straight leg between the previous and the active base waypoint
    P = L.x(:,9:10); cte = nan(size(P,1),1); idx = zeros(size(P,1),1);
    k = 2;
    for i = 1:size(P,1)
        if ~L.active(i), continue; end
        while k < size(Wp,1) && norm(L.g(i,:) - Wp(k,:)) > 1e-6 && ~onLeg(L.g(i,:), Wp(k-1,:), Wp(k,:))
            k = k + 1;
        end
        A = Wp(k-1,:); B = Wp(k,:); AB = B - A;
        t = min(max(((P(i,:) - A)*AB.')/(AB*AB.'), 0), 1);
        cte(i) = norm(P(i,:) - (A + t*AB)); idx(i) = k;
    end
end

function tf = onLeg(g, A, B)
% sub-goal of the segmenter lies (up to the 0.3 m tolerance) on the leg A-B
    AB = B - A; t = ((g - A)*AB.')/(AB*AB.');
    tf = t >= -0.05 && t <= 1.05 && norm(g - (A + t*AB)) < 0.5;
end
