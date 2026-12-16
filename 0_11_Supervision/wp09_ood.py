# Author: Hobbani
"""WP09: input-domain analysis of the segmentation/fallback ablation (Table 9, Fig. 13).

Uses only saved data: 0_1_Measurements_Nested/nested_nmpc_training_norm.mat (training features)
and 0_4_Stability_Terminal_Neuro/nested_neuro_nmpc_fallback_data.mat (four ablation runs).
Run from the repository root:  python -I 0_11_Supervision/wp09_ood.py
Needs numpy and scipy. No simulation is run; numbers go into Sec. 3.4 and 4.2 of the WP09 manuscript.
"""

import os
import sys

import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wp09_seg import subgoals

TOL, LSEG = 0.3, 20.0
HALF = np.array(
    [0.5, 0.05, 0.025, 0.025]
)  # neighbourhood half-widths: e_p [m], e_theta [rad], v_l, v_r [m/s]
NMIN = 10  # covered: at least NMIN training samples in the neighbourhood


def load(p):
    keys = [
        "Xmin",
        "Xmax",
        "Xn",
        "sim_results",
        "x_pos",
        "y_pos",
        "x_set",
        "y_set",
        "x_waypoint_nn",
        "y_waypoint_nn",
        "theta_pos",
        "v_left_act",
        "v_right_act",
    ]
    return sio.loadmat(p, squeeze_me=True, struct_as_record=False, variable_names=keys)


T = load("0_1_Measurements_Nested/nested_nmpc_training_norm.mat")
Xmin, Xmax = T["Xmin"], T["Xmax"]
X = Xmin + (T["Xn"] + 1) / 2 * (Xmax - Xmin)  # physical training features [e_p, e_theta, v_l, v_r]
tree = cKDTree(X / HALF)


def count(F):
    return np.asarray(tree.query_ball_point(F / HALF, r=1.0, p=np.inf, return_length=True))


print("== Training set: %d samples" % len(X))
ep = X[:, 0]
print(
    "  e_p max %.2f m; P95 %.2f, P98 %.2f, P99 %.2f m; share > %.0f m: %.2f %%"
    % (ep.max(), *np.percentile(ep, [95, 98, 99]), LSEG, 100 * (ep > LSEG).mean())
)
print("  percentile rank of 20 m: %.1f" % (100 * (ep <= LSEG).mean()))
ae = np.abs(X[:, 1])
print(
    "  |e_theta|: P50 %.3f, P90 %.3f, P95 %.3f, P99 %.3f rad; share > 0.19 rad %.1f %%"
    % (*np.percentile(ae, [50, 90, 95, 99]), 100 * (ae > 0.19).mean())
)
far = ep > 10
print(
    "  among e_p > 10 m: share |e_theta| > 0.19 rad %.2f %%, > 0.5 rad %.2f %%"
    % (100 * (ae[far] > 0.19).mean(), 100 * (ae[far] > 0.5).mean())
)
cself = count(X) - 1
print(
    "  self-coverage (>= %d neighbours excl. self): %.1f %%" % (NMIN, 100 * (cself >= NMIN).mean())
)

D = load("0_4_Stability_Terminal_Neuro/nested_neuro_nmpc_fallback_data.mat")
R = D["sim_results"]
print("\n== Goal distance seen by the network (samples outside the 0.3 m goal circle)")
for r in R:
    if r.do_segmenter:
        gx, gy = subgoals(r.simtime, r.x_pos, r.y_pos, r.x_set, r.y_set, LSEG, TOL)
    else:
        gx, gy = r.x_set.astype(float), r.y_set.astype(float)
    e = np.hypot(gx - r.x_pos, gy - r.y_pos)
    act = e >= TOL
    fb = r.nn_fb_active > 0.5
    nnin = act & ~fb if r.do_fallback else act  # samples on which the network command is applied
    beyond = e > Xmax[0]
    print(
        "  seg %d fb %d: max e_p %.1f m | e_p > %.2f m (training max): %.1f %% of active samples (%.0f s); "
        "applied network samples beyond: %.1f %% | e_p > 20 m: %.1f %% | fallback/monitor share beyond %.1f %% vs within %.1f %%"
        % (
            r.do_segmenter,
            r.do_fallback,
            e[act].max(),
            Xmax[0],
            100 * beyond[act].mean(),
            0.1 * (beyond & act).sum(),
            100 * beyond[nnin].mean(),
            100 * (e[act] > LSEG).mean(),
            100 * fb[act & beyond].mean() if (act & beyond).any() else float("nan"),
            100 * fb[act & ~beyond].mean(),
        )
    )

print(
    "\n== Joint coverage, segmentation on / fallback off (exact network features saved for this run)"
)
r = R[3]
assert r.do_segmenter == 1 and r.do_fallback == 0
assert np.allclose(D["x_pos"], r.x_pos)
# The logged e_p/e_theta refer to the base waypoint on the first sub-segment of a split leg (logging only);
# the network receives the distance and bearing to the sub-goal x/y_waypoint_nn. With these features the
# deployed network (nn1layer_best_trainlm.m) reproduces v_left_nn/v_right_nn to machine precision.
xw, yw, th = D["x_waypoint_nn"], D["y_waypoint_nn"], D["theta_pos"]
gx, gy = subgoals(r.simtime, r.x_pos, r.y_pos, r.x_set, r.y_set, LSEG, TOL)
assert np.allclose(gx, xw) and np.allclose(gy, yw)  # segmenter reconstruction is exact
F = np.c_[
    np.hypot(xw - r.x_pos, yw - r.y_pos),
    np.angle(np.exp(1j * (np.arctan2(yw - r.y_pos, xw - r.x_pos) - th))),
    D["v_left_act"],
    D["v_right_act"],
]
act = F[:, 0] >= TOL
c = count(F)
cov = c >= NMIN
mon = r.nn_fb_active > 0.5
aet = np.abs(F[:, 1])
print(
    "  e_p max %.2f m (segment length <= %.0f m); range violations per feature: %s"
    % (
        F[act, 0].max(),
        LSEG,
        [int(((F[act, i] < Xmin[i]) | (F[act, i] > Xmax[i])).sum()) for i in range(4)],
    )
)
print(
    "  covered: %.1f %% of active samples; uncovered %.1f %% (%.0f s)"
    % (100 * cov[act].mean(), 100 * (~cov[act]).mean(), 0.1 * (act & ~cov).sum())
)
turn = aet > 0.19
print(
    "  uncovered share in turns (|e_theta| > 0.19): %.1f %%, on straight legs: %.1f %%; turns hold %.0f %% of the uncovered samples"
    % (
        100 * (~cov[act & turn]).mean(),
        100 * (~cov[act & ~turn]).mean(),
        100 * turn[act & ~cov].mean(),
    )
)
print(
    "  monitor: P(reject | uncovered) %.2f, P(reject | covered) %.2f; uncovered samples the monitor accepts: %.1f %% of uncovered (%.0f s)"
    % (
        mon[act & ~cov].mean(),
        mon[act & cov].mean(),
        100 * (~mon[act & ~cov]).mean(),
        0.1 * (act & ~cov & ~mon).sum(),
    )
)
acc_unc = act & ~cov & ~mon
print(
    "  accepted-but-uncovered: median e_p %.1f m, median |e_theta| %.3f rad, median (v_l+v_r)/2 %.2f m/s"
    % (np.median(F[acc_unc, 0]), np.median(aet[acc_unc]), np.median(F[acc_unc, 2:].mean(1)))
)
# where along the segment: time since the active target changed
chg = np.r_[0, np.where((np.diff(xw) != 0) | (np.diff(yw) != 0))[0] + 1]
since = np.zeros(len(xw))
idx = np.searchsorted(chg, np.arange(len(xw)), side="right") - 1
since = 0.1 * (np.arange(len(xw)) - chg[idx])
print(
    "  uncovered samples within 15 s after a target change: %.0f %%"
    % (100 * (since[act & ~cov] <= 15).mean())
)
for nmin, hw in [(1, 1.0), (10, 2.0), (10, 0.5), (30, 1.0)]:
    tr = cKDTree(X / (HALF * hw))
    cc = np.asarray(tr.query_ball_point(F / (HALF * hw), r=1.0, p=np.inf, return_length=True))
    print(
        "  sensitivity n>=%d, box x%.1f: uncovered %.1f %% (turns %.0f %%, straight %.0f %%), monitor accepts %.0f %% of them"
        % (
            nmin,
            hw,
            100 * (cc[act] < nmin).mean(),
            100 * (cc[act & turn] < nmin).mean(),
            100 * (cc[act & ~turn] < nmin).mean(),
            100 * (~mon[act & (cc < nmin)]).mean(),
        )
    )

print("\n== Factorial reading of Table 9 (R^2 in %)")
M = {(r.do_segmenter, r.do_fallback): (r.metrics.R_squared, r.metrics.RMSE) for r in R}
R2 = {k: v[0] for k, v in M.items()}
print("  ", {k: round(v, 2) for k, v in R2.items()})
print(
    "  segmentation effect: with fb %.2f, without fb %.2f pp"
    % (R2[1, 1] - R2[0, 1], R2[1, 0] - R2[0, 0])
)
print(
    "  fallback effect: with seg %.2f, without seg %.2f pp"
    % (R2[1, 1] - R2[1, 0], R2[0, 1] - R2[0, 0])
)
print(
    "  main effects: seg %.2f, fb %.2f, interaction (fb effect with seg minus without) %.2f pp"
    % (
        (R2[1, 1] + R2[1, 0] - R2[0, 1] - R2[0, 0]) / 2,
        (R2[1, 1] + R2[0, 1] - R2[1, 0] - R2[0, 0]) / 2,
        (R2[1, 1] - R2[1, 0]) - (R2[0, 1] - R2[0, 0]),
    )
)

print(
    "\n== Nominal comparison (Fig. 8), 0_6_Simulation_Results: no segmentation, no supervisor; saved features = Neuro-NMPC run"
)
N = load("0_6_Simulation_Results/nested_terminal_neuro_nmpc_simulation_data.mat")
e = np.hypot(N["x_set"] - N["x_pos"], N["y_set"] - N["y_pos"])
act = e >= TOL
print(
    "  longest goal distance %.2f m; beyond the training maximum during %.1f s"
    % (e.max(), 0.1 * (act & (e > Xmax[0])).sum())
)
print(
    "  disturbance tests (Fig. 11): transition (0,0)->(7,7), initial goal distance %.2f m (training P50 %.2f m)"
    % (np.hypot(7, 7), np.median(ep))
)
