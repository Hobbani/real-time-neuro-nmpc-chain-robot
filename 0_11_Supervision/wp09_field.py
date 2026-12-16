# Author: Hobbani
"""WP08/WP09 on the robot: executed fallback and input coverage of Neuro-NMPC in the field runs of 5 Dec 2026.

The firmware of 3 Dec runs the waypoint segmentation (d_max = 20 m) and the sliding-mode fallback and logs
/smc_fallback_active, /wp_segmenter_x|y and the raw network output /v_left|right_nn_raw. This script
  1. rebuilds the network input z = [e_p, e_theta, v_l, v_r] from the logged states and checks it against
     the logged raw output of the deployed network (nn1layer_best_trainlm.m),
  2. gives the executed fallback share and episodes per scenario,
  3. applies the coverage measure of wp09_ood.py (training samples within +-0.5 m, +-0.05 rad,
     +-0.025 m/s around z; covered if at least 10) to every control step outside the goal circle,
  4. writes the per-step table for the figure (Plot_Field_Fallback_WP08.m) to WP09_field_steps.csv.
Run from the repository root:  python -I 0_11_Supervision/wp09_field.py [campaign folder]
Needs numpy and scipy.
"""

import csv
import glob
import os
import re
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "0_8_Real_World_Tests"))
from wp08_nnlib import net, parse_net  # noqa: E402

CAMP = (
    sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "0_8_Real_World_Tests", "2026-12-05")
)
TOL, LSEG, VMAX, THBAR = 0.3, 20.0, 0.4, 0.19
HALF = np.array([0.5, 0.05, 0.025, 0.025])
NMIN = 10


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


T = sio.loadmat(
    os.path.join(ROOT, "0_1_Measurements_Nested", "nested_nmpc_training_norm.mat"),
    squeeze_me=True,
    variable_names=["Xmin", "Xmax", "Xn"],
)
Xmin, Xmax = T["Xmin"], T["Xmax"]
Xtr = Xmin + (T["Xn"] + 1) / 2 * (Xmax - Xmin)
tree = cKDTree(Xtr / HALF)
P = parse_net(os.path.join(ROOT, "0_8_Real_World_Tests", "nn1layer_best_trainlm.m"))


def count(F, tr=tree, half=HALF):
    return np.asarray(tr.query_ball_point(F / half, r=1.0, p=np.inf, return_length=True))


def read(con, topic, kind="d"):
    tid = con.execute("select id from topics where name=?", (topic,)).fetchone()[0]
    rows = con.execute(
        "select timestamp,data from messages where topic_id=? order by timestamp", (tid,)
    ).fetchall()
    t = np.array([r[0] for r in rows]) * 1e-9
    v = np.array(
        [(r[1][4] != 0) if kind == "b" else struct.unpack_from("<d", r[1], 4)[0] for r in rows],
        float,
    )
    return t, v


def nearest(tq, t, v):
    i = np.clip(np.searchsorted(t, tq), 1, len(t) - 1)
    return v[np.where(np.abs(t[i - 1] - tq) <= np.abs(t[i] - tq), i - 1, i)]


def load(db):
    con = sqlite3.connect(Path(db).resolve().as_uri() + "?immutable=1", uri=True)
    tr, nl = read(con, "/v_left_nn_raw")  # one message per control step
    R = {"t": tr - tr[0], "nn_l": nl, "nn_r": nearest(tr, *read(con, "/v_right_nn_raw"))}
    for k, kind in [
        ("smc_fallback_active", "b"),
        ("goal_reached", "b"),
        ("do_auto_nav", "b"),
        ("wp_segmenter_x", "d"),
        ("wp_segmenter_y", "d"),
        ("x_set", "d"),
        ("y_set", "d"),
        ("odom_x", "d"),
        ("odom_y", "d"),
        ("odom_theta", "d"),
        ("left_motor_vel_f", "d"),
        ("right_motor_vel_f", "d"),
        ("left_nnmpc_vel_set", "d"),
        ("right_nnmpc_vel_set", "d"),
    ]:
        R[k] = nearest(tr, *read(con, "/" + k, kind))
    con.close()
    return R


def features(R, lag):
    dx, dy = R["wp_segmenter_x"] - R["odom_x"], R["wp_segmenter_y"] - R["odom_y"]
    F = np.c_[
        np.hypot(dx, dy),
        wrap(np.arctan2(dy, dx) - R["odom_theta"]),
        R["left_motor_vel_f"],
        R["right_motor_vel_f"],
    ]
    return np.r_[np.repeat(F[:1], lag, 0), F[: len(F) - lag]] if lag else F


def episodes(f, dt=0.1):
    d = np.diff(np.r_[0, f.astype(int), 0])
    return (np.where(d == -1)[0] - np.where(d == 1)[0]) * dt


rows, steps = [], []
for db in sorted(glob.glob(os.path.join(CAMP, "sc*", "*ctrl5_NeuroNMPC*", "*.db3"))):
    sc = int(re.search(r"sc(\d)_auto", db).group(1)) + 1
    R = load(db)
    # network input: which lag reproduces the logged raw network output?
    err = {}
    for lag in (0, 1, 2):
        F = features(R, lag)
        Y = net(P, 2 * (F - Xmin) / (Xmax - Xmin) - 1)
        err[lag] = np.median(np.abs(Y - np.c_[R["nn_l"], R["nn_r"]]).max(1))
    lag = min(err, key=err.get)
    F = features(R, lag)
    act = (R["do_auto_nav"] > 0) & (R["goal_reached"] == 0) & (F[:, 0] >= TOL)
    fb = R["smc_fallback_active"] > 0
    cov = count(F) >= NMIN
    raw = np.c_[R["nn_l"], R["nn_r"]]
    clip = np.abs(raw - np.clip(raw, -VMAX, VMAX)).max(1) > 0.01
    ep = episodes(fb & act)
    rows.append(
        dict(
            bag=Path(db).parent.name,
            sc=sc,
            lag=lag,
            err=err[lag],
            n=act.sum(),
            fb=100 * fb[act].mean(),
            eps=len(ep),
            ep_med=np.median(ep) if len(ep) else 0,
            ep_max=ep.max() if len(ep) else 0,
            epmax=F[act, 0].max(),
            unc=100 * (~cov[act]).mean(),
            p_fb_unc=fb[act & ~cov].mean(),
            p_fb_cov=fb[act & cov].mean(),
            acc_unc=100 * (~fb[act & ~cov]).mean(),
            clip=100 * clip[act & ~fb].mean(),
            turn_unc=100 * (~cov[act & (np.abs(F[:, 1]) > THBAR)]).mean(),
            str_unc=100 * (~cov[act & (np.abs(F[:, 1]) <= THBAR)]).mean(),
            fb_turn=100 * fb[act & (np.abs(F[:, 1]) > THBAR)].mean(),
            fb_str=100 * fb[act & (np.abs(F[:, 1]) <= THBAR)].mean(),
        )
    )
    run = os.path.basename(os.path.dirname(db))
    for k in np.where(act)[0]:
        steps.append(
            (
                sc,
                run,
                R["t"][k],
                F[k, 0],
                F[k, 1],
                fb[k],
                cov[k],
                F[k, 2],
                F[k, 3],
                R["odom_x"][k],
                R["odom_y"][k],
                R["wp_segmenter_x"][k],
                R["wp_segmenter_y"][k],
                R["x_set"][k],
                R["y_set"][k],
            )
        )

if any(sum(r["sc"] == s for r in rows) != 6 for s in range(1, 6)):
    raise ValueError("Expected six Neuro-NMPC runs per scenario")
with open(os.path.join(HERE, "field_supervision.csv"), "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

print("== Neuro-NMPC field runs in %s: %d runs" % (CAMP, len(rows)))
print(
    "  network input lag that reproduces /v_*_nn_raw: %s; median |net - logged| %.2e m/s (worst run %.2e)"
    % (
        sorted({r["lag"] for r in rows}),
        np.median([r["err"] for r in rows]),
        max(r["err"] for r in rows),
    )
)
print(
    "\n  Scen | runs | fb share [%] mean+-SD | episodes/run | median ep [s] | longest [s] | max e_p [m] | "
    "uncovered [%] | P(fb|unc) | P(fb|cov) | unc. accepted [%] | clipped [%] | fb turn/straight [%]"
)
for sc in sorted({r["sc"] for r in rows}):
    S = [r for r in rows if r["sc"] == sc]

    def m(k):
        return np.mean([r[k] for r in S])

    print(
        "   %d   |  %d   | %5.1f +- %.1f | %5.1f | %4.1f | %4.1f | %5.1f | %5.1f | %.2f | %.3f | %5.1f | %4.1f | %5.1f / %4.1f"
        % (
            sc,
            len(S),
            m("fb"),
            np.std([r["fb"] for r in S], ddof=1),
            m("eps"),
            m("ep_med"),
            max(r["ep_max"] for r in S),
            max(r["epmax"] for r in S),
            m("unc"),
            m("p_fb_unc"),
            m("p_fb_cov"),
            m("acc_unc"),
            m("clip"),
            m("fb_turn"),
            m("fb_str"),
        )
    )
A = np.array([(s[3], s[4], s[5], s[6], s[7], s[8]) for s in steps], float)
ae = np.abs(A[:, 1])
fbv = A[:, 2] > 0
covv = A[:, 3] > 0
print(
    "\n  all scenarios: %d steps outside the goal circle, uncovered %.1f %%, of them in turns (|e_theta| > %.2f) %.0f %%"
    % (len(A), 100 * (~covv).mean(), THBAR, 100 * (ae[~covv] > THBAR).mean())
)
print(
    "  fallback while covered %.1f %%, while uncovered %.1f %%; uncovered steps the monitor accepts %.1f %%"
    % (100 * fbv[covv].mean(), 100 * fbv[~covv].mean(), 100 * (~fbv[~covv]).mean())
)
print(
    "  fallback below |e_theta| = 0.05 rad: %.2f %%; above 0.1 rad: %.1f %%"
    % (100 * fbv[ae < 0.05].mean(), 100 * fbv[ae > 0.1].mean())
)
Fall = A[:, [0, 1, 4, 5]]
for nmin, hw in [(1, 1.0), (10, 2.0), (10, 0.5), (30, 1.0)]:
    cc = count(Fall, cKDTree(Xtr / (HALF * hw)), HALF * hw)
    unc = cc < nmin
    print(
        "  sensitivity n>=%d, box x%.1f: uncovered %.1f %% (turns %.0f %%, straight %.0f %%), fallback on %.0f %% of them"
        % (
            nmin,
            hw,
            100 * unc.mean(),
            100 * unc[ae > THBAR].mean(),
            100 * unc[ae <= THBAR].mean(),
            100 * fbv[unc].mean(),
        )
    )

with open(os.path.join(HERE, "WP09_field_steps.csv"), "w") as fh:
    fh.write(
        "scenario,run,t,e_p,e_theta,fallback,covered,v_l,v_r,x,y,x_target,y_target,x_wp,y_wp\n"
    )
    for s in steps:
        fh.write("%d,%s,%.1f,%.4f,%.5f,%d,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f\n" % s)
print("\n  per-step table: %s" % os.path.join(HERE, "WP09_field_steps.csv"))
