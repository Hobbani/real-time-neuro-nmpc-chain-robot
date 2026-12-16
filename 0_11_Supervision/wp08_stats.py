# Author: Hobbani
"""WP08 cross-check: saturation and fallback statistics from the saved simulation workspaces.

Saturation and monitor statistics for Sections 3.4 and 4.2 and Table 13.
Run from the repository root:  python -I 0_11_Supervision/wp08_stats.py
Needs numpy and scipy only. No simulation is run.
"""

import numpy as np
import scipy.io as sio

VMAX, TS, CLIP = 0.4, 0.1, 0.01


def load(path):
    return sio.loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["sim_results", "v_left_nn", "v_right_nn"],
    )


def runs(mask):
    m = np.r_[0, mask.astype(int), 0]
    dm = np.diff(m)
    return np.where(dm == 1)[0], np.where(dm == -1)[0]


def episodes(t, mask):
    a, b = runs(mask)
    longest = max(
        [t[e - 1] - t[s] for s, e in zip(a, b)], default=0.0
    )  # convention of the original scripts
    return 100 * mask.mean(), len(a), longest, (b - a) * TS


def excess(L, R):
    return np.maximum(np.maximum(np.abs(L), np.abs(R)) - VMAX, 0.0)


print("== Nominal simulation (Fig. 9), 0_6_Simulation_Results, last run = Neuro-NMPC")
d = load("0_6_Simulation_Results/nested_terminal_neuro_nmpc_simulation_data.mat")
L, R = np.ravel(d["v_left_nn"]), np.ravel(d["v_right_nn"])
ex = excess(L, R)
cruise = np.minimum(L, R) > 0.35
print(
    "  clipped %.1f %%, >0.01: %.1f %%, peak %.3f m/s, cruise share of clipped %.0f %%"
    % (100 * (ex > 0).mean(), 100 * (ex > CLIP).mean(), ex.max(), 100 * cruise[ex > 0].mean())
)

print(
    "== Fig. 12 runs (segmentation + fallback on), 0_4_Stability_Terminal_Neuro/nested_neuro_nmpc_saturation_data.mat"
)
d = load("0_4_Stability_Terminal_Neuro/nested_neuro_nmpc_saturation_data.mat")
for r in d["sim_results"]:
    c = [c for c in np.atleast_1d(r.ctrl) if c.ctrl_name == "Neuro-NMPC"][0]
    ex = excess(c.v_left_nn, c.v_right_nn)
    fb = c.nn_fb_active > 0.5
    cruise = np.minimum(c.v_left_nn, c.v_right_nn) > 0.35
    share, n, longest, _ = episodes(c.simtime, fb)
    print(
        "  %s: clipped %.1f %%, cruise %.0f %%, applied >0.01 %.1f %%, raw peak during fallback %.3f, "
        "fallback %.1f %% in %d episodes, longest %.1f s"
        % (
            r.scenario_name,
            100 * (ex > 0).mean(),
            100 * cruise[ex > 0].mean(),
            100 * (ex[~fb] > CLIP).mean(),
            ex[fb].max(),
            share,
            n,
            longest,
        )
    )

print(
    "== Ablation (Fig. 13 / Table 9), 0_4_Stability_Terminal_Neuro/nested_neuro_nmpc_fallback_data.mat"
)
d = load("0_4_Stability_Terminal_Neuro/nested_neuro_nmpc_fallback_data.mat")
for r in d["sim_results"]:
    t, fb = r.simtime, r.nn_fb_active > 0.5
    applied = ~fb if r.do_fallback else np.ones_like(fb)
    ex = excess(r.v_left_nn, r.v_right_nn)
    share, n, longest, dur = episodes(t, fb)
    u = np.c_[r.v_left_set, r.v_right_set]
    du = np.abs(np.diff(u, axis=0)).max(1)
    sw = np.where(np.diff(fb.astype(int)) != 0)[0]
    rest = np.delete(du, sw)
    near = np.where((np.hypot(r.x_pos, r.y_pos) < 0.3) & (t > 50))[0]
    print(
        "  seg %d fb %d: R2 %.2f RMSE %.2f | fallback %.1f %% in %d ep., longest %.1f s, %d ep. < 1 s | "
        "applied clip>0.01 %.1f %% | %d switches, max jump %.2f, P99 between %.3f | arrival %.1f s"
        % (
            r.do_segmenter,
            r.do_fallback,
            r.metrics.R_squared,
            r.metrics.RMSE,
            share,
            n,
            longest,
            (dur < 1).sum(),
            100 * (ex[applied] > CLIP).mean(),
            len(sw),
            du[sw].max() if len(sw) else 0,
            np.percentile(rest, 99),
            t[near[0]],
        )
    )

print(
    "== Teacher-preservation runs (Table 13), 0_4_Stability_Terminal_Neuro (segmentation on, fallback off)"
)
d = load("0_4_Stability_Terminal_Neuro/nested_terminal_neuro_nmpc_saturation_fallback_data.mat")
for s, r in enumerate(d["sim_results"]):
    for k, c in enumerate(r.ctrl):
        sfx = "" if k == 0 else "_t"
        L, R = getattr(c, "v_left_nn" + sfx), getattr(c, "v_right_nn" + sfx)
        fb = getattr(c, "nn_fb_active" + sfx) > 0.5
        xw, yw = getattr(c, "x_waypoint_nn" + sfx), getattr(c, "y_waypoint_nn" + sfx)
        ex = excess(L, R)
        cruise = np.minimum(L, R) > 0.35
        moving = np.hypot(xw - c.x_pos, yw - c.y_pos) > 0.3
        et = np.abs(c.e_Theta)
        share, n, longest, _ = episodes(c.simtime, fb)
        print(
            "  Sc%d %s: sat %.2f %%, >0.01 %.2f %%, peak %.4f, cruise %.0f %% | monitor %.2f %%, longest %.1f s | "
            "P(reject | moving, |e|>0.1) %.3f, P(reject | moving, |e|<0.05) %.3f"
            % (
                s + 1,
                ["Nested", "Terminal"][k],
                100 * (ex > 0).mean(),
                100 * (ex > CLIP).mean(),
                ex.max(),
                100 * cruise[ex > 0].mean(),
                share,
                longest,
                fb[moving & (et > 0.1)].mean(),
                fb[moving & (et < 0.05)].mean(),
            )
        )

dth = TS * 2 * VMAX / 0.785
print(
    "== Lemma: T_s*omega_bar = %.3f rad, theta_bar = %.3f rad"
    % (dth, max(np.deg2rad(5) + dth, dth / 0.9))
)
