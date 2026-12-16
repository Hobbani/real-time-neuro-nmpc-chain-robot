# Author: Hobbani
# WP08 cross-check of Auto_Nav_Fallback_Replay_WP08.m in Python (reads the .db3 bags directly).
# Passive replay of neuro_fallback_control_smc on the 60 runs of 29 Nov 2026.
# Usage: python3 wp08_field_replay.py [campaign_folder]   (prints per-run and summary numbers)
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

S = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S, "2026-11-29")
m = sio.loadmat(os.path.join(S, "Horizion_Chain_Model.mat"))
dT = 0.1


def cl(A, B, C, Kp, Ki):
    Ac = np.block([[A - B @ (Kp * C), B * Ki], [-dT * C, np.ones((1, 1))]])
    Bc = np.vstack([B * Kp, [[dT]]])
    Cc = np.hstack([C, [[0]]])
    return Ac, Bc, Cc


Al, Bl, Cl = cl(m["Al"], m["Bl"], m["Cl"].astype(float), 0.093191, 1.8638)
Ar, Br, Cr = cl(m["Ar"], m["Br"], m["Cr"].astype(float), 0.074915, 1.4983)


def gain(A, C, q=0.001, r=0.5):
    P = np.eye(4)
    for _ in range(2000):
        K = P @ C.T / (C @ P @ C.T + r)
        Pp = (np.eye(4) - K @ C) @ P
        P = A @ Pp @ A.T + q * np.eye(4)
    return P @ C.T / (C @ P @ C.T + r)


Ll, Lr = gain(Al, Cl), gain(Ar, Cr)
topics = dict(
    do_auto_nav="bool",
    left_ctrl_vel_set="f",
    right_ctrl_vel_set="f",
    left_motor_vel_f="f",
    right_motor_vel_f="f",
    odom_theta="f",
    odom_x="f",
    odom_y="f",
    x_set="f",
    y_set="f",
)


def load(db):
    c = sqlite3.connect(Path(db).resolve().as_uri() + "?immutable=1", uri=True)
    tid = {n: i for i, n in c.execute("select id,name from topics")}
    D = {}
    for k, ty in topics.items():
        rows = c.execute(
            "select timestamp,data from messages where topic_id=? order by timestamp",
            (tid["/" + k],),
        ).fetchall()
        t = np.array([r[0] for r in rows]) * 1e-9
        y = np.array(
            [(r[1][4] != 0) if ty == "bool" else struct.unpack("<d", r[1][4:12])[0] for r in rows],
            float,
        )
        t, iu = np.unique(t, return_index=True)
        D[k] = (t, y[iu])
    t0 = max(v[0][0] for v in D.values())
    t1 = min(v[0][-1] for v in D.values())
    tg = np.arange(t0, t1 + 1e-9, dT)
    R = {"t": tg - tg[0]}

    def zoh(t, y):
        i = np.searchsorted(t, tg, side="right") - 1
        return y[np.clip(i, 0, len(y) - 1)]

    for k, ty in topics.items():
        t, y = D[k]
        if ty == "bool":
            R[k] = zoh(t, y)
        elif k == "odom_theta":
            R[k] = np.angle(np.exp(1j * np.interp(tg, t, np.unwrap(y))))
        else:
            R[k] = np.interp(tg, t, y)
    R["xs"] = zoh(*D["x_set"])
    R["ys"] = zoh(*D["y_set"])
    # debounce: x_set and y_set arrive on separate topics; a goal held < 3 samples is a mixed transient
    g = np.c_[R["xs"], R["ys"]]
    ch = np.r_[0, np.where(np.any(np.diff(g, axis=0) != 0, axis=1))[0] + 1, len(g)]
    for a, b in reversed(list(zip(ch[:-1], ch[1:]))):
        if b - a < 3 and b < len(g):
            g[a:b] = g[b]
    R["xs"], R["ys"] = g[:, 0].copy(), g[:, 1].copy()
    return R


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def replay(R, lag=1):
    n = len(R["t"])
    U = np.c_[R["left_ctrl_vel_set"], R["right_ctrl_vel_set"]]
    Y = np.c_[R["left_motor_vel_f"], R["right_motor_vel_f"]]
    xl = np.zeros((4, 1))
    xr = np.zeros((4, 1))
    XL = np.zeros((n, 4))
    XR = np.zeros((n, 4))
    ve = np.full((n, 2), np.nan)
    for k in range(n):
        xl = xl + Ll * (Y[k, 0] - (Cl @ xl).item())
        xr = xr + Lr * (Y[k, 1] - (Cr @ xr).item())
        XL[k] = xl[:, 0]
        XR[k] = xr[:, 0]
        xl = np.zeros((4, 1)) if U[k, 0] == 0 else Al @ xl + Bl * U[k, 0]
        xr = np.zeros((4, 1)) if U[k, 1] == 0 else Ar @ xr + Br * U[k, 1]
        if k < n - 1:
            ve[k + 1] = [xl[0, 0] - Y[k + 1, 0], xr[0, 0] - Y[k + 1, 1]]
    act = np.zeros(n, bool)
    rej = np.zeros(n, bool)
    why = np.zeros((n, 3), bool)
    e = np.full(n, np.nan)
    for k in range(lag, n):
        j = k - lag
        if R["do_auto_nav"][j] == 0:
            continue
        dx = R["xs"][j] - R["odom_x"][j]
        dy = R["ys"][j] - R["odom_y"][j]
        if np.hypot(dx, dy) < 0.3:
            continue
        act[k] = True
        th = R["odom_theta"][j]
        u = U[k]
        xl1 = np.zeros(4) if u[0] == 0 else Al @ XL[j] + Bl[:, 0] * u[0]
        xr1 = np.zeros(4) if u[1] == 0 else Ar @ XR[j] + Br[:, 0] * u[1]
        om = (xr1[0] - xl1[0]) / 0.785
        thd = np.arctan2(dy, dx)
        ep = wrap(thd - wrap(th + om * dT))
        e0 = wrap(thd - th)
        ins = abs(ep) <= max(np.deg2rad(5), 0.1 * abs(e0))
        imp = abs(ep) <= abs(e0) + np.deg2rad(2)
        z = abs(u[0]) < 1e-6 and abs(u[1]) < 1e-6
        rej[k] = not (ins and imp and not z)
        why[k] = [not ins, not imp, z]
        e[k] = abs(e0)
    m_ = rej & act
    d = np.diff(np.r_[0, m_.astype(int), 0])
    s0 = np.where(d == 1)[0]
    s1 = np.where(d == -1)[0] - 1
    a = np.where(act)[0]
    rj = rej[a]
    ea = e[a]
    gch = np.r_[0, np.where((np.diff(R["xs"]) != 0) | (np.diff(R["ys"]) != 0))[0] + 1]
    legs = np.hypot(R["xs"][gch] - R["odom_x"][gch], R["ys"][gch] - R["odom_y"][gch])
    nr = max(rj.sum(), 1)
    return dict(
        demand=100 * rj.mean(),
        ep=len(s0),
        longest=max((R["t"][s1] - R["t"][s0]), default=0),
        tol=100 * why[a[rj], 0].sum() / nr,
        imp=100 * why[a[rj], 1].sum() / nr,
        zero=100 * why[a[rj], 2].sum() / nr,
        pbig=rj[ea > 0.1].mean() if (ea > 0.1).any() else np.nan,
        psmall=rj[ea < 0.05].mean() if (ea < 0.05).any() else np.nan,
        maxleg=legs.max(),
        vrmse=np.sqrt(np.nanmean(ve[act] ** 2)),
        fe=100 * np.mean(ea > 0.19),
        n=len(a),
        e=ea,
        r=rj,
    )


out = []
for db in sorted(glob.glob(root + "/sc*/sc*_auto_nav_ctrl*/*.db3")):
    nm = os.path.basename(os.path.dirname(db))
    mo = re.match(r"sc(\d)_auto_nav_ctrl(\d)_", nm)
    sc, mode = int(mo[1]) + 1, int(mo[2])
    R = load(db)
    r = replay(R)
    r.update(bag=nm, sc=sc, ctrl=["Terminal", "Nested", "Neuro"][mode - 3])
    out.append(r)
    print(
        f"sc{sc} {r['ctrl']:8s} dem {r['demand']:5.2f} ep {r['ep']:3d} long {r['longest']:5.1f} tol {r['tol']:5.1f} imp {r['imp']:5.1f} zero {r['zero']:5.1f} pbig {r['pbig']:.3f} psm {r['psmall']:.3f} leg {r['maxleg']:5.2f} vrmse {r['vrmse']:.4f} |e|>0.19 {r['fe']:.1f}",
        flush=True,
    )
if len(out) != 60:
    raise ValueError("Expected 60 November bags")
with open(os.path.join(S, "monitor_replay.csv"), "w", newline="") as fh:
    writer = csv.DictWriter(
        fh, fieldnames=["bag", "sc", "ctrl", "n", "demand", "ep"], extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(out)
print("\nsummary")
for sc in range(1, 5):
    for c in ["Terminal", "Nested", "Neuro"]:
        X = [o for o in out if o["sc"] == sc and o["ctrl"] == c]
        d = np.array([o["demand"] for o in X])
        print(
            sc,
            c,
            len(X),
            f"{d.mean():.2f}+-{d.std(ddof=1):.2f} ep {np.mean([o['ep'] for o in X]):.1f} long {np.mean([o['longest'] for o in X]):.1f} pbig {np.nanmean([o['pbig'] for o in X]):.3f} psm {np.nanmean([o['psmall'] for o in X]):.3f} leg {max(o['maxleg'] for o in X):.2f}",
        )
for c in ["Terminal", "Nested", "Neuro"]:
    e = np.concatenate([o["e"] for o in out if o["ctrl"] == c])
    r = np.concatenate([o["r"] for o in out if o["ctrl"] == c])
    print(
        c,
        "pooled demand",
        100 * r.mean(),
        "bins",
        [
            (
                b,
                round(100 * r[(e >= b) & (e < b + 0.05)].mean(), 1)
                if ((e >= b) & (e < b + 0.05)).sum() > 20
                else None,
            )
            for b in np.arange(0, 0.5, 0.05)
        ],
    )
