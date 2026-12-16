# Author: Hobbani
import numpy as np


def subgoals(t, x, y, xs, ys, L=20.0, tol=0.3):
    """Segmenter target: each leg is split once, at activation, into ceil(len/L) equal parts from the robot position."""
    N = len(t)
    gx = np.zeros(N)
    gy = np.zeros(N)
    cur = None
    queue = []
    base = (None, None)
    for k in range(N):
        b = (xs[k], ys[k])
        if b != base:
            base = b
            p0 = np.array([x[k], y[k]])
            g = np.array(b, float)
            Lk = np.linalg.norm(g - p0)
            n = max(1, int(np.ceil(Lk / L - 1e-9)))
            queue = [p0 + (j / n) * (g - p0) for j in range(1, n + 1)]
            cur = queue.pop(0)
        elif queue and np.hypot(cur[0] - x[k], cur[1] - y[k]) < tol:
            cur = queue.pop(0)
        gx[k], gy[k] = cur
    return gx, gy
