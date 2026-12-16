# Author: Hobbani
import re

import numpy as np


def parse_net(path):
    with open(path, encoding="utf-8") as file:
        s = file.read()

    def arr(name):
        m = re.search(re.escape(name) + r"\s*=\s*\[(.*?)\];", s, re.S)
        txt = m.group(1)
        rows = [r for r in txt.split(";") if r.strip()]
        return np.array([[float(v) for v in re.split(r"[\s,]+", r.strip()) if v] for r in rows])

    P = {
        k: arr(k)
        for k in [
            "x1_step1.xoffset",
            "x1_step1.gain",
            "b1",
            "IW1_1",
            "b2",
            "LW2_1",
            "y1_step1.gain",
            "y1_step1.xoffset",
        ]
    }
    P["xymin"] = float(re.search(r"x1_step1.ymin\s*=\s*(\S+);", s).group(1))
    P["yymin"] = float(re.search(r"y1_step1.ymin\s*=\s*(\S+);", s).group(1))
    P["act"] = "radbas" if "radbas_apply" in s else "tansig"
    return P


def net(P, X):  # X: N x 4 already normalised to [-1,1] by Xmin/Xmax
    xp = (X.T - P["x1_step1.xoffset"]) * P["x1_step1.gain"] + P["xymin"]
    n = P["b1"] + P["IW1_1"] @ xp
    a = np.exp(-n * n) if P["act"] == "radbas" else 2 / (1 + np.exp(-2 * n)) - 1
    y = P["b2"] + P["LW2_1"] @ a
    return (((y - P["yymin"]) / P["y1_step1.gain"]) + P["y1_step1.xoffset"]).T
