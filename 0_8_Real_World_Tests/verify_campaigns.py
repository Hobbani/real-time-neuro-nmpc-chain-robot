"""Verify the repeated field campaigns and recompute pooled timing from ROS 2 bags."""
# Author: Hobbani

import csv
import hashlib
import re
import sqlite3
import struct
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = {3: "Terminal", 4: "Nested", 5: "Neuro"}
DESIGN = {"2026-11-29": (4, 5), "2026-12-05": (5, 6)}
SUPERVISOR = {
    "/segmenter_runtime",
    "/fallback_runtime",
    "/smc_fallback_active",
    "/wp_segmenter_x",
    "/wp_segmenter_y",
    "/v_left_nn_raw",
    "/v_right_nn_raw",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def samples(db, topic):
    """Read little-endian CDR scalars, preserving integer timestamps."""
    tid, kind = db.execute("SELECT id, type FROM topics WHERE name=?", (topic,)).fetchone()
    scalar = struct.Struct({"std_msgs/msg/Float64": "<d", "std_msgs/msg/Bool": "<?"}[kind])
    rows = db.execute(
        "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp", (tid,)
    )
    t, y = zip(*((stamp, scalar.unpack_from(data, 4)[0]) for stamp, data in rows))
    return np.asarray(t), np.asarray(y)


def align(stamps, values, nearest=False):
    t, y = values
    i = np.clip(np.searchsorted(t, stamps, side="right") - 1, 0, len(t) - 1)
    if nearest:
        j = np.minimum(i + 1, len(t) - 1)
        i = np.where(abs(t[j] - stamps) <= abs(t[i] - stamps), j, i)
    return y[i]


def evaluate(path, row, supervised):
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"{path} differs from the archived bag")
    metadata = path.with_name("metadata.yaml").read_text(encoding="utf-8")
    expected = int(re.search(r"(?m)^  message_count: (\d+)", metadata)[1])
    with closing(sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True)) as db:
        if (
            path.name not in metadata
            or db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] != expected
        ):
            raise ValueError(f"Inconsistent metadata in {path}")
        topics = {r[0] for r in db.execute("SELECT name FROM topics")}
        if supervised and not SUPERVISOR.issubset(topics):
            raise ValueError(f"Missing supervisor signals in {path}")
        t, runtime = samples(db, "/ctrl_runtime")
        active = align(t, samples(db, "/do_auto_nav")) & ~align(t, samples(db, "/goal_reached"))
        keep = active & (runtime > 0)
        if not keep.any():
            raise ValueError(f"No timed steps in {path}")
        for topic, value in [
            ("/ctrl_mode", int(row["mode"])),
            ("/scenario_id", int(row["scenario"]) - 1),
        ]:
            if np.median(align(t, samples(db, topic))[keep]) != value:
                raise ValueError(f"Unexpected {topic} in {path}")
        if supervised and row["mode"] == "5":
            for topic in ("/segmenter_runtime", "/fallback_runtime"):
                runtime += align(t, samples(db, topic), nearest=True)
        return runtime[keep] * 1000


def verify(date, scenarios, repeats):
    manifest = read_csv(ROOT / date / "runs.csv")
    runs = read_csv(ROOT / ("Sec44_" + date) / "Sec44_per_run.csv")
    by_name = {r["Bag"]: r for r in runs}
    expected = {
        (s, mode, rep)
        for s in range(1, scenarios + 1)
        for mode in MODES
        for rep in range(1, repeats + 1)
    }
    design = Counter((int(r["scenario"]), int(r["mode"]), int(r["repeat"])) for r in manifest)
    bags = {p.parent.name: p for p in (ROOT / date).glob("sc*/*/*.db3")}
    if (
        design != Counter(expected)
        or set(bags) != {r["bag"] for r in manifest}
        or len(bags) != len(expected)
    ):
        raise ValueError(f"Unexpected set of recordings for {date}")
    if set(by_name) != set(bags) or len(runs) != len(bags):
        raise ValueError(f"Unexpected set of per-run results for {date}")

    pooled = defaultdict(list)
    for row in manifest:
        bag = row["bag"]
        ctrl = MODES[int(row["mode"])]
        r = by_name[bag]
        if (r["Scenario"], r["Controller"], r["Repeat"]) != (row["scenario"], ctrl, row["repeat"]):
            raise ValueError(f"Incorrect trial assignment for {bag}")
        x = evaluate(bags[bag], row, date == "2026-12-05")
        if len(x) != int(r["RT_n"]) or not np.isclose(x.mean(), float(r["RT_mean_ms"]), atol=1e-8):
            raise ValueError(f"Timing mismatch for {bag}: {len(x)} samples, mean {x.mean():.9g} ms")
        pooled[ctrl].append(x)

    print(f"{date}: {len(bags)} verified recordings")
    summary = read_csv(ROOT / ("Sec44_" + date) / "Sec44_runtime_pooled.csv")
    if Counter(r["Controller"] for r in summary) != Counter(MODES.values()):
        raise ValueError("Expected one pooled result per controller")
    for r in summary:
        ctrl = r["Controller"]
        x = np.concatenate(pooled[ctrl])
        stats = [
            len(x),
            x.mean(),
            x.std(ddof=1),
            *np.percentile(x, [50, 95, 99]),
            x.max(),
            sum(x > 100),
        ]
        keys = ["n", "mean_ms", "sd_ms", "median_ms", "P95_ms", "P99_ms", "max_ms", "deadline_miss"]
        np.testing.assert_allclose(stats, [float(r["RT_" + k]) for k in keys], rtol=1e-7)
        print(
            f"  {ctrl:8s} n={len(x):5d}  mean={x.mean():.6f} ms  P99={stats[5]:.6f} ms  >100 ms={stats[-1]}"
        )


if __name__ == "__main__":
    for date, (scenarios, repeats) in DESIGN.items():
        verify(date, scenarios, repeats)
