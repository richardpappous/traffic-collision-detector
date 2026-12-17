"""sweep_thresholds.py: try many threshold values at once (Phase 4 tuning).

Written by an AI assistant (Claude). It runs the experiments; choosing the
final values, and explaining why, is Richard's job.

For every combination of SLOWDOWN_MIN, STOP_SECONDS and STOP_SPEED below it:
  - scores the TUNE clips (crashes caught, alerts that weren't a crash, delay)
  - re-runs the made-up traps from check_rules.py (red-light queue, near miss,
    busy traffic, ...) and lists any that break
and saves everything to outputs/sweep_thresholds.csv.

    python sweep_thresholds.py
    python sweep_thresholds.py --closing     # only CLOSING_MIN, other thresholds as in collision_rules.py

It never looks at the test split. collision_rules.py itself isn't changed:
the values are swapped in only while this script runs.
"""

import argparse
import csv
import itertools
from pathlib import Path

import collision_rules as cr
import scenarios as sc
from evaluate import evaluate, load_labels, summary
from stitch import repair_tracks
from tracks import load_tracks

SLOWDOWN_MINS = [1.5, 1.0, 0.75, 0.5, 0.3]
STOP_SECONDS = [3.0, 2.0, 1.5, 1.0]
STOP_SPEEDS = [0.3, 0.5]
CLOSING_MINS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]   # 0 = closing-speed signal off
MIN_SCORE = 0.5


def set_thresholds(slowdown_min, stop_seconds, stop_speed, closing_min):
    cr.CLOSING_MIN = closing_min
    cr.SLOWDOWN_MIN = slowdown_min
    cr.STOP_SECONDS = stop_seconds
    cr.STOP_SPEED = stop_speed
    cr.stopped_for.__defaults__ = (stop_speed,)   # stopped_for keeps its own copy as a default


def broken_traps():
    """Names of made-up scenarios that give the wrong answer with the current thresholds."""
    broken = []
    for name, make in sc.SCENARIOS.items():
        tracks, crashes, _, _ = make()
        alerts = cr.detect_collisions(tracks, sc.FPS, min_score=MIN_SCORE)
        if crashes:
            ok = len(alerts) == 1 and crashes[0] - 1 <= alerts[0]["time_s"] <= crashes[0] + 10
        else:
            ok = not alerts
        if not ok:
            broken.append(name)
    return broken


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closing", action="store_true", help="sweep only CLOSING_MIN")
    args = p.parse_args()
    labels = load_labels("data/cadp/labels.csv", "tune")
    data = {}
    for video, crashes in labels.items():
        tracks, meta = load_tracks(Path("outputs") / Path(video).stem / "tracks.csv")
        tracks, _ = repair_tracks(tracks, meta["fps"])
        data[video] = (tracks, meta, crashes)

    rows = []
    if args.closing:
        combos = [(cr.SLOWDOWN_MIN, cr.STOP_SECONDS, cr.STOP_SPEED, c) for c in CLOSING_MINS]
    else:
        combos = [c + (cr.CLOSING_MIN,) for c in itertools.product(SLOWDOWN_MINS, STOP_SECONDS, STOP_SPEEDS)]
    for n, (slow, stop_s, stop_v, closing) in enumerate(combos, 1):
        set_thresholds(slow, stop_s, stop_v, closing)
        total, _ = evaluate(data, MIN_SCORE)
        recall, precision, _, delay = summary(total)
        traps = broken_traps()
        rows.append({"SLOWDOWN_MIN": slow, "STOP_SECONDS": stop_s, "STOP_SPEED": stop_v, "CLOSING_MIN": closing,
                     "caught": total["caught"], "crashes": total["crashes"],
                     "wrong_alerts": total["false"], "median_delay_s": round(delay, 1) if delay == delay else "",
                     "broken_traps": " ".join(traps)})
        print(f"[{n:2d}/{len(combos)}] slowdown {slow:<4} stop {stop_s:<3} s at < {stop_v} closing {closing:<3}: "
              f"caught {total['caught']}/{total['crashes']}, wrong alerts {total['false']}, "
              f"traps broken: {', '.join(traps) or 'none'}")

    out = Path("outputs/sweep_closing.csv" if args.closing else "outputs/sweep_thresholds.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
