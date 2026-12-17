"""evaluate.py: measure how well your rules work (Phase 4).

You need a labels file (see videos/labels_template.csv) listing each video,
whether it's for tuning or testing, and when each crash happens. Every video
must already be tracked (python track_video.py videos/<name>.mp4).

    python evaluate.py --labels videos/labels.csv --split tune     # while adjusting thresholds
    python evaluate.py --labels videos/labels.csv --split test     # ONCE, at the end
    python evaluate.py --labels videos/labels.csv --split tune --sweep

Try it now on the made-up scenarios:
    python scenarios.py
    python evaluate.py --labels outputs/labels_synthetic.csv

How alerts are scored:
- Alerts less than MERGE_S apart in the same video count as one event.
- A crash is CAUGHT if an event happens between 1 s before and 10 s after it.
- Any other event is a FALSE ALARM.
- Delay = seconds from the crash to the alert.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import collision_rules as cr
from stitch import repair_tracks
from tracks import load_tracks

MERGE_S = 5.0
EARLY_S, LATE_S = 1.0, 10.0


def load_labels(path, split):
    """{video: [crash times]}. Clips marked "?" (not labeled yet) or "skip" are left out."""
    videos, left_out = {}, set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if split and r.get("split", "").strip() != split:
                continue
            video, value = r["video"].strip(), r.get("crash_time_s", "").strip().lower()
            if value in ("?", "skip"):
                left_out.add(video)
                continue
            crashes = videos.setdefault(video, [])
            if value:
                crashes.append(float(value))
    if left_out:
        print(f"(Left out {len(left_out)} clip(s) marked '?' or 'skip')")
    return {v: c for v, c in videos.items() if v not in left_out}


def events_from(alerts):
    times = sorted(float(a["time_s"]) for a in alerts)
    events = []
    for t in times:
        if not events or t - events[-1] >= MERGE_S:
            events.append(t)
    return events


def score_video(events, crashes):
    caught, delays, used = 0, [], set()
    for c in crashes:
        hits = [k for k, e in enumerate(events) if c - EARLY_S <= e <= c + LATE_S]
        if hits:
            caught += 1
            delays.append(events[hits[0]] - c)
            used.update(hits)
    return caught, len(events) - len(used), delays


def evaluate(data, min_score):
    total = {"crashes": 0, "caught": 0, "events": 0, "false": 0, "hours": 0.0, "delays": []}
    per_video = []
    for name, (tracks, meta, crashes) in data.items():
        events = events_from(cr.detect_collisions(tracks, meta["fps"], min_score=min_score))
        caught, false, delays = score_video(events, crashes)
        per_video.append((name, len(crashes), caught, false, meta["duration_s"]))
        total["crashes"] += len(crashes)
        total["caught"] += caught
        total["events"] += len(events)
        total["false"] += false
        total["hours"] += meta["duration_s"] / 3600
        total["delays"] += delays
    return total, per_video


def summary(total):
    recall = total["caught"] / total["crashes"] if total["crashes"] else float("nan")
    true_events = total["events"] - total["false"]
    precision = true_events / total["events"] if total["events"] else float("nan")
    fa_hour = total["false"] / total["hours"] if total["hours"] else float("nan")
    delay = float(np.median(total["delays"])) if total["delays"] else float("nan")
    return recall, precision, fa_hour, delay


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True)
    p.add_argument("--split", default=None, help="'tune' or 'test' (default: all rows)")
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--sweep", action="store_true", help="try many min-score values and graph the trade-off")
    p.add_argument("--outputs", default="outputs", help="where the tracked videos are (default outputs)")
    p.add_argument("--no-repair", action="store_true", help="skip stitch.py (to compare with and without it)")
    args = p.parse_args()

    labels = load_labels(args.labels, args.split)
    if not labels:
        raise SystemExit(f"No rows in {args.labels}" + (f" with split = {args.split}" if args.split else ""))
    data = {}
    for video, crashes in labels.items():
        csv_path = Path(args.outputs) / Path(video).stem / "tracks.csv"
        if not csv_path.exists():
            raise SystemExit(f"{video} isn't tracked yet. Run:  python track_video.py videos/{video}")
        tracks, meta = load_tracks(csv_path)
        if not args.no_repair:
            tracks, _ = repair_tracks(tracks, meta["fps"])
        data[video] = (tracks, meta, crashes)

    total, per_video = evaluate(data, args.min_score)
    recall, precision, fa_hour, delay = summary(total)
    print(f"\nSplit: {args.split or 'all'} | {len(data)} videos, {total['hours'] * 60:.1f} minutes, "
          f"{total['crashes']} crashes | min_score = {args.min_score} | "
          f"track repair {'OFF' if args.no_repair else 'on'}\n")
    print(f"  {'video':<28} {'crashes':>7} {'caught':>6} {'false alarms':>12}")
    for name, n, caught, false, _ in per_video:
        print(f"  {name:<28} {n:>7} {caught:>6} {false:>12}")
    print(f"\n  Crashes caught (recall):      {total['caught']}/{total['crashes']}"
          + (f" = {recall:.0%}" if total["crashes"] else ""))
    print(f"  Alerts that were real (precision): "
          + (f"{precision:.0%}" if total["events"] else "no alerts"))
    print(f"  False alarms per hour:        {fa_hour:.2f}  ({total['false']} in {total['hours'] * 60:.1f} min)")
    print(f"  Median delay after impact:    " + (f"{delay:.1f} s" if total["delays"] else "n/a"))
    if total["hours"] < 1:
        print("\n  Note: under an hour of video, so false alarms per hour is a rough estimate.")

    if args.sweep:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        scores = np.round(np.linspace(0.05, 0.95, 19), 2)
        rows = []
        print(f"\n  {'min_score':>9} {'recall':>7} {'false/hour':>11}")
        for s in scores:
            r, _, fa, _ = summary(evaluate(data, s)[0])
            rows.append((s, r, fa))
            print(f"  {s:>9.2f} {r:>7.0%} {fa:>11.2f}")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r[2] for r in rows], [100 * r[1] for r in rows], "o-")
        for s, r, fa in rows[::3]:
            ax.annotate(f"{s}", (fa, 100 * r), textcoords="offset points", xytext=(5, -10), fontsize=8)
        ax.set_xlabel("False alarms per hour")
        ax.set_ylabel("Crashes caught (%)")
        ax.set_title("Trade-off as min_score changes (labels = min_score)")
        ax.grid(alpha=0.3)
        out = Path(args.outputs) / "sweep.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
        print(f"\n  Graph -> {out}")
        if len({(r[1], r[2]) for r in rows}) == 1:
            print("  (Every min_score gave the same result: is your detect_collisions using min_score?)")


if __name__ == "__main__":
    main()
