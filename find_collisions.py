"""find_collisions.py: run YOUR rules on one tracked video and look at the result.

    python find_collisions.py outputs/clip01/tracks.csv
    python find_collisions.py outputs/clip01/tracks.csv --video videos/clip01.mp4   # also save a review video
    python find_collisions.py outputs/clip01/tracks.csv --plot                      # speed graph
    python find_collisions.py outputs/clip01/tracks.csv --plot --ids 3 7            # graph chosen vehicles

Prints each alert. --video saves outputs/<name>/collisions.mp4 with the
vehicles in each alert boxed in red and a banner when the alert fires.
--plot saves outputs/<name>/speeds.png: speed over time, which is the best
way to see why your rules did or didn't fire.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import collision_rules as cr
from stitch import repair_tracks
from tracks import load_tracks
from video_utils import GREEN, RED, draw_banner, draw_box, read_frames, video_writer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks_csv")
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--video", help="the original video, to save a review video")
    p.add_argument("--plot", action="store_true", help="save a speed-over-time graph")
    p.add_argument("--ids", type=int, nargs="*", help="vehicle IDs to graph (default: those in alerts)")
    p.add_argument("--no-repair", action="store_true", help="skip stitch.py (join broken tracks, drop double boxes)")
    args = p.parse_args()

    csv_path = Path(args.tracks_csv)
    tracks, meta = load_tracks(csv_path)
    if not args.no_repair:
        tracks, notes = repair_tracks(tracks, meta["fps"])
        for n in notes:
            print(f"  track repair: {n}")
    alerts = cr.detect_collisions(tracks, meta["fps"], min_score=args.min_score)
    alerts = sorted(alerts, key=lambda a: a["time_s"])

    print(f"{meta['video']}: {len(tracks)} vehicles, {meta['duration_s']:.0f} s")
    if not alerts:
        print("No collisions detected.")
    for a in alerts:
        print(f"  COLLISION at t = {a['time_s']:.1f} s (overlap at frame {a['frame']}), "
              f"vehicles {tuple(a['track_ids'])}, score {float(a['score']):.2f}")

    if args.plot:
        ids = args.ids or sorted({int(i) for a in alerts for i in a["track_ids"]})
        if not ids:
            print("Nothing to graph: no alerts. Pick vehicles with --ids.")
        else:
            fig, ax = plt.subplots(figsize=(9, 4))
            for tid in ids:
                tr = tracks[tid]
                ax.plot(tr.t, tr.speed_rel, label=f"vehicle {tid} ({tr.cls})")
            for a in alerts:
                ax.axvline(a["time_s"], color="red", ls="--", lw=1)
            ax.axhline(cr.STOP_SPEED, color="gray", ls=":", lw=1, label="STOP_SPEED")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Speed (vehicle lengths / s)")
            ax.set_title(f"{Path(meta['video']).name}: red dashed lines = alerts")
            ax.grid(alpha=0.3)
            ax.legend()
            out = csv_path.parent / "speeds.png"
            fig.savefig(out, dpi=130, bbox_inches="tight")
            print(f"Speed graph -> {out}")

    if args.video:
        out = csv_path.parent / "collisions.mp4"
        writer = video_writer(out, meta["fps"], meta["width"], meta["height"])
        for frame, img in read_frames(args.video):
            t = frame / meta["fps"]
            red_ids = {int(i) for a in alerts if a["time_s"] - 6 <= t <= a["time_s"] + 5
                       for i in a["track_ids"]}
            for tr in tracks.values():
                i = tr.index_at(frame)
                if i is not None:
                    color = RED if tr.track_id in red_ids else GREEN
                    draw_box(img, tr.boxes[i], color, f"{tr.track_id} {tr.speed_rel[i]:.1f}")
            firing = [a for a in alerts if a["time_s"] <= t <= a["time_s"] + 5]
            if firing:
                draw_banner(img, f"COLLISION DETECTED  vehicles {tuple(firing[0]['track_ids'])}  "
                                 f"score {float(firing[0]['score']):.2f}")
            writer.write(img)
        writer.release()
        print(f"Review video -> {out}")


if __name__ == "__main__":
    main()
