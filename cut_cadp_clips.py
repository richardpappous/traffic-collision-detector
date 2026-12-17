"""cut_cadp_clips.py: cut CADP source videos into short traffic-camera clips (Phase 4).

CADP's annotation file gives the start and end time (in seconds) of every
traffic-camera clip inside each YouTube source video. This script cuts those
clips out and starts a labels sheet for you to fill in.

    python cut_cadp_clips.py

Reads:   data/cadp/annotations_1531762138.1303267.json
         data/cadp/source_videos/*.mp4   (only the videos you downloaded)
Writes:  data/cadp/clips/cadp_<YouTube id>_<nn>.mp4
         data/cadp/labels.csv            (crash_time_s = "?" until you label it)

Then run label_clips.py to mark when each crash happens.

Clips from the same source video always land in the same split (tune or
test), so the test set never contains a near-copy of something you tuned on.
Running this again only adds new clips; labels you already entered are kept.
"""

import argparse
import csv
import json
import random
from pathlib import Path

from video_utils import read_frames, video_info, video_writer

TEST_FRACTION = 0.3   # about 30% of clips are kept back for the final test
SEED = 7              # fixed, so the split is the same every time
FIELDS = ["video", "split", "crash_time_s", "length_s", "source"]


def load_segments(path):
    """{source video name: [(start_s, end_s), ...]} from the CADP annotation file."""
    data = json.load(open(path, encoding="utf-8"))
    segments = {}
    for video, annotations in data.items():
        spans = []
        for a in annotations:
            times = [k["frame"] for k in a.get("keyframes", [])]   # "frame" is really seconds
            if len(times) >= 2 and max(times) > min(times):
                spans.append((min(times), max(times)))
        segments[video] = sorted(spans)
    return segments


def cut_video(src, spans, out_dir):
    """Write each (start_s, end_s) span of src to its own clip. Returns [(clip path, length_s)]."""
    info = video_info(src)
    fps = info["fps"]
    clips = []   # [path, first frame, end frame (not included), writer]
    for i, (start, end) in enumerate(spans):
        path = out_dir / f"cadp_{src.stem}_{i:02d}.mp4"
        clips.append([path, round(start * fps), min(round(end * fps), info["n_frames"]), None])
    todo = [c for c in clips if not c[0].exists()]
    if todo:
        last = max(c[2] for c in todo)
        for f, img in read_frames(src):      # one pass through the source video
            if f >= last:
                break
            for c in todo:
                if c[1] <= f < c[2]:
                    if c[3] is None:
                        c[3] = video_writer(c[0], fps, info["width"], info["height"])
                    c[3].write(img)
        for c in todo:
            if c[3] is not None:
                c[3].release()
    return [(c[0], round((c[2] - c[1]) / fps, 1)) for c in clips if c[0].exists()]


def pick_test_sources(clip_counts):
    """Choose whole source videos for the test split until about TEST_FRACTION of clips."""
    sources = sorted(clip_counts)
    random.Random(SEED).shuffle(sources)
    total, chosen, n = sum(clip_counts.values()), set(), 0
    for s in sources:
        if n + clip_counts[s] <= TEST_FRACTION * total:
            chosen.add(s)
            n += clip_counts[s]
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", default="data/cadp/annotations_1531762138.1303267.json")
    p.add_argument("--sources", default="data/cadp/source_videos")
    p.add_argument("--out", default="data/cadp/clips")
    p.add_argument("--labels", default="data/cadp/labels.csv")
    args = p.parse_args()

    segments = load_segments(args.annotations)
    out_dir = Path(args.out)
    made = {}   # source name -> [(clip path, length_s)]
    for src in sorted(Path(args.sources).glob("*.mp4")):
        spans = segments.get(src.name)
        if not spans:
            print(f"  {src.name}: not in the annotation file, skipped")
            continue
        made[src.name] = cut_video(src, spans, out_dir)
        print(f"  {src.name}: {len(made[src.name])} clips")

    labels_path = Path(args.labels)
    rows = []
    if labels_path.exists():   # keep everything already labeled
        with open(labels_path, newline="") as f:
            rows = list(csv.DictReader(f))
    have = {r["video"] for r in rows}
    split_of = {r["source"]: r["split"] for r in rows if r.get("source")}
    new_sources = [s for s in made if s not in split_of]
    test = pick_test_sources({s: len(made[s]) for s in new_sources})
    for s in new_sources:
        split_of[s] = "test" if s in test else "tune"

    added = 0
    for source, clips in made.items():
        for path, length in clips:
            video = path.as_posix()
            if video not in have:
                rows.append({"video": video, "split": split_of[source], "crash_time_s": "?",
                             "length_s": length, "source": source})
                added += 1
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_clips = sum(len(c) for c in made.values())
    n_test = sum(1 for r in rows if r["split"] == "test")
    print(f"\n{n_clips} clips in {out_dir}/ | {added} new rows in {labels_path} "
          f"({len(rows) - n_test} tune, {n_test} test)")
    print("Next: python label_clips.py")


if __name__ == "__main__":
    main()
