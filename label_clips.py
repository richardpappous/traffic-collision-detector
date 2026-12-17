"""label_clips.py: watch each clip and mark when the crash happens (Phase 4).

Opens every clip in data/cadp/labels.csv whose crash_time_s is still "?",
one after another. Your answer is saved to the CSV as soon as you finish a clip,
so you can quit any time and pick up where you left off.

    python label_clips.py                      # label the clips still marked "?"
    python label_clips.py --redo cadp_3KSHg1inZS8_03   # label one clip again

Keys (click the video window first):
  Space    pause / play
  A / D    one frame back / forward   (pause first)
  J / L    one second back / forward
  C        mark a crash at the current time (press again for a second crash)
  U        undo the last mark
  Enter    save the marks and go to the next clip
  N        save "no crash in this clip"
  K        save "skip": not a fixed camera, crash before the clip starts,
           too blurry to tell, ... (skipped clips are left out of evaluate.py)
  Q / Esc  quit without saving this clip

What counts as the crash time: the first frame where the vehicles touch (or a
vehicle hits something). If you can't see the moment of contact, use the
first frame where it's clearly already happened.
"""

import argparse
import csv
from pathlib import Path

import cv2

WINDOW = "label_clips  (Space play/pause, A/D frame, J/L second, C mark, Enter save, N none, K skip, Q quit)"
YELLOW, RED, WHITE = (0, 220, 255), (40, 40, 230), (255, 255, 255)


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_rows(path, fields, rows):
    tmp = Path(path).with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)   # swap in the new file only once it's fully written


def set_answer(rows, video, values):
    """Replace this video's row(s) with one row per value (several crashes = several rows)."""
    idx = [i for i, r in enumerate(rows) if r["video"] == video]
    template = dict(rows[idx[0]])
    new = [{**template, "crash_time_s": v} for v in values]
    return rows[:idx[0]] + new + [r for i, r in enumerate(rows) if i > idx[0] and i not in idx]


def display(img, t, frame, n, fps, marks, playing, title):
    h, w = img.shape[:2]
    scale = min(960 / w, 600 / h, 3.0)   # small clips get enlarged, big ones shrunk
    img = cv2.resize(img, (int(w * scale), int(h * scale)))
    bar = img.copy()
    cv2.rectangle(bar, (0, 0), (img.shape[1], 56), (0, 0, 0), -1)
    img = cv2.addWeighted(bar, 0.6, img, 0.4, 0)
    state = "playing" if playing else "PAUSED"
    cv2.putText(img, f"t = {t:5.2f} s   frame {frame + 1}/{n}   {state}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    text = "marks: " + (", ".join(f"{m:.2f} s" for m in marks) if marks else "none (press C)")
    cv2.putText(img, f"{title}   {text}", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                YELLOW if marks else WHITE, 1, cv2.LINE_AA)
    x = int((frame / max(n - 1, 1)) * (img.shape[1] - 1))   # progress line with mark ticks
    cv2.line(img, (0, img.shape[0] - 3), (x, img.shape[0] - 3), WHITE, 3)
    for m in marks:
        mx = int((m * fps / max(n - 1, 1)) * (img.shape[1] - 1))
        cv2.line(img, (mx, img.shape[0] - 14), (mx, img.shape[0] - 1), RED, 3)
    cv2.imshow(WINDOW, img)


def label_one(path, title):
    """Play one clip. Returns ("crash", [times]), ("none", []), ("skip", []) or ("quit", [])."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"  can't open {path}")
        return "skip", []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame, img, playing, marks = -1, None, True, []

    def go_to(k):
        nonlocal frame, img
        k = max(0, min(n - 1, k))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, im = cap.read()
        if ok:
            frame, img = k, im

    go_to(0)
    while True:
        display(img, frame / fps, frame, n, fps, marks, playing, title)
        key = cv2.waitKey(max(1, int(1000 / fps)) if playing else 50) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            cap.release()
            return "quit", []
        if key == 255:   # no key pressed
            if playing:
                ok, im = cap.read()
                if ok:
                    frame, img = frame + 1, im
                else:
                    playing = False   # stop on the last frame
            continue
        k = chr(key).lower() if key < 128 else ""
        if k == " ":
            playing = not playing
            if playing and frame >= n - 1:
                go_to(0)
        elif k in "ad" and k:
            playing = False
            go_to(frame + (1 if k == "d" else -1))
        elif k in "jl" and k:
            go_to(frame + round(fps) * (1 if k == "l" else -1))
        elif k == "c":
            marks = sorted(set(marks + [round(frame / fps, 2)]))
        elif k == "u" and marks:
            marks.pop()
        elif key == 13:   # Enter
            if marks:
                cap.release()
                return "crash", marks
        elif k == "n":
            cap.release()
            return "none", []
        elif k == "k":
            cap.release()
            return "skip", []
        elif k == "q" or key == 27:
            cap.release()
            return "quit", []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", default="data/cadp/labels.csv")
    p.add_argument("--redo", help="clip name (with or without .mp4) to label again")
    args = p.parse_args()

    fields, rows = read_rows(args.labels)
    if args.redo:
        todo = [r["video"] for r in rows if Path(r["video"]).stem == Path(args.redo).stem][:1]
        if not todo:
            raise SystemExit(f"No clip named {args.redo} in {args.labels}")
    else:
        todo = [r["video"] for r in rows if r["crash_time_s"].strip() == "?"]
    total = len({r["video"] for r in rows})
    print(f"{len(todo)} clip(s) to label ({total} in {args.labels})")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    for i, video in enumerate(todo, 1):
        answer, marks = label_one(video, f"[{i}/{len(todo)}] {Path(video).stem}")
        if answer == "quit":
            break
        values = [f"{m:.2f}" for m in marks] if answer == "crash" else [""] if answer == "none" else ["skip"]
        rows = set_answer(rows, video, values)
        write_rows(args.labels, fields, rows)
        print(f"  {Path(video).stem}: {answer} {' '.join(values)}")
    cv2.destroyAllWindows()

    left = sum(1 for r in rows if r["crash_time_s"].strip() == "?")
    print(f"Saved. {left} clip(s) still to label." if left else "All clips labeled!")


if __name__ == "__main__":
    main()
