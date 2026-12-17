"""make_alerts.py: Phase 5, turn detections into alerts a person could act on.

For every collision your rules find in one video it:
  1. saves an ALERT RECORD: camera label, time, score, the signals behind it
  2. saves a SNAPSHOT of the moment of contact, with license-plate areas and
     people pixelated for privacy
  3. rebuilds a simple ALERT PAGE (outputs/alerts/index.html) listing every
     alert saved so far; open it in any browser
and with --demo also makes a short DEMO VIDEO for the README / LinkedIn.

    python make_alerts.py data/cadp/clips/cadp_1tBtgW63TVI_08.mp4 --camera "Dubai, Cargo 1 camera (CADP)" --demo
    python make_alerts.py VIDEO --note "Known issue: ..."      # add a note shown on the alert

The video must already be tracked (outputs/<name>/tracks.csv, from
track_video.py). Alerts are DEMO ONLY: nothing is ever sent anywhere.

Privacy blur, in plain words: YOLO doesn't find license plates or faces, so
this pixelates the bottom part of every tracked vehicle's box (where plates
are) and every person YOLO finds (whole body). It can only blur what the
detector sees, so check snapshots before sharing them.
"""

import argparse
import csv
import html
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import collision_rules as cr
from stitch import repair_tracks
from tracks import load_tracks
from video_utils import GREEN, RED, WHITE, draw_banner, draw_box, read_frames, video_writer

PLATE_BAND = 0.35    # bottom fraction of each vehicle box that gets pixelated
PIXEL = 8            # size of the pixelation blocks, pixels
PERSON_CONF = 0.25   # YOLO confidence needed to blur a person
SCALE = 2            # demo video and snapshots are drawn 2x larger so text is readable
SLOW = 3             # slow-motion replay shows each frame 3 times (1/3 speed)
ALERT_DIR = Path("outputs/alerts")
DEMO_NOTICE = "DEMO ONLY - not sent to any emergency service"
REPO = "github.com/richardpappous/traffic-collision-detector"


# ---------- privacy ----------

def pixelate(img, box):
    """Replace a box of the image with big blocks so details can't be read."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, (x2 - x1) // PIXEL), max(1, (y2 - y1) // PIXEL)),
                       interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def plate_zone(box):
    """The bottom PLATE_BAND of a vehicle box: where front and rear plates are."""
    x1, y1, x2, y2 = box
    return (x1, y2 - PLATE_BAND * (y2 - y1), x2, y2)


def privacy_blur(img, vehicle_boxes, person_boxes):
    for b in vehicle_boxes:
        pixelate(img, plate_zone(b))
    for b in person_boxes:
        pixelate(img, b)
    return img


class PersonFinder:
    """Finds people with the same YOLO model, so they can be blurred.
    Loaded only when first needed, and remembers answers per frame."""

    def __init__(self, weights="yolo26n.pt"):
        self.weights, self.model, self.cache = weights, None, {}

    def find(self, frame, img):
        if frame not in self.cache:
            if self.model is None:
                from ultralytics import YOLO
                self.model = YOLO(self.weights)
            r = self.model.predict(img, classes=[0], conf=PERSON_CONF, verbose=False)[0]
            self.cache[frame] = r.boxes.xyxy.cpu().numpy().tolist()
        return self.cache[frame]


def vehicle_boxes_at(tracks, frame):
    out = []
    for tr in tracks.values():
        i = tr.index_at(frame)
        if i is not None:
            out.append(tr.boxes[i])
    return out


def clean_frame(img, frame, tracks, people):
    """A copy of the frame with plates and people pixelated."""
    img = img.copy()
    return privacy_blur(img, vehicle_boxes_at(tracks, frame), people.find(frame, img))


# ---------- alert records ----------

def signals_for(alert, tracks):
    """The raw signal values behind an alert, for the record."""
    ta, tb = (tracks[t] for t in alert["track_ids"])
    i, j = ta.index_at(alert["frame"]), tb.index_at(alert["frame"])
    return {
        "overlap_iou": round(cr.iou(ta.boxes[i], tb.boxes[j]), 2),
        "slowdown_lengths_per_s": round(max(cr.sudden_slowdown(ta, i), cr.sudden_slowdown(tb, j)), 2),
        "both_stopped_s": round(min(cr._longest_stop_soon_after(ta, i), cr._longest_stop_soon_after(tb, j)), 2),
        "closing_lengths_per_s": round(cr.closing_speed(ta, i, tb, j), 2),
    }


def labeled_impact(video):
    """Crash time from labels.csv, if this clip was labeled (used only to
    show the impact in the demo replay, never by the rules)."""
    labels = Path("data/cadp/labels.csv")
    if not labels.exists():
        return None
    for row in csv.DictReader(open(labels, newline="")):
        if Path(row["video"]).name == Path(video).name:
            try:
                return float(row["crash_time_s"])
            except ValueError:
                return None
    return None


def read_frame(video, frame):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Can't read frame {frame} of {video}")
    return img


def info_bar(img, lines):
    """Black bar under an image with lines of white text."""
    h = 14 + 26 * len(lines)
    bar = np.zeros((h, img.shape[1], 3), np.uint8)
    for k, line in enumerate(lines):
        cv2.putText(bar, line, (12, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def make_snapshot(video, alert, record, tracks, people):
    img = clean_frame(read_frame(video, alert["frame"]), alert["frame"], tracks, people)
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
    for tid in alert["track_ids"]:
        tr = tracks[tid]
        box = tr.boxes[tr.index_at(alert["frame"])] * SCALE
        draw_box(img, box, RED, f"vehicle {tid}")
    return info_bar(img, [
        f"{record['camera']}   |   contact seen at {record['contact_s']:.1f} s, alert at {record['alert_s']:.1f} s",
        f"score {record['score']:.2f}   |   {DEMO_NOTICE}",
    ])


def save_alerts(video, camera, note, alerts, tracks, fps, people):
    ALERT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = ALERT_DIR / "alerts.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    stem = Path(video).stem
    new = []
    for a in alerts:
        record = {
            "id": f"{stem}_f{a['frame']}",
            "camera": camera,
            "video": Path(video).name,
            "contact_s": round(a["frame"] / fps, 2),
            "alert_s": round(a["time_s"], 2),
            "score": round(a["score"], 2),
            "vehicles": [{"id": int(t), "type": tracks[t].cls} for t in a["track_ids"]],
            "signals": signals_for(a, tracks),
            "note": note,
            "snapshot": f"{stem}_f{a['frame']}.jpg",
            "saved": datetime.now().isoformat(timespec="seconds"),
        }
        cv2.imwrite(str(ALERT_DIR / record["snapshot"]), make_snapshot(video, a, record, tracks, people))
        log = [r for r in log if r["id"] != record["id"]] + [record]   # re-running replaces, never duplicates
        new.append(record)
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    write_page(log)
    return new


# ---------- alert page ----------

def write_page(log):
    """outputs/alerts/index.html: every saved alert, newest first. Plain HTML,
    no server needed. All text is escaped, so a label can't break the page."""
    e = lambda x: html.escape(str(x))
    cards = []
    for r in sorted(log, key=lambda r: r["saved"], reverse=True):
        s = r["signals"]
        vehicles = ", ".join(f"{v['id']} ({v['type']})" for v in r["vehicles"])
        note = f'<p class="note">{e(r["note"])}</p>' if r.get("note") else ""
        cards.append(f"""
  <article>
    <img src="{e(r['snapshot'])}" alt="Privacy-blurred snapshot of alert {e(r['id'])}">
    <h2>Possible collision: {e(r['camera'])}</h2>
    <dl>
      <dt>Contact seen</dt><dd>{e(r['contact_s'])} s into {e(r['video'])}</dd>
      <dt>Alert raised</dt><dd>{e(r['alert_s'])} s</dd>
      <dt>Score</dt><dd>{e(r['score'])} <small>(weakest of the 4 signals, 0 to 1; not a probability)</small></dd>
      <dt>Vehicles</dt><dd>{e(vehicles)}</dd>
      <dt>Signals</dt><dd>overlap {e(s['overlap_iou'])}, slowdown {e(s['slowdown_lengths_per_s'])} lengths/s,
        both stopped {e(s['both_stopped_s'])} s, closing {e(s['closing_lengths_per_s'])} lengths/s</dd>
      <dt>Saved</dt><dd>{e(r['saved'])}</dd>
    </dl>{note}
  </article>""")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Collision alerts (demo)</title>
<style>
  :root {{ color-scheme: light dark; --bg:#f4f4f5; --card:#fff; --text:#18181b; --muted:#52525b; --warn:#b91c1c; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#18181b; --card:#27272a; --text:#f4f4f5; --muted:#a1a1aa; --warn:#f87171; }} }}
  body {{ margin:0; padding:16px; background:var(--bg); color:var(--text); font:16px/1.45 system-ui, sans-serif; }}
  header, main {{ max-width:760px; margin:0 auto; }}
  .demo {{ color:var(--warn); font-weight:600; }}
  article {{ background:var(--card); border-radius:10px; padding:14px; margin:16px 0; }}
  img {{ width:100%; height:auto; border-radius:6px; }}
  h2 {{ font-size:1.1rem; margin:12px 0 6px; }}
  dl {{ display:grid; grid-template-columns:max-content 1fr; gap:4px 12px; margin:0; }}
  dt {{ color:var(--muted); }} dd {{ margin:0; }}
  small, .note {{ color:var(--muted); }}
  @media (max-width:480px) {{ dl {{ grid-template-columns:1fr; }} dd {{ margin-bottom:6px; }} }}
</style>
</head>
<body>
<header>
  <h1>Collision alerts</h1>
  <p class="demo">{e(DEMO_NOTICE)}. Plates and people are pixelated.</p>
  <p>{len(log)} alert(s). Made by make_alerts.py.</p>
</header>
<main>{''.join(cards) or '<p>No alerts yet.</p>'}
</main>
</body>
</html>
"""
    (ALERT_DIR / "index.html").write_text(page, encoding="utf-8")


# ---------- demo video ----------

def card(w, h, lines, color=WHITE):
    """A black slide with centered lines of text: (text, size) pairs."""
    img = np.zeros((h, w, 3), np.uint8)
    total = sum(int(40 * s) + 14 for _, s in lines)
    y = (h - total) // 2
    for text, s in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
        y += int(40 * s)
        cv2.putText(img, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, 2, cv2.LINE_AA)
        y += 14
    return img


def make_demo(video, alerts, records, tracks, fps, people, impact_s):
    a, rec = alerts[0], records[0]
    frames = dict(read_frames(video))
    n = len(frames)
    h, w = frames[0].shape[:2]
    W, H = w * SCALE, h * SCALE
    out = ALERT_DIR / f"demo_{Path(video).stem}.mp4"
    writer = video_writer(out, fps, W, H)
    hold = lambda img, s: [writer.write(img) for _ in range(int(s * fps))]
    pair = set(a["track_ids"])

    def drawn(f, tag, banner=None):
        img = cv2.resize(clean_frame(frames[f], f, tracks, people), (W, H))
        for tr in tracks.values():
            i = tr.index_at(f)
            if i is not None:
                red = tr.track_id in pair and f >= a["frame"]
                draw_box(img, tr.boxes[i] * SCALE, RED if red else GREEN, str(tr.track_id))
        if banner:
            draw_banner(img, banner)
        cv2.putText(img, tag, (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        return img

    hold(card(W, H, [("Traffic camera collision detector", 1.1),
                     ("YOLO + ByteTrack + 4 rule-based signals", 0.75),
                     ("Real crash clip: CADP dataset, research use", 0.65),
                     ("Plates and people pixelated", 0.65)]), 4)
    for f in range(n):                                    # 1. real speed
        writer.write(drawn(f, f"real speed   {f / fps:4.1f} s"))
    banner = f"COLLISION ALERT  vehicles {a['track_ids'][0]} & {a['track_ids'][1]}  score {a['score']:.2f}"
    hold(drawn(n - 1, "alert", banner), 3)
    start = min(a["frame"], int((impact_s if impact_s is not None else 99) * fps)) - int(1 * fps)
    end = min(n - 1, a["frame"] + int(0.7 * fps))
    for f in range(max(start, 0), end + 1):               # 2. slow-motion replay
        tag = f"replay 1/{SLOW} speed   {f / fps:4.1f} s"
        if impact_s is not None and abs(f / fps - impact_s) < 0.5:
            tag += "   <- impact (hand-labeled)"
        img = drawn(f, tag)
        for _ in range(SLOW):
            writer.write(img)
    snap = cv2.imread(str(ALERT_DIR / rec["snapshot"]))   # 3. the saved alert
    snap = cv2.resize(snap, (W, int(snap.shape[0] * W / snap.shape[1])))
    slide = np.zeros((H, W, 3), np.uint8)
    top = min(snap.shape[0], H)
    slide[:top] = snap[:top]
    hold(slide, 5)
    s = rec["signals"]
    hold(card(W, H, [("Alert record", 1.0),
                     (f"{rec['camera']}", 0.6),
                     (f"contact {rec['contact_s']:.1f} s  ->  alert {rec['alert_s']:.1f} s   score {rec['score']:.2f}", 0.6),
                     (f"slowdown {s['slowdown_lengths_per_s']}  stopped {s['both_stopped_s']} s  closing {s['closing_lengths_per_s']}", 0.55),
                     (DEMO_NOTICE, 0.55)]), 5)
    if rec.get("note"):                                   # 4. honest note
        words, lines, line = rec["note"].split(), [], ""
        for word in words:
            if len(line) + len(word) > 44:
                lines.append(line)
                line = ""
            line = (line + " " + word).strip()
        lines.append(line)
        hold(card(W, H, [("Known issue", 1.0)] + [(l, 0.65) for l in lines]), 6)
    hold(card(W, H, [("Held-out test: 1 of 22 crashes caught", 0.8),
                     ("Main limit: tracking at impact, night, low resolution", 0.6),
                     (REPO, 0.6)]), 4)
    writer.release()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--camera", default="", help='camera / location label, e.g. "Main St & 5th, camera 2"')
    p.add_argument("--note", default="", help="optional note shown with the alert")
    p.add_argument("--demo", action="store_true", help="also make a demo video of the first alert")
    p.add_argument("--min-score", type=float, default=0.5)
    args = p.parse_args()

    video = Path(args.video)
    tracks, meta = load_tracks(Path("outputs") / video.stem / "tracks.csv")
    tracks, _ = repair_tracks(tracks, meta["fps"])
    alerts = sorted(cr.detect_collisions(tracks, meta["fps"], min_score=args.min_score), key=lambda a: a["time_s"])
    if not alerts:
        print(f"{video.name}: no collisions detected, nothing saved.")
        return
    people = PersonFinder()
    camera = args.camera or video.stem
    records = save_alerts(video, camera, args.note, alerts, tracks, meta["fps"], people)
    for r in records:
        print(f"ALERT {r['id']}: contact {r['contact_s']} s, alert {r['alert_s']} s, score {r['score']} -> {ALERT_DIR / r['snapshot']}")
    print(f"Alert page -> {ALERT_DIR / 'index.html'}")
    if args.demo:
        out = make_demo(video, alerts, records, tracks, meta["fps"], people, labeled_impact(video))
        print(f"Demo video -> {out}")


if __name__ == "__main__":
    main()
