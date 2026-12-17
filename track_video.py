"""track_video.py: find and follow every vehicle in a video (Phases 1-2).

Runs a pretrained YOLO detector plus the ByteTrack tracker on each frame and
saves every vehicle's box, frame by frame, to outputs/<video name>/tracks.csv.
This is the slow step; your collision rules then run on the saved CSV, so
you can tweak and re-run them in seconds.

Examples (from this folder):
    python track_video.py videos/demo_bus.mp4 --save-video
    python track_video.py videos/clip01.mp4 --device cpu      # compare speed without the GPU
    python track_video.py videos/clip01.mp4 --show            # watch live (press q to stop)

The first run downloads the detector weights (yolo26n.pt, a few MB) from
Ultralytics if the file isn't in this folder yet.
"""

import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from tracks import save_tracks
from video_utils import GREEN, draw_box, video_info, video_writer

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO class numbers


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="path to a video file")
    p.add_argument("--model", default="yolo26n.pt", help="detector weights (default yolo26n.pt)")
    p.add_argument("--device", default=None, help="'0' for the GPU, 'cpu' for the processor (default: GPU if available)")
    p.add_argument("--conf", type=float, default=0.3, help="minimum detection confidence, 0-1 (default 0.3)")
    p.add_argument("--save-video", action="store_true", help="also save a video with boxes and IDs drawn")
    p.add_argument("--show", action="store_true", help="show the video live while processing")
    args = p.parse_args()

    video = Path(args.video)
    info = video_info(video)
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    out_dir = Path("outputs") / video.stem
    print(f"{video.name}: {info['n_frames']} frames, {info['width']}x{info['height']}, "
          f"{info['fps']:.1f} fps | device: {'GPU' if device != 'cpu' else 'CPU'}")

    model = YOLO(args.model)
    writer = (video_writer(out_dir / "tracked.mp4", info["fps"], info["width"], info["height"])
              if args.save_video else None)

    rows, n = [], 0
    start = time.perf_counter()
    results = model.track(source=str(video), stream=True, persist=True, tracker="bytetrack.yaml",
                          classes=list(VEHICLES), conf=args.conf, device=device, verbose=False)
    for frame, r in enumerate(results):
        n += 1
        t = frame / info["fps"]
        img = r.orig_img.copy() if (writer or args.show) else None
        if r.boxes is not None and r.boxes.id is not None:
            for box, tid, c, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist(),
                                         r.boxes.cls.int().cpu().tolist(), r.boxes.conf.cpu().tolist()):
                rows.append({"frame": frame, "time_s": round(t, 4), "track_id": tid,
                             "cls": VEHICLES.get(c, str(c)), "conf": round(conf, 3),
                             "x1": round(float(box[0]), 1), "y1": round(float(box[1]), 1),
                             "x2": round(float(box[2]), 1), "y2": round(float(box[3]), 1)})
                if img is not None:
                    draw_box(img, box, GREEN, f"{tid} {VEHICLES.get(c, c)}")
        if writer:
            writer.write(img)
        if args.show:
            cv2.imshow("tracking (q to stop)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if n % 100 == 0:
            print(f"  {n}/{info['n_frames']} frames")

    elapsed = time.perf_counter() - start
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    proc_fps = n / elapsed if elapsed else 0.0
    meta = {"video": str(video), "fps": info["fps"], "n_frames": n, "width": info["width"],
            "height": info["height"], "duration_s": round(n / info["fps"], 3),
            "model": args.model, "device": "GPU" if device != "cpu" else "CPU",
            "processing_fps": round(proc_fps, 1)}
    save_tracks(rows, out_dir / "tracks.csv", meta)

    n_tracks = len({r["track_id"] for r in rows})
    print(f"\nDone: {n} frames in {elapsed:.1f} s = {proc_fps:.1f} frames per second on {meta['device']}")
    print(f"{n_tracks} vehicles tracked -> {out_dir / 'tracks.csv'}")
    if writer:
        print(f"Video with boxes -> {out_dir / 'tracked.mp4'}")


if __name__ == "__main__":
    main()
