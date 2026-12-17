"""make_demo_video.py: make a short test video so you can try the pipeline
before you have any traffic footage.

It slides the sample bus photo that comes with Ultralytics across the frame,
so the bus "drives" through the video. Output: videos/demo_bus.mp4

    python make_demo_video.py
    python track_video.py videos/demo_bus.mp4 --save-video
"""

from pathlib import Path

import cv2
import numpy as np
import ultralytics

from video_utils import video_writer

W, H, FPS, SECONDS = 1280, 720, 30, 5


def main():
    photo = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    photo = cv2.resize(photo, None, fx=H / photo.shape[0], fy=H / photo.shape[0])  # make it 720 px tall
    pw = photo.shape[1]
    out = Path("videos") / "demo_bus.mp4"
    writer = video_writer(out, FPS, W, H)
    n = FPS * SECONDS
    for k in range(n):
        frame = np.full((H, W, 3), 60, np.uint8)       # gray background
        x = int(-pw + (W + pw) * k / (n - 1))           # slide from off the left edge to off the right
        a, b = max(0, x), min(W, x + pw)
        if b > a:
            frame[:, a:b] = photo[:, a - x:b - x]
        writer.write(frame)
    writer.release()
    print(f"Wrote {out} ({SECONDS} s, {W}x{H}, {FPS} fps)")


if __name__ == "__main__":
    main()
