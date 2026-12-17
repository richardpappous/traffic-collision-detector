"""video_utils.py: reading, writing and drawing on video with OpenCV."""

from pathlib import Path

import cv2

GREEN = (80, 200, 80)    # OpenCV colors are (blue, green, red)
RED = (40, 40, 230)
WHITE = (255, 255, 255)


def video_info(path):
    """fps, frame count, width and height of a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Can't open video: {path}")
    info = {"fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
            "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def read_frames(path):
    """Yield (frame_number, image) for every frame of a video."""
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, img
        i += 1
    cap.release()


def video_writer(path, fps, width, height):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))


def draw_box(img, box, color, label=""):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


def draw_banner(img, text, color=RED):
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), color, -1)
    cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
