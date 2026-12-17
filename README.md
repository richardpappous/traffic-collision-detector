# Traffic Collision Detector

A computer-vision system that watches traffic-camera video, tracks every vehicle, and flags collisions automatically, with a demo alert. Built and evaluated on public datasets; alerts are a demo only and never go to real emergency services.

**Status:** in progress (detection and tracking working; collision rules in progress)

## How it works
1. **Detect** vehicles in each frame with a pretrained YOLO model (`yolo26n`, Ultralytics).
2. **Track** each vehicle across frames with ByteTrack, then compute its speed and heading. Speeds are in vehicle lengths per second, so they're fair near and far from the camera.
3. **Decide** (`collision_rules.py`): a crash is flagged when two vehicles' boxes overlap, one slows down sharply, and both stay stopped afterward. An optional fourth signal, **closing speed** (were the two coming *at* each other just before?), is meant to reject stop-and-go traffic jams, where cars side by side overlap on camera but move together.
4. **Evaluate** on labeled clips: crashes caught, false alarms per hour of normal traffic, and delay from impact to alert.

## Results
Final thresholds were chosen on a **tune** split, then run **once** on a held-out **test** split (Dec 16, 2026). Clips from the same source video or camera never appear in both splits.

| | Tune (used for choosing) | **Test (run once)** |
|---|---|---|
| Crash clips (CADP, fixed traffic cameras) | 50 crashes | **22 crashes** |
| Normal traffic (TAD highway cameras) | 26.9 min | **5.8 min** |
| Crashes caught | 2 / 50 (4%) | **1 / 22 (5%)** |
| Alerts that were real crashes | 67% | **50%** |
| False alarms | 1 in 32.9 min | **1 in 9.3 min** (rough: under an hour of video) |
| Median alert delay after impact | 4.6 s* | **3.5 s** |
| Tracking speed (RTX 5060 laptop GPU) | about 39 frames/s on 1080p video | |

\* before the closing-speed signal was added.

Tune and test scores are about the same, so the thresholds weren't overfit to the tune clips. **The system works on clean simulated scenarios (3/3 caught, 0 false alarms) but catches very few real crashes.** Why the 21 test crashes were missed:

| Reason | Crashes |
|---|---|
| The detector never saw two overlapping vehicles near the crash (night glare, low-resolution video, small or hidden cars) | 8 |
| Overlap seen, but the "both stay stopped" signal failed (clip ends soon after impact, or a vehicle's track was lost) | 7 |
| Overlap seen, but the slowdown looked too gentle on screen | 4 |
| Overlap seen, but the approach (closing speed) looked too slow | 2 |

The one caught test crash is partly luck: the truck's track at impact was later joined by `stitch.py` to a different car behind the car that was hit, and the alert's overlap and stop came from that wrong car. (A truck-to-car class change could block such joins; not added, since rules are frozen after the test.)

The one test false alarm was at night: a moving car and its headlight smear were boxed as two separate vehicles. In tuning, the main false alarms were stop-and-go traffic jams, which the closing-speed signal was added to reject. It worked on simulated jams but separated real crashes from jams only weakly.

**What this shows:** a hand-written rule system built from detection + tracking is limited mostly by the tracker on real footage (lost tracks at impact, missed vehicles at night), not by the thresholds. Next steps would be a stronger detector, longer clips after each crash, and training a model on the crash moments (Phase 7).

## Running it
Install (Windows, NVIDIA GPU):
```
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install ultralytics opencv-python matplotlib
```
Then:
```
python make_demo_video.py                                   # a short test video
python track_video.py videos/demo_bus.mp4 --save-video      # detect + track -> outputs/demo_bus/
python check_rules.py                                       # test the collision rules on made-up scenarios
python scenarios.py                                         # save the made-up scenarios as tracks
python evaluate.py --labels outputs/labels_synthetic.csv    # score the rules
python find_collisions.py outputs/<video>/tracks.csv --video videos/<video>.mp4 --plot
```
Real crash clips (CADP; the videos aren't in this repo, see Data):
```
python cut_cadp_clips.py                                    # source videos -> data/cadp/clips/ + labels.csv
python label_clips.py                                      # mark the moment of impact in each clip
python evaluate.py --labels data/cadp/labels.csv --split tune
```
Demo alerts (snapshot with plates and people pixelated, a local alert page, a demo video):
```
python make_alerts.py data/cadp/clips/<clip>.mp4 --camera "camera label" --demo
```

## Files
| File | What it does |
|---|---|
| `track_video.py` | YOLO + ByteTrack on a video; saves every vehicle's boxes to `outputs/<video>/tracks.csv` |
| `tracks.py` | Loads tracks; computes speed, speed in vehicle lengths/s, heading |
| `collision_rules.py` | **The collision logic**: overlap + sudden stop + both stay stopped |
| `make_alerts.py` | Turns detections into demo alerts: an alert record (camera, time, score, signals), a snapshot with plates and people pixelated, a local alert page (`outputs/alerts/index.html`) and an optional demo video. Never sends anything anywhere. |
| `get_tad_videos.py` | Downloads chosen TAD videos out of its 4.5 GB zip (byte ranges + checksum), without the whole file |
| `sweep_thresholds.py` | Tries a grid of threshold values on the tune clips and the made-up traps; saves a table |
| `stitch.py` | Track repair: drops double boxes on one car, joins a car the tracker lost and found again |
| `check_rules.py` | Automatic checks on made-up scenarios with known answers |
| `scenarios.py` | The made-up scenarios: crashes, red-light queue, near miss, 10 min of busy traffic |
| `find_collisions.py` | Runs the rules on one video; prints alerts, saves a review video and a speed graph |
| `evaluate.py` | Scores the rules on labeled videos; `--sweep` graphs the trade-off |
| `make_demo_video.py`, `video_utils.py` | Test video and drawing helpers |
| `cut_cadp_clips.py` | Cuts CADP source videos into its annotated clips; splits whole source videos into tune/test |
| `label_clips.py` | Video player for marking crash times into `labels.csv` |
| `videos/labels_template.csv` | Format for labeling crash times |

## Limitations
- Public dataset video differs from any one real camera (angle, resolution, weather, lighting).
- Not yet tested at night, in rain or with sun glare. These make the detector miss or jitter, which can break tracking.
- **Hit-and-runs are missed by design:** the rules require both vehicles to stay stopped, so a car that flees cancels the alert. A separate lower-confidence rule (only one vehicle stays stopped) is a planned experiment.
- A vehicle hidden behind a truck can lose its track and come back with a new ID, splitting one car's history in two.
- A real deployment would need a city partnership, privacy safeguards (blurring faces and plates) and a person reviewing every alert.

## Data and licenses
- Datasets: [CADP](https://ankitshah009.github.io/accident-forecasting-traffic-camera/) (Shah et al., 2018), used for non-commercial research under its terms. Its clips come from YouTube, so they aren't redistributed here. Crash times were labeled by me (CADP's public files give clip boundaries only).
- Normal traffic: [TAD](https://github.com/yajunbaby/TAD-benchmark) (Xu et al., *IEEE Access*, 2025), 127 no-accident highway-camera videos, used for research under the authors' request to cite the paper. Not redistributed here. `get_tad_videos.py` downloads only the chosen videos from the authors' zip.
- Ultralytics YOLO is AGPL-3.0, so this project is open source as well.

## Notes
The code was written with an AI assistant (Claude), including the collision rules in `collision_rules.py` and the track repair in `stitch.py`. The threshold experiments (`sweep_thresholds.py`) were also run with the AI. The approach (overlap + sudden stop + both vehicles staying stopped), choosing the final thresholds from those experiments, labeling the crash times, and the evaluation results are my own work, and I can explain every part of the logic and the trade-offs behind each choice.
