"""Checks your collision_rules.py on made-up scenarios with known answers.

Run it from this folder:

    python check_rules.py

PASS      = correct
FAIL      = runs but gives the wrong answer (the message says what happened)
ERROR     = your code crashed (the message says why)
NOT DONE  = still has `raise NotImplementedError`

Passing these doesn't mean the rules work on real video (real video is
messier). It means the logic is right on clear-cut cases. Phase 4
(evaluate.py on real clips) is the real test.
"""

import time
from pathlib import Path

import numpy as np

import collision_rules as cr
import scenarios as sc

results = []


def check(group, name, test):
    try:
        note = test()
        results.append((group, name, "PASS", note or ""))
    except NotImplementedError:
        results.append((group, name, "NOT DONE", ""))
    except AssertionError as e:
        results.append((group, name, "FAIL", str(e)))
    except Exception as e:
        results.append((group, name, "ERROR", f"{type(e).__name__}: {e}"))


def close(got, want, tol, what):
    assert abs(float(got) - want) <= tol, f"{what}: got {float(got):.4g}, expected {want:.4g}"


# ------------------------------------------------------------- the signals

def t_iou():
    close(cr.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0, 1e-9, "identical boxes")
    close(cr.iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0, 1e-9, "far-apart boxes")
    close(cr.iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0, 1e-9, "boxes touching at an edge")
    close(cr.iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3, 1e-9, "half-overlapping boxes")
    close(cr.iou((0, 0, 10, 10), (2, 2, 8, 8)), 0.36, 1e-9, "small box inside a big one")


def max_slowdown(track):
    return max(float(cr.sudden_slowdown(track, i)) for i in range(len(track)))


def t_slowdown():
    hard = sc.hard_brake_alone()[0][1]
    gentle = sc.red_light_queue()[0][2]
    steady = sc.passing_lanes()[0][1]
    h, g, s = max_slowdown(hard), max_slowdown(gentle), max_slowdown(steady)
    assert s < 0.3, f"steady driving should give about 0, got {s:.2f}"
    assert h > 1.5, f"a hard brake should give a big drop (over 1.5), got {h:.2f}"
    assert g < 1.0, f"gentle braking at a light should give a small drop (under 1.0), got {g:.2f}"
    return f"max drop: hard brake {h:.2f}, gentle {g:.2f}, steady {s:.2f}"


def t_stopped():
    car = sc.t_bone()[0][1]
    i = car.index_at_time(4.0)
    s = float(cr.stopped_for(car, i))
    assert 7.5 <= s <= 8.1, f"car 1 is stopped from t = 4 s to the end (12 s), so about 8 s; got {s:.2f}"
    s0 = float(cr.stopped_for(car, car.index_at_time(1.0)))
    assert s0 == 0, f"car 1 is driving at t = 1 s, so 0; got {s0:.2f}"
    waiter = sc.hard_brake_alone()[0][1]
    w = float(cr.stopped_for(waiter, waiter.index_at_time(3.0)))
    assert 2.0 <= w <= 3.4, f"braking car waits from about 2.3 s to 6 s, so about 3 s from t = 3; got {w:.2f}"
    return f"{s:.2f} s and {w:.2f} s"


def peak_closing(tracks, a, b):
    best = 0.0
    for i in range(len(tracks[a])):
        j = tracks[b].index_at(tracks[a].frames[i])
        if j is not None:
            best = max(best, float(cr.closing_speed(tracks[a], i, tracks[b], j)))
    return best


def t_closing():
    crash = peak_closing(sc.t_bone()[0], 1, 2)
    rear = peak_closing(sc.rear_end()[0], 1, 2)
    jam = peak_closing(sc.traffic_jam()[0], 1, 2)
    assert crash > 2.0, f"T-bone cars drive at each other, should be over 2, got {crash:.2f}"
    assert rear > 2.0, f"rear-end: car 2 drives into car 1, should be over 2, got {rear:.2f}"
    assert jam < 0.3, f"jam cars move side by side together, should be about 0, got {jam:.2f}"
    return f"peak approach: T-bone {crash:.2f}, rear-end {rear:.2f}, jam {jam:.2f}"


for name, t in [("iou: overlap of two boxes", t_iou),
                ("sudden_slowdown: hard vs. gentle braking", t_slowdown),
                ("stopped_for: how long a car stays stopped", t_stopped),
                ("closing_speed: crash vs. traffic jam", t_closing)]:
    check("Signals", name, t)


# ------------------------------------------------------------- whole scenarios

def check_alert_format(alerts):
    assert isinstance(alerts, list), f"detect_collisions should return a list, got {type(alerts).__name__}"
    for a in alerts:
        assert isinstance(a, dict), f"each alert should be a dict, got {type(a).__name__}"
        missing = {"time_s", "frame", "track_ids", "score"} - set(a)
        assert not missing, f"alert is missing {sorted(missing)}"
        assert 0 <= float(a["score"]) <= 1, f"score should be 0-1, got {a['score']}"


def scenario_test(name):
    def test():
        tracks, crashes, duration, desc = sc.SCENARIOS[name]()
        start = time.perf_counter()
        alerts = cr.detect_collisions(tracks, sc.FPS)
        secs = time.perf_counter() - start
        check_alert_format(alerts)
        if not crashes:
            assert not alerts, (f"{desc}: expected no alerts, got {len(alerts)}, first at "
                                f"t = {alerts[0]['time_s']:.1f} s between vehicles {alerts[0]['track_ids']}")
            return f"no alerts ({secs:.1f} s to run)" if secs > 1 else "no alerts"
        crash = crashes[0]
        hits = [a for a in alerts if crash - 1 <= a["time_s"] <= crash + 10]
        assert hits, (f"{desc}: missed the crash at t = {crash} s "
                      f"({len(alerts)} alerts, none between {crash - 1} and {crash + 10} s)")
        extra = [a for a in alerts if a not in hits]
        assert not extra, f"{desc}: caught it, but also a false alarm at t = {extra[0]['time_s']:.1f} s"
        assert len(hits) == 1, f"{desc}: caught it, but alerted {len(hits)} times for one crash. Keep one alert per crash."
        a = hits[0]
        assert set(map(int, a["track_ids"])) == {1, 2}, f"{desc}: alert names vehicles {a['track_ids']}, expected 1 and 2"
        return f"alert {a['time_s'] - crash:.1f} s after impact, score {float(a['score']):.2f}"
    return test


for name, label in [("t_bone", "T-bone crash: caught once"),
                    ("rear_end", "rear-end crash: caught once"),
                    ("noisy_t_bone", "T-bone with jittery boxes and missed frames: caught once"),
                    ("red_light_queue", "red-light queue: no alert"),
                    ("passing_lanes", "passing in the next lane: no alert"),
                    ("hard_brake_alone", "hard brake with nobody near: no alert"),
                    ("near_miss", "near miss: no alert"),
                    ("traffic_jam", "stop-and-go jam, cars side by side: no alert"),
                    ("busy_traffic", "10 minutes of busy traffic: no alerts")]:
    check("Scenarios", label, scenario_test(name))


# ------------------------------------------------------------- track repairs (stitch.py)

import stitch
from tracks import build_track


def piece(track, t_from, t_to, new_id):
    """The part of a track between two times, as its own track with a new id."""
    keep = (track.t >= t_from) & (track.t < t_to)
    return build_track(new_id, track.cls, track.frames[keep], track.t[keep], track.boxes[keep], sc.FPS)


def caught_once(alerts, crash):
    hits = [a for a in alerts if crash - 1 <= a["time_s"] <= crash + 10]
    return len(hits) == 1 and len(alerts) == 1


def t_join_at_impact():
    tracks = sc.t_bone()[0]
    car = tracks[1]   # lost just before impact (2.9 s), found again at 3.8 s as vehicle 7
    broken = {1: piece(car, 0, 2.9, 1), 7: piece(car, 3.8, 99, 7), 2: tracks[2]}
    before = cr.detect_collisions(broken, sc.FPS)
    assert not caught_once(before, 3.0), "test setup: the broken T-bone should be missed before repair"
    fixed, notes = stitch.repair_tracks(broken, sc.FPS)
    assert sorted(fixed) == [1, 2], f"vehicle 7 should be joined onto 1, got ids {sorted(fixed)}"
    assert len(fixed[1]) == len(car), f"gap not filled: joined track has {len(fixed[1])} frames, original {len(car)}"
    after = cr.detect_collisions(fixed, sc.FPS)
    assert caught_once(after, 3.0), f"after repair the crash should be caught once, got {len(after)} alerts"
    return "missed before repair, caught after; " + notes[0]


def t_double_box():
    tracks = sc.hard_brake_alone()[0]
    car = tracks[1]
    twin = build_track(9, "truck", car.frames, car.t, car.boxes + 4, sc.FPS)   # same car, boxed twice
    doubled = {**tracks, 9: twin}
    saved, cr.CLOSING_MIN = cr.CLOSING_MIN, 0   # closing speed alone also stops this one; test the repair without it
    try:
        before = cr.detect_collisions(doubled, sc.FPS)
        assert before, "test setup: a double-boxed hard brake should look like a crash before repair"
        fixed, notes = stitch.repair_tracks(doubled, sc.FPS)
        assert 9 not in fixed, "the second box (vehicle 9) should be removed"
        assert not cr.detect_collisions(fixed, sc.FPS), "after repair there should be no alert"
    finally:
        cr.CLOSING_MIN = saved
    return "false alarm before repair, none after (tested with closing speed off)"


def t_no_wrong_joins():
    t = sc.times(10)
    leaves = sc.vehicle(1, t, *sc.path(t, (900, 360), (1, 0), 300), sc.HORIZ)          # exits on the right ~1.4 s
    arrives = sc.vehicle(2, t + 1.8, *sc.path(t, (-50, 360), (1, 0), 300), sc.HORIZ)   # enters on the left after
    parked = sc.vehicle(3, t[:60], sc.np.full(60, 400.0), sc.np.full(60, 600.0), sc.HORIZ)  # gone at 2 s...
    later = sc.vehicle(4, t[150:], sc.np.full(150, 400.0), sc.np.full(150, 600.0), sc.HORIZ)  # ...another car there at 5 s
    tracks = sc.collect(leaves, arrives, parked, later)
    fixed, notes = stitch.repair_tracks(tracks, sc.FPS)
    assert sorted(fixed) == [1, 2, 3, 4], f"nothing should be joined here, but: {notes}"


def t_scenarios_unchanged():
    changed = []
    for name, make in sc.SCENARIOS.items():
        tracks = make()[0]
        fixed, notes = stitch.repair_tracks(tracks, sc.FPS)
        if notes:
            changed.append(f"{name}: {notes[0]}")
        assert caught_or_quiet(name, fixed), f"{name}: the answer changed after repair"
    assert not changed, "repairs changed a clean scenario: " + "; ".join(changed)
    return f"all {len(sc.SCENARIOS)} scenarios untouched"


def caught_or_quiet(name, tracks):
    crashes = sc.SCENARIOS[name]()[1]
    alerts = cr.detect_collisions(tracks, sc.FPS)
    return caught_once(alerts, crashes[0]) if crashes else not alerts


for name, t in [("joins a car lost at impact (T-bone)", t_join_at_impact),
                ("removes a car boxed twice", t_double_box),
                ("doesn't join different cars (opposite ways, or too long missing)", t_no_wrong_joins),
                ("leaves the clean scenarios alone", t_scenarios_unchanged)]:
    check("Repairs", name, t)


# ------------------------------------------------------------- alerts (make_alerts.py)

def t_blur():
    import make_alerts as ma
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    before = img.copy()
    car, person = (50, 40, 150, 140), (200, 20, 260, 180)
    ma.privacy_blur(img, [car], [person])
    plate_top = int(140 - ma.PLATE_BAND * 100)
    assert not np.array_equal(img[plate_top:140, 50:150], before[plate_top:140, 50:150]), "plate area not pixelated"
    assert np.array_equal(img[40:plate_top - 1, 50:150], before[40:plate_top - 1, 50:150]), "top of the car was blurred too"
    assert not np.array_equal(img[20:180, 200:260], before[20:180, 200:260]), "person not pixelated"
    assert np.array_equal(img[:, 160:195], before[:, 160:195]), "pixels outside the boxes changed"
    ma.pixelate(img, (-40, -40, 10, 10))      # box partly off the image
    ma.pixelate(img, (5, 5, 6, 6))            # box too small to matter
    ma.pixelate(img, (290, 190, 400, 400))


def t_page_escapes():
    import tempfile
    import make_alerts as ma
    old_dir = ma.ALERT_DIR
    with tempfile.TemporaryDirectory() as tmp:
        ma.ALERT_DIR = Path(tmp)
        try:
            ma.write_page([{"id": "x", "camera": "<script>alert(1)</script>", "video": "v.mp4",
                            "contact_s": 1, "alert_s": 3, "score": 0.9, "snapshot": "x.jpg",
                            "vehicles": [{"id": 1, "type": "car"}], "note": "a & b", "saved": "2026-12-16",
                            "signals": {"overlap_iou": .2, "slowdown_lengths_per_s": 2,
                                        "both_stopped_s": 2, "closing_lengths_per_s": 2}}])
            page = (Path(tmp) / "index.html").read_text(encoding="utf-8")
        finally:
            ma.ALERT_DIR = old_dir
    assert "<script>" not in page, "a label could run code in the alert page"
    assert "&lt;script&gt;" in page and "a &amp; b" in page, "labels weren't shown (escaped)"
    assert "DEMO ONLY" in page, "demo-only notice missing"


for name, t in [("pixelates plates and people, nothing else", t_blur),
                ("alert page shows labels safely", t_page_escapes)]:
    check("Alerts", name, t)


# ------------------------------------------------------------- report

for group in ("Signals", "Scenarios", "Repairs", "Alerts"):
    rows = [r for r in results if r[0] == group]
    print(f"\n{group}: {sum(r[2] == 'PASS' for r in rows)}/{len(rows)} passing")
    for _, name, status, msg in rows:
        print(f"  {status:<8}  {name}")
        if msg:
            print(f"            {msg}")
print()
