"""Fast unit tests (no models, no video files needed). Run with:  pytest -q"""
import json
import sqlite3

import cv2
import numpy as np

from vcount.recognition import Gallery
from vcount.source import VideoSource
from vcount.store import Store
from vcount.tracker import Tracker
from vcount.detector import Detection
from vcount.visits import Event, Visits


def unit(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def det(x, y, s=60):
    return Detection(np.array([x, y, x + s, y + s], np.float32), 0.9, np.zeros((5, 2), np.float32))


# -- gallery ---------------------------------------------------------------------------------------
def test_gallery_is_capped_and_keeps_registration_embedding():
    g = Gallery(0.4, max_per_id=4)
    first = unit(0)
    g.add(1, first)
    for i in range(1, 30):
        g.add(1, unit(i))
    assert len(g.embs[1]) == 4  # used to grow without bound
    assert np.allclose(g.embs[1][0], first)  # index 0 is never dropped


def test_gallery_match_and_threshold():
    g = Gallery(0.4)
    g.add(1, unit(1))
    g.add(2, unit(2))
    assert g.match(unit(2))[0] == 2
    assert g.match(unit(99))[0] is None


# -- tracker / visits ------------------------------------------------------------------------------
def test_tracker_follows_and_expires():
    tr = Tracker(max_age_s=1.0)
    _, new, _ = tr.update([det(100, 100)], 0.0)
    assert len(new) == 1
    matched, new, _ = tr.update([det(104, 102)], 0.1)
    assert len(matched) == 1 and not new
    _, _, removed = tr.update([], 2.0)
    assert len(removed) == 1


def test_one_entry_one_exit():
    v = Visits(exit_grace_s=2.0)
    crop = np.zeros((10, 10, 3), np.uint8)
    bbox = np.array([0, 0, 10, 10])
    assert v.seen(7, 1.0, bbox, crop, 1.0, bbox, crop).event == "entry"
    assert v.seen(7, 1.5, bbox, crop, 1.0, bbox, crop) is None
    assert v.expire(2.0) == []
    (exit_ev,) = v.expire(5.0)
    assert exit_ev.event == "exit" and exit_ev.video_time_s == 1.5


# -- store: crash recovery -------------------------------------------------------------------------
def make_event(face_id, kind, t):
    crop = np.full((40, 40, 3), 128, np.uint8)
    return Event(face_id, kind, t, np.array([1, 2, 3, 4]), crop)


def test_store_commits_crop_row_log_and_jsonl_together(tmp_path):
    s = Store(tmp_path)
    fid = s.add_face(unit(1), 1.0)
    s.add_event(make_event(fid, "entry", 1.0))
    s.flush()
    s.close()
    rows = sqlite3.connect(tmp_path / "visitors.db").execute("SELECT crop FROM events").fetchall()
    assert len(rows) == 1
    assert cv2.imread(str(tmp_path / rows[0][0])) is not None
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 1
    assert f"crop={rows[0][0]}" in (tmp_path / "events.log").read_text()


def test_recovery_after_kill_between_commit_and_jsonl(tmp_path):
    """A row is committed but the process dies before events.jsonl gets its line (plus a torn line and an orphan crop)."""
    s = Store(tmp_path)
    fid = s.add_face(unit(1), 1.0)
    s.add_event(make_event(fid, "entry", 1.0))
    s.pending_lines.clear()  # as if killed after the commit, before the jsonl append
    s.flush()
    s.db.close()  # no clean-up, like a kill
    (tmp_path / "events.jsonl").write_text('{"face_id": 99, "ev')  # torn last line
    orphan = tmp_path / "logs" / "entries" / "2000-01-01" / "5_entry_9.00.jpg"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"not a real crop")
    (orphan.parent / "6_entry_1.00.jpg.tmp").write_bytes(b"half")

    s2 = Store(tmp_path)  # restart repairs everything
    s2.close()
    lines = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [(e["face_id"], e["event"]) for e in lines] == [(fid, "entry")]  # torn line gone, missing line restored
    assert not orphan.exists() and not list(tmp_path.rglob("*.tmp"))


# -- source: skipped frames are not decoded --------------------------------------------------------
def test_video_source_grab_only(tmp_path):
    path = str(tmp_path / "t.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(6):
        w.write(np.full((48, 64, 3), i * 30, np.uint8))
    w.release()
    src = VideoSource(path)
    frame, t, _ = src.read(decode=True)
    assert frame is not None and t is not None
    frame, t, _ = src.read(decode=False)
    assert frame is None
    assert src.frames_read == 2  # skipped frames still count as read
    while src.read() is not None:
        pass
    assert src.ended and src.frames_read == 6
