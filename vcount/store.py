"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops.

Crash safety (the process may be killed with SIGKILL at any instant)
--------------------------------------------------------------------
Every event is made durable in a fixed order, one batch per processed frame:

  1. crop JPEG   written to ``<name>.tmp``, fsync'd, then ``os.replace``d into place (atomic: a crop is
                 either absent or complete, never half-written)
  2. events.log  one line per event (flushed by the logging handler)
  3. visitors.db the frame's new faces and events in ONE transaction (all or nothing); this commit is
                 the moment an event officially exists
  4. events.jsonl appended and fsync'd

So a row in the database always has its crop and its log line. The only thing a kill can leave behind
is a committed row whose events.jsonl line is missing (or torn), or an orphan crop with no row. Both
are repaired on the next start (`_recover`), so after any kill + restart every event has exactly one
crop, one database row, one events.log line and one events.jsonl line.
"""
import json
import logging
import os
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT);
"""
JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 90]


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, out_dir, save_frames=False):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.save_frames = save_frames
        self.db = sqlite3.connect(self.out / "visitors.db", timeout=30)
        self.db.executescript(SCHEMA)
        self._recover()
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")
        self.pending_lines = []  # events.jsonl lines for rows not yet committed
        self.pending_crops = []  # (final path, jpeg bytes) not yet on disk

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)

    # -- start-up repair -------------------------------------------------------------------------
    def _recover(self):
        """Repair what a kill can leave behind, so a restart always begins from a consistent state."""
        self._reconcile_jsonl()
        self._remove_orphan_crops()

    def _reconcile_jsonl(self):
        """Drop a torn last line, then re-append lines for committed rows that missed theirs.
        (Rows are committed before their line is written, so the database is never behind events.jsonl.)"""
        path = self.out / "events.jsonl"
        if not path.exists():
            return
        lines = []
        for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not raw.endswith("\n"):
                continue
            try:
                lines.append((raw, json.loads(raw)))
            except json.JSONDecodeError:
                continue
        have = Counter((d["face_id"], d["event"], d["video_time_s"]) for _, d in lines)
        missing = []
        rows = self.db.execute("SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id")
        for face_id, event, t, x1, y1, x2, y2, crop in rows:
            if have[(face_id, event, t)] > 0:
                have[(face_id, event, t)] -= 1
            else:
                line = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": [x1, y1, x2, y2], "crop": crop}
                missing.append(json.dumps(line) + "\n")
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("".join(raw for raw, _ in lines) + "".join(missing))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _remove_orphan_crops(self):
        """Delete leftover ``.tmp`` files and crops whose event never reached the database."""
        known = {r[0] for r in self.db.execute("SELECT crop FROM events")}
        for folder in ("entries", "exits"):
            for p in (self.out / "logs" / folder).glob("*/*"):
                rel = p.relative_to(self.out).as_posix()
                if p.suffix == ".tmp" or rel not in known:
                    p.unlink(missing_ok=True)

    # -- writes ----------------------------------------------------------------------------------
    def load_faces(self):
        rows = self.db.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s):
        """Insert a new face. Joins the current frame's transaction; committed together with its events."""
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding) VALUES (?, ?, ?)",
            (round(video_s, 2), now_iso(), emb.astype(np.float32).tobytes()),
        )
        return cur.lastrowid

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        folder = "entries" if ev.event == "entry" else "exits"
        rel = f"logs/{folder}/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{t:.2f}.jpg"
        crop = ev.crop if ev.crop is not None and ev.crop.size else np.zeros((8, 8, 3), np.uint8)
        ok, jpg = cv2.imencode(".jpg", crop, JPEG_PARAMS)
        if not ok:
            raise RuntimeError(f"cannot encode crop for {rel}")
        self.pending_crops.append((self.out / rel, jpg.tobytes()))

        self.db.execute(
            "INSERT INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ev.face_id, ev.event, t, *bbox, rel, now_iso()),
        )
        line = {"face_id": ev.face_id, "event": ev.event, "video_time_s": t, "bbox": bbox, "crop": rel}
        self.pending_lines.append(json.dumps(line))
        self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", t, ev.event, ev.face_id, bbox, rel)

    def flush(self):
        """Make the frame's events durable, in the order described at the top of this file."""
        if not (self.pending_crops or self.pending_lines or self.db.in_transaction):
            return
        for path, data in self.pending_crops:  # 1. crops, atomically
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        self.pending_crops = []
        if self.db.in_transaction:  # 3. the events officially exist from here
            self.db.commit()
        if self.pending_lines:  # 4. events.jsonl
            self.jsonl.write("".join(line + "\n" for line in self.pending_lines))
            self.jsonl.flush()
            os.fsync(self.jsonl.fileno())
            self.pending_lines = []

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        """Optional full-frame snapshot (off by default: a 4K PNG takes ~100 ms and is not part of the output spec)."""
        if not self.save_frames:
            return
        path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame, JPEG_PARAMS)
