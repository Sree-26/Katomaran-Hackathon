"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import queue
import threading
import time
from collections import defaultdict

import numpy as np

from .align import align_face, face_quality
from .detector import Detection
from .recognition import Gallery
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store):
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        # A track that already has an identity is only re-embedded every this many video seconds
        # (0 = every detection cycle, the original behaviour). Embedding is the second-biggest cost and
        # a face that was just recognised does not need re-checking 12 times a second.
        self.reembed_interval_s = float(cfg.get("reembed_interval_s", 0.0))
        self.save_frames = bool(cfg.get("save_frames", False))
        # With no active tracks, run ONE pass per cycle, alternating normal and mirrored, instead of
        # normal-then-mirror. A face only one orientation finds is picked up at most one cycle later.
        self.idle_alternate_mirror = bool(cfg.get("idle_alternate_mirror", False))
        self._idle_mirror_turn = False
        # While no track is active, detect only on every Nth detection frame. Once a face appears the
        # normal rate resumes, so a face is picked up at most (N-1)*skip frames late, and tracking
        # (where IoU matching needs the short gaps) is untouched.
        self.idle_detect_every = max(1, int(cfg.get("idle_detect_every", 1)))
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.frame_idx = 0
        self.stage_s = defaultdict(float)  # seconds spent per stage, reported in metrics.json
        self.cycles = 0  # detection cycles run
        self.log.info("start: %d known faces", len(self.gallery.embs))

    def idle_skips(self, index):
        """True if the frame with this 0-based index is a detection frame that idle mode leaves out.
        Depends only on the index and on whether tracks exist, so the reader thread can ask too."""
        return (
            self.idle_detect_every > 1
            and not self.tracker.tracks
            and (index // self.skip) % self.idle_detect_every != 0
        )

    def reader_preprocess(self, frame, index):
        """What the reader thread runs on a decoded frame: the detector input, unless idle mode will drop it."""
        return None if self.idle_skips(index) else self.detector.preprocess(frame)

    def wants_frame(self, index):
        """True if the frame with this 0-based index goes through detection. The reader uses it to skip
        decoding frames nobody will look at."""
        return index % self.skip == 0

    def process(self, frame, t, prepared=None):
        """One frame. `frame` is None for frames that are not detection frames (never decoded).
        `prepared` is the detector input if the reader thread already built it."""
        self.frame_idx += 1
        if (self.frame_idx - 1) % self.skip or frame is None:
            return  # detection runs on every `detection_frame_skip`-th frame
        if self.idle_skips(self.frame_idx - 1):
            return  # nothing is being tracked: idle mode looks less often
        self.cycles += 1
        clock = time.perf_counter

        t0 = clock()
        if prepared is None:
            prepared = self.detector.preprocess(frame)
        h, w = frame.shape[:2]
        if self.idle_alternate_mirror and not self.tracker.tracks:
            self._idle_mirror_turn = not self._idle_mirror_turn
            if self._idle_mirror_turn:
                dets = unmirror(self.detector.detect_prepared(self.detector.mirrored(prepared), w, h), w)
            else:
                dets = self.detector.detect_prepared(prepared, w, h)
        else:
            dets = self.detector.detect_prepared(prepared, w, h)
            if not dets:
                # Nothing found: try the mirror image as well. The detector misses more faces turned to
                # one side than to the other, and mirroring swaps the sides.
                dets = unmirror(self.detector.detect_prepared(self.detector.mirrored(prepared), w, h), w)
        dets = [d for d in dets if d.size >= self.min_face_px]
        t1 = clock()
        matched, new, removed = self.tracker.update(dets, t)
        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)
        t2 = clock()

        for tr in matched + new:
            self._recognise(tr, frame, t)
            if tr.face_id is None:
                continue
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
                self.store.save_frame(frame, ev)
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            self.store.save_frame(frame, ev)
        t3 = clock()
        self.store.flush()
        t4 = clock()
        self.stage_s["detect"] += t1 - t0
        self.stage_s["track"] += t2 - t1
        self.stage_s["recognise"] += t3 - t2
        self.stage_s["store"] += t4 - t3

    def _recognise(self, tr, frame, t):
        if tr.face_id is not None and t - tr.last_embed_t < self.reembed_interval_s:
            return  # identity was confirmed recently
        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        if quality < self.registration_min_quality:
            return  # blurry, small or side-on: wait for a better crop
        tr.last_embed_t = t
        emb = self.embedder.embed(aligned)
        best_id, sim = self.gallery.match(emb)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        if tr.face_id is None:
            if best_id is not None:
                tr.face_id = best_id
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                tr.face_id = self.store.add_face(emb, t)
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        own = self.gallery.similarity(tr.face_id, emb)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox)
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


FILE_PREFETCH_FRAMES = 2  # enough to overlap decode with inference; deeper only adds queueing delay
LIVE_PREFETCH_FRAMES = 1  # a live stream must never fall behind: keep only the newest frame waiting
END = object()


class Prefetcher:
    """Reads the source on a background thread, a few frames ahead of the frame loop.

    Besides decoding, the reader thread does the work that needs no state from the pipeline, so it
    overlaps with the network running on the main thread (OpenCV and ONNX Runtime release the GIL):
      * frames the detector will not look at are only `grab()`bed, not converted and copied;
      * for detection frames, the resize + normalise that builds the detector input.
    """

    def __init__(self, source, wants_frame=lambda i: True, preprocess=None, depth=None):
        self.source = source
        self.wants_frame = wants_frame
        self.preprocess = preprocess
        # A live source hands over only its newest frame; a deep queue here would bring back the very
        # backlog it is built to avoid.
        depth = depth or (LIVE_PREFETCH_FRAMES if getattr(source, "live", False) else FILE_PREFETCH_FRAMES)
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        index = 0
        live = getattr(self.source, "live", False)
        while not self._stop.is_set():
            # A live source can drop frames between calls, so its indices are those of delivered frames.
            decode = self.wants_frame(index)
            item = self.source.read(timeout=0.5, decode=decode)
            if item is None and self.source.ended:
                item = END
            elif item is not None:
                index += 1
                frame = item[0]
                prepared = self.preprocess(frame, index - 1) if (frame is not None and self.preprocess) else None
                item = (*item, prepared)
            elif live:
                continue  # nothing arrived in time; ask again
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time, prepared), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop):
    """Frame loop. Returns the metrics.json dict."""
    latencies, done = [], []  # per frame: read-to-finished in ms, finish time in s since start
    frames = Prefetcher(source, pipeline.wants_frame, pipeline.reader_preprocess)
    ended = False
    start = time.perf_counter()
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t, prepared = item
            pipeline.process(frame, video_t, prepared)
            now = time.perf_counter()
            latencies.append((now - read_t) * 1000.0)
            done.append(now - start)
    finally:
        frames.close()
    wall = time.perf_counter() - start
    if ended:
        pipeline.finish()

    lat = np.array(latencies) if latencies else np.zeros(1)
    cycles = max(pipeline.cycles, 1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": len(latencies),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(float(lat.max()), 1),
        "fps_by_tenth": fps_by_tenth(done),
        # extra, for tuning: detection cycles run and the main thread's mean time per cycle in each stage
        "detection_cycles": pipeline.cycles,
        "stage_ms_per_cycle": {k: round(1000 * v / cycles, 2) for k, v in pipeline.stage_s.items()},
    }


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
