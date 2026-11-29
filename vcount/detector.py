"""YOLOv8n-face detector: boxes, scores and 5 landmarks (eyes, nose, mouth corners).

Speed notes (same weights, same maths, less work):
- The ONNX session is created once per input shape and reused. (It used to be rebuilt on every call.)
- Frames are letterboxed to the *smallest* multiple-of-32 rectangle that holds them instead of a full
  square canvas. A 16:9 frame at 640 px wide is 640x384 (245k cells) instead of 640x640 (410k): about
  40% less convolution work, and the padding is the same grey 114 as before.
- Decoding works on the confidence channel first: only cells above the threshold are gathered and
  transposed, rather than transposing the whole (80, cells) output of every stride.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

REG_MAX = 16
STRIDES = (8, 16, 32)
PAD_VALUE = 114
_DFL_BINS = np.arange(REG_MAX, dtype=np.float32)


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] float, source-frame pixels
    score: float
    kps: np.ndarray  # (5, 2): left eye, right eye, nose, left mouth, right mouth (image left/right)

    @property
    def size(self):
        return min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])


@dataclass
class Prepared:
    resized: np.ndarray  # frame at detector scale (kept so the mirror pass need not resize again)
    scale: float
    blob: np.ndarray  # (1, 3, padded_h, padded_w) float32 network input


class Detector:
    def __init__(self, model_path, input_size, conf, nms_iou=0.45, session_factory=None, rect=True):
        if input_size % 32:
            raise ValueError("det_input_size must be a multiple of 32")
        self.model_path = model_path
        self.size = input_size  # the longer side of the letterboxed frame
        self.conf = conf
        self.nms_iou = nms_iou
        self.rect = rect
        # Raw (pre-sigmoid) score threshold: sigmoid is monotonic, so compare in logit space and
        # never evaluate exp() for the thousands of cells that are clearly background.
        self.logit_conf = math.log(conf / (1.0 - conf))
        self._session_factory = session_factory
        self._sessions = {}  # (padded_h, padded_w) -> (session, input name)
        self._anchors = {}  # (stride, grid_h, grid_w) -> (cells, 2) float32

    # -- helpers ---------------------------------------------------------------------------------
    def _session(self, ph, pw):
        key = (ph, pw)
        if key not in self._sessions:
            if self._session_factory is None:
                import onnxruntime as ort

                sess = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
            else:
                try:
                    sess = self._session_factory({"height": ph, "width": pw})
                except Exception:  # model without symbolic dims: fall back to the plain session
                    sess = self._session_factory(None)
            self._sessions[key] = (sess, sess.get_inputs()[0].name)
        return self._sessions[key]

    def _anchor(self, stride, gh, gw):
        key = (stride, gh, gw)
        if key not in self._anchors:
            ys, xs = np.mgrid[0:gh, 0:gw]
            self._anchors[key] = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) + 0.5
        return self._anchors[key]

    def preprocess(self, frame):
        """Resize to the detector's scale. Returns a Prepared holding the small image; safe to run on another thread."""
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        # INTER_AREA averages every source pixel; plain bilinear skips most of them at a 4x shrink and
        # aliases fine detail, which costs the detector its smallest faces.
        resized = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        return Prepared(resized, scale, self._blob(resized))

    def mirrored(self, prepared):
        """The same frame flipped left-right. Flips the small image, not the full-resolution frame."""
        flipped = cv2.flip(prepared.resized, 1)
        return Prepared(flipped, prepared.scale, self._blob(flipped))

    def _blob(self, resized):
        rh, rw = resized.shape[:2]
        if self.rect:
            ph, pw = math.ceil(rh / 32) * 32, math.ceil(rw / 32) * 32
        else:
            ph = pw = self.size
        canvas = cv2.copyMakeBorder(resized, 0, ph - rh, 0, pw - rw, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
        # YOLO models are trained on RGB; swapRB converts the BGR frame.
        return cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)

    # -- inference -------------------------------------------------------------------------------
    def detect(self, frame):
        return self.detect_prepared(self.preprocess(frame), frame.shape[1], frame.shape[0])

    def detect_prepared(self, prepared, w, h):
        """Run the network on a preprocessed frame and decode it. (w, h) is the source frame size."""
        blob, scale = prepared.blob, prepared.scale
        ph, pw = blob.shape[2:]
        session, name = self._session(ph, pw)
        outputs = session.run(None, {name: blob})

        boxes, scores, kpss = [], [], []
        for out in outputs:
            _, ch, gh, gw = out.shape
            stride = ph // gh
            flat = out[0].reshape(ch, -1)  # (80, cells): a view, nothing is copied
            raw = flat[4 * REG_MAX]
            keep = np.flatnonzero(raw >= self.logit_conf)
            if keep.size == 0:
                continue
            p = flat[:, keep].T  # only the surviving cells: (n, 80)
            score = 1.0 / (1.0 + np.exp(-raw[keep]))
            anchor = self._anchor(stride, gh, gw)[keep]
            dfl = p[:, : 4 * REG_MAX].reshape(-1, 4, REG_MAX)
            dfl = np.exp(dfl - dfl.max(axis=2, keepdims=True))
            dist = (dfl / dfl.sum(axis=2, keepdims=True)) @ _DFL_BINS
            box = np.concatenate([anchor - dist[:, :2], anchor + dist[:, 2:]], axis=1) * stride
            kps = p[:, 4 * REG_MAX + 1 :].reshape(-1, 5, 3)[:, :, :2]
            kps = (kps * 2.0 + (anchor[:, None, :] - 0.5)) * stride
            boxes.append(box)
            scores.append(score)
            kpss.append(kps)
        if not boxes:
            return []

        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.nms_iou)
        return [Detection(boxes[i], float(scores[i]), kpss[i]) for i in np.array(idx).ravel()]
