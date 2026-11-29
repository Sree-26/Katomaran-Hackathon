"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    """Resolve `num_threads` (0 = all cores) and apply it to OpenCV."""
    n = num_threads if num_threads > 0 else os.cpu_count()
    cv2.setNumThreads(n)
    return n


def make_session(path, num_threads, fixed_dims=None):
    """One ONNX Runtime CPU session.

    The networks here are plain feed-forward graphs, so there is nothing to run in parallel *between*
    operators: sequential execution with `inter_op=1` avoids the thread hand-off cost of
    ORT_PARALLEL, and all threads go to intra-op parallelism (inside each convolution).
    `fixed_dims` ({"height": 384, "width": 640}) pins symbolic input dimensions so ONNX Runtime can plan
    memory and fuse kernels for one concrete shape.
    """
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = True
    so.enable_cpu_mem_arena = True
    so.log_severity_level = 3
    for name, value in (fixed_dims or {}).items():
        so.add_free_dimension_override_by_name(name, int(value))
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    detector = Detector(
        cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"],
        session_factory=lambda dims: make_session(cfg["models"]["detector"], n, dims),
    )
    embedder = Embedder(make_session(cfg["models"]["recognizer"], n))
    return detector, embedder
