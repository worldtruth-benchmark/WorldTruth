"""Video sampling and alignment for the WorldTruth protocol."""

from itertools import count
from pathlib import Path

import cv2
import numpy as np


FPS_TOLERANCE = 0.01
TIMESTAMP_TOLERANCE_SECONDS = 0.001
FRAME_INDEX_EPSILON = 1e-7
FRAME_METRIC_SAMPLE_FPS = 8
JUDGE_SAMPLE_FPS = 4


class Video:
    """Read constant-frame-rate video and address frames by time or index."""

    def __init__(self, path):
        self.path = Path(path)
        capture = cv2.VideoCapture(str(self.path))
        try:
            self.fps = capture.get(cv2.CAP_PROP_FPS)
            self.frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            self.size = (
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            if (not capture.isOpened() or not np.isfinite(self.fps) or self.fps <= 0
                    or self.frame_count < 1 or min(self.size) < 1):
                raise ValueError(f"Could not open a nonempty video: {self.path}")
        finally:
            capture.release()

    @property
    def duration(self):
        return self.frame_count / self.fps

    def _check_timestamp(self, capture, index, first_timestamp):
        timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if first_timestamp is None:
            first_timestamp = timestamp
        expected_elapsed = index / self.fps
        if (
            not np.isfinite(timestamp)
            or abs(timestamp - first_timestamp - expected_elapsed) > TIMESTAMP_TOLERANCE_SECONDS
        ):
            raise ValueError(f"{self.path.name}: frame {index} has a missing or irregular timestamp "
                             f"(expected constant {self.fps:.3f} fps)")
        return first_timestamp

    def _decode(self, selected=None):
        capture = cv2.VideoCapture(str(self.path))
        first_timestamp = None
        last_index = max(selected) if selected is not None else None
        try:
            for index in count():
                if not capture.grab():
                    return
                first_timestamp = self._check_timestamp(capture, index, first_timestamp)
                if selected is None or index in selected:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"{self.path.name}: could not decode frame {index}")
                    if frame.shape[:2] != self.size[::-1]:
                        raise ValueError(f"{self.path.name}: frame {index} has an unexpected resolution")
                    yield index, frame
                if index == last_index:
                    return
        finally:
            capture.release()

    def validate_frames(self):
        """Decode the complete video and check frame count, size, and timing."""
        decoded = sum(1 for _ in self._decode())
        if decoded != self.frame_count:
            raise ValueError(f"{self.path.name}: decoded {decoded} of {self.frame_count} reported frames")

    def times(self, rate, *, exclude_first=False):
        times = np.arange(0, self.duration, 1 / rate)
        indices = self.frame_indices(times)
        keep = indices < self.frame_count
        if exclude_first:
            keep &= indices > 0
        sampled = times[keep]
        if not len(sampled):
            raise ValueError(f"{self.path.name}: no frames to sample at {rate} fps after excluding the first frame")
        return sampled

    def sample(self, times):
        return self.sample_indices(self.frame_indices(times))

    def frame_indices(self, times):
        # Keep times on a frame boundary from rounding down to the previous frame.
        return np.floor(np.asarray(times) * self.fps + FRAME_INDEX_EPSILON).astype(int)

    def sample_indices(self, indices):
        """Read frames by index, preserving order and repeated indices."""
        indices = np.asarray(indices)
        if (indices.ndim != 1 or not indices.size or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(indices >= self.frame_count)):
            raise ValueError(f"No valid sampling grid for {self.path}")
        selected = set(indices)
        frames = {index: cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                  for index, frame in self._decode(selected)}
        if len(frames) != len(selected):
            raise ValueError(f"{self.path.name}: could not decode requested frame {min(selected - frames.keys())}")
        return np.stack([frames[index] for index in indices])


def require_alignment(reference, prediction):
    if (reference.frame_count != prediction.frame_count
            or not np.isclose(reference.fps, prediction.fps, atol=FPS_TOLERANCE, rtol=0)
            or reference.size != prediction.size):
        raise ValueError("Track A requires identical frame counts, frame rates, and resolutions")


def segments(reference, prediction, *, sample_fps):
    """Pair 1-second reference segments with equal-length prediction segments."""
    reference_edges = np.r_[np.arange(0, reference.duration, 1.0), reference.duration]
    prediction_edges = np.linspace(0, prediction.duration, len(reference_edges))

    def sample_by_segment(video, edges):
        times = video.times(sample_fps)
        return [times[(times >= start) & (times < end)] for start, end in zip(edges[:-1], edges[1:])]

    return sample_by_segment(reference, reference_edges), sample_by_segment(prediction, prediction_edges)
