"""Select and run WorldTruth metrics for video pairs."""

import subprocess

from ..video import FRAME_METRIC_SAMPLE_FPS, Video, require_alignment
from . import judge, metrics


TRACK_A = ("PSNR", "SSIM", "JEPA", "SC", "MS", "VAM", "WPA", "VSD", "OPA", "FEP")
TRACK_T = ("SC", "MS", "VAM", "VSD", "FEP")

FRAME_METRICS = ("PSNR", "SSIM", "JEPA")
SEGMENT_METRICS = ("VAM", "VSD")
POSITION_METRICS = ("WPA", "OPA")


def evaluate_pair(row, selected, score, learned, track, annotations, *, reference_box_cache=None):
    """Score one pair using a judge callable and a cache of reference boxes."""
    reference = Video(row["reference"])
    prediction = Video(row["prediction"])
    if track == "A":
        require_alignment(reference, prediction)
    result = {"id": row["id"], "metrics": {}}
    if "model" in row:
        result["model"] = row["model"]
    metric_results = result["metrics"]

    frame_metrics = [name for name in FRAME_METRICS if name in selected]
    segment_metrics = [name for name in SEGMENT_METRICS if name in selected]
    position_metrics = [name for name in POSITION_METRICS if name in selected]

    if frame_metrics:
        times = reference.times(FRAME_METRIC_SAMPLE_FPS, exclude_first=True)
        indices = reference.frame_indices(times)
        reference_frames = reference.sample_indices(indices)
        predicted_frames = prediction.sample_indices(indices)
        if "PSNR" in frame_metrics:
            metric_results["PSNR"] = metrics.psnr(reference_frames, predicted_frames)
        if "SSIM" in frame_metrics:
            metric_results["SSIM"] = metrics.ssim(reference_frames, predicted_frames)
        if "JEPA" in frame_metrics:
            metric_results["JEPA"] = learned.jepa_similarity(reference_frames, predicted_frames)

    if "SC" in selected:
        metric_results["SC"] = learned.subject_consistency(prediction.path)
    if "MS" in selected:
        metric_results["MS"] = learned.motion_smoothness(prediction.path)

    if segment_metrics:
        metric_results.update(judge.segment_anomalies(score, reference, prediction, segment_metrics))

    if position_metrics:
        positions = judge.position_anomalies(score, reference, prediction, annotations, reference_box_cache)
        metric_results.update({name: positions[name] for name in position_metrics})

    if "FEP" in selected:
        metric_results["FEP"] = judge.failure_event(score, reference, prediction, row["failure_definition"])
    return result


def evaluate_pairs(rows, selected, score, learned, track, *, reference_box_cache=None,
                   reference_annotations=None):
    """Score a batch with a shared cache of reference annotations."""
    if reference_annotations is None:
        reference_annotations = {}
    for row in rows:
        try:
            result = evaluate_pair(row, selected, score, learned, track, reference_annotations,
                                   reference_box_cache=reference_box_cache)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            raise RuntimeError(f"{row['id']}: {error}") from error
        yield result
