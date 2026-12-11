"""Prepare video evidence and apply the appendix judgment rules."""

import json
from pathlib import Path

from PIL import ImageDraw

from ..judge_client import DISPLAY_SIZE, display, object_schema
from ..judge_client import CodexJudge as CodexJudge, ReplayJudge as ReplayJudge
from ..video import JUDGE_SAMPLE_FPS, segments

PROMPTS = Path(__file__).with_name("prompts")
POSITION_BATCH_SIZE = 8
POSITION_LABELS = ["normal", "abnormal", "unknown"]


def prompt(name):
    return (PROMPTS / (name + ".txt")).read_text(encoding="utf-8")


def labels(values, choices, size):
    if not isinstance(values, list) or len(values) != size or any(v not in choices for v in values):
        raise ValueError(f"Expected {size} labels in {choices}")
    return values


def count_labels(values, positive):
    unknown = values.count("unknown")
    return {"count": values.count(positive), "valid": len(values) - unknown, "unknown": unknown}


def _fixed_array(items, length):
    return {"type": "array", "items": items, "minItems": length, "maxItems": length}


def failure_event(judge, reference, prediction, definition):
    reference_times = reference.times(JUDGE_SAMPLE_FPS)
    prediction_times = prediction.times(JUDGE_SAMPLE_FPS)
    evidence = display(reference.sample(reference_times), [f"GT {t:.2f}s" for t in reference_times])
    evidence += display(prediction.sample(prediction_times), [f"Prediction {t:.2f}s" for t in prediction_times])
    allowed = ["match", "different", "unknown"]
    rule = prompt("failure_event").replace("<reference_video>", "GT panels")
    rule = rule.replace("<generated_video>", "Prediction panels").replace("<failure_definition>", definition)
    result = judge(rule, evidence, object_schema(label={"type": "string", "enum": allowed}))
    return labels([result["label"]], allowed, 1)[0]


def segment_anomalies(judge, reference, prediction, selected):
    def evidence_for(video, segment_times, caption):
        all_times = [time for times in segment_times for time in times]
        frames = iter(video.sample(all_times))
        panels = []
        for segment_number, times in enumerate(segment_times, start=1):
            segment_frames = [next(frames) for _ in times]
            segment_labels = [f"{caption} segment {segment_number} {time:.2f}s" for time in times]
            panels.append(display(segment_frames, segment_labels))
        return panels

    reference_times, prediction_times = segments(reference, prediction, sample_fps=JUDGE_SAMPLE_FPS)
    reference_panels = (
        evidence_for(reference, reference_times, "GT") if "VAM" in selected
        else [[] for _ in reference_times]
    )
    prediction_panels = evidence_for(prediction, prediction_times, "Prediction")
    evidence = []
    for gt_panels, pred_panels in zip(reference_panels, prediction_panels, strict=True):
        evidence.extend(gt_panels)
        evidence.extend(pred_panels)
    available = [number for number, times in enumerate(prediction_times, start=1) if len(times)]
    choices = {"VAM": ["match", "different", "unknown"], "VSD": ["normal", "defect", "unknown"]}
    schema = object_schema(**{
        key: _fixed_array({"type": "string", "enum": choices[key]}, len(available)) for key in selected
    })
    rule = prompt("interaction_anomalies")
    rule = rule.replace("<reference_video>", "GT panels" if "VAM" in selected else "unused for VSD")
    rule = rule.replace("<generated_video>", "Prediction panels")
    rule = rule.replace("<reference_boxes>", "unused for segment-level scoring")
    task = (f"\nThe caller has sampled and aligned the panels. Return one label for each of "
            f"segments {available}, in that order, for {', '.join(selected)}. Use neighboring "
            "segments as context and follow the supplied JSON schema.")
    result = judge(rule + task, evidence, schema)
    unobserved = ["unknown"] * (len(prediction_times) - len(available))
    counts = {}
    for metric_name in selected:
        allowed = choices[metric_name]
        observed = labels(result[metric_name], allowed, len(available))
        counts[metric_name] = count_labels(observed + unobserved, allowed[1])
    return counts


def localize_reference(judge, gt, times):
    definition, localization = prompt("reference_targets").split("REQUEST 2.", 1)
    target_schema = object_schema(id={"type": "string"}, type={"type": "string", "enum": ["wrist", "object"]},
                                  description={"type": "string"})
    result = judge(definition, gt, object_schema(targets={"type": "array", "items": target_schema}))
    targets = result["targets"]
    identities = [target["id"] for target in targets]
    if len(identities) != len(set(identities)) or any(t["type"] not in ("wrist", "object") for t in targets):
        raise ValueError("Target identities must be unique wrists or objects")
    if not targets:
        raise ValueError("The judge found no reference wrist or object to evaluate")

    box = {"anyOf": [{"type": "null"}, _fixed_array({"type": "integer"}, 4)]}
    row_schema = _fixed_array(box, len(targets))
    reference_boxes = []
    width, height = DISPLAY_SIZE
    for start in range(0, len(times), POSITION_BATCH_SIZE):
        stop = min(start + POSITION_BATCH_SIZE, len(times))
        task = "REQUEST 2." + localization
        for key, value in {"<count>": stop - start, "<first>": start, "<last>": stop - 1,
                           "<times>": times[start:stop].tolist(), "<targets>": targets}.items():
            task = task.replace(key, str(value) if isinstance(value, int) else json.dumps(value))
        box_schema = object_schema(boxes=_fixed_array(row_schema, stop - start))
        boxes = judge(task, gt[start:stop], box_schema)["boxes"]
        if len(boxes) != stop - start or any(len(row) != len(targets) for row in boxes):
            raise ValueError("Reference boxes do not match the frame and target order")
        for row in boxes:
            for coords in row:
                if coords is not None and (len(coords) != 4 or not 0 <= coords[0] < coords[2] <= width
                                           or not 0 <= coords[1] < coords[3] <= height):
                    raise ValueError(f"Invalid reference box: {coords}")
        reference_boxes.extend(boxes)
    return targets, reference_boxes


def _overlay_reference_boxes(prediction_frames, targets, boxes):
    evidence = []
    for (tag, frame), frame_boxes in zip(prediction_frames, boxes, strict=True):
        panel = frame.copy()
        draw = ImageDraw.Draw(panel)
        for target, coords in zip(targets, frame_boxes, strict=True):
            if coords is None:
                continue
            color = "blue" if target["type"] == "wrist" else "red"
            label_position = (coords[0], max(0, coords[1] - 10))
            draw.rectangle(coords, outline=color, width=2)
            draw.text(label_position, target["id"], fill="black", stroke_width=1, stroke_fill="white")
        evidence.append((f"{tag} with GT boxes", panel))
    return evidence


def position_anomalies(judge, reference, prediction, annotations, reference_box_cache=None):
    times = reference.times(JUDGE_SAMPLE_FPS, exclude_first=True)
    indices = reference.frame_indices(times)
    gt = display(reference.sample_indices(indices), [f"G{i} {t:.2f}s" for i, t in enumerate(times)])
    if reference.path not in annotations:
        def annotate():
            return localize_reference(judge, gt, times)

        if reference_box_cache is None:
            annotations[reference.path] = annotate()
        else:
            sampling = {
                "version": 1,
                "target_prompt": prompt("reference_targets"),
                "display_size": DISPLAY_SIZE,
                "fps": JUDGE_SAMPLE_FPS,
                "localization_batch_size": POSITION_BATCH_SIZE,
                "frame_indices": indices.tolist(),
                "timestamps": times.tolist(),
            }
            annotations[reference.path] = reference_box_cache.get_or_create(reference.path, sampling, annotate)
    targets, reference_boxes = annotations[reference.path]
    result_by_type = {"WPA": [], "OPA": []}

    pred = display(prediction.sample_indices(indices), [f"P{i} {t:.2f}s" for i, t in enumerate(times)])
    rule = prompt("interaction_anomalies").replace("<reference_video>", "GT panels")
    rule = rule.replace("<generated_video>", "Prediction panels with GT boxes")
    row_schema = _fixed_array({"type": "string", "enum": POSITION_LABELS}, len(targets))
    for start in range(0, len(times), POSITION_BATCH_SIZE):
        stop = min(start + POSITION_BATCH_SIZE, len(times))
        count = stop - start
        boxes = reference_boxes[start:stop]
        evidence = _overlay_reference_boxes(pred[start:stop], targets, boxes)
        schema = object_schema(positions=_fixed_array(row_schema, count))
        frame_ids = ", ".join(f"P{index}" for index in range(start, stop))
        task = (f"\nTrack A. Evaluate WPA and OPA only for this batch. "
                f"Return exactly {count} rows, one for each prediction frame in this order: {frame_ids}. "
                "Use the GT panels only as references. Each row must contain "
                f"{len(targets)} labels in this target order: {json.dumps(targets)}.")
        instruction = rule.replace("<reference_boxes>", json.dumps(boxes)) + task
        rows = judge(instruction, gt[start:stop] + evidence, schema)["positions"]
        if len(rows) != count:
            raise ValueError(f"Expected {count} position rows for {frame_ids}, got {len(rows)}")
        for row, frame_boxes in zip(rows, boxes, strict=True):
            judgments = labels(row, POSITION_LABELS, len(targets))
            for value, coords, target in zip(judgments, frame_boxes, targets, strict=True):
                metric_name = "WPA" if target["type"] == "wrist" else "OPA"
                result_by_type[metric_name].append("unknown" if coords is None else value)
    return {name: count_labels(values, "abnormal") for name, values in result_by_type.items()}
