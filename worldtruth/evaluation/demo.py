"""Generate an offline demo for seven WorldTruth metrics.

Compute PSNR and SSIM from the synthetic videos. Replay fixed judge responses
for VAM, WPA, VSD, OPA, and FEP.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def _write_demo_video(path, color_step):
    width, height = 320, 240
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open the MP4 encoder")
    try:
        for frame_index in range(36):
            frame = np.full((height, width, 3), 200, dtype=np.uint8)
            cv2.rectangle(frame, (140, 128), (173, 166), (75, 110, 45), -1)
            tool_left = 35 + min(frame_index * 3, 65)
            tool_top = 130 - max(0, frame_index - 21) * 3
            tool_color = (60 + frame_index * color_step, 65, 130)
            cv2.rectangle(frame, (tool_left, tool_top), (tool_left + 25, tool_top + 18), tool_color, -1)
            writer.write(frame)
    finally:
        writer.release()


def _generate_demo(output):
    output.mkdir(parents=True, exist_ok=False)
    reference = output / "reference.mp4"
    prediction = output / "prediction.mp4"
    _write_demo_video(reference, color_step=0)
    _write_demo_video(prediction, color_step=2)

    definition = "Undershoot. The tool stops short of the object before lifting, and the object stays on its support."
    with (output / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "reference", "prediction", "failure_definition"])
        writer.writerow(["demo", reference.name, prediction.name, definition])

    judge_responses = [
        {"VAM": ["match", "unknown"], "VSD": ["normal", "normal"]},
        {"targets": [{"id": "object1", "type": "object", "description": "green block"},
                     {"id": "left_wrist", "type": "wrist", "description": "moving tool"}]},
        {"boxes": [[[140, 128, 173, 166], [45, 110, 120, 145]]] * 4},
        {"positions": [["normal", "normal"], ["normal", "abnormal"], ["normal", "unknown"],
                       ["normal", "normal"]]},
        {"label": "match"},
    ]
    (output / "judge-responses.json").write_text(json.dumps(judge_responses, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    _generate_demo(parser.parse_args().output)


if __name__ == "__main__":
    main()
