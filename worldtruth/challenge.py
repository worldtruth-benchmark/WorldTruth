"""Read challenge conditions, validate submissions, and pair episode videos."""

import argparse
import csv
from io import BytesIO
import json
from os.path import relpath
from pathlib import Path
import re

from PIL import Image

from .video import FPS_TOLERANCE, Video

DATASET = "worldtruth-benchmark/WorldTruth-Challenge"
IMAGE_FIELD = "observation.images.initial_head_camera"
EPISODE_FILE_PATTERN = re.compile(r"episode_([0-9]{6})\.mp4")


def read_episode(root, episode_index):
    """Return the initial RGB frame and recorded motion for one episode."""
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if not 0 <= episode_index < info["total_episodes"]:
        raise ValueError(f"Episode index out of range: {episode_index}")
    relative_path = info["data_path"].format(
        episode_chunk=episode_index // info["chunks_size"], episode_index=episode_index
    )
    source = pq.ParquetFile(root / relative_path)
    first_batch = next(source.iter_batches(batch_size=1, columns=[IMAGE_FIELD]), None)
    if first_batch is None:
        raise ValueError(f"Episode {episode_index} has no initial frame")
    image_bytes = first_batch.column(0)[0].as_py()["bytes"]
    with Image.open(BytesIO(image_bytes)) as image:
        frame = image.convert("RGB")
    motion = source.read(columns=["timestamp", "action", "observation.eef_pose"])
    return frame, motion


def _validate_prediction(path, frame_count, fps, size):
    video = Video(path)
    if video.frame_count != frame_count or abs(video.fps - fps) > FPS_TOLERANCE:
        raise ValueError(f"{path.name}: expected {frame_count} frames at {fps} fps")
    if video.size != size:
        width, height = size
        raise ValueError(f"{path.name}: expected {width} × {height} pixels")
    video.validate_frames()


def validate_submission(root, predictions, *, allow_partial=False):
    root, predictions = Path(root), Path(predictions)
    if not predictions.is_dir():
        return 0, [f"Expected a directory of generated MP4 videos: {predictions}"]
    info_path, episodes_path = root / "meta/info.json", root / "meta/episodes.jsonl"
    if not info_path.is_file() or not episodes_path.is_file():
        return 0, [f"Expected a downloaded challenge dataset containing meta/info.json and meta/episodes.jsonl: {root}"]
    info = json.loads(info_path.read_text(encoding="utf-8"))
    height, width, _ = info["features"][IMAGE_FIELD]["shape"]
    episode_lengths = {}
    with episodes_path.open(encoding="utf-8") as stream:
        for line in stream:
            episode = json.loads(line)
            episode_lengths[episode["episode_index"]] = episode["length"]

    seen_episodes = set()
    validated = 0
    errors = []
    for path in sorted(predictions.iterdir()):
        match = EPISODE_FILE_PATTERN.fullmatch(path.name)
        if not path.is_file() or match is None:
            errors.append(f"Unexpected submission entry: {path.name}")
            continue
        episode_index = int(match[1])
        if episode_index not in episode_lengths:
            errors.append(f"Unknown episode index: {episode_index}")
            continue
        seen_episodes.add(episode_index)
        try:
            _validate_prediction(path, episode_lengths[episode_index], info["fps"], (width, height))
        except ValueError as error:
            errors.append(str(error))
            continue
        validated += 1

    missing = sorted(set(episode_lengths) - seen_episodes)
    if missing and not allow_partial:
        errors.append(f"Missing {len(missing)} episodes, beginning with {missing[:5]}")
    if not seen_episodes:
        errors.append("No prediction videos found")
    return validated, errors


def _read_failure_definitions(path):
    definitions = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not {"episode_index", "failure_definition"}.issubset(rows.fieldnames or ()):
            raise ValueError("Failure definitions CSV must have episode_index and failure_definition columns")
        for row in rows:
            episode = int(row["episode_index"] or "")
            definition = (row["failure_definition"] or "").strip()
            if episode < 0 or episode in definitions or not definition:
                raise ValueError(f"Invalid or repeated failure definition for episode {episode}")
            definitions[episode] = definition
    return definitions


def write_pairs(reference, predictions, output, *, failure_definitions=None):
    """Write a scoring manifest by matching submitted and reference episode filenames."""
    if not reference.is_dir() or not predictions.is_dir():
        raise ValueError("Provide one reference video directory and one prediction video directory")
    definitions = _read_failure_definitions(failure_definitions) if failure_definitions else None
    parent = output.resolve().parent

    def video_path(path):
        resolved = path.resolve()
        if resolved.drive != parent.drive:
            return str(resolved)
        return relpath(resolved, parent)

    rows = []
    for prediction in sorted(predictions.iterdir()):
        episode = EPISODE_FILE_PATTERN.fullmatch(prediction.name)
        if episode is None or not prediction.is_file():
            raise ValueError(f"Unexpected submission entry: {prediction.name}")
        gt = reference / prediction.name
        if not gt.is_file():
            raise ValueError(f"Missing reference video for {prediction.name}")
        row = [prediction.stem, video_path(gt), video_path(prediction)]
        if definitions is not None:
            index = int(episode[1])
            if index not in definitions:
                raise ValueError(f"Missing failure definition for {prediction.name}")
            row.append(definitions[index])
        rows.append(row)
    if not rows:
        raise ValueError("No prediction videos found")

    fields = ["id", "reference", "prediction"]
    if definitions is not None:
        fields.append("failure_definition")
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download the Track A challenge dataset")
    download.add_argument("output", type=Path, help="Directory to download the dataset into")
    inspect = commands.add_parser("inspect", help="Inspect a challenge episode")
    inspect.add_argument("root", type=Path, help="Downloaded dataset directory containing meta/ and data/")
    inspect.add_argument("episode", type=int, help="Zero-based episode number, such as 0")
    inspect.add_argument("--first-frame", type=Path, help="Save the episode's initial RGB image here")
    validate = commands.add_parser(
        "validate", help="Check your model's generated videos locally",
        description="Validate the file layout and video properties for a Track A submission.",
        epilog="Example: worldtruth-data validate data/challenge predictions",
    )
    validate.add_argument("root", metavar="DATASET_DIR", type=Path, help="Downloaded challenge dataset")
    validate.add_argument(
        "predictions", metavar="PREDICTIONS_DIR", type=Path,
        help="Folder containing your model's MP4 files directly, named episode_000000.mp4, etc.",
    )
    validate.add_argument("--allow-partial", action="store_true", help="Check a subset of episodes during development")
    pair = commands.add_parser("pair", help="Match episode videos and write a scoring CSV")
    pair.add_argument("reference", type=Path, help="Directory containing reference MP4s for one camera")
    pair.add_argument("predictions", type=Path, help="Directory containing submitted episode MP4s")
    pair.add_argument("--failure-definitions", type=Path,
                      help="CSV with episode_index and failure_definition columns for FEP")
    pair.add_argument("--output", type=Path, default=Path("pairs.csv"), help="New scoring CSV (default: pairs.csv)")
    args = parser.parse_args()

    if args.command == "download":
        from huggingface_hub import snapshot_download
        snapshot_download(DATASET, repo_type="dataset", local_dir=args.output,
                          allow_patterns=["README.md", "SHA256SUMS", "meta/*", "data/*/*.parquet"])
    elif args.command == "inspect":
        try:
            first, motion = read_episode(args.root, args.episode)
            if args.first_frame:
                first.save(args.first_frame)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(f"Episode {args.episode:06d}: {motion.num_rows} steps, RGB {first.width} × {first.height}")
    elif args.command == "validate":
        try:
            count, errors = validate_submission(args.root, args.predictions, allow_partial=args.allow_partial)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        if errors:
            parser.exit(1, "\n".join(errors) + "\n")
        print(f"Validated {count} prediction videos.")
    else:
        try:
            count = write_pairs(args.reference, args.predictions, args.output,
                                failure_definitions=args.failure_definitions)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(f"Wrote {count} video pairs to {args.output}.")


if __name__ == "__main__":
    main()
