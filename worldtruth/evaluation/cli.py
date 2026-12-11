"""Evaluate reference and generated video pairs with the WorldTruth protocol."""

import argparse
from contextlib import nullcontext, redirect_stdout
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from os import walk
from pathlib import Path
import sys

from ..judge_client import DEFAULT_JUDGE_MODEL, DEFAULT_REASONING_EFFORT, CodexJudge, ReplayJudge
from ..locking import file_lock
from .judge import PROMPTS
from .metrics import DEFAULT_JEPA, LearnedMetricOptions, LearnedMetrics
from .reference_cache import ReferenceBoxCache
from .reports import EvaluationReport
from .scoring import POSITION_METRICS, TRACK_A, TRACK_T, evaluate_pairs


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"id", "reference", "prediction"}.issubset(rows[0]):
        raise ValueError("Manifest must contain at least one pair and the id, reference, prediction columns")
    pair_ids = [(row["id"] or "").strip() for row in rows]
    if not all(pair_ids) or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Pair IDs must be nonempty and unique")
    for pair_id, row in zip(pair_ids, rows, strict=True):
        row["id"] = pair_id
        if "model" in row:
            row["model"] = (row["model"] or "").strip()
            if not row["model"]:
                raise ValueError(f"{pair_id}: model is empty")
        for field in ("reference", "prediction"):
            filename = (row[field] or "").strip()
            video_path = path.parent / filename
            if not filename or not video_path.is_file():
                raise ValueError(f"{pair_id}: {field} must point to a video file (got {filename!r})")
            row[field] = video_path.resolve()
    return rows


def _make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with id, reference, and prediction columns")
    parser.add_argument("--track", choices=("A", "T"), default="A", help="Action- or text-conditioned track")
    parser.add_argument("--metrics", nargs="+", choices=TRACK_A, default=["VAM", "VSD", "FEP"],
                        help="Metrics to evaluate (default: VAM VSD FEP)")
    parser.add_argument("--output", type=Path, help="Save or resume a JSON report after each scored pair")

    judge = parser.add_argument_group("Judge options")
    judge.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Model ID for the live Codex judge")
    judge.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT, help="Reasoning setting for the judge")
    judge.add_argument("--judge-responses", type=Path, help="Replay saved judge responses offline")
    judge.add_argument("--reference-box-cache", type=Path,
                       help="SQLite file for reusing WPA and OPA reference annotations across live runs")

    models = parser.add_argument_group("Learned metric options")
    models.add_argument("--device", help="Device for learned metrics, such as cuda or cpu")
    models.add_argument("--jepa", default=DEFAULT_JEPA, help="V-JEPA 2 checkpoint ID or local directory")
    models.add_argument("--dino-repo", help="Local DINO checkout for SC")
    models.add_argument("--dino-weights", help="DINO ViT-B/16 weights for SC")
    models.add_argument("--amt-config", help="AMT-S config for MS")
    models.add_argument("--amt-weights", help="AMT-S weights for MS")
    return parser


def _validate_options(parser, args, rows, selected):
    if args.output or args.reference_box_cache:
        inputs = {args.manifest.resolve()} | {row[key] for row in rows for key in ("reference", "prediction")}
        if args.judge_responses:
            inputs.add(args.judge_responses.resolve())
    if args.output:
        if args.output.resolve() in inputs:
            parser.error("--output must point to a separate report file")
        if args.output.is_dir() or not args.output.parent.is_dir():
            parser.error("--output must name a report file in an existing directory")
    if args.track == "T" and set(selected) - set(TRACK_T):
        parser.error("Track T supports only " + ", ".join(TRACK_T))
    if args.reference_box_cache:
        if args.judge_responses or not set(selected).intersection(POSITION_METRICS):
            parser.error("--reference-box-cache requires live scoring with WPA or OPA")
        cache_path = args.reference_box_cache.resolve()
        if cache_path in inputs or (args.output and cache_path == args.output.resolve()) or cache_path.is_dir():
            parser.error("--reference-box-cache must point to a separate SQLite file")
    if "FEP" in selected and any(not (row.get("failure_definition") or "").strip() for row in rows):
        parser.error("FEP requires a target failure_definition for every reference video")
    if "SC" in selected and not (args.dino_repo and args.dino_weights):
        parser.error("SC requires --dino-repo and --dino-weights")
    if "MS" in selected and not (args.amt_config and args.amt_weights):
        parser.error("MS requires --amt-config and --amt-weights")


def _local_model_files(path):
    for directory, subdirectories, filenames in walk(path):
        subdirectories[:] = sorted(name for name in subdirectories if name not in {".git", "__pycache__"})
        for filename in sorted(filenames):
            if filename == ".git" or filename.endswith(".pyc"):
                continue
            source = Path(directory) / filename
            if source.is_file():
                info = source.stat()
                yield (str(source.absolute()), str(source.resolve()), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _run_signature(args, rows, selected):
    def stamp(path):
        info = path.stat()
        return (str(path.resolve()), info.st_size, info.st_mtime_ns)

    videos = {row[field] for row in rows for field in ("reference", "prediction")}
    sources = [stamp(path) for path in sorted(videos)]
    for name in ("judge_responses", "jepa", "dino_repo", "dino_weights", "amt_config", "amt_weights"):
        value = getattr(args, name)
        if not value:
            continue
        path = Path(value)
        if path.is_file():
            sources.append(stamp(path))
        elif name in ("jepa", "dino_repo") and path.is_dir():
            sources.extend(_local_model_files(path))
    signature = {
        "version": 1,
        "options": {key: value for key, value in vars(args).items() if key not in {"manifest", "output", "metrics"}},
        "metrics": selected,
        "pairs": [[row.get(field) for field in ("id", "model", "reference", "prediction", "failure_definition")]
                  for row in rows],
        "input_files": sources,
        "prompts": [path.read_text(encoding="utf-8") for path in sorted(PROMPTS.glob("*.txt"))],
    }
    if {"PSNR", "SSIM"}.intersection(selected):
        signature["pyiqa_version"] = version("pyiqa")
    data = json.dumps(signature, default=str, sort_keys=True)
    return sha256(data.encode("utf-8")).hexdigest()


def _run_evaluation(args, rows, selected):
    report = EvaluationReport(
        selected, len(rows), track=args.track,
        judge="replay" if args.judge_responses else args.judge_model,
        reasoning_effort=args.reasoning_effort,
    )
    output = args.output.resolve() if args.output else None
    lock = file_lock(output.with_name(output.name + ".lock")) if output else nullcontext()
    with lock:
        if output:
            report.resume(output, _run_signature(args, rows, selected), rows)
            if len(report.pairs) == len(rows):
                print("Evaluation already complete.", file=sys.stderr)
                return report
            if report.pairs:
                print(f"Resuming evaluation after {len(report.pairs)} of {len(rows)} pairs.", file=sys.stderr)
            if not output.exists():
                report.save(output)

        reference_box_cache = None
        if args.reference_box_cache:
            reference_box_cache = ReferenceBoxCache(args.reference_box_cache, args.judge_model, args.reasoning_effort)
        judge_client = (ReplayJudge(args.judge_responses, report.replay_offset) if args.judge_responses
                        else CodexJudge(args.judge_model, args.reasoning_effort))
        options = LearnedMetricOptions(
            device=args.device, jepa=args.jepa, dino_repo=args.dino_repo, dino_weights=args.dino_weights,
            amt_config=args.amt_config, amt_weights=args.amt_weights,
        )
        with redirect_stdout(sys.stderr):
            learned = LearnedMetrics(options, selected)
            for result in evaluate_pairs(rows[len(report.pairs):], selected, judge_client, learned, args.track,
                                         reference_box_cache=reference_box_cache,
                                         reference_annotations=report.reference_annotations):
                report.pairs.append(result)
                if args.judge_responses:
                    report.replay_offset = judge_client.offset
                if output:
                    report.save(output)
    return report


def main():
    parser = _make_parser()
    args = parser.parse_args()
    selected = tuple(dict.fromkeys(args.metrics))
    try:
        rows = read_manifest(args.manifest)
        _validate_options(parser, args, rows, selected)
        report = _run_evaluation(args, rows, selected)
    except (OSError, ImportError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    if not args.output:
        print(report.to_json(), end="")


if __name__ == "__main__":
    main()
