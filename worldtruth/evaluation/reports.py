"""Aggregate metric results and save JSON reports independently of the CLI."""

import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

ANOMALY_METRICS = ("VAM", "WPA", "VSD", "OPA")


def _validate_saved_metrics(pair):
    """Check the judge and scalar contracts before skipping a completed row."""
    for name, value in pair["metrics"].items():
        if name == "FEP":
            valid = value in ("match", "different", "unknown")
        elif name in ANOMALY_METRICS:
            valid = (
                isinstance(value, dict)
                and all(type(value.get(key)) is int and value[key] >= 0
                        for key in ("count", "valid", "unknown"))
                and value["count"] <= value["valid"]
            )
        else:
            valid = type(value) is int or (type(value) is float and math.isfinite(value))
        if not valid:
            raise ValueError(f"Invalid saved {name} metric for pair {pair['id']}")


def aggregate(results, selected):
    """Sum anomaly counts, compute valid-pair FEP, and average other scores."""
    summary = {}
    for metric_name in selected:
        values = [result["metrics"][metric_name] for result in results]
        if metric_name in ANOMALY_METRICS:
            summary[metric_name] = {
                field: sum(value[field] for value in values) for field in ("count", "valid", "unknown")
            }
        elif metric_name == "FEP":
            matched = values.count("match")
            unknown = values.count("unknown")
            valid = len(values) - unknown
            summary[metric_name] = {
                "percent": 100 * matched / valid if valid else None,
                "match": matched,
                "valid": valid,
                "unknown": unknown,
            }
        else:
            summary[metric_name] = mean(values)
    return summary


class EvaluationReport:
    """Serialize completed pairs and their summaries, even during an interrupted batch."""

    def __init__(self, selected, total, *, track, judge, reasoning_effort):
        self.selected = selected
        self.total = total
        self.track = track
        self.judge = judge
        self.reasoning_effort = reasoning_effort
        self.pairs = []
        self.reference_annotations = {}
        self.replay_offset = 0
        self.signature = None
        self.reference_ids = {}

    def resume(self, path, signature, rows):
        """Load a matching report and restore the state of its completed prefix."""
        self.signature = signature
        self.reference_ids = {row["reference"]: row["id"] for row in reversed(rows)}
        if not path.exists():
            return
        saved = json.loads(path.read_text(encoding="utf-8"))
        state = saved.get("checkpoint") if isinstance(saved, dict) else None
        if not isinstance(state, dict) or state.get("signature") != signature:
            raise ValueError("Existing report does not match this evaluation. Use a new --output path.")
        pairs = saved.get("pairs")
        if not isinstance(pairs, list) or len(pairs) > min(self.total, len(rows)):
            raise ValueError("Invalid saved evaluation results")
        for pair, row in zip(pairs, rows):
            if (not isinstance(pair, dict) or pair.get("id") != row["id"]
                    or pair.get("model") != row.get("model") or not isinstance(pair.get("metrics"), dict)
                    or set(pair["metrics"]) != set(self.selected)):
                raise ValueError("Saved evaluation results do not match the completed input rows")
            _validate_saved_metrics(pair)
        annotations = state.get("reference_annotations", {})
        offset = state.get("replay_offset", 0)
        completed = {self.reference_ids[row["reference"]]: row["reference"] for row in rows[:len(pairs)]}
        if (type(offset) is not int or offset < 0 or not isinstance(annotations, dict)
                or not annotations.keys() <= completed.keys()):
            raise ValueError("Invalid saved evaluation checkpoint")
        self.pairs = pairs
        self.replay_offset = offset
        self.reference_annotations = {completed[key]: boxes for key, boxes in annotations.items()}

    def to_json(self):
        output = {
            "track": self.track,
            "judge": self.judge,
            "reasoning_effort": self.reasoning_effort,
            "complete": len(self.pairs) == self.total,
            "total_pairs": self.total,
            "pairs": self.pairs,
        }
        if self.pairs and "model" in self.pairs[0]:
            by_model = {}
            for result in self.pairs:
                by_model.setdefault(result["model"], []).append(result)
            output["summary_by_model"] = {
                model: aggregate(group, self.selected) for model, group in by_model.items()
            }
        elif self.pairs:
            output["summary"] = aggregate(self.pairs, self.selected)
        if self.signature is not None:
            checkpoint = {"signature": self.signature, "replay_offset": self.replay_offset}
            if not output["complete"] and self.reference_annotations:
                checkpoint["reference_annotations"] = {
                    self.reference_ids[path]: boxes for path, boxes in self.reference_annotations.items()
                }
            output["checkpoint"] = checkpoint
        return json.dumps(output, indent=2, allow_nan=False) + "\n"

    def save(self, path):
        """Replace the report atomically after serialization succeeds."""
        content = self.to_json()
        with TemporaryDirectory(prefix=".worldtruth-report-", dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(path)
