"""Shared judge clients for live Codex requests and local response replay."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw


DISPLAY_SIZE = (320, 240)
DEFAULT_JUDGE_MODEL = "gpt-6.2-sol"
DEFAULT_REASONING_EFFORT = "low"
PANELS_PER_SHEET = 8


def object_schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def response_fields(result, schema):
    required = schema["required"]
    if not isinstance(result, dict) or set(result) != set(required):
        raise ValueError(f"Expected judge response fields: {', '.join(required)}")
    return result


class CodexJudge:
    """Send labeled image sheets and return the judge's structured response."""

    def __init__(self, model=DEFAULT_JUDGE_MODEL, reasoning_effort=DEFAULT_REASONING_EFFORT):
        self.model = model
        self.reasoning_effort = reasoning_effort

    def __call__(self, instruction, evidence, schema):
        with TemporaryDirectory(prefix="worldtruth-judge-") as directory:
            workspace = Path(directory)
            schema_path = workspace / "schema.json"
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            result_path = workspace / "output.json"
            command = [
                "codex", "--ask-for-approval", "never", "exec", "--sandbox", "read-only",
                "--ephemeral", "--skip-git-repo-check", "--disable", "shell_tool",
                "--disable", "view_image", "--model", self.model,
                "-c", f"model_reasoning_effort={json.dumps(self.reasoning_effort)}",
                "--output-schema", str(schema_path), "--output-last-message", str(result_path),
            ]
            width, height = DISPLAY_SIZE
            caption_height = 22
            row_height = height + caption_height
            for page, start in enumerate(range(0, len(evidence), PANELS_PER_SHEET)):
                images = evidence[start:start + PANELS_PER_SHEET]
                columns, rows = min(2, len(images)), (len(images) + 1) // 2
                canvas = Image.new("RGB", (width * columns, row_height * rows), "white")
                draw = ImageDraw.Draw(canvas)
                for index, (label, image) in enumerate(images):
                    x, y = (index % 2) * width, (index // 2) * row_height
                    draw.text((x + 5, y + 4), label, fill="black")
                    canvas.paste(image, (x, y + caption_height))
                sheet_path = workspace / f"evidence-{page}.png"
                canvas.save(sheet_path)
                command.extend(["--image", str(sheet_path)])
            subprocess.run(command + ["-"], input=instruction, text=True, check=True,
                           stdout=subprocess.DEVNULL, cwd=workspace, timeout=900)
            return response_fields(json.loads(result_path.read_text(encoding="utf-8")), schema)


class ReplayJudge:
    """Play back test responses in the order the judge is called."""

    def __init__(self, path, offset=0):
        self.responses = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(self.responses, list) or not 0 <= offset <= len(self.responses):
            raise ValueError("Invalid judge replay file or checkpoint offset")
        self.offset = offset

    def __call__(self, instruction, evidence, schema):
        if self.offset == len(self.responses):
            raise ValueError("The judge replay file ran out of responses")
        result = response_fields(self.responses[self.offset], schema)
        self.offset += 1
        return result


def display(frames, tags):
    return [(tag, Image.fromarray(frame).resize(DISPLAY_SIZE, Image.Resampling.BILINEAR))
            for frame, tag in zip(frames, tags, strict=True)]
