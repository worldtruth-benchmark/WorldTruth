"""Persist reference annotations across independent evaluation batches."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3


class ReferenceBoxCache:
    def __init__(self, path, judge_model, reasoning_effort):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.judge_model = judge_model
        self.reasoning_effort = reasoning_effort

    def get_or_create(self, video_path, sampling, annotate):
        digest = sha256()
        with video_path.open("rb") as video:
            while block := video.read(1024 * 1024):
                digest.update(block)
        video_hash = digest.hexdigest()
        protocol = json.dumps(sampling, sort_keys=True)
        key = (video_hash, sha256(protocol.encode("utf-8")).hexdigest())

        try:
            with closing(sqlite3.connect(self.path)) as database:
                database.execute(
                    "CREATE TABLE IF NOT EXISTS reference_boxes ("
                    "video_sha256 TEXT NOT NULL, protocol_sha256 TEXT NOT NULL, "
                    "annotation TEXT NOT NULL, PRIMARY KEY (video_sha256, protocol_sha256))"
                )
                query = "SELECT annotation FROM reference_boxes WHERE video_sha256 = ? AND protocol_sha256 = ?"
                row = database.execute(query, key).fetchone()
                if row is None:
                    targets, boxes = annotate()
                    annotation = json.dumps({
                        "judge_model": self.judge_model,
                        "reasoning_effort": self.reasoning_effort,
                        "targets": targets,
                        "boxes": boxes,
                    })
                    with database:
                        database.execute(
                            "INSERT OR IGNORE INTO reference_boxes VALUES (?, ?, ?)", (*key, annotation)
                        )
                    row = database.execute(query, key).fetchone()
        except sqlite3.Error as error:
            raise ValueError(f"Could not use reference box cache {self.path}: {error}") from error
        saved = json.loads(row[0])
        return saved["targets"], saved["boxes"]
