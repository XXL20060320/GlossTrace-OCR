from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TextIO

JSONL_SCHEMA = "glosstrace.page/1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pil_image_sha256(image: object) -> str:
    header = f"{image.mode}:{image.size[0]}x{image.size[1]}:".encode("ascii")
    return image_bytes_sha256(header + image.tobytes())


def normalize_model_fingerprint(
    model_arg: str | os.PathLike[str] | None,
    hub: str = "auto",
    resolved_source: str | os.PathLike[str] | None = None,
) -> str:
    candidate = (
        resolved_source
        if resolved_source is not None and str(resolved_source).strip()
        else model_arg
    )
    if candidate is not None and str(candidate).strip():
        text = str(candidate).strip()
        path = Path(text).expanduser()
        if path.exists():
            return str(path.resolve())
        return text

    env_dir = os.environ.get("GLOSSTRACE_MODEL_DIR", "").strip()
    if env_dir:
        path = Path(env_dir).expanduser()
        if path.exists():
            return str(path.resolve())
        return f"env_dir:{env_dir}"

    env_id = os.environ.get("GLOSSTRACE_MODEL_ID", "").strip()
    if env_id:
        return f"default:{hub}:id={env_id}"

    return f"default:{hub}"


def normalize_grounding_lora_fingerprint(
    grounding_lora: str | os.PathLike[str] | None,
) -> str:
    if grounding_lora is not None and str(grounding_lora).strip():
        text = str(grounding_lora).strip()
        path = Path(text).expanduser()
        if path.exists():
            return str(path.resolve())
        return text
    return "default"


# Backward-compatible alias
normalize_layout_model_fingerprint = normalize_grounding_lora_fingerprint


def page_status(stats: dict, error: str | None) -> str:
    if error is not None:
        return "error"
    if not stats.get("eos", True):
        return "truncated"
    return "rescued" if stats.get("rescued_non_eos") else "ok"


def build_page_record(
    *,
    source: str,
    sha256: str | None,
    backend: str,
    model: str,
    params: dict,
    text: str = "",
    diplomatic_text: str | None = None,
    simplified_text: str | None = None,
    native_lines: list[str] | None = None,
    stats: dict | None = None,
    chars: list[dict] | None = None,
    lines: list[dict] | None = None,
    layout: dict | None = None,
    error: str | None = None,
    extra: dict | None = None,
) -> dict:
    stats = {"eos": error is None, "rescued_non_eos": False, **(stats or {})}
    record = {
        **(extra or {}),
        "schema": JSONL_SCHEMA,
        "source": source,
        "sha256": sha256,
        "backend": backend,
        "model": model,
        "params": params,
        "text": text,
        "native_lines": native_lines or [],
        "stats": stats,
        "status": page_status(stats, error),
        "error": error,
    }
    if diplomatic_text is not None:
        record["diplomatic_text"] = diplomatic_text
    if simplified_text is not None:
        record["simplified_text"] = simplified_text
    if chars is not None:
        record["chars"] = chars
        align_target = diplomatic_text if diplomatic_text is not None else text
        record["chars_aligned"] = (
            "".join(c.get("char", c.get("ch", "")) for c in chars) == align_target
        )
    if lines is not None:
        record["lines"] = lines
    if layout is not None:
        record["layout"] = layout
    return record


def prepare_resume_jsonl(
    path: str | Path, expected_backend: str, expected_model: str, expected_params: dict
) -> set[tuple[str, str]]:
    path = Path(path)
    completed = set()
    if not path.exists():
        return completed
    discard = set()
    missing_newline = False
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            missing_newline = not line.endswith(b"\n")
            try:
                record = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if missing_newline and not stream.peek(1):
                    discard.add(number)
                    break
                raise ValueError(f"{path} 第 {number} 行 JSON 损坏") from exc
            if not isinstance(record, dict):
                if missing_newline and not stream.peek(1):
                    discard.add(number)
                    break
                raise ValueError(f"{path} 第 {number} 行 JSON 损坏")
            if (record.get("backend"), record.get("model"), record.get("params")) != (
                expected_backend,
                expected_model,
                expected_params,
            ):
                continue
            if record.get("status") == "error":
                discard.add(number)
            elif record.get("source") and record.get("sha256"):
                completed.add((record["source"], record["sha256"]))
    if discard or missing_newline:
        orig_mode = stat.S_IMODE(path.stat().st_mode)
        temp_path = None
        try:
            with (
                path.open("rb") as stream,
                tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp,
            ):
                temp_path = Path(tmp.name)
                for number, line in enumerate(stream, 1):
                    if number not in discard:
                        tmp.write(line if line.endswith(b"\n") else line + b"\n")
                tmp.flush()
                os.fsync(tmp.fileno())
            os.chmod(temp_path, orig_mode)
            os.replace(temp_path, path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    return completed


class JsonlPageWriter(AbstractContextManager):
    def __init__(
        self, path_or_stream: str | Path | TextIO, append: bool = False
    ) -> None:
        self.owned = isinstance(path_or_stream, (str, os.PathLike))
        if self.owned:
            path = Path(path_or_stream)
            path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            self.stream = path.open(mode, encoding="utf-8", newline="\n")
        else:
            self.stream = path_or_stream
        self.sync = self.owned and stat.S_ISREG(os.fstat(self.stream.fileno()).st_mode)

    def write_record(self, rec: dict) -> None:
        self.stream.write(
            json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self.stream.flush()
        if self.sync:
            os.fsync(self.stream.fileno())

    def __exit__(self, *args: object) -> None:
        if self.owned:
            self.stream.close()
