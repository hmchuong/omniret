from __future__ import annotations

import json
import random
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset

from .config import OmniRetDataConfig
from .media import MODALITY_BITS
from .media import audit_media_references
from .media import infer_task_modalities

TASK_INSTRUCTIONS: dict[str, str] = {
    "0": "Identify the news-related image in line with the described event.",
    "1": "Retrieve passages from Wikipedia that provide answers to the following question.",
    "2": "Find a news image that matches the provided caption.",
    "3": "Find a caption for the news in the given photo.",
    "4": "Find a day-to-day image that looks similar to the provided image.",
    "5": "Find the candidate matching the composed query.",
    "6": "Retrieve a Wikipedia paragraph that provides an answer to the given query about the image.",
    "7": "Find a fashion image that aligns with the reference image and style note.",
    "8": "Retrieve a Wikipedia image-description pair that provides evidence for the question of this image.",
    "9": "Find the text that best describes the given audio.",
    "10": "Find the audio that matches the given text.",
    "11": "Find the candidate matching the query.",
    "12": "Find the text that best describes the given video.",
    "13": "Find the video that best matches the given caption.",
    "14": "Find the video that matches the reference video and modification text.",
}

_MEDIA_LABELS = {"image": "Image:", "video": "Video:", "audio": "Audio:"}
_MEDIA_PLACEHOLDERS = {"image": "<image>", "video": "<video>", "audio": "<audio>"}
TASK_CONTENTS = {
    task: (frozenset(query), frozenset(candidate))
    for task, (query, candidate) in {
        "0": (("text",), ("image",)),
        "1": (("text",), ("text",)),
        "2": (("text",), ("image", "text")),
        "3": (("image",), ("text",)),
        "4": (("image",), ("image",)),
        "6": (("image", "text"), ("text",)),
        "7": (("image", "text"), ("image",)),
        "8": (("image", "text"), ("image", "text")),
        "9": (("audio",), ("text",)),
        "10": (("text",), ("audio",)),
        "12": (("video",), ("text",)),
        "13": (("text",), ("video",)),
        "14": (("video", "text"), ("video",)),
        "26": (("audio",), ("video",)),
        "27": (("video",), ("audio",)),
    }.items()
}


def normalize_media_id(value: Any) -> str | None:
    value = None if value is None else str(value)
    return None if not value or value == "m1" else value


def _content(text: Any, media_id: str | None, modality: str) -> frozenset[str]:
    values = set()
    if (_first_text(text) or "").strip():
        values.add("text")
    if media_id:
        values.add(modality)
    return frozenset(values)


def _validate_task_contents(
    task_id: str,
    row_id: str,
    query_text: Any,
    query_media_id: str | None,
    candidate_text: Any,
    candidate_media_id: str | None,
) -> None:
    if task_id not in TASK_CONTENTS:
        raise ValueError(f"unsupported task {task_id} in row {row_id}")
    query_modality, candidate_modality = infer_task_modalities(task_id)
    actual = (
        _content(query_text, query_media_id, query_modality),
        _content(candidate_text, candidate_media_id, candidate_modality),
    )
    for side, expected, found in zip(("query", "candidate"), TASK_CONTENTS[task_id], actual, strict=True):
        if found != expected:
            raise ValueError(
                f"task {task_id} row {row_id}: {side} expected {sorted(expected)}, got {sorted(found)}"
            )


def _first_text(value: Any) -> str | None:
    if isinstance(value, list):
        return next((str(x) for x in value if x is not None), None)
    return None if value is None else str(value)


def format_query_text(
    text: str,
    task_id: str,
    data_id: str | None = None,
    instruction_map: dict[tuple[str, str], str] | None = None,
) -> str:
    if text.startswith("Instruct: "):
        return _normalize_query_marker(text)
    instruction = None
    if instruction_map is not None and data_id is not None:
        instruction = instruction_map.get((str(task_id), str(data_id)))
    instruction = instruction or TASK_INSTRUCTIONS.get(str(task_id), TASK_INSTRUCTIONS["0"])
    return f"Instruct: {instruction}\nQuery:\n{text}"


def _normalize_query_marker(text: str) -> str:
    if "\nQuery:\n" in text:
        return text
    marker = "\nQuery: "
    if marker not in text:
        return text
    head, tail = text.split(marker, 1)
    return f"{head}\nQuery:\n{tail}"


def _split_query_prefix(text: str) -> tuple[str, str]:
    for marker in ("\nQuery:\n", "\nQuery: "):
        if marker in text:
            head, tail = text.split(marker, 1)
            return head + marker, tail
    return "", text


def _add_media_label(text: Any, modality: str, has_media: bool) -> str:
    raw = _first_text(text) or ""
    if not has_media:
        return raw
    prefix, body = _split_query_prefix(raw)
    body = body.strip()
    modality = str(modality)
    label = _MEDIA_LABELS.get(modality, "Image:")
    media_prefix = f"{label} {_MEDIA_PLACEHOLDERS.get(modality, '<image>')}"
    for existing_label in _MEDIA_LABELS.values():
        if not body.startswith(existing_label):
            continue
        rest = body[len(existing_label) :].strip()
        if rest.startswith(tuple(_MEDIA_PLACEHOLDERS.values())):
            return prefix + body
        if not rest:
            return prefix + media_prefix
        return prefix + f"{media_prefix}\n{body}"
    if not body:
        return prefix + media_prefix
    return prefix + f"{media_prefix}\n{body}"


def _semantic_media_body(text: Any) -> str:
    raw = _first_text(text) or ""
    _, body = _split_query_prefix(raw)
    body = body.strip()
    for label in _MEDIA_LABELS.values():
        if body.startswith(label):
            body = body[len(label) :].strip()
            break
    for placeholder in _MEDIA_PLACEHOLDERS.values():
        if body.startswith(placeholder):
            body = body[len(placeholder) :].strip()
            break
    return body


def _placeholder_media_id(text: Any) -> str | None:
    text = _first_text(text)
    if text is None:
        return None
    _, text = _split_query_prefix(text)
    text = text.strip()
    for prefix in ("media ", "candidate "):
        if text.startswith(prefix):
            media_id = text.removeprefix(prefix).split(maxsplit=1)[0]
            if len(media_id) > 1 and media_id[0] == "m" and media_id[1:].isdigit():
                return normalize_media_id(media_id)
    return None


def _strip_media_placeholder(text: Any) -> Any:
    """Remove a leading ``media m<id>`` / ``candidate m<id>`` media pointer from the
    query segment, keeping the instruction prefix and any real trailing text.

    The manifest encodes a media side as literal text (e.g. ``"candidate m461141"`` or
    ``"...\\nQuery: media m0"``). That pointer carries no semantics but is fed through
    the frozen text encoder as near-constant noise, which biases media-side embeddings
    toward each other. The reference feeds a dedicated media token in-place instead, so
    we strip the pointer and rely on inserted media embeddings for the signal. Real
    text candidates (Wikipedia passages) do not match the pattern and are untouched.
    """
    raw = _first_text(text)
    if raw is None:
        return text
    prefix_part, query_part = _split_query_prefix(raw)
    stripped = query_part.strip()
    for token in ("media ", "candidate "):
        if stripped.startswith(token):
            rest = stripped.removeprefix(token)
            parts = rest.split(maxsplit=1)
            if parts and len(parts[0]) > 1 and parts[0][0] == "m" and parts[0][1:].isdigit():
                remainder = parts[1] if len(parts) > 1 else ""
                return prefix_part + remainder
    return text


def normalize_candidate_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("did") or row.get("id") or row.get("media_id"),
        "text": _first_text(row.get("text") or row.get("caption") or row.get("tgt_caption")),
        "media_id": normalize_media_id(
            row.get("media_id") or row.get("audio_id") or row.get("video_id") or row.get("image_id")
        ),
        "audio": row.get("audio"),
        "image": row.get("image"),
        "video": row.get("video"),
    }


def normalize_acm_query_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("sample_id") or row.get("id"),
        "target_id": row.get("tgt_audio_id") or row.get("tgt_id") or row.get("target_id"),
        "text": _first_text(row.get("modified_text") or row.get("text")),
        "audio_id": row.get("src_audio_id") or row.get("audio_id"),
        "image_id": row.get("image_id"),
        "video_id": row.get("video_id"),
    }


@dataclass
class RetrievalPairDataset:
    pairs: Sequence[dict[str, Any]]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.pairs[index]

    @property
    def task_ids(self) -> list[str]:
        return [str(row.get("task_id", "0")) for row in self.pairs]

    @property
    def data_ids(self) -> list[str]:
        ids = []
        for row in self.pairs:
            data_id = row.get("data_id")
            if data_id is None:
                data_id = str(row.get("id", "0")).split(":", 1)[0]
            ids.append(str(data_id))
        return ids

    @property
    def task_data_ids(self) -> list[str]:
        return [f"{task_id}_{data_id}" for task_id, data_id in zip(self.task_ids, self.data_ids, strict=True)]


def load_hf_dataset(repo: str, config: str, split: str, data_config: OmniRetDataConfig):
    if repo == data_config.train_repo:
        return load_dataset(str(data_config.train_data_dir), config, split=split)
    return load_dataset(repo, config, split=split, cache_dir=str(data_config.hf_cache_dir))


def load_instruction_map(data_config: OmniRetDataConfig) -> dict[tuple[str, str], str]:
    rows = load_hf_dataset(data_config.train_repo, "instructions", "train", data_config)
    instructions = {}
    for row in rows:
        if "prompts" not in row:
            continue
        prompts = json.loads(row["prompts"])
        instructions[(str(row["task_id"]), str(row["dataset_id"]))] = prompts.get("prompt_1") or next(
            value for key, value in prompts.items() if key.startswith("prompt_")
        )
    return instructions


def load_omniret_text_pairs(
    data_config: OmniRetDataConfig,
    train_samples: int,
    include_task_ids: Sequence[str] = (),
    exclude_task_ids: Sequence[str] = (),
    data_seed: int = 12345,
) -> RetrievalPairDataset:
    instruction_map = load_instruction_map(data_config)
    if train_samples <= 0 and data_config.pair_manifest_path.exists():
        candidate_index_path = data_config.candidate_index_path if data_config.candidate_index_path.exists() else None
        return load_pair_manifest(
            data_config.pair_manifest_path,
            include_task_ids,
            exclude_task_ids,
            instruction_map,
            candidate_index_path=candidate_index_path,
        )
    query_split = "train" if train_samples <= 0 else f"train[:{train_samples}]"
    queries = load_hf_dataset(data_config.train_repo, "queries", query_split, data_config)
    candidate_index = CandidateIndex(data_config.candidate_index_path) if data_config.candidate_index_path.exists() else None
    candidate_by_id = {} if candidate_index is not None else _candidate_lookup(data_config, None)
    rng = random.Random(data_seed)
    try:
        pairs = _pairs_from_rows(
            queries,
            candidate_by_id,
            candidate_index=candidate_index,
            include_task_ids=include_task_ids,
            exclude_task_ids=exclude_task_ids,
            instruction_map=instruction_map,
            rng=rng,
        )
    finally:
        if candidate_index is not None:
            candidate_index.close()
    return RetrievalPairDataset(pairs)


def load_pair_manifest(
    path: Path | str,
    include_task_ids: Sequence[str] = (),
    exclude_task_ids: Sequence[str] = (),
    instruction_map: dict[tuple[str, str], str] | None = None,
    candidate_index_path: Path | str | None = None,
) -> RetrievalPairDataset:
    include = set(map(str, include_task_ids))
    exclude = set(map(str, exclude_task_ids))
    rows = []
    missing_candidate_media_ids = set()
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            task_id = str(row.get("task_id", "0"))
            if include and task_id not in include:
                continue
            if exclude and task_id in exclude:
                continue
            rows.append(row)
            if task_id not in TASK_CONTENTS or "text" not in TASK_CONTENTS[task_id][1]:
                continue
            media_id = normalize_media_id(row.get("candidate_media_id")) or _placeholder_media_id(
                row.get("candidate_text")
            )
            if media_id and not _semantic_media_body(_strip_media_placeholder(row.get("candidate_text"))):
                missing_candidate_media_ids.add(str(media_id))

    candidate_media_texts = {}
    if missing_candidate_media_ids and candidate_index_path is not None and Path(candidate_index_path).exists():
        with CandidateIndex(candidate_index_path) as index:
            candidate_media_texts = index.get_texts_by_media_ids(missing_candidate_media_ids)

    pairs = []
    for row in rows:
        task_id = str(row.get("task_id", "0"))
        row["query_media_id"] = normalize_media_id(row.get("query_media_id")) or _placeholder_media_id(
            row.get("query_text")
        )
        row["candidate_media_id"] = normalize_media_id(row.get("candidate_media_id")) or _placeholder_media_id(
            row.get("candidate_text")
        )
        row["query_modality"], row["candidate_modality"] = infer_task_modalities(task_id)
        row["query_text"] = _strip_media_placeholder(row.get("query_text", ""))
        row["candidate_text"] = _strip_media_placeholder(row.get("candidate_text", ""))
        if row["candidate_media_id"] and not _semantic_media_body(row["candidate_text"]):
            row["candidate_text"] = candidate_media_texts.get(str(row["candidate_media_id"]), row["candidate_text"])
        _validate_task_contents(
            task_id,
            str(row.get("id", "0:0")),
            _semantic_media_body(row["query_text"]),
            row["query_media_id"],
            _semantic_media_body(row["candidate_text"]),
            row["candidate_media_id"],
        )
        row["query_text"] = _add_media_label(row.get("query_text", ""), row["query_modality"], bool(row["query_media_id"]))
        row["candidate_text"] = _add_media_label(
            row.get("candidate_text", ""), row["candidate_modality"], bool(row["candidate_media_id"])
        )
        row["query_text"] = format_query_text(row.get("query_text", ""), task_id, row.get("data_id"), instruction_map)
        pairs.append(row)
    return RetrievalPairDataset(pairs)


def _candidate_lookup(data_config: OmniRetDataConfig, sample_size: int | None) -> dict[str, dict[str, Any]]:
    split = "train" if sample_size is None else f"train[:{sample_size}]"
    candidates = load_hf_dataset(data_config.train_repo, "candidates", split, data_config)
    return {row["did"]: normalize_candidate_row(row) for row in candidates}


def _pairs_from_rows(
    queries,
    candidate_by_id: dict[str, dict[str, Any]],
    candidate_index: "CandidateIndex | None" = None,
    include_task_ids: Sequence[str] = (),
    exclude_task_ids: Sequence[str] = (),
    instruction_map: dict[tuple[str, str], str] | None = None,
    rng: random.Random | None = None,
) -> list[dict[str, str]]:
    pairs = []
    include = set(map(str, include_task_ids))
    exclude = set(map(str, exclude_task_ids))
    for row in queries:
        task_id = str(row.get("task_id", "0"))
        if include and task_id not in include:
            continue
        if exclude and task_id in exclude:
            continue
        candidate_ids = sorted(row.get("candidates") or [])
        candidate_id = None
        indexed = {}
        if candidate_index is not None:
            indexed = candidate_index.get_many([cid for cid in candidate_ids if cid not in candidate_by_id])
        available = [cid for cid in candidate_ids if cid in candidate_by_id or cid in indexed]
        if available:
            candidate_id = available[0] if len(available) == 1 or rng is None else rng.choice(available)
        if candidate_id is None:
            continue
        data_id = str(row.get("id", "0:0")).split(":", 1)[0]
        query_media_id = normalize_media_id(row.get("media_id"))
        query_text = _first_text(row.get("text")) or ""
        candidate = candidate_by_id.get(candidate_id) or indexed.get(candidate_id, {})
        candidate_media_id = normalize_media_id(candidate.get("media_id"))
        candidate_text = _first_text(candidate.get("text")) or ""
        query_modality, candidate_modality = infer_task_modalities(task_id)
        _validate_task_contents(
            task_id,
            str(row.get("id", "0:0")),
            query_text,
            query_media_id,
            candidate_text,
            candidate_media_id,
        )
        query_text = _add_media_label(query_text, query_modality, bool(query_media_id))
        candidate_text = _add_media_label(candidate_text, candidate_modality, bool(candidate_media_id))
        pairs.append(
            {
                "id": row.get("id", "0:0"),
                "task_id": task_id,
                "data_id": data_id,
                "query_text": format_query_text(query_text, task_id, data_id, instruction_map),
                "candidate_text": candidate_text,
                "candidate_id": candidate_id,
                "query_media_id": query_media_id,
                "candidate_media_id": candidate_media_id,
                "query_modality": query_modality,
                "candidate_modality": candidate_modality,
            }
        )
    return pairs


class CandidateIndex:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CandidateIndex":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def get_many(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        found = {}
        ids = list(dict.fromkeys(ids))
        for start in range(0, len(ids), 900):
            chunk = ids[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"select did, text, media_id from candidates where did in ({placeholders})",
                chunk,
            )
            found.update(
                {
                    did: {"id": did, "text": text, "media_id": normalize_media_id(media_id)}
                    for did, text, media_id in rows
                }
            )
        return found

    def get_texts_by_media_ids(self, media_ids: set[str]) -> dict[str, str]:
        if not media_ids:
            return {}
        media_ids = set(map(str, media_ids))
        rows = self.conn.execute("select text, media_id from candidates where media_id is not null and text is not null")
        found = {}
        ambiguous = set()
        for text, media_id in rows:
            media_id = normalize_media_id(media_id)
            if media_id is None:
                continue
            if media_id not in media_ids or not text:
                continue
            if media_id in found and found[media_id] != text:
                ambiguous.add(media_id)
                found.pop(media_id, None)
            elif media_id not in ambiguous:
                found[media_id] = text
        return found


def write_candidate_index(rows: Sequence[dict[str, Any]], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("drop table if exists candidates")
        conn.execute("create table candidates (did text primary key, text text, media_id text)")
        conn.executemany(
            "insert or replace into candidates (did, text, media_id) values (?, ?, ?)",
            (
                (
                    item["id"],
                    item.get("text"),
                    item.get("media_id"),
                )
                for item in (normalize_candidate_row(row) for row in rows)
            ),
        )
        conn.commit()


def build_candidate_index(data_config: OmniRetDataConfig, limit: int | None = None) -> Path:
    split = "train" if limit is None else f"train[:{limit}]"
    rows = load_hf_dataset(data_config.train_repo, "candidates", split, data_config)
    write_candidate_index(rows, data_config.candidate_index_path)
    return data_config.candidate_index_path


def build_pair_manifest(
    data_config: OmniRetDataConfig,
    limit: int | None = None,
    data_seed: int = 12345,
    audit_report: dict[str, Any] | None = None,
) -> Path:
    split = "train" if limit is None else f"train[:{limit}]"
    queries = load_hf_dataset(data_config.train_repo, "queries", split, data_config)
    instruction_map = load_instruction_map(data_config)
    rng = random.Random(data_seed)
    path = data_config.pair_manifest_path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.unlink(missing_ok=True)
    media_references: dict[str, int] = {}
    try:
        with CandidateIndex(data_config.candidate_index_path) as candidate_index, tmp_path.open(
            "w", encoding="utf-8"
        ) as handle:
            batch = []

            def write_batch() -> None:
                candidate_ids = [
                    str(candidate_id) for row in batch for candidate_id in row.get("candidates") or []
                ]
                indexed = candidate_index.get_many(candidate_ids)
                missing = sorted(set(candidate_ids) - set(indexed))
                if missing:
                    raise ValueError(f"candidate ids missing from candidate index: {missing[:20]}")
                pairs = _pairs_from_rows(batch, indexed, instruction_map=instruction_map, rng=rng)
                if len(pairs) != len(batch):
                    raise ValueError("query rows missing candidate references")
                for pair in pairs:
                    handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    for side in ("query", "candidate"):
                        media_id = pair.get(f"{side}_media_id")
                        if media_id:
                            modality = str(pair[f"{side}_modality"])
                            media_references[media_id] = media_references.get(media_id, 0) | MODALITY_BITS[modality]

            for row in queries:
                batch.append(row)
                if len(batch) == 10_000:
                    write_batch()
                    batch.clear()
            if batch:
                write_batch()
        audit = audit_media_references(media_references, data_config.media_index_path)
        if audit_report is not None:
            audit_report.clear()
            audit_report.update(audit)
        if audit.get("missing_index_ids"):
            raise ValueError(f"media ids missing from media index: {audit['missing_index_ids'][:20]}")
        if audit.get("duplicate_index_ids"):
            raise ValueError(f"media ids duplicated in media index: {audit['duplicate_index_ids'][:20]}")
        fatal = {
            key: audit.get(key, [])
            for key in ("out_of_range_rows", "missing_modality_rows")
            if audit.get(key)
        }
        if fatal:
            raise ValueError(f"media audit failed: {fatal}")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path
