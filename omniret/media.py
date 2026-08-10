from __future__ import annotations

import os
import re
import sqlite3
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from datasets import load_dataset
from PIL import Image

from .config import OmniRetDataConfig

_MEDIA_ID_RE = re.compile(r"^m(\d+)$")
_SHARD_SIZE = 200_000
MODALITY_BITS = {"image": 1, "video": 2, "audio": 4}
_FOUND_BIT = 8
_LEGACY_SET_BIT = 16


def media_id_to_shard_row(media_id: str) -> tuple[str, int]:
    match = _MEDIA_ID_RE.match(str(media_id))
    if match is None:
        raise ValueError(f"Unsupported OmniRet media id: {media_id}")
    index = int(match.group(1))
    return f"media_shard_{index // _SHARD_SIZE:06d}", index % _SHARD_SIZE


def infer_task_modality(task_id: str | int) -> str:
    task = str(task_id)
    if task in {"9", "10"}:
        return "audio"
    if task in {"12", "13", "14"}:
        return "video"
    return "image"


def infer_task_modalities(task_id: str | int) -> tuple[str, str]:
    task = str(task_id)
    if task == "26":
        return "audio", "video"
    if task == "27":
        return "video", "audio"
    modality = infer_task_modality(task)
    return modality, modality


def resolve_indexed_media_path(path_value: str | Path, train_data_dir: str | Path) -> Path:
    path = Path(path_value)
    if path.exists():
        return path
    for index, part in enumerate(path.parts):
        if part.startswith("media_shard_"):
            return Path(train_data_dir).joinpath(*path.parts[index:])
    return path


class OmniRetMediaStore:
    def __init__(self, data_config: OmniRetDataConfig) -> None:
        self.data_config = data_config
        self._shards: dict[str, Any] = {}
        self._parquet_files: dict[str, tuple[pq.ParquetFile, list[int]]] = {}
        self._index_conn = (
            sqlite3.connect(f"file:{data_config.media_index_path}?mode=ro", uri=True)
            if data_config.media_index_path.exists()
            else None
        )

    def get(self, media_id: str | None) -> dict[str, Any] | None:
        if not media_id:
            return None
        if self._index_conn is not None:
            return self._get_indexed(media_id)
        shard_name, row_index = media_id_to_shard_row(media_id)
        if shard_name not in self._shards:
            self._shards[shard_name] = load_dataset(str(self.data_config.train_data_dir), shard_name, split="train")
        shard = self._shards[shard_name]
        if row_index >= len(shard):
            raise KeyError(f"Media id {media_id} maps past end of {shard_name}")
        return dict(shard[row_index])

    def _get_indexed(self, media_id: str) -> dict[str, Any]:
        assert self._index_conn is not None
        row = self._index_conn.execute(
            """
            select files.path, media.row_index
            from media join files on files.id = media.file_id
            where media.media_id = ?
            """,
            (media_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Media id {media_id} is not in {self.data_config.media_index_path}")
        path, row_index = row
        path = str(resolve_indexed_media_path(path, self.data_config.train_data_dir))
        return _decode_media_row(_read_parquet_row(self._parquet_files, path, row_index))


def _read_parquet_row(cache: dict[str, tuple[pq.ParquetFile, list[int]]], path: str, row_index: int) -> dict[str, Any]:
    if path not in cache:
        parquet_file = pq.ParquetFile(path)
        starts = []
        total = 0
        for index in range(parquet_file.metadata.num_row_groups):
            starts.append(total)
            total += parquet_file.metadata.row_group(index).num_rows
        cache[path] = (parquet_file, starts)
    parquet_file, starts = cache[path]
    row_group = bisect_right(starts, row_index) - 1
    if row_group < 0:
        raise IndexError(row_index)
    local_index = row_index - starts[row_group]
    table = parquet_file.read_row_group(row_group)
    return {name: table[name][local_index].as_py() for name in table.column_names}


def _decode_image(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    if value.get("bytes") is not None:
        return Image.open(BytesIO(value["bytes"])).convert("RGB")
    if value.get("path"):
        return Image.open(value["path"]).convert("RGB")
    return None


def _decode_audio(value: Any) -> Any:
    if value is None:
        return None
    data: bytes | None = None
    open_path: str | None = None
    if isinstance(value, bytes):
        data = value
    elif isinstance(value, dict):
        if value.get("bytes") is not None:
            data = value["bytes"]
        elif value.get("path"):
            open_path = value["path"]
    if data is None and open_path is None:
        return None
    try:
        if data is not None:
            result = np.load(BytesIO(data))
        else:
            result = np.load(open_path)  # type: ignore[arg-type]
        return result["log_mel"]
    except Exception:
        return None


def _decode_media_row(row: dict[str, Any]) -> dict[str, Any]:
    row["image"] = _decode_image(row.get("image"))
    row["video"] = [image for image in (_decode_image(item) for item in row.get("video") or []) if image is not None]
    row["audio"] = _decode_audio(row.get("audio"))
    return row


def _has_stored_file(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    data = value.get("bytes")
    if isinstance(data, (bytes, bytearray, memoryview)) and len(data) > 0:
        return True
    path = value.get("path")
    try:
        return bool(path) and Path(path).is_file() and Path(path).stat().st_size > 0
    except OSError:
        return False


def _has_modality(value: Any, modality: str) -> bool:
    if modality == "image":
        return _has_stored_file(value)
    if modality == "video":
        return isinstance(value, list) and bool(value) and all(_has_stored_file(frame) for frame in value)
    if modality == "audio":
        return (isinstance(value, (bytes, bytearray, memoryview)) and len(value) > 0) or _has_stored_file(value)
    return False


def _modality_mask(value: int | set[str]) -> int:
    if isinstance(value, int):
        return value
    return sum(MODALITY_BITS[modality] for modality in value)


def _mask_modalities(mask: int) -> tuple[str, ...]:
    return tuple(modality for modality, bit in MODALITY_BITS.items() if mask & bit)


def _audit_media_file(
    path_value: str, entries: list[tuple[int, str, int]]
) -> tuple[set[str], set[str], set[str]]:
    missing_files = set()
    out_of_range_rows = set()
    missing_modality_rows = set()
    path = Path(path_value)
    if not path.exists():
        return {str(path)}, out_of_range_rows, missing_modality_rows
    parquet_file = pq.ParquetFile(path)
    starts = []
    total = 0
    for group in range(parquet_file.metadata.num_row_groups):
        starts.append(total)
        total += parquet_file.metadata.row_group(group).num_rows
    available = set(parquet_file.schema_arrow.names)

    def valid_entries():
        for row_index, media_id, mask in entries:
            if not 0 <= row_index < total:
                out_of_range_rows.add(media_id)
                continue
            yield row_index, media_id, mask

    for group, group_entries_iter in groupby(
        valid_entries(), key=lambda entry: bisect_right(starts, entry[0]) - 1
    ):
        group_entries = list(group_entries_iter)
        columns = sorted(
            ({modality for _, _, mask in group_entries for modality in _mask_modalities(mask)} | {"media_id"})
            & available
        )
        table = parquet_file.read_row_group(group, columns=columns)
        for row_index, media_id, mask in group_entries:
            local_index = row_index - starts[group]
            if "media_id" not in available or str(table["media_id"][local_index].as_py()) != media_id:
                out_of_range_rows.add(media_id)
                continue
            for modality in _mask_modalities(mask):
                if modality not in available or not _has_modality(table[modality][local_index].as_py(), modality):
                    missing_modality_rows.add(f"{media_id}:{modality}")
    return missing_files, out_of_range_rows, missing_modality_rows


def audit_media_references(references: dict[str, int | set[str]], media_index_path: Path | str) -> dict[str, Any]:
    duplicate_index_ids = set()
    missing_files = set()
    out_of_range_rows = set()
    missing_modality_rows = set()
    workers = max(1, int(os.environ.get("OMNIRET_AUDIT_WORKERS", "4")))

    def merge(result: tuple[set[str], set[str], set[str]]) -> None:
        file_issues, row_issues, modality_issues = result
        missing_files.update(file_issues)
        out_of_range_rows.update(row_issues)
        missing_modality_rows.update(modality_issues)

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = deque()
            with sqlite3.connect(f"file:{Path(media_index_path)}?mode=ro", uri=True) as conn:
                current_path = None
                entries = []
                for media_id, path, row_index in conn.execute(
                    "select media.media_id, files.path, media.row_index "
                    "from media join files on files.id = media.file_id "
                    "order by media.file_id, media.row_index"
                ):
                    state = references.get(media_id)
                    if state is None:
                        continue
                    mask = _modality_mask(state)
                    if mask & _FOUND_BIT:
                        duplicate_index_ids.add(media_id)
                        continue
                    references[media_id] = mask | _FOUND_BIT | (_LEGACY_SET_BIT if not isinstance(state, int) else 0)
                    if current_path is not None and path != current_path:
                        pending.append(executor.submit(_audit_media_file, current_path, entries))
                        if len(pending) >= workers:
                            merge(pending.popleft().result())
                        entries = []
                    current_path = path
                    entries.append((int(row_index), media_id, mask))
                if current_path is not None:
                    pending.append(executor.submit(_audit_media_file, current_path, entries))
            while pending:
                merge(pending.popleft().result())

        report = {
            "referenced_media_ids": len(references),
            "missing_index_ids": sorted(
                media_id for media_id, state in references.items() if not (_modality_mask(state) & _FOUND_BIT)
            ),
            "duplicate_index_ids": sorted(duplicate_index_ids),
            "missing_files": sorted(missing_files),
            "out_of_range_rows": sorted(out_of_range_rows),
            "missing_modality_rows": sorted(missing_modality_rows),
        }
        report["training_ready"] = not any(report[key] for key in report if key != "referenced_media_ids")
        return report
    finally:
        for media_id, state in references.items():
            if isinstance(state, int) and state & _FOUND_BIT:
                mask = state & sum(MODALITY_BITS.values())
                references[media_id] = set(_mask_modalities(mask)) if state & _LEGACY_SET_BIT else mask


def _snapshot_dir(data_config: OmniRetDataConfig) -> Path:
    if data_config.train_data_dir.exists():
        return data_config.train_data_dir
    repo_dir = f"datasets--{data_config.train_repo.replace('/', '--')}"
    snapshots = sorted((data_config.hf_cache_dir / repo_dir / "snapshots").glob("*"))
    if not snapshots:
        raise FileNotFoundError(f"No cached dataset snapshot found under {data_config.hf_cache_dir / repo_dir}")
    return snapshots[-1]


def build_media_index(data_config: OmniRetDataConfig) -> Path:
    snapshot = _snapshot_dir(data_config)
    files = sorted(snapshot.glob("media_shard_*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No media shard parquet files found under {snapshot}")
    path = data_config.media_index_path
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()
    with sqlite3.connect(tmp_path) as conn:
        conn.execute("pragma journal_mode=off")
        conn.execute("pragma synchronous=off")
        conn.execute("create table files (id integer primary key, path text not null unique)")
        conn.execute("create table media (media_id text primary key, file_id integer not null, row_index integer not null)")
        batch = []
        for file_path in files:
            cursor = conn.execute("insert into files (path) values (?)", (str(file_path),))
            file_id = cursor.lastrowid
            parquet_file = pq.ParquetFile(file_path)
            offset = 0
            for row_group in range(parquet_file.metadata.num_row_groups):
                column = parquet_file.read_row_group(row_group, columns=["media_id"])["media_id"]
                batch.extend((media_id, file_id, offset + index) for index, media_id in enumerate(column.to_pylist()))
                offset += len(column)
                if len(batch) >= 100_000:
                    conn.executemany("insert or replace into media values (?, ?, ?)", batch)
                    batch.clear()
        if batch:
            conn.executemany("insert or replace into media values (?, ?, ?)", batch)
        conn.commit()
    tmp_path.replace(path)
    return path
