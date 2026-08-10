import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor as StdlibThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _write_media_index(path, entries):
    with sqlite3.connect(path) as conn:
        conn.execute("create table files (id integer primary key, path text not null unique)")
        conn.execute("create table media (media_id text primary key, file_id integer not null, row_index integer not null)")
        for file_id, (file_path, rows) in enumerate(entries, start=1):
            conn.execute("insert into files values (?, ?)", (file_id, str(file_path)))
            conn.executemany("insert into media values (?, ?, ?)", ((media_id, file_id, row) for media_id, row in rows))


def _media_schema(pa):
    payload = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    return pa.schema(
        [
            ("media_id", pa.string()),
            ("image", payload),
            ("video", pa.list_(payload)),
            ("audio", payload),
        ]
    )


def _audit_fixture(tmp_path, count):
    import pyarrow as pa
    import pyarrow.parquet as pq

    entries = []
    references = {}
    paths = []
    for index in range(count):
        media_id = f"m{index}"
        path = tmp_path / f"{media_id}.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [{"media_id": media_id, "image": {"bytes": b"image", "path": None}, "video": [], "audio": None}],
                schema=_media_schema(pa),
            ),
            path,
        )
        entries.append((path, [(media_id, 0)]))
        references[media_id] = {"image"}
        paths.append(path)
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, entries)
    return index_path, references, paths


def test_media_id_to_shard_row_uses_omniret_200k_shards():
    from omniret.media import media_id_to_shard_row

    assert media_id_to_shard_row("m461141") == ("media_shard_000002", 61141)
    assert media_id_to_shard_row("m0") == ("media_shard_000000", 0)


def test_media_id_to_shard_row_rejects_unknown_format():
    from omniret.media import media_id_to_shard_row

    with pytest.raises(ValueError, match="media id"):
        media_id_to_shard_row("audio-1")


def test_infer_task_modality_groups_paper_tasks():
    from omniret.media import infer_task_modality

    assert infer_task_modality("0") == "image"
    assert infer_task_modality("9") == "audio"
    assert infer_task_modality("14") == "video"


def test_media_store_reads_indexed_snapshot_parquet_rows(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from omniret.config import OmniRetDataConfig
    from omniret.media import OmniRetMediaStore
    from omniret.media import build_media_index

    image = Image.new("RGB", (1, 1), (255, 0, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    shard = (
        tmp_path
        / "cache"
        / "datasets--chuonghm--OmniRet-train"
        / "snapshots"
        / "rev"
        / "media_shard_000000"
    )
    shard.mkdir(parents=True)
    schema = pa.schema(
        [
            ("media_id", pa.string()),
            ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            ("video", pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
            ("audio", pa.binary()),
            ("has_audio", pa.bool_()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"media_id": "m2", "image": {"bytes": image_bytes, "path": None}, "video": [], "audio": None, "has_audio": False},
                {"media_id": "m0", "image": {"bytes": image_bytes, "path": None}, "video": [], "audio": None, "has_audio": False},
            ],
            schema=schema,
        ),
        shard / "train-00000-of-00001.parquet",
        row_group_size=1,
    )

    data_config = OmniRetDataConfig(
        train_data_dir=tmp_path / "missing-train-data",
        hf_cache_dir=tmp_path / "cache",
        media_index_path=tmp_path / "media_index.sqlite",
    )
    build_media_index(data_config)

    row = OmniRetMediaStore(data_config).get("m0")

    assert row["media_id"] == "m0"
    assert row["image"].size == (1, 1)


def test_build_media_index_reads_local_dataset_dir(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.config import OmniRetDataConfig
    from omniret.media import build_media_index

    shard = tmp_path / "OmniRet-train-data" / "media_shard_000000"
    shard.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"media_id": "m0"}]), shard / "train-00000-of-00001.parquet")
    data_config = OmniRetDataConfig(train_data_dir=tmp_path / "OmniRet-train-data", media_index_path=tmp_path / "media.sqlite")

    build_media_index(data_config)

    assert data_config.media_index_path.exists()


def test_media_store_remaps_index_path_to_download_root(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.config import OmniRetDataConfig
    from omniret.media import OmniRetMediaStore

    train_root = tmp_path / "portable" / "OmniRet-train-data"
    shard = train_root / "media_shard_000000" / "train-00000.parquet"
    shard.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"media_id": "m0"}]), shard)
    indexed_elsewhere = tmp_path / "publisher" / "media_shard_000000" / shard.name
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(indexed_elsewhere, [("m0", 0)])])

    config = OmniRetDataConfig(train_data_dir=train_root, media_index_path=index_path)

    assert OmniRetMediaStore(config).get("m0")["media_id"] == "m0"


def test_audit_media_references_accepts_valid_image_video_and_audio(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    parquet_path = tmp_path / "media.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"media_id": "m0", "image": {"bytes": b"image", "path": None}, "video": [], "audio": None},
                {
                    "media_id": "m2",
                    "image": None,
                    "video": [{"bytes": b"frame", "path": None}],
                    "audio": None,
                },
                {"media_id": "m3", "image": None, "video": [], "audio": {"bytes": b"audio", "path": None}},
            ],
            schema=_media_schema(pa),
        ),
        parquet_path,
        row_group_size=1,
    )
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(parquet_path, [("m0", 0), ("m2", 1), ("m3", 2)])])

    report = audit_media_references(
        {"m0": {"image"}, "m2": {"video"}, "m3": {"audio"}},
        index_path,
    )

    assert report == {
        "referenced_media_ids": 3,
        "missing_index_ids": [],
        "duplicate_index_ids": [],
        "missing_files": [],
        "out_of_range_rows": [],
        "missing_modality_rows": [],
        "training_ready": True,
    }


def test_audit_media_references_accepts_compact_modality_masks_without_mutating_them(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    parquet_path = tmp_path / "media.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"media_id": "m0", "image": {"bytes": b"image", "path": None}, "video": [], "audio": None}],
            schema=_media_schema(pa),
        ),
        parquet_path,
    )
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(parquet_path, [("m0", 0)])])
    references = {"m0": 1, "missing": 4}

    report = audit_media_references(references, index_path)

    assert references == {"m0": 1, "missing": 4}
    assert report["missing_index_ids"] == ["missing"]
    assert report["missing_modality_rows"] == []


def test_audit_media_references_reports_missing_file_and_out_of_range_row(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    parquet_path = tmp_path / "media.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"media_id": "m0", "image": {"bytes": b"image", "path": None}, "video": [], "audio": None}],
            schema=_media_schema(pa),
        ),
        parquet_path,
    )
    missing_path = tmp_path / "missing.parquet"
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(parquet_path, [("m0", 8)]), (missing_path, [("m2", 0)])])

    report = audit_media_references({"m0": {"image"}, "m2": {"video"}, "m9": {"audio"}}, index_path)

    assert report["missing_index_ids"] == ["m9"]
    assert report["missing_files"] == [str(missing_path)]
    assert report["out_of_range_rows"] == ["m0"]
    assert report["training_ready"] is False


def test_audit_media_references_checks_every_row_group_and_missing_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    parquet_path = tmp_path / "media.parquet"
    payload = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"media_id": "m0", "image": {"bytes": b"image", "path": None}, "video": []},
                {"media_id": "m2", "image": {"bytes": b"", "path": None}, "video": []},
            ],
            schema=pa.schema([("media_id", pa.string()), ("image", payload), ("video", pa.list_(payload))]),
        ),
        parquet_path,
        row_group_size=1,
    )
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(parquet_path, [("m0", 0), ("m2", 1)])])

    report = audit_media_references({"m0": {"image", "audio"}, "m2": {"image", "video"}}, index_path)

    assert report["missing_modality_rows"] == ["m0:audio", "m2:image", "m2:video"]
    assert report["training_ready"] is False


def test_audit_media_references_requires_existing_nonempty_media_paths(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    missing_media = tmp_path / "missing.bin"
    empty_media = tmp_path / "empty.bin"
    empty_media.touch()
    parquet_path = tmp_path / "media.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "media_id": "m0",
                    "image": {"bytes": None, "path": str(missing_media)},
                    "video": [{"bytes": None, "path": str(empty_media)}],
                    "audio": {"bytes": None, "path": str(missing_media)},
                }
            ],
            schema=_media_schema(pa),
        ),
        parquet_path,
    )
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(parquet_path, [("m0", 0)])])

    report = audit_media_references({"m0": {"image", "video", "audio"}}, index_path)

    assert report["missing_modality_rows"] == ["m0:audio", "m0:image", "m0:video"]


def test_audit_media_references_rejects_video_with_any_unusable_frame(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    parquet_path = tmp_path / "media.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "media_id": "m0",
                    "image": None,
                    "video": [
                        {"bytes": b"frame", "path": None},
                        {"bytes": b"", "path": None},
                    ],
                    "audio": None,
                }
            ],
            schema=_media_schema(pa),
        ),
        parquet_path,
    )
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(parquet_path, [("m0", 0)])])

    report = audit_media_references({"m0": {"video"}}, index_path)

    assert report["missing_modality_rows"] == ["m0:video"]


def test_audit_media_references_reports_index_rows_pointing_at_another_media_id(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    parquet_path = tmp_path / "media.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"media_id": "m0", "image": {"bytes": b"image", "path": None}, "video": [], "audio": None},
                {"media_id": "m2", "image": {"bytes": b"image", "path": None}, "video": [], "audio": None},
            ],
            schema=_media_schema(pa),
        ),
        parquet_path,
    )
    index_path = tmp_path / "media.sqlite"
    _write_media_index(index_path, [(parquet_path, [("m0", 1)])])

    report = audit_media_references({"m0": {"image"}}, index_path)

    assert report["out_of_range_rows"] == ["m0"]
    assert report["training_ready"] is False


def test_audit_media_references_reports_duplicate_index_ids(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from omniret.media import audit_media_references

    parquet_path = tmp_path / "media.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"media_id": "m0", "image": {"bytes": b"image", "path": None}, "video": [], "audio": None}],
            schema=_media_schema(pa),
        ),
        parquet_path,
    )
    index_path = tmp_path / "media.sqlite"
    with sqlite3.connect(index_path) as conn:
        conn.execute("create table files (id integer primary key, path text not null unique)")
        conn.execute("create table media (media_id text, file_id integer not null, row_index integer not null)")
        conn.execute("insert into files values (1, ?)", (str(parquet_path),))
        conn.executemany("insert into media values ('m0', 1, 0)", [(), ()])

    report = audit_media_references({"m0": {"image"}}, index_path)

    assert report["duplicate_index_ids"] == ["m0"]
    assert report["training_ready"] is False


def test_audit_media_references_audits_files_in_parallel(monkeypatch, tmp_path):
    import omniret.media as media

    index_path, references, _ = _audit_fixture(tmp_path, 2)
    barrier = threading.Barrier(2)
    threads = set()

    def audit_file(_path, _entries):
        threads.add(threading.get_ident())
        barrier.wait(timeout=5)
        return set(), set(), set()

    monkeypatch.setenv("OMNIRET_AUDIT_WORKERS", "2")
    monkeypatch.setattr(media, "_audit_media_file", audit_file, raising=False)

    report = media.audit_media_references(references, index_path)

    assert len(threads) == 2
    assert report["training_ready"] is True


def test_audit_media_references_one_worker_is_serial(monkeypatch, tmp_path):
    import omniret.media as media

    index_path, references, _ = _audit_fixture(tmp_path, 3)
    lock = threading.Lock()
    active = 0
    max_active = 0
    threads = set()

    def audit_file(_path, _entries):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            threads.add(threading.get_ident())
        with lock:
            active -= 1
        return set(), set(), set()

    monkeypatch.setenv("OMNIRET_AUDIT_WORKERS", "1")
    monkeypatch.setattr(media, "_audit_media_file", audit_file, raising=False)

    media.audit_media_references(references, index_path)

    assert max_active == 1
    assert len(threads) == 1
    assert threading.get_ident() not in threads


def test_audit_media_references_merges_worker_results_deterministically(monkeypatch, tmp_path):
    import omniret.media as media

    index_path, references, paths = _audit_fixture(tmp_path, 3)
    release_first = threading.Event()

    def audit_file(path, _entries):
        if path == str(paths[0]):
            assert release_first.wait(timeout=5)
            return {"z.parquet"}, {"m8"}, {"m8:video"}
        if path == str(paths[1]):
            release_first.set()
            return {"a.parquet"}, {"m2"}, {"m2:image"}
        return set(), set(), {"m1:audio"}

    monkeypatch.setenv("OMNIRET_AUDIT_WORKERS", "2")
    monkeypatch.setattr(media, "_audit_media_file", audit_file, raising=False)

    report = media.audit_media_references(references, index_path)

    assert report == {
        "referenced_media_ids": 3,
        "missing_index_ids": [],
        "duplicate_index_ids": [],
        "missing_files": ["a.parquet", "z.parquet"],
        "out_of_range_rows": ["m2", "m8"],
        "missing_modality_rows": ["m1:audio", "m2:image", "m8:video"],
        "training_ready": False,
    }


def test_audit_media_references_bounds_outstanding_file_futures(monkeypatch, tmp_path):
    import omniret.media as media

    index_path, references, _ = _audit_fixture(tmp_path, 6)
    outstanding = 0
    max_outstanding = 0

    class TrackedFuture:
        def __init__(self, future):
            self.future = future
            self.consumed = False

        def result(self):
            nonlocal outstanding
            try:
                return self.future.result()
            finally:
                if not self.consumed:
                    outstanding -= 1
                    self.consumed = True

    class TrackingExecutor:
        def __init__(self, max_workers):
            self.executor = StdlibThreadPoolExecutor(max_workers=max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.executor.shutdown(wait=True)

        def submit(self, function, *args):
            nonlocal outstanding, max_outstanding
            outstanding += 1
            max_outstanding = max(max_outstanding, outstanding)
            return TrackedFuture(self.executor.submit(function, *args))

    monkeypatch.setenv("OMNIRET_AUDIT_WORKERS", "2")
    monkeypatch.setattr(media, "ThreadPoolExecutor", TrackingExecutor, raising=False)
    monkeypatch.setattr(media, "_audit_media_file", lambda *_args: (set(), set(), set()), raising=False)

    media.audit_media_references(references, index_path)

    assert max_outstanding == 2
    assert outstanding == 0


def test_audit_media_references_propagates_worker_errors_and_restores_references(monkeypatch, tmp_path):
    import omniret.media as media

    index_path, references, _ = _audit_fixture(tmp_path, 1)
    original = {key: set(value) for key, value in references.items()}

    def audit_file(*_args):
        raise RuntimeError("broken parquet")

    monkeypatch.setenv("OMNIRET_AUDIT_WORKERS", "1")
    monkeypatch.setattr(media, "_audit_media_file", audit_file, raising=False)

    with pytest.raises(RuntimeError, match="broken parquet"):
        media.audit_media_references(references, index_path)

    assert references == original
