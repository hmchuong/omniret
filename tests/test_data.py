import json
import random
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


TASK_CASES = {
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
}

TASK_MODALITIES = {
    **{task_id: ("image", "image") for task_id in ("0", "1", "2", "3", "4", "6", "7", "8")},
    **{task_id: ("audio", "audio") for task_id in ("9", "10")},
    **{task_id: ("video", "video") for task_id in ("12", "13", "14")},
    "26": ("audio", "video"),
    "27": ("video", "audio"),
}


@pytest.mark.parametrize("value", [None, "", "m1"])
def test_normalize_media_id_treats_missing_and_m1_as_no_media(value):
    from omniret.data import normalize_media_id

    assert normalize_media_id(value) is None


def test_normalize_media_id_preserves_real_media_ids():
    from omniret.data import normalize_media_id

    assert normalize_media_id("m2100037") == "m2100037"


@pytest.mark.parametrize("task_id,contents", TASK_CASES.items())
def test_pairs_enforce_every_task_content_contract(task_id, contents):
    from omniret.data import _pairs_from_rows
    from omniret.data import _semantic_media_body

    query_contents, candidate_contents = map(set, contents)
    query = {
        "id": "19:12",
        "task_id": task_id,
        "text": ["query semantic"] if "text" in query_contents else None,
        "media_id": "m100" if query_contents - {"text"} else "m1",
        "candidates": ["19:12"],
    }
    candidate = {
        "id": "19:12",
        "text": "candidate semantic" if "text" in candidate_contents else None,
        "media_id": "m200" if candidate_contents - {"text"} else "m1",
    }

    pair = _pairs_from_rows([query], {"19:12": candidate})[0]

    assert _semantic_media_body(pair["query_text"]) == ("query semantic" if "text" in query_contents else "")
    assert _semantic_media_body(pair["candidate_text"]) == (
        "candidate semantic" if "text" in candidate_contents else ""
    )
    assert pair["query_media_id"] == ("m100" if query_contents - {"text"} else None)
    assert pair["candidate_media_id"] == ("m200" if candidate_contents - {"text"} else None)
    assert (pair["query_modality"], pair["candidate_modality"]) == TASK_MODALITIES[task_id]
    assert "media m" not in pair["query_text"]
    assert "candidate m" not in pair["candidate_text"]


@pytest.mark.parametrize(
    "query,candidate,error",
    [
        (
            {"id": "0:0", "task_id": "0", "text": None, "media_id": "m1", "candidates": ["0:a"]},
            {"id": "0:a", "text": None, "media_id": "m2"},
            "task 0.*query.*expected.*text",
        ),
        (
            {"id": "0:0", "task_id": "3", "text": None, "media_id": "m1", "candidates": ["0:a"]},
            {"id": "0:a", "text": "caption", "media_id": "m1"},
            "task 3.*query.*expected.*image",
        ),
        (
            {"id": "0:0", "task_id": "1", "text": "question", "media_id": "m2", "candidates": ["0:a"]},
            {"id": "0:a", "text": "answer", "media_id": "m1"},
            "task 1.*query.*expected.*text",
        ),
        (
            {"id": "0:0", "task_id": "99", "text": "question", "media_id": "m1", "candidates": ["0:a"]},
            {"id": "0:a", "text": "answer", "media_id": "m1"},
            "unsupported task 99.*0:0",
        ),
    ],
)
def test_pairs_reject_invalid_task_content(query, candidate, error):
    from omniret.data import _pairs_from_rows

    with pytest.raises(ValueError, match=error):
        _pairs_from_rows([query], {candidate["id"]: candidate})


def test_task_14_preserves_source_video_and_modification_text():
    from omniret.data import _pairs_from_rows

    query = {
        "id": "19:12",
        "task_id": 14,
        "text": ["add a rope to make it a rope swing."],
        "media_id": "m2100037",
        "candidates": ["19:12"],
    }
    candidate = {"id": "19:12", "text": None, "media_id": "m2156847"}

    pair = _pairs_from_rows([query], {"19:12": candidate})[0]

    assert pair["query_text"] == (
        "Instruct: Find the video that matches the reference video and modification text.\n"
        "Query:\nVideo: <video>\nadd a rope to make it a rope swing."
    )
    assert pair["candidate_text"] == "Video: <video>"


def test_pair_manifest_rejects_legacy_m1_as_required_media(tmp_path):
    from omniret.data import load_pair_manifest

    path = tmp_path / "pairs.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "32:1",
                "task_id": "26",
                "data_id": "32",
                "query_text": "media m1",
                "candidate_text": "candidate m20",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="task 26.*query.*expected.*audio"):
        load_pair_manifest(path)


def test_normalize_omniret_candidate_row():
    from omniret.data import normalize_candidate_row

    row = {"did": "3:abc", "text": ["caption"], "media_id": "m1"}

    item = normalize_candidate_row(row)

    assert item["id"] == "3:abc"
    assert item["text"] == "caption"
    assert item["media_id"] is None


def test_normalize_acm_composed_audio_query_row():
    from omniret.data import normalize_acm_query_row

    row = {
        "sample_id": "7_0",
        "src_audio_id": "src",
        "modified_text": "replace bell with applause",
        "tgt_audio_id": "tgt",
    }

    item = normalize_acm_query_row(row)

    assert item["id"] == "7_0"
    assert item["target_id"] == "tgt"
    assert item["text"] == "replace bell with applause"
    assert item["audio_id"] == "src"


def test_maybe_grain_dataset_keeps_indexed_access():
    from omniret.grain_data import maybe_grain_dataset

    rows = [{"id": "a"}, {"id": "b"}]
    ds = maybe_grain_dataset(rows, use_grain=True)

    assert len(ds) == 2
    assert ds[1]["id"] == "b"


def test_candidate_index_round_trip(tmp_path):
    from omniret.data import CandidateIndex
    from omniret.data import write_candidate_index

    path = tmp_path / "candidates.sqlite"
    write_candidate_index(
        [
            {"did": "1:a", "text": ["first"], "media_id": "m1"},
            {"did": "1:b", "text": ["second"], "media_id": "m2"},
        ],
        path,
    )

    with CandidateIndex(path) as index:
        rows = index.get_many(["1:b", "missing"])

    assert rows == {"1:b": {"id": "1:b", "text": "second", "media_id": "m2"}}


def test_candidate_index_normalizes_existing_m1_row(tmp_path):
    from omniret.data import CandidateIndex

    path = tmp_path / "candidates.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("create table candidates (did text primary key, text text, media_id text)")
        conn.execute("insert into candidates values ('1:a', 'text', 'm1')")

    with CandidateIndex(path) as index:
        row = index.get_many(["1:a"])["1:a"]

    assert row["media_id"] is None


def test_candidate_index_missing_path_is_not_created(tmp_path):
    from omniret.data import CandidateIndex

    path = tmp_path / "missing.sqlite"

    with pytest.raises(sqlite3.OperationalError):
        CandidateIndex(path)

    assert not path.exists()


def test_candidate_index_get_many_batches_sqlite_parameters():
    from omniret.data import CandidateIndex

    class Connection:
        def execute(self, _query, ids):
            assert len(ids) <= 900
            return [(did, did, None) for did in ids]

    index = CandidateIndex.__new__(CandidateIndex)
    index.conn = Connection()
    ids = [f"1:{index}" for index in range(901)]

    assert set(index.get_many(ids)) == set(ids)


def test_pairs_use_candidate_index_when_sample_lookup_misses(tmp_path):
    from omniret.data import CandidateIndex
    from omniret.data import _pairs_from_rows
    from omniret.data import write_candidate_index

    path = tmp_path / "candidates.sqlite"
    write_candidate_index([{"did": "9:z", "text": ["indexed"], "media_id": "m1"}], path)
    queries = [{"id": "q1", "task_id": "9", "text": None, "media_id": "m9", "candidates": ["9:z"]}]

    with CandidateIndex(path) as index:
        pairs = _pairs_from_rows(queries, {}, candidate_index=index)

    assert pairs == [
        {
            "id": "q1",
            "task_id": "9",
            "data_id": "q1",
            "query_text": "Instruct: Find the text that best describes the given audio.\nQuery:\nAudio: <audio>",
            "candidate_text": "indexed",
            "candidate_id": "9:z",
            "query_media_id": "m9",
            "candidate_media_id": None,
            "query_modality": "audio",
            "candidate_modality": "audio",
        }
    ]


def test_add_media_label_keeps_reference_media_line_when_text_already_starts_with_label():
    from omniret.data import _add_media_label

    assert _add_media_label("Image: caption", "image", True) == "Image: <image>\nImage: caption"


def test_pairs_sample_available_candidates_with_seed():
    from omniret.data import _pairs_from_rows

    query = {"id": "0:0", "task_id": "1", "text": ["query"], "candidates": ["0:a", "0:b", "0:c"]}
    candidates = {
        "0:a": {"text": "first"},
        "0:b": {"text": "second"},
        "0:c": {"text": "third"},
    }
    rng = random.Random(0)

    chosen = [_pairs_from_rows([query], candidates, rng=rng)[0]["candidate_id"] for _ in range(5)]

    assert len(set(chosen)) > 1


def test_candidate_text_is_not_instruction_prefixed(tmp_path):
    from omniret.data import CandidateIndex
    from omniret.data import _pairs_from_rows
    from omniret.data import write_candidate_index

    path = tmp_path / "candidates.sqlite"
    write_candidate_index([{"did": "0:a", "text": ["candidate"], "media_id": "m0"}], path)
    queries = [{"id": "q1", "task_id": "2", "text": ["query"], "candidates": ["0:a"]}]

    with CandidateIndex(path) as index:
        pair = _pairs_from_rows(queries, {}, candidate_index=index)[0]

    assert pair["query_text"].startswith("Instruct: ")
    assert pair["candidate_text"] == "Image: <image>\ncandidate"


def test_retrieval_pair_dataset_exposes_old_sampler_ids():
    from omniret.data import RetrievalPairDataset

    ds = RetrievalPairDataset(
        [
            {"query_text": "q0", "candidate_text": "c0", "task_id": 9, "id": "13:abc"},
            {"query_text": "q1", "candidate_text": "c1", "task_id": "10", "data_id": "16"},
        ]
    )

    assert ds.task_ids == ["9", "10"]
    assert ds.data_ids == ["13", "16"]
    assert ds.task_data_ids == ["9_13", "10_16"]


def test_full_train_samples_uses_train_split(monkeypatch, tmp_path):
    import omniret.data as data
    from omniret.config import OmniRetDataConfig

    seen = []

    def fake_load_hf_dataset(_repo, config, split, _data_config):
        seen.append((config, split))
        return [{"id": "0:0", "task_id": 1, "text": ["q"], "candidates": ["0:a"]}]

    monkeypatch.setattr(data, "load_hf_dataset", fake_load_hf_dataset)
    monkeypatch.setattr(data, "_candidate_lookup", lambda *_args: {"0:a": {"text": "c"}})

    data_config = OmniRetDataConfig(
        candidate_index_path=tmp_path / "missing.sqlite",
        pair_manifest_path=tmp_path / "missing.jsonl",
    )
    data.load_omniret_text_pairs(data_config, 0)

    assert seen == [("instructions", "train"), ("queries", "train")]


def test_sampled_loading_uses_full_candidate_lookup_without_index(monkeypatch, tmp_path):
    import omniret.data as data
    from omniret.config import OmniRetDataConfig

    seen = []
    lookup_sizes = []

    def fake_load_hf_dataset(_repo, config, split, _data_config):
        seen.append((config, split))
        if config == "queries":
            return [{"id": "0:0", "task_id": 1, "text": ["q"], "candidates": ["0:a"]}]
        return []

    def fake_candidate_lookup(_data_config, sample_size):
        lookup_sizes.append(sample_size)
        return {"0:a": {"text": "c"}}

    monkeypatch.setattr(data, "load_hf_dataset", fake_load_hf_dataset)
    monkeypatch.setattr(data, "_candidate_lookup", fake_candidate_lookup)

    data_config = OmniRetDataConfig(
        candidate_index_path=tmp_path / "missing.sqlite",
        pair_manifest_path=tmp_path / "missing.jsonl",
    )
    data.load_omniret_text_pairs(data_config, 1)

    assert seen == [("instructions", "train"), ("queries", "train[:1]")]
    assert lookup_sizes == [None]


def test_loading_does_not_synthesize_missing_candidates(monkeypatch, tmp_path):
    import omniret.data as data
    from omniret.config import OmniRetDataConfig

    def fake_load_hf_dataset(_repo, config, _split, _data_config):
        if config == "queries":
            return [{"id": "0:0", "task_id": 0, "text": ["q"], "candidates": ["0:missing"]}]
        return []

    monkeypatch.setattr(data, "load_hf_dataset", fake_load_hf_dataset)
    monkeypatch.setattr(data, "_candidate_lookup", lambda *_args: {})

    data_config = OmniRetDataConfig(
        candidate_index_path=tmp_path / "missing.sqlite",
        pair_manifest_path=tmp_path / "missing.jsonl",
    )
    ds = data.load_omniret_text_pairs(data_config, 1)

    assert ds.pairs == []


def test_load_hf_dataset_prefers_local_train_data_dir(monkeypatch, tmp_path):
    import omniret.data as data
    from omniret.config import OmniRetDataConfig

    seen = {}

    def fake_load_dataset(path, config, split, cache_dir=None):
        seen.update(path=path, config=config, split=split, cache_dir=cache_dir)
        return []

    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)

    data.load_hf_dataset(
        "chuonghm/OmniRet-train",
        "queries",
        "train",
        OmniRetDataConfig(train_data_dir=tmp_path / "OmniRet-train-data", hf_cache_dir=tmp_path / "cache"),
    )

    assert seen == {"path": str(tmp_path / "OmniRet-train-data"), "config": "queries", "split": "train", "cache_dir": None}


def test_pair_manifest_round_trip(tmp_path):
    from omniret.data import load_pair_manifest

    path = tmp_path / "pairs.jsonl"
    path.write_text(
        '{"id":"0:0","task_id":"0","data_id":"0","query_text":"q0","candidate_text":"c0"}\n'
        '{"id":"20:0","task_id":"12","data_id":"20","query_text":"","candidate_text":"c1","query_media_id":"m20"}\n',
        encoding="utf-8",
    )

    ds = load_pair_manifest(path, include_task_ids=("12",))

    assert len(ds) == 1
    assert ds[0]["query_text"] == "Instruct: Find the text that best describes the given video.\nQuery:\nVideo: <video>"
    assert ds.task_data_ids == ["12_20"]


def test_pair_manifest_normalizes_old_prefixed_query_template(tmp_path):
    from omniret.data import load_pair_manifest

    path = tmp_path / "pairs.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "0:0",
                "task_id": "3",
                "data_id": "0",
                "query_text": "Instruct: custom instruction\nQuery: media m12",
                "candidate_text": "caption",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    row = load_pair_manifest(path)[0]

    assert row["query_text"] == "Instruct: custom instruction\nQuery:\nImage: <image>"


def test_pair_manifest_uses_first_query_delimiter(tmp_path):
    from omniret.data import load_pair_manifest

    path = tmp_path / "pairs.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "0:0",
                "task_id": "1",
                "data_id": "0",
                "query_text": "Instruct: custom instruction\nQuery: body line\nQuery: quoted text",
                "candidate_text": "answer",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    row = load_pair_manifest(path)[0]

    assert row["query_text"] == "Instruct: custom instruction\nQuery:\nbody line\nQuery: quoted text"


def test_pair_manifest_backfills_media_ids_from_old_placeholder_text(tmp_path):
    from omniret.data import load_pair_manifest

    path = tmp_path / "pairs.jsonl"
    path.write_text(
        '{"id":"0:0","task_id":"3","data_id":"0","query_text":"media m12","candidate_text":"caption"}\n'
        '{"id":"9:0","task_id":"0","data_id":"9","query_text":"caption","candidate_text":"candidate m34"}\n',
        encoding="utf-8",
    )

    rows = load_pair_manifest(path).pairs

    assert rows[0]["query_media_id"] == "m12"
    assert rows[0].get("candidate_media_id") is None
    assert rows[0]["query_text"].endswith("\nQuery:\nImage: <image>")
    assert rows[1].get("query_media_id") is None
    assert rows[1]["candidate_media_id"] == "m34"
    assert rows[1]["candidate_text"] == "Image: <image>"


def test_pair_manifest_preserves_directional_audio_video_modalities(tmp_path):
    from omniret.data import load_pair_manifest

    path = tmp_path / "pairs.jsonl"
    rows = [
        {
            "id": "32:1",
            "task_id": "26",
            "data_id": "32",
            "query_text": "Instruct: Retrieve the video that aligns with the audio.\nQuery: media m10",
            "candidate_text": "candidate m20",
        },
        {
            "id": "32:0",
            "task_id": "27",
            "data_id": "32",
            "query_text": "Instruct: Retrieve the audio that matches the given video.\nQuery: media m20",
            "candidate_text": "candidate m10",
        },
    ]
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")

    loaded = load_pair_manifest(path).pairs

    assert [
        (row["query_modality"], row["candidate_modality"], row["query_text"], row["candidate_text"])
        for row in loaded
    ] == [
        (
            "audio",
            "video",
            "Instruct: Retrieve the video that aligns with the audio.\nQuery:\nAudio: <audio>",
            "Video: <video>",
        ),
        (
            "video",
            "audio",
            "Instruct: Retrieve the audio that matches the given video.\nQuery:\nVideo: <video>",
            "Audio: <audio>",
        ),
    ]


def test_pair_manifest_recovers_placeholder_candidate_text_from_candidate_index_media_id(tmp_path):
    from omniret.data import load_pair_manifest
    from omniret.data import write_candidate_index

    manifest_path = tmp_path / "pairs.jsonl"
    index_path = tmp_path / "candidates.sqlite"
    manifest_path.write_text(
        json.dumps(
            {
                "id": "9:0",
                "task_id": "2",
                "data_id": "9",
                "query_text": "caption",
                "candidate_text": "candidate m34",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    write_candidate_index([{"did": "0:a", "text": ["indexed caption"], "media_id": "m34"}], index_path)

    row = load_pair_manifest(manifest_path, candidate_index_path=index_path)[0]

    assert row["candidate_media_id"] == "m34"
    assert row["candidate_text"] == "Image: <image>\nindexed caption"


def test_pair_manifest_reads_jsonl_once_for_candidate_text_recovery(monkeypatch, tmp_path):
    from omniret.data import load_pair_manifest
    from omniret.data import write_candidate_index

    manifest_path = tmp_path / "pairs.jsonl"
    index_path = tmp_path / "candidates.sqlite"
    manifest_path.write_text(
        json.dumps(
            {
                "id": "9:0",
                "task_id": "2",
                "data_id": "9",
                "query_text": "caption",
                "candidate_text": "candidate m34",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    write_candidate_index([{"did": "0:a", "text": ["indexed caption"], "media_id": "m34"}], index_path)
    opens = 0
    original_open = Path.open

    def counting_open(self, *args, **kwargs):
        nonlocal opens
        if self == manifest_path:
            opens += 1
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)

    row = load_pair_manifest(manifest_path, candidate_index_path=index_path)[0]

    assert row["candidate_text"] == "Image: <image>\nindexed caption"
    assert opens == 1


def test_pair_manifest_keeps_ambiguous_media_id_candidate_media_only(tmp_path):
    from omniret.data import load_pair_manifest
    from omniret.data import write_candidate_index

    manifest_path = tmp_path / "pairs.jsonl"
    index_path = tmp_path / "candidates.sqlite"
    manifest_path.write_text(
        json.dumps(
            {
                "id": "9:0",
                "task_id": "0",
                "data_id": "9",
                "query_text": "caption",
                "candidate_text": "candidate m34",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    write_candidate_index(
        [
            {"did": "0:a", "text": ["first caption"], "media_id": "m34"},
            {"did": "0:b", "text": ["second caption"], "media_id": "m34"},
        ],
        index_path,
    )

    row = load_pair_manifest(manifest_path, candidate_index_path=index_path)[0]

    assert row["candidate_media_id"] == "m34"
    assert row["candidate_text"] == "Image: <image>"


def _write_media_index(path, media_ids):
    with sqlite3.connect(path) as conn:
        conn.execute("create table media (media_id text primary key)")
        conn.executemany("insert into media values (?)", ((media_id,) for media_id in media_ids))


def _audit_report(**updates):
    report = {
        "referenced_media_ids": 0,
        "missing_index_ids": [],
        "duplicate_index_ids": [],
        "missing_files": [],
        "out_of_range_rows": [],
        "missing_modality_rows": [],
        "training_ready": True,
    }
    report.update(updates)
    return report


def _atomic_build_fixture(monkeypatch, tmp_path, queries, candidates, media_ids):
    import omniret.data as data
    from omniret.config import OmniRetDataConfig

    config = OmniRetDataConfig(
        candidate_index_path=tmp_path / "candidates.sqlite",
        media_index_path=tmp_path / "media.sqlite",
        pair_manifest_path=tmp_path / "pairs.jsonl",
    )
    data.write_candidate_index(candidates, config.candidate_index_path)
    _write_media_index(config.media_index_path, media_ids)
    config.pair_manifest_path.write_text("old manifest\n", encoding="utf-8")
    monkeypatch.setattr(
        data,
        "load_hf_dataset",
        lambda _repo, name, _split, _config: queries if name == "queries" else [],
    )
    monkeypatch.setattr(data, "audit_media_references", lambda *_args: _audit_report(), raising=False)
    return data, config


def test_build_pair_manifest_replaces_atomically_and_preserves_task_14_media(monkeypatch, tmp_path):
    query = {
        "id": "19:12",
        "task_id": 14,
        "text": ["add a rope to make it a rope swing."],
        "media_id": "m2100037",
        "candidates": ["19:12"],
    }
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "19:12", "text": None, "media_id": "m2156847"}],
        ["m2100037", "m2156847"],
    )

    assert data.build_pair_manifest(config) == config.pair_manifest_path

    row = json.loads(config.pair_manifest_path.read_text(encoding="utf-8"))
    assert row["query_media_id"] == "m2100037"
    assert row["candidate_media_id"] == "m2156847"
    assert row["query_text"].endswith("Video: <video>\nadd a rope to make it a rope swing.")
    assert not config.pair_manifest_path.with_suffix(".jsonl.tmp").exists()


def test_build_pair_manifest_unresolved_reference_preserves_old_manifest(monkeypatch, tmp_path):
    query = {"id": "1:0", "task_id": 1, "text": ["question"], "media_id": "m1", "candidates": ["missing"]}
    data, config = _atomic_build_fixture(monkeypatch, tmp_path, [query], [], [])

    with pytest.raises(ValueError, match="candidate ids missing from candidate index.*missing"):
        data.build_pair_manifest(config)

    assert config.pair_manifest_path.read_text(encoding="utf-8") == "old manifest\n"
    assert not config.pair_manifest_path.with_suffix(".jsonl.tmp").exists()


def test_build_pair_manifest_unresolved_reference_missing_media_preserves_old_manifest(monkeypatch, tmp_path):
    query = {"id": "3:0", "task_id": 3, "text": None, "media_id": "m10", "candidates": ["3:a"]}
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "3:a", "text": ["caption"], "media_id": "m1"}],
        [],
    )
    monkeypatch.setattr(
        data,
        "audit_media_references",
        lambda *_args: _audit_report(missing_index_ids=["m10"], training_ready=False),
    )

    with pytest.raises(ValueError, match="media ids missing from media index.*m10"):
        data.build_pair_manifest(config)

    assert config.pair_manifest_path.read_text(encoding="utf-8") == "old manifest\n"
    assert not config.pair_manifest_path.with_suffix(".jsonl.tmp").exists()


def test_build_pair_manifest_duplicate_media_reference_preserves_old_manifest(monkeypatch, tmp_path):
    query = {"id": "3:0", "task_id": 3, "text": None, "media_id": "m10", "candidates": ["3:a"]}
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "3:a", "text": ["caption"], "media_id": "m1"}],
        [],
    )
    with sqlite3.connect(config.media_index_path) as conn:
        conn.execute("drop table media")
        conn.execute("create table media (media_id text)")
        conn.executemany("insert into media values (?)", [("m10",), ("m10",)])
    monkeypatch.setattr(
        data,
        "audit_media_references",
        lambda *_args: _audit_report(duplicate_index_ids=["m10"], training_ready=False),
    )

    with pytest.raises(ValueError, match="media ids duplicated in media index.*m10"):
        data.build_pair_manifest(config)

    assert config.pair_manifest_path.read_text(encoding="utf-8") == "old manifest\n"
    assert not config.pair_manifest_path.with_suffix(".jsonl.tmp").exists()


def test_build_pair_manifest_cleans_tmp_on_keyboard_interrupt(monkeypatch, tmp_path):
    query = {"id": "1:0", "task_id": 1, "text": ["question"], "media_id": "m1", "candidates": ["1:a"]}
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "1:a", "text": ["answer"], "media_id": "m1"}],
        [],
    )

    def interrupt(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(data, "audit_media_references", interrupt)

    with pytest.raises(KeyboardInterrupt):
        data.build_pair_manifest(config)

    assert config.pair_manifest_path.read_text(encoding="utf-8") == "old manifest\n"
    assert not config.pair_manifest_path.with_suffix(".jsonl.tmp").exists()


def test_build_pair_manifest_does_not_scan_media_index_before_audit(monkeypatch, tmp_path):
    query = {"id": "1:0", "task_id": 1, "text": ["question"], "media_id": "m1", "candidates": ["1:a"]}
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "1:a", "text": ["answer"], "media_id": "m1"}],
        [],
    )
    assert not hasattr(data, "_validate_media_index_ids")
    data.build_pair_manifest(config)


def test_build_pair_manifest_populates_report_sink_from_its_single_audit(monkeypatch, tmp_path):
    query = {"id": "1:0", "task_id": 1, "text": ["question"], "media_id": "m1", "candidates": ["1:a"]}
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "1:a", "text": ["answer"], "media_id": "m1"}],
        [],
    )
    expected = _audit_report(referenced_media_ids=0)
    calls = 0

    def audit(*_args):
        nonlocal calls
        calls += 1
        return expected

    monkeypatch.setattr(data, "audit_media_references", audit)
    report = {}

    path = data.build_pair_manifest(config, audit_report=report)

    assert path == config.pair_manifest_path
    assert calls == 1
    assert report == expected


@pytest.mark.parametrize(
    "fatal_key,value,error",
    [
        ("duplicate_index_ids", ["m10"], "media ids duplicated in media index"),
        ("missing_index_ids", ["m10"], "media ids missing from media index"),
        ("out_of_range_rows", ["m10"], "media audit failed.*out_of_range_rows"),
        ("missing_modality_rows", ["m10:image"], "media audit failed.*missing_modality_rows"),
    ],
)
def test_build_pair_manifest_fatal_media_audit_preserves_old_manifest(
    monkeypatch, tmp_path, fatal_key, value, error
):
    query = {"id": "3:0", "task_id": 3, "text": None, "media_id": "m10", "candidates": ["3:a"]}
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "3:a", "text": ["caption"], "media_id": "m1"}],
        ["m10"],
    )
    seen = {}

    def audit(references, media_index_path):
        seen.update(references=references, media_index_path=media_index_path)
        return _audit_report(**{fatal_key: value}, training_ready=False)

    monkeypatch.setattr(data, "audit_media_references", audit)

    with pytest.raises(ValueError, match=error):
        data.build_pair_manifest(config)

    assert seen == {"references": {"m10": 1}, "media_index_path": config.media_index_path}
    assert config.pair_manifest_path.read_text(encoding="utf-8") == "old manifest\n"
    assert not config.pair_manifest_path.with_suffix(".jsonl.tmp").exists()


def test_build_pair_manifest_missing_media_files_still_replaces(monkeypatch, tmp_path):
    query = {"id": "3:0", "task_id": 3, "text": None, "media_id": "m10", "candidates": ["3:a"]}
    data, config = _atomic_build_fixture(
        monkeypatch,
        tmp_path,
        [query],
        [{"did": "3:a", "text": ["caption"], "media_id": "m1"}],
        ["m10"],
    )
    monkeypatch.setattr(
        data,
        "audit_media_references",
        lambda *_args: _audit_report(missing_files=["missing.parquet"], training_ready=False),
    )

    data.build_pair_manifest(config)

    assert json.loads(config.pair_manifest_path.read_text(encoding="utf-8"))["query_media_id"] == "m10"
    assert not config.pair_manifest_path.with_suffix(".jsonl.tmp").exists()


def test_build_pair_manifest_batches_candidate_lookup(monkeypatch, tmp_path):
    queries = [
        {"id": "1:0", "task_id": 1, "text": ["question 0"], "media_id": "m1", "candidates": ["1:a"]},
        {"id": "1:1", "task_id": 1, "text": ["question 1"], "media_id": "m1", "candidates": ["1:b"]},
    ]
    candidates = [
        {"did": "1:a", "text": ["answer 0"], "media_id": "m1"},
        {"did": "1:b", "text": ["answer 1"], "media_id": "m1"},
    ]
    data, config = _atomic_build_fixture(monkeypatch, tmp_path, queries, candidates, [])
    calls = []
    original = data.CandidateIndex.get_many

    def recording_get_many(self, ids):
        calls.append(list(ids))
        return original(self, ids)

    monkeypatch.setattr(data.CandidateIndex, "get_many", recording_get_many)

    data.build_pair_manifest(config)

    assert calls == [["1:a", "1:b"]]
