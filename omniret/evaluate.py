from __future__ import annotations

import argparse
import csv
import json
import os
import wave
from collections.abc import Iterable
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from safetensors.torch import load_model as load_safetensors_model

from .config import OmniRetDataConfig
from .config import stage_config
from .embedding import OmniRetEmbedder
from .embedding import resolve_model_dir
from .train import create_model

_EXPECTED_ACM_COUNTS = {
    "A,T->A": (4251, 4251),
    "A->I": (1292, 5480),
    "I->A": (1292, 5480),
    "A->V": (1292, 5480),
    "V->A": (1292, 5480),
}


def validate_acm_cardinality(task: str, queries: int, candidates: int) -> None:
    expected_queries, expected_candidates = _EXPECTED_ACM_COUNTS[task]
    if (queries, candidates) != (expected_queries, expected_candidates):
        raise ValueError(
            f"{task} expected {expected_queries} queries and {expected_candidates} candidates, "
            f"got {queries} queries and {candidates} candidates"
        )


def recall_at_k(
    query_embeddings: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    target_ids: list[str | set[str] | list[str] | tuple[str, ...]],
    candidate_ids: list[str],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    query_embeddings = F.normalize(query_embeddings, dim=-1)
    candidate_embeddings = F.normalize(candidate_embeddings, dim=-1)
    sims = query_embeddings @ candidate_embeddings.T
    order = sims.argsort(dim=1, descending=True)
    metrics = {}
    for k in ks:
        hits = 0
        for row, target_id in zip(order[:, :k], target_ids, strict=True):
            targets = {target_id} if isinstance(target_id, str) else set(target_id)
            hits += bool(targets & {candidate_ids[i] for i in row.tolist()})
        metrics[f"recall@{k}"] = hits / max(1, len(target_ids))
    return metrics


def embed_rows(
    model,
    rows: Sequence[dict[str, Any]],
    id_key: str,
    text_key: str,
    media_key: str | None,
    modality: str,
    batch_size: int = 32,
    exclude_instruction_prefix: bool = False,
    media_root: str | Path | None = None,
    media_id_key: str | None = None,
) -> tuple[list[str], torch.Tensor]:
    ids: list[str] = []
    chunks = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        ids.extend(str(row[id_key]) for row in batch_rows)
        texts = [str(row.get(text_key) or "") for row in batch_rows]
        modalities = [modality] * len(batch_rows)
        tokens = None
        media_mask = None
        if media_key is not None:
            def load(row):
                item = row.get(media_key)
                if item is None and media_root is not None:
                    media_id = row[media_id_key or id_key]
                    item = load_local_media(media_root, modality, str(media_id))
                return item

            with ThreadPoolExecutor(max_workers=min(8, len(batch_rows))) as pool:
                media = list(pool.map(load, batch_rows))
            raw_media = model.encode_raw_media_batch(media, modalities)
            if isinstance(raw_media, tuple):
                tokens, media_mask = raw_media
            else:
                tokens = raw_media
        with torch.no_grad():
            encode_kwargs = {"exclude_instruction_prefix": True} if exclude_instruction_prefix else {}
            if media_mask is None:
                embeddings, _ = model.encode_batch(texts, tokens, modalities, **encode_kwargs)
            else:
                embeddings, _ = model.encode_batch(texts, tokens, modalities, media_mask, **encode_kwargs)
        chunks.append(embeddings.detach().float().cpu())
    return ids, torch.cat(chunks, dim=0) if chunks else torch.empty(0, 0)


def evaluate_composed_audio_rows(
    model,
    queries: Sequence[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    ks: tuple[int, ...] = (1, 5, 10),
    batch_size: int = 32,
    instruction: str | None = None,
) -> dict[str, float]:
    candidates = [{**row, "input_text": "Audio: <audio>"} for row in candidates]
    queries = [
        {
            **row,
            "input_text": (
                f"Instruct: {instruction}\nQuery:\nAudio: <audio>\n{row['modified_text']}"
                if instruction
                else str(row["modified_text"])
            ),
        }
        for row in queries
    ]
    candidate_ids, candidate_embeddings = embed_rows(
        model,
        candidates,
        id_key="audio_id",
        text_key="input_text",
        media_key="audio",
        modality="audio",
        batch_size=batch_size,
    )
    _, query_embeddings = embed_rows(
        model,
        queries,
        id_key="sample_id",
        text_key="input_text",
        media_key="src_audio",
        modality="audio",
        batch_size=batch_size,
        exclude_instruction_prefix=bool(instruction),
    )
    return recall_at_k(query_embeddings, candidate_embeddings, [str(row["tgt_audio_id"]) for row in queries], candidate_ids, ks)


def filter_composed_audio_candidates(
    candidates: Iterable[Any],
    queries: Iterable[Any],
) -> list[dict[str, Any]]:
    target_ids = {str(row["tgt_audio_id"]) for row in queries}
    filtered = [dict(row) for row in candidates if str(row["audio_id"]) in target_ids]
    candidate_ids = [str(row["audio_id"]) for row in filtered]
    if set(candidate_ids) != target_ids or len(candidate_ids) != len(target_ids):
        raise ValueError("AT2A candidate pool must contain exactly one row for each target audio")
    return filtered


def load_prompt1(path: str | Path, query: str, candidates: str, dataset: str) -> str:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("Query") == query and row.get("Candidates") == candidates and row.get("Dataset") == dataset:
                return row["Prompt 1"]
    raise ValueError(f"Prompt 1 not found for {query} -> {candidates} on {dataset}")


def load_pcm_wav(path: str | Path) -> np.ndarray:
    with wave.open(str(path)) as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, 16000):
            raise ValueError(f"expected mono 16-bit 16 kHz PCM WAV: {path}")
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def load_video_frames(path: str | Path, max_frames: int = 8) -> list[Image.Image]:
    reader = imageio_ffmpeg.read_frames(path)
    try:
        metadata = next(reader)
    finally:
        reader.close()
    total = max(1, int(float(metadata["fps"]) * float(metadata["duration"])))
    indices = np.linspace(0, total - 1, min(max_frames, total)).round().astype(int).tolist()
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    reader = imageio_ffmpeg.read_frames(path, output_params=["-vf", f"select={select}", "-vsync", "0"])
    try:
        metadata = next(reader)
        frames = [Image.frombytes("RGB", metadata["size"], frame) for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"no video frames decoded: {path}")
    return frames


def load_local_media(media_root: str | Path, modality: str, media_id: str):
    media_root = Path(media_root)
    if modality == "audio":
        return load_pcm_wav(media_root / "audios" / f"{media_id}.wav")
    if modality == "video":
        cached_frames = sorted((media_root / "video_frames" / media_id).glob("*.jpg"))
        if cached_frames:
            return [Image.open(frame).convert("RGB") for frame in cached_frames]
        return load_video_frames(media_root / "videos" / f"{media_id}.mp4")
    with Image.open(media_root / "images" / f"{media_id}.jpg") as image:
        return image.convert("RGB")


_AUDIO_VISUAL_DIRECTIONS = {
    "A->V": ("audio", "audio_caption", "video", "video_caption"),
    "V->A": ("video", "video_caption", "audio", "audio_caption"),
    "A->I": ("audio", "audio_caption", "image", "audio_caption"),
    "I->A": ("image", "video_caption", "audio", "audio_caption"),
}


def merge_rank_outputs(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "candidate_ids": sum((part["candidate_ids"] for part in parts), []),
        "candidate_embeddings": torch.cat([part["candidate_embeddings"] for part in parts]),
        "query_ids": sum((part["query_ids"] for part in parts), []),
        "target_ids": sum((part["target_ids"] for part in parts), []),
        "query_embeddings": torch.cat([part["query_embeddings"] for part in parts]),
    }


def evaluate_audio_visual_rows(
    model,
    queries: Sequence[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    direction: str = "A->V",
    ks: tuple[int, ...] = (1, 5, 10),
    batch_size: int = 32,
    instruction: str | None = None,
    media_root: str | Path | None = None,
) -> dict[str, float]:
    query_media_key, _, candidate_media_key, _ = _AUDIO_VISUAL_DIRECTIONS[direction]
    candidates = [{**row, "input_text": f"{candidate_media_key.title()}: <{candidate_media_key}>"} for row in candidates]
    queries = [
        {
            **row,
            "input_text": (
                f"Instruct: {instruction}\nQuery:\n{query_media_key.title()}: <{query_media_key}>"
                if instruction
                else f"{query_media_key.title()}: <{query_media_key}>"
            ),
        }
        for row in queries
    ]
    candidate_ids, candidate_embeddings = embed_rows(
        model,
        candidates,
        id_key="id",
        text_key="input_text",
        media_key=candidate_media_key,
        media_id_key=f"{candidate_media_key}_id",
        media_root=media_root,
        modality=candidate_media_key,
        batch_size=batch_size,
    )
    _, query_embeddings = embed_rows(
        model,
        queries,
        id_key="query_id",
        text_key="input_text",
        media_key=query_media_key,
        media_id_key=f"{query_media_key}_id",
        media_root=media_root,
        modality=query_media_key,
        batch_size=batch_size,
        exclude_instruction_prefix=bool(instruction),
    )
    return recall_at_k(query_embeddings, candidate_embeddings, [str(row["id"]) for row in queries], candidate_ids, ks)


def _load_eval_model(checkpoint: str, data_config: OmniRetDataConfig, device: str = "cpu"):
    checkpoint_path = Path(checkpoint)
    model_dir = resolve_model_dir(checkpoint)
    config_path = model_dir / "config.json"
    if config_path.is_file() and "base_models" in json.loads(config_path.read_text()):
        return OmniRetEmbedder(model_dir, device=device).model

    model = create_model("full", stage_config(2), data_config)
    path = checkpoint_path if checkpoint_path.exists() else model_dir
    if path.is_dir():
        for name in ("model.safetensors", "pytorch_model.bin", "omniret.pt"):
            if (path / name).is_file():
                path = path / name
                break
        else:
            raise FileNotFoundError(f"No model checkpoint found in {path}")
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".safetensors":
        model = model.to(dtype=torch.bfloat16)
        load_safetensors_model(model, str(path), strict=True)
    else:
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--synthetic-smoke-test", action="store_true")
    parser.add_argument("--task", choices=["composed-audio", "audio-visual"], default="composed-audio")
    parser.add_argument("--direction", choices=sorted(_AUDIO_VISUAL_DIRECTIONS), default="A->V")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ks", default="1,5,10")
    parser.add_argument("--media-root", type=Path, default=None)
    parser.add_argument(
        "--instruction-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "instructions.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/acm"))
    args = parser.parse_args()
    if args.synthetic_smoke_test:
        metrics = recall_at_k(torch.eye(3), torch.eye(3), ["a", "b", "c"], ["a", "b", "c"])
        print(metrics)
        return
    data_config = OmniRetDataConfig(root=args.data_root) if args.data_root else OmniRetDataConfig()
    media_root = args.media_root or data_config.eval_data_dir / "media"
    ks = tuple(int(item) for item in args.ks.split(",") if item)
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(rank)
    distributed = world_size > 1
    if distributed:
        torch.distributed.init_process_group("nccl" if device.startswith("cuda") else "gloo")
    model = _load_eval_model(args.checkpoint, data_config, device=device)

    if args.task == "composed-audio":
        instruction = load_prompt1(args.instruction_csv, "audio,text", "audio", "Ours ACM")
        candidates = load_dataset(
            data_config.eval_repo,
            "composed_audio_retrieval_candidates",
            split="test",
            cache_dir=str(data_config.hf_cache_dir),
        ).remove_columns(["audio"])
        queries = load_dataset(
            data_config.eval_repo,
            "composed_audio_retrieval_queries",
            split="test",
            cache_dir=str(data_config.hf_cache_dir),
        ).remove_columns(["src_audio", "tgt_audio"])
        candidates = filter_composed_audio_candidates(candidates, queries)
        query_modality = candidate_modality = "audio"
        candidate_id_key = candidate_media_id_key = "audio_id"
        query_id_key, query_media_key, query_media_id_key, target_id_key = (
            "sample_id",
            "src_audio",
            "src_audio_id",
            "tgt_audio_id",
        )
        task_name = "A,T->A"
    else:
        query_modality, _, candidate_modality, _ = _AUDIO_VISUAL_DIRECTIONS[args.direction]
        instruction = load_prompt1(args.instruction_csv, query_modality, candidate_modality, "Ours ATV")
        candidates = load_dataset(
            data_config.eval_repo,
            "audio_visual_candidates",
            split="test",
            cache_dir=str(data_config.hf_cache_dir),
        ).remove_columns(["audio", "video", "image"])
        queries = load_dataset(
            data_config.eval_repo,
            "audio_visual_queries",
            split="test",
            cache_dir=str(data_config.hf_cache_dir),
        ).remove_columns(["audio", "video", "image"])
        candidate_id_key, candidate_media_id_key = "id", f"{candidate_modality}_id"
        query_id_key, query_media_key, query_media_id_key, target_id_key = (
            "query_id",
            query_modality,
            f"{query_modality}_id",
            "id",
        )
        task_name = args.direction

    validate_acm_cardinality(task_name, len(queries), len(candidates))
    candidate_rows = []
    for i in range(rank, len(candidates), world_size):
        row = dict(candidates[i])
        row["input_text"] = f"{candidate_modality.title()}: <{candidate_modality}>"
        candidate_rows.append(row)
    query_rows = []
    for i in range(rank, len(queries), world_size):
        row = dict(queries[i])
        body = f"\n{row['modified_text']}" if args.task == "composed-audio" else ""
        row["input_text"] = f"Instruct: {instruction}\nQuery:\n{query_modality.title()}: <{query_modality}>{body}"
        query_rows.append(row)
    candidate_ids, candidate_embeddings = embed_rows(
        model,
        candidate_rows,
        id_key=candidate_id_key,
        text_key="input_text",
        media_key=candidate_modality,
        media_id_key=candidate_media_id_key,
        media_root=media_root,
        modality=candidate_modality,
        batch_size=args.batch_size,
    )
    query_ids, query_embeddings = embed_rows(
        model,
        query_rows,
        id_key=query_id_key,
        text_key="input_text",
        media_key=query_media_key,
        media_id_key=query_media_id_key,
        media_root=media_root,
        modality=query_modality,
        batch_size=args.batch_size,
        exclude_instruction_prefix=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "candidate_ids": candidate_ids,
            "candidate_embeddings": candidate_embeddings,
            "query_ids": query_ids,
            "target_ids": [str(row[target_id_key]) for row in query_rows],
            "query_embeddings": query_embeddings,
        },
        args.output_dir / f"rank_{rank}.pt",
    )
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if rank:
        return
    merged = merge_rank_outputs(
        [torch.load(args.output_dir / f"rank_{i}.pt", map_location="cpu", weights_only=True) for i in range(world_size)]
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    metrics = recall_at_k(
        merged["query_embeddings"].to(device),
        merged["candidate_embeddings"].to(device),
        merged["target_ids"],
        merged["candidate_ids"],
        ks,
    )
    result = {
        "task": task_name,
        "prompt_1": instruction,
        "queries": len(merged["query_ids"]),
        "candidates": len(merged["candidate_ids"]),
        "metrics": metrics,
        "percent": {key: 100 * value for key, value in metrics.items()},
    }
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
