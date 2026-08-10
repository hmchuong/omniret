import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_parse_taskdata_group():
    from omniret.sampling import parse_taskdata_group

    assert parse_taskdata_group("taskdata_20000_n3", gradient_accumulation_steps=2) == (40000, 3)
    assert parse_taskdata_group("taskdata_1000", gradient_accumulation_steps=1) == (1000, None)
    assert parse_taskdata_group("none", gradient_accumulation_steps=1) == (None, None)


def test_taskdata_sampler_rejects_bad_ids():
    from omniret.sampling import TaskDataBalancedSampler

    with pytest.raises(ValueError, match="Expected format"):
        TaskDataBalancedSampler(1, 1, ["bad"], 1)


def test_taskdata_sampler_n3_samples_video_audio_image_tasks():
    from omniret.sampling import TaskDataBalancedSampler

    task_data_ids = []
    for task in ["0", "9", "12"]:
        for data in ["0", "1"]:
            task_data_ids.extend([f"{task}_{data}"] * 8)

    sampler = TaskDataBalancedSampler(
        batch_size=3,
        world_size=1,
        task_ids=task_data_ids,
        dataset_size=len(task_data_ids),
        num_batches=2,
        n_task_per_batch=3,
        generator=torch.Generator(device="cpu").manual_seed(12345),
    )

    sampled = [task_data_ids[i] for i in sampler]
    batch_tasks = [{item.split("_")[0] for item in sampled[i : i + 3]} for i in range(0, len(sampled), 3)]

    assert all(tasks == {"0", "9", "12"} for tasks in batch_tasks)


def test_taskdata_sampler_n6_uses_available_stage1_tasks():
    from omniret.sampling import TaskDataBalancedSampler

    task_data_ids = []
    for task in ["0", "1", "3", "4", "9", "10"]:
        task_data_ids.extend([f"{task}_0"] * 8)

    sampler = TaskDataBalancedSampler(
        batch_size=6,
        world_size=1,
        task_ids=task_data_ids,
        dataset_size=len(task_data_ids),
        num_batches=1,
        n_task_per_batch=6,
        generator=torch.Generator(device="cpu").manual_seed(12345),
    )

    sampled = [task_data_ids[i].split("_")[0] for i in sampler]

    assert set(sampled) == {"0", "1", "3", "4", "9", "10"}


def test_taskdata_sampler_n6_falls_back_when_combo_tasks_are_missing():
    from omniret.sampling import TaskDataBalancedSampler

    task_data_ids = []
    for task in ["0", "1", "3", "4", "9", "10", "12", "13", "14"]:
        task_data_ids.extend([f"{task}_0"] * 8)

    sampler = TaskDataBalancedSampler(
        batch_size=6,
        world_size=1,
        task_ids=task_data_ids,
        dataset_size=len(task_data_ids),
        num_batches=1,
        n_task_per_batch=6,
        generator=torch.Generator(device="cpu").manual_seed(12345),
    )

    sampled = [task_data_ids[i].split("_")[0] for i in sampler]

    assert len(sampled) == 6
    assert set(sampled) <= {"0", "1", "3", "4", "9", "10", "12", "13", "14"}
