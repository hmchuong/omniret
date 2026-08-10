from __future__ import annotations

import math
import random
from collections.abc import Iterator
from collections.abc import Sequence
from itertools import product

import torch
import torch.nn.functional as F
from torch.utils.data import Sampler


def parse_taskdata_group(group_by_task: str, gradient_accumulation_steps: int = 1) -> tuple[int | None, int | None]:
    if group_by_task == "taskdata" or group_by_task.startswith("taskdata_"):
        parts = group_by_task.split("_")
        num_batches = int(parts[1]) * gradient_accumulation_steps if len(parts) > 1 and parts[1].isdigit() else None
        n_task_per_batch = int(parts[2][1:]) if len(parts) > 2 and parts[2].startswith("n") and parts[2][1:].isdigit() else None
        return num_batches, n_task_per_batch
    return None, None


class TaskDataBalancedSampler(Sampler[int]):
    def __init__(
        self,
        batch_size: int,
        world_size: int,
        task_ids: Sequence[str],
        dataset_size: int,
        num_batches: int | None = None,
        generator: torch.Generator | None = None,
        shuffle: bool = True,
        n_task_per_batch: int | None = None,
        rank: int = 0,
        use_data_weights: bool = True,
    ) -> None:
        self.batch_size = batch_size
        self.world_size = world_size
        self.task_data_ids = list(task_ids)
        self.dataset_size = dataset_size
        self.shuffle = shuffle
        self.n_task_per_batch = n_task_per_batch
        self.rank = rank
        self.generator = generator or torch.Generator(device="cpu").manual_seed(0)
        self.use_data_weights = use_data_weights
        self.task_to_data_to_indices: dict[str, dict[str, list[int]]] = {}
        for idx, task_data_id in enumerate(self.task_data_ids):
            parts = task_data_id.split("_", 1)
            if len(parts) != 2:
                raise ValueError(f"Invalid task_data_id format: {task_data_id}. Expected format: <task_id>_<data_id>")
            task_id, data_id = parts
            self.task_to_data_to_indices.setdefault(task_id, {}).setdefault(data_id, []).append(idx)
        if not self.task_to_data_to_indices:
            raise ValueError("No valid tasks found in the dataset")
        if self.n_task_per_batch is not None and self.n_task_per_batch > len(self.task_to_data_to_indices):
            self.n_task_per_batch = None
        self.upsampled_task_to_data_indices = {
            task_id: {data_id: indices.copy() for data_id, indices in data_to_indices.items()}
            for task_id, data_to_indices in self.task_to_data_to_indices.items()
        }
        self.global_batch_size = self.batch_size * self.world_size
        tasks_per_batch = self.n_task_per_batch or len(self.upsampled_task_to_data_indices)
        base_samples_per_task = (self.global_batch_size // tasks_per_batch // self.world_size) * self.world_size
        if base_samples_per_task == 0:
            base_samples_per_task = self.world_size
        self.samples_per_task = {task_id: base_samples_per_task for task_id in self.upsampled_task_to_data_indices}
        total_allocated = base_samples_per_task * tasks_per_batch
        remaining = self.global_batch_size - total_allocated
        sorted_tasks = sorted(
            self.upsampled_task_to_data_indices,
            key=lambda task_id: sum(len(indices) for indices in self.upsampled_task_to_data_indices[task_id].values()),
            reverse=True,
        )
        task_idx = 0
        while remaining >= self.world_size and sorted_tasks:
            self.samples_per_task[sorted_tasks[task_idx]] += self.world_size
            remaining -= self.world_size
            task_idx = (task_idx + 1) % len(sorted_tasks)
        self.samples_per_task_per_device = {task_id: count // self.world_size for task_id, count in self.samples_per_task.items()}
        total_samples_per_global_batch = sum(self.samples_per_task[t] for t in sorted_tasks[:tasks_per_batch])
        self.total_batches = num_batches or max(1, dataset_size // total_samples_per_global_batch)
        self.balanced_size = self.total_batches * self.batch_size * self.world_size
        available_tasks = set(self.upsampled_task_to_data_indices)
        self.all_possible_task_ids = [row for row in self._compute_all_possible_task_ids() if set(row) <= available_tasks]
        self.data_repeats: dict[str, dict[str, float]] = {}

    def __len__(self) -> int:
        return self.balanced_size

    def _compute_all_possible_task_ids(self) -> list[list[str]]:
        groups = [["1"], ["9", "10"], ["0", "3", "4"], ["12", "13"], ["14"], ["2", "6", "7", "8"]]
        rows = [list(comb) for comb in product(*groups)]
        random.Random(12345).shuffle(rows)
        return rows

    def _task_weight(self, _task_id: str) -> float:
        return 1.0

    def _data_multipliers(self) -> dict[str, dict[str, float]]:
        weights = {
            "0": {"0": 1.0, "9": 1.0, "1": 0.75, "10": 0.5},
            "1": {"2": 1.0, "23": 0.5, "24": 0.5, "25": 0.5, "26": 0.5, "27": 0.5, "28": 0.5, "29": 0.5},
            "2": {"2": 2.0, "3": 3.0},
            "3": {"0": 1.0, "9": 1.0, "1": 0.75, "10": 0.5},
            "4": {"4": 1.0},
            "6": {"5": 1.0, "6": 1.0},
            "7": {"7": 0.8, "8": 1.0, "11": 0.6, "12": 0.6},
            "8": {"5": 1.0, "6": 1.0},
            "9": {"13": 1.5, "14": 0.25, "15": 0.05, "16": 1.75},
            "10": {"13": 1.5, "14": 0.25, "15": 0.05, "16": 1.75},
            "12": {"20": 3.0, "21": 0.25, "18": 0.65, "22": 0.6},
            "13": {"20": 3.0, "21": 0.25, "18": 0.65, "22": 0.6},
            "14": {"19": 1.0},
            "26": {"32": 1.0},
            "27": {"32": 1.0},
        }
        if not self.use_data_weights:
            return {task_id: {data_id: 1.0 for data_id in data_ids} for task_id, data_ids in weights.items()}
        return weights

    def __iter__(self) -> Iterator[int]:
        shuffled = {}
        for task_id, data_to_indices in self.upsampled_task_to_data_indices.items():
            shuffled[task_id] = {}
            for data_id, indices in data_to_indices.items():
                if self.shuffle:
                    perm = torch.randperm(len(indices), generator=self.generator).tolist()
                    shuffled[task_id][data_id] = [indices[i] for i in perm]
                else:
                    shuffled[task_id][data_id] = indices.copy()
        positions = {task_id: {data_id: 0 for data_id in data_to_indices} for task_id, data_to_indices in shuffled.items()}
        self.data_repeats = {task_id: {data_id: 0.0 for data_id in data_to_indices} for task_id, data_to_indices in shuffled.items()}
        multipliers = self._data_multipliers()
        task_data_probs = {}
        for task_id, data_to_indices in shuffled.items():
            data_ids = sorted(data_to_indices)
            vals = torch.tensor([multipliers.get(task_id, {}).get(data_id, 1.0) for data_id in data_ids], dtype=torch.float32)
            task_data_probs[task_id] = vals / vals.sum()
        all_indices = []
        all_task_ids = list(self.upsampled_task_to_data_indices)
        task_generators = {task_id: torch.Generator(device="cpu").manual_seed(int(task_id) + self.generator.initial_seed()) for task_id in all_task_ids}
        task_probs = torch.tensor([self._task_weight(task_id) for task_id in all_task_ids], dtype=torch.float32)
        task_probs_video = torch.tensor([self._task_weight(t) if t in ["12", "13", "14"] else 0.0 for t in all_task_ids], dtype=torch.float32)
        task_probs_audio = torch.tensor([self._task_weight(t) if t in ["9", "10"] else 0.0 for t in all_task_ids], dtype=torch.float32)
        task_probs_image = torch.tensor([self._task_weight(t) if t in ["0", "1", "2", "3", "4", "6", "7", "8"] else 0.0 for t in all_task_ids], dtype=torch.float32)
        for batch_idx in range(self.total_batches):
            batch_task_ids = all_task_ids
            if self.n_task_per_batch is not None:
                scale = 1.0 / min(0.1 + (batch_idx * 0.001), 10.0)
                if self.n_task_per_batch == len(all_task_ids):
                    # Stage-1 warm-up has exactly six tasks, so every batch intentionally uses all six.
                    batch_task_ids = all_task_ids
                elif self.n_task_per_batch == 6 and self.all_possible_task_ids:
                    batch_task_ids = self.all_possible_task_ids[batch_idx % len(self.all_possible_task_ids)]
                elif self.n_task_per_batch == 3 and torch.rand(size=(1,), generator=self.generator) > 0.2:
                    batch_task_ids = [
                        self._sample_task(all_task_ids, task_probs_video, scale),
                        self._sample_task(all_task_ids, task_probs_audio, scale),
                        self._sample_task(all_task_ids, task_probs_image, scale),
                    ]
                else:
                    probs = F.softmax(task_probs * scale, dim=0)
                    batch_task_ids = [all_task_ids[i] for i in torch.multinomial(probs, self.n_task_per_batch, replacement=False, generator=self.generator).tolist()]
            device_batches = [[] for _ in range(self.world_size)]
            for task_id in batch_task_ids:
                samples_per_device = self.samples_per_task_per_device[task_id]
                data_ids = sorted(shuffled[task_id])
                n_datasets = min(len(data_ids), 2) if torch.rand(size=(1,), generator=self.generator) < 0.2 and self.n_task_per_batch is not None else 1
                selected = torch.multinomial(task_data_probs[task_id], n_datasets, replacement=False, generator=task_generators[task_id]).tolist()
                selected_data_ids = [data_ids[i] for i in selected]
                for data_i, data_id in enumerate(selected_data_ids):
                    n_samples = samples_per_device // n_datasets if data_i < n_datasets - 1 else samples_per_device - ((samples_per_device // n_datasets) * (n_datasets - 1))
                    batch = self._get_samples(task_id, data_id, n_samples * self.world_size, shuffled, positions, task_generators[task_id])
                    for rank in range(self.world_size):
                        device_batches[rank].extend(batch[rank::self.world_size])
            for rank in range(self.world_size):
                all_indices.extend(device_batches[rank])
        return iter(all_indices)

    def _sample_task(self, all_task_ids: list[str], weights: torch.Tensor, scale: float) -> str:
        probs = F.softmax(weights * scale, dim=0)
        probs[weights == 0.0] = 0.0
        return all_task_ids[torch.multinomial(probs, 1, replacement=False, generator=self.generator).item()]

    def _get_samples(self, task_id: str, data_id: str, num_samples: int, indices_dict, positions, generator) -> list[int]:
        if num_samples == 0:
            return []
        batch = []
        data_indices = indices_dict[task_id][data_id]
        data_size = len(data_indices)
        current_pos = positions[task_id][data_id]
        if (current_pos + num_samples) >= data_size:
            self.data_repeats[task_id][data_id] = math.ceil(self.data_repeats[task_id][data_id])
        if (current_pos + num_samples) > data_size and self.shuffle and data_size > 1:
            perm = torch.randperm(data_size, generator=generator).tolist()
            indices_dict[task_id][data_id] = [data_indices[i] for i in perm]
            data_indices = indices_dict[task_id][data_id]
            current_pos = 0
        for i in range(num_samples):
            batch.append(data_indices[(current_pos + i) % data_size])
        positions[task_id][data_id] = (current_pos + num_samples) % data_size
        self.data_repeats[task_id][data_id] = math.floor(self.data_repeats[task_id][data_id]) + (positions[task_id][data_id] / data_size)
        return batch
