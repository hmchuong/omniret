from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class IndexedRows:
    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def maybe_grain_dataset(rows: Sequence[dict[str, Any]], use_grain: bool = False):
    indexed = IndexedRows(rows)
    if not use_grain:
        return indexed
    try:
        from grain import python as grain
    except Exception:
        return indexed
    if hasattr(grain, "MapDataset"):
        return grain.MapDataset.source(indexed)
    return indexed
