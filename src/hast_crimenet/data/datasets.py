from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TensorDictDataset(Dataset[dict[str, Any]]):
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        lengths = {len(value) for value in arrays.values()}
        if len(lengths) != 1:
            raise ValueError(f"Array lengths differ: {lengths}")
        self.arrays = arrays
        self.length = lengths.pop()

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        item: dict[str, Any] = {}
        for key, value in self.arrays.items():
            element = value[index]
            if key == "sample_id":
                item[key] = str(element)
            elif np.issubdtype(value.dtype, np.integer):
                item[key] = torch.as_tensor(element, dtype=torch.long)
            else:
                item[key] = torch.as_tensor(element, dtype=torch.float32)
        return item


def make_loader(
    arrays: dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        TensorDictDataset(arrays),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
