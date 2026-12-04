"""
PyTorch Dataset for AgroVision binary leaf-presence classification.
"""

import csv
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset

CLASS_TO_IDX: Dict[str, int] = {
    "NO_LEAF_PRESENT": 0,
    "LEAF_PRESENT": 1,
}
IDX_TO_CLASS: Dict[int, str] = {v: k for k, v in CLASS_TO_IDX.items()}


def load_manifest_rows(manifest_path: Path) -> List[Dict[str, str]]:
    """Load rows from a manifest CSV file."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class LeafPresenceDataset(Dataset):
    """Dataset reading RGB images from backend/leaf_presence/datasets/{class_label}/{local_filename}."""

    def __init__(
        self,
        rows: List[Dict[str, str]],
        datasets_dir: Path,
        transform: Optional[Callable] = None,
    ):
        self.rows = rows
        self.datasets_dir = Path(datasets_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[Any, int, Dict[str, str]]:
        row = self.rows[idx]
        label_str = row["class_label"]
        label = CLASS_TO_IDX[label_str]
        img_path = self.datasets_dir / label_str / row["local_filename"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        tensor = self.transform(rgb) if self.transform is not None else rgb
        return tensor, label, row
