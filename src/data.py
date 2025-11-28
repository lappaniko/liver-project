import os
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def read_list(path: str) -> List[str]:
    """Read split file (one filename per line)."""
    with open(path, "r") as f:
        return [ln.strip() for ln in f if ln.strip()]


def resolve_mask_name(labels_dir: str, image_name: str) -> Optional[str]:
    """
    Resolve ground-truth mask filename for a given image filename.
    Convention: <stem>_mask.png  (e.g., 000.png -> 000_mask.png)
    """
    stem, _ = os.path.splitext(os.path.basename(image_name))
    cand = f"{stem}_mask.png"
    cand_path = os.path.join(labels_dir, cand)
    return cand if os.path.exists(cand_path) else None


class LiverDataset(Dataset):
    """
    Liver segmentation dataset.

    - images_dir: directory containing images (e.g., data/Images)
    - labels_dir: directory containing masks (e.g., data/Labels)
    - split_file: txt file listing image filenames (e.g., data/splits/train.txt)
    - size: (W, H) resize target for both image and mask
    - strict: if True, raise if any pair missing; otherwise skip in __init__
    - transform: optional Albumentations transform (expects keys "image","mask")
    """
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        split_file: str,
        size: Tuple[int, int] = (512, 512),
        strict: bool = True,
        transform=None
    ):
        super().__init__()
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.size = size  # (W, H)
        self.strict = strict
        self.transform = transform

        names = read_list(split_file)
        self.image_paths: List[str] = []
        self.mask_paths: List[str] = []

        for nm in names:
            img_p = os.path.join(images_dir, nm)
            mk = resolve_mask_name(labels_dir, nm)
            if mk is None:
                if strict:
                    raise FileNotFoundError(f"Mask not found for {nm}")
                else:
                    continue
            msk_p = os.path.join(labels_dir, mk)
            if not (os.path.exists(img_p) and os.path.exists(msk_p)):
                if strict:
                    raise FileNotFoundError(f"Missing pair: {img_p} / {msk_p}")
                else:
                    continue
            self.image_paths.append(img_p)
            self.mask_paths.append(msk_p)

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No valid pairs found from {split_file}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        msk_path = self.mask_paths[idx]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(img_path)
        if msk is None:
            raise FileNotFoundError(msk_path)

        # Resize to (W, H) → note cv2 takes size as (W, H)
        W, H = self.size
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST)

        # Binarize mask to {0,1}
        msk = (msk > 127).astype(np.uint8)

        # Albumentations (if provided)
        if self.transform is not None:
            out = self.transform(image=img, mask=msk)
            img, msk = out["image"], out["mask"]

        # To tensors: [1, H, W], float32
        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        msk_t = torch.from_numpy(msk.astype(np.float32)).unsqueeze(0)

        return img_t, msk_t
