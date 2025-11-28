import os
import random
import hashlib
import pathlib
import argparse

# Tuodaan resolve suoraan data.py:sta (pidämme pathing.py:n poissa)
from src.data import resolve_mask_name


def _sha256(path):
    p = pathlib.Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def list_valid_pairs(images_dir, masks_dir, ext=".png"):
    imgs = [f for f in os.listdir(images_dir) if f.endswith(ext)]
    valid, missing = [], []
    for img in sorted(imgs):
        if resolve_mask_name(masks_dir, img):
            valid.append(img)
        else:
            missing.append(img)
    return valid, missing


def _write_list(path, items):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(items))


def create_splits(images_dir="data/Images",
                  masks_dir="data/Labels",
                  train=320, val=40, test=40,
                  seed=42, freeze_test=True, force=False):
    """
    freeze_test=True  -> ei ylikirjoita data/splits/test.txt, jos se on olemassa.
    force=True        -> ylikirjoittaa test.txt:n (käytä tietoisesti).
    """
    test_path = "data/splits/test.txt"
    test_hash_path = "data/splits/test.sha256"

    valid, missing = list_valid_pairs(images_dir, masks_dir)
    print(f"Kelvollisia pareja: {len(valid)} | Puuttuvia maskeja: {len(missing)}")
    if missing:
        print("Esimerkkejä puuttuvista:", missing[:10])

    random.seed(seed)
    random.shuffle(valid)

    total_needed = train + val + test
    if len(valid) < total_needed:
        print(f"[WARN] Vain {len(valid)} paria — säädetään suhteessa.")
        ratio = len(valid) / total_needed
        train = int(train * ratio)
        val   = int(val * ratio)
        test  = len(valid) - train - val

    train_split = valid[:train]
    val_split   = valid[train:train+val]
    test_split  = valid[train+val:train+val+test]

    # Kirjoita train/val
    _write_list("data/splits/train.txt", train_split)
    _write_list("data/splits/val.txt",   val_split)

    # TEST: jäädytä/elä ylikirjoita
    if freeze_test and os.path.exists(test_path) and not force:
        print("[INFO] test.txt on jäädytetty; ei ylikirjoiteta.")
        # Lue olemassa oleva test-lista takaisin muistiin:
        with open(test_path, "r") as f:
            test_split = [ln.strip() for ln in f if ln.strip()]
    else:
        _write_list(test_path, test_split)
        # Päivitä hash kun test kirjoitetaan:
        h = _sha256(test_path)
        pathlib.Path(test_hash_path).write_text(h or "")
        print("test.sha256 päivitetty.")

    _write_list("data/splits/missing_masks.txt", missing)
    print("Splitit luotu: train.txt, val.txt, test.txt, missing_masks.txt")
    return train_split, val_split, test_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", default="data/Images")
    p.add_argument("--masks_dir",  default="data/Labels")
    p.add_argument("--train", type=int, default=320)
    p.add_argument("--val",   type=int, default=40)
    p.add_argument("--test",  type=int, default=40)
    p.add_argument("--seed",  type=int, default=42)
    p.add_argument("--no_freeze_test", action="store_true")
    p.add_argument("--force", action="store_true", help="ylikirjoita test.txt")
    args = p.parse_args()

    create_splits(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        train=args.train, val=args.val, test=args.test,
        seed=args.seed,
        freeze_test=not args.no_freeze_test,
        force=args.force
    )


if __name__ == "__main__":
    main()
