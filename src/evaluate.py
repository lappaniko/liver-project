import os, sys, json
import torch
from torch.utils.data import DataLoader

# Mahdollistaa ajon myös suoraan tiedostosta (Run ▶️)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.testset_guard import read_list, verify_test_hash, assert_no_overlap
from src.data import LiverDataset
from src.models.unet import UNet
from src.metrics import evaluate_batch


@torch.no_grad()
def tta_logits(model, images):  # images: [B,1,H,W] (0..1)
    """4x Test-Time Augmentation: id, hflip, vflip, hvflip (logits-keskiarvo)."""
    outs = []
    x = images
    outs.append(model(x))                                      # id
    outs.append(model(torch.flip(x, dims=[-1])))               # hflip
    outs.append(model(torch.flip(x, dims=[-2])))               # vflip
    outs.append(model(torch.flip(x, dims=[-2, -1])))           # hvflip
    # palauta flippaukset takaisin ennen keskiarvoa
    outs[1] = torch.flip(outs[1], dims=[-1])
    outs[2] = torch.flip(outs[2], dims=[-2])
    outs[3] = torch.flip(outs[3], dims=[-2, -1])
    return sum(outs) / len(outs)


@torch.no_grad()
def evaluate(model, loader, device, thr=0.5, use_tta=True):
    model.eval()
    ious, pas = [], []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = tta_logits(model, images) if use_tta else model(images)
        miou, mpa = evaluate_batch(logits, masks, thr=thr)
        ious.append(miou.item()); pas.append(mpa.item())
    return float(sum(ious)/len(ious)), float(sum(pas)/len(pas))


def main():
    # ---------- Guardit ----------
    train_l = read_list("data/splits/train.txt")
    val_l   = read_list("data/splits/val.txt")
    test_l  = read_list("data/splits/test.txt")
    assert_no_overlap(train_l, val_l, test_l)
    verify_test_hash("data/splits/test.txt", "data/splits/test.sha256")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- Malli + painot ----------
    model = UNet(in_ch=1, out_ch=1, base=64).to(device)
    ckpt = "runs/checkpoints/best.pt"
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    print(f"[INFO] Loaded {ckpt}")

    # ---------- Testidataloader ----------
    ds_test = LiverDataset("data/Images", "data/Labels", "data/splits/test.txt", size=(512, 512))
    dl_test = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    # ---------- Arviointi (TTA ON) ----------
    miou, mpa = evaluate(model, dl_test, device, thr=0.5, use_tta=True)
    print(f"[TEST] mIoU={miou:.4f} | mPA={mpa:.4f}")

    # ---------- Raporttiin ----------
    os.makedirs("report", exist_ok=True)
    with open("report/test_metrics.json", "w") as f:
        json.dump({"mIoU": miou, "mPA": mpa}, f, indent=2)
    print("[INFO] Saved: report/test_metrics.json")


if __name__ == "__main__":
    main()
