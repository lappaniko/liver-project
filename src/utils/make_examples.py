import os, sys, cv2, json, numpy as np, torch, argparse

# Mahdollistaa ajon suoraan (Run ▶️) tai `python -m src.utils.make_examples`
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import resolve_mask_name  # käytetään maskipolun ratkaisuun
from src.models.unet import UNet

def read_list(path):
    with open(path, "r") as f:
        return [ln.strip() for ln in f if ln.strip()]

def load_pair(images_dir, masks_dir, name, size=(512,512)):
    img_p = os.path.join(images_dir, name)
    mask_name = resolve_mask_name(masks_dir, name)
    if mask_name is None:
        raise FileNotFoundError(f"Mask not found for {name}")
    msk_p = os.path.join(masks_dir, mask_name)

    img = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
    msk = cv2.imread(msk_p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(img_p)
    if msk is None:
        raise FileNotFoundError(msk_p)

    img_r = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    msk_r = cv2.resize(msk, size, interpolation=cv2.INTER_NEAREST)
    msk_bin = (msk_r > 127).astype(np.uint8)

    ten = torch.from_numpy(img_r.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    return img_r, msk_bin, ten

@torch.no_grad()
def predict_one(model, tensor, device, thr=0.5):
    model.eval()
    logits = model(tensor.to(device))
    prob = torch.sigmoid(logits)[0,0].cpu().numpy()
    pred = (prob > thr).astype(np.uint8)
    return pred

def overlay(image_gray, mask_bin, color=(0,0,255), alpha=0.45):
    """Piirtää läpinäkyvän värikalvon maskialueille."""
    color_img = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
    lay = color_img.copy()
    lay[mask_bin > 0] = color
    return cv2.addWeighted(lay, alpha, color_img, 1 - alpha, 0)

def iou(pred, target, eps=1e-7):
    inter = np.logical_and(pred>0, target>0).sum()
    union = np.logical_or(pred>0, target>0).sum()
    return (inter + eps) / (union + eps)

def panel3(orig_gray, gt_bin, pred_bin, miou=None):
    """Palauttaa 3-paneelisen kuvan: [orig | GT | PRED]."""
    h, w = orig_gray.shape
    vis_orig = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)
    vis_gt   = overlay(orig_gray, gt_bin, color=(0,255,0))    # vihreä = GT
    vis_pred = overlay(orig_gray, pred_bin, color=(0,0,255))  # punainen = PRED

    if miou is not None:
        txt = f"mIoU={miou:.3f}"
        for canvas in (vis_gt, vis_pred):
            cv2.putText(canvas, txt, (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

    return np.concatenate([vis_orig, vis_gt, vis_pred], axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default="data/Images")
    ap.add_argument("--masks_dir",  default="data/Labels")
    ap.add_argument("--test_list",  default="data/splits/test.txt")
    ap.add_argument("--out_dir",    default="report/figures")
    ap.add_argument("--model",      default="runs/checkpoints/best.pt")
    ap.add_argument("--k", type=int, default=3, help="montako esimerkkiä tehdään")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--size", type=int, nargs=2, default=[512,512])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Lataa malli
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_ch=1, out_ch=1, base=64).to(device)
    state = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(state)

    # Valitse k ensimmäistä testikuvaa (deterministinen)
    test_names = read_list(args.test_list)
    picks = test_names[:max(0, min(args.k, len(test_names)))]

    saved = []
    for idx, name in enumerate(picks, start=1):
        img, gt, ten = load_pair(args.images_dir, args.masks_dir, name, size=tuple(args.size))
        pred = predict_one(model, ten, device, thr=args.thr)

        score = iou(pred, gt)
        vis = panel3(img, gt, pred, miou=score)

        out_path = os.path.join(args.out_dir, f"example_{idx:03d}.png")
        cv2.imwrite(out_path, vis)
        saved.append({"name": name, "out": out_path, "mIoU": float(score)})

    # Lokita JSON (hyödyllinen raportissa)
    meta_path = os.path.join(args.out_dir, "examples_meta.json")
    with open(meta_path, "w") as f:
        json.dump(saved, f, indent=2)

    print("[OK] Saved examples:")
    for rec in saved:
        print(f" - {rec['out']}  ({rec['name']})  mIoU={rec['mIoU']:.3f}")
    print(f"[OK] Meta: {meta_path}")

if __name__ == "__main__":
    main()
