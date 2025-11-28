import os
import sys
import argparse
import cv2
import numpy as np
import torch

# Mahdollistaa ajon myös suoraan tiedostosta (Run ▶️), ei vain `python -m src.predict_one`
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.unet import UNet


def preprocess(img_path, size=(512, 512)):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ten = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    return img, ten


@torch.no_grad()
def infer(model, tensor, device, thr=0.5):
    model.eval()
    logits = model(tensor.to(device))
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    pred = (prob > thr).astype(np.uint8) * 255
    return pred


def overlay(image_gray, mask_pred, alpha=0.45):
    color = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
    over = color.copy()
    over[mask_pred > 0] = (0, 0, 255)  # punainen peite maskialueelle
    return cv2.addWeighted(over, alpha, color, 1 - alpha, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Syötekuvan polku")
    ap.add_argument("--model", default="runs/checkpoints/best.pt", help="Mallipainojen polku (state_dict)")
    ap.add_argument("--out",   default="report/figures/pred_one.png", help="Tallennuspolku")
    ap.add_argument("--thr",   type=float, default=0.5, help="Binarisoinnin kynnys [0..1]")
    ap.add_argument("--size",  type=int, nargs=2, default=[512, 512], help="Koon muutos W H")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_ch=1, out_ch=1, base=64).to(device)

    # Turvallinen lataus: vain painot (poistaa pickle-varoituksen)
    state = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(state)

    img_gray, ten = preprocess(args.image, size=tuple(args.size))
    pred = infer(model, ten, device, thr=args.thr)
    vis  = overlay(img_gray, pred, alpha=0.45)

    cv2.imwrite(args.out, vis)
    print(f"[OK] Saved: {args.out}")


if __name__ == "__main__":
    main()
