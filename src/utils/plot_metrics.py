import os, sys, json
import matplotlib.pyplot as plt

def main():
    path = "runs/logs/metrics.jsonl"
    epochs, tr, vl, miou, mpa = [], [], [], [], []
    with open(path, "r") as f:
        for ln in f:
            rec = json.loads(ln)
            epochs.append(rec["epoch"])
            tr.append(rec["train_loss"])
            vl.append(rec["val_loss"])
            miou.append(rec["val_mIoU"])
            mpa.append(rec["val_mPA"])

    os.makedirs("report/figures", exist_ok=True)

    # Loss-käyrä
    plt.figure()
    plt.plot(epochs, tr, label="train_loss")
    plt.plot(epochs, vl, label="val_loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("Learning Curves (Loss)")
    plt.tight_layout(); plt.savefig("report/figures/learning_loss.png"); plt.close()

    # mIoU-käyrä
    plt.figure()
    plt.plot(epochs, miou, label="val_mIoU")
    plt.xlabel("epoch"); plt.ylabel("mIoU"); plt.legend(); plt.title("Validation mIoU")
    plt.tight_layout(); plt.savefig("report/figures/learning_mIoU.png"); plt.close()

    print("[OK] Saved plots to report/figures/")

if __name__ == "__main__":
    main()
