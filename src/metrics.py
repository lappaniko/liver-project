import torch

#
# IoU = TP/(TP+FP+FN), PA = (TP+TN)/(TP+TN+FP+FN). Binäärinen (0/1) kynnys 0.5.

def binarize(logits, thr=0.5):
    return (torch.sigmoid(logits) > thr).float()

def iou(pred, target, eps=1e-7):
    # pred, target: [B,1,H,W] binääri
    dims = (1,2,3)
    inter = torch.sum(pred * target, dims)
    union = torch.sum((pred + target) > 0, dims).float()
    return ((inter + eps) / (union + eps)).mean()

def pa(pred, target):
    # Pixel Accuracy
    dims = (1,2,3)
    TP = torch.sum(pred * target, dims).float()
    TN = torch.sum((1 - pred) * (1 - target), dims).float()
    FP = torch.sum(pred * (1 - target), dims).float()
    FN = torch.sum((1 - pred) * target, dims).float()
    return ((TP + TN) / (TP + TN + FP + FN)).mean()

@torch.no_grad()
def evaluate_batch(logits, targets, thr=0.5):
    pred = binarize(logits, thr)
    return iou(pred, targets), pa(pred, targets)
