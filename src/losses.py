import torch
import torch.nn as nn

#
# DiceLoss mittaa päällekkäisyyttä segmenttien välillä. Käytämme "logits=True",
# eli sisääntulo on suoraan mallin ulostulo ennen sigmoidia.

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        dims = (1,2,3)
        intersection = torch.sum(probs * targets, dims)
        union = torch.sum(probs, dims) + torch.sum(targets, dims)
        dice = (2 * intersection + self.eps) / (union + self.eps)
        loss = 1 - dice
        return loss.mean()

class DiceBCELoss(nn.Module):
    def __init__(self, dice_w=0.5, bce_w=0.5):
        super().__init__()
        self.dice = DiceLoss()
        self.bce  = nn.BCEWithLogitsLoss()
        self.dw   = dice_w
        self.bw   = bce_w

    def forward(self, logits, targets):
        return self.dw * self.dice(logits, targets) + self.bw * self.bce(logits, targets)
