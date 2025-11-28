import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))

class Up(nn.Module):
    """
    Upsample + concat (kanava- ja kokoturvallinen):
    - ConvTranspose2d: in_ch -> out_ch (spatiaalinen 2x)
    - concat skip: [out_ch] + [skip_ch] -> DoubleConv(out_ch + skip_ch, out_ch)
    """
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Pieni varmistus, jos mitat heittävät 1px (harvinaista 512-koolla)
        if x.shape[-2:] != skip.shape[-2:]:
            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            if dh != 0 or dw != 0:
                skip = skip[..., max(0, dh//2): skip.shape[-2]-max(0, (dh+1)//2),
                            max(0, dw//2): skip.shape[-1]-max(0, (dw+1)//2)]
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    """
    U-Net (A2): 64–128–256–512 + 1024 bottleneck.
    Encoder: 512→256→128→64→32
    Decoder: 32→64 (skip x4) →128 (skip x3) →256 (skip x2) →512 (skip x1)
    """
    def __init__(self, in_ch=1, out_ch=1, base=64):
        super().__init__()
        # Encoder (4 downsamplea)
        self.inc   = DoubleConv(in_ch, base)          # x1:  64 @ 512x512
        self.down1 = Down(base,   base*2)             # x2: 128 @ 256x256
        self.down2 = Down(base*2, base*4)             # x3: 256 @ 128x128
        self.down3 = Down(base*4, base*8)             # x4: 512 @  64x64
        self.down4 = Down(base*8, base*16)            # x5: 1024 @ 32x32

        # Bottleneck
        self.bot   = DoubleConv(base*16, base*16)     # 1024 @ 32x32

        # Decoder (up + oikea skip)
        self.up1 = Up(in_ch=base*16, skip_ch=base*8,  out_ch=base*8)   # 32→64,  skip x4 (512ch)
        self.up2 = Up(in_ch=base*8,  skip_ch=base*4,  out_ch=base*4)   # 64→128, skip x3 (256ch)
        self.up3 = Up(in_ch=base*4,  skip_ch=base*2,  out_ch=base*2)   # 128→256,skip x2 (128ch)
        self.up4 = Up(in_ch=base*2,  skip_ch=base,    out_ch=base)     # 256→512,skip x1 (64ch)

        self.outc = nn.Conv2d(base, out_ch, kernel_size=1)             # logits

    def forward(self, x):
        x1 = self.inc(x)      # 64,  512x512
        x2 = self.down1(x1)   # 128, 256x256
        x3 = self.down2(x2)   # 256, 128x128
        x4 = self.down3(x3)   # 512,  64x64
        x5 = self.down4(x4)   # 1024, 32x32

        xb = self.bot(x5)     # 1024, 32x32

        x  = self.up1(xb, x4) # -> 64x64
        x  = self.up2(x,  x3) # -> 128x128
        x  = self.up3(x,  x2) # -> 256x256
        x  = self.up4(x,  x1) # -> 512x512

        return self.outc(x)   # logits (älä lisää Sigmoidia täällä)
