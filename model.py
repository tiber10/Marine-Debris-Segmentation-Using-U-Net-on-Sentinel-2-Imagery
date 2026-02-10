"""
U-Net model for 128x128 binary segmentation.
"""

import torch
import torch.nn as nn


class UNet128(nn.Module):
    """Standard U-Net for 128x128 input patches.

    Architecture: 4 encoder stages, bottleneck, 4 decoder stages with
    skip connections. Uses batch normalization after each convolution.

    Args:
        input_channels: number of input spectral bands.
        output_channels: number of output classes (1 for binary).
    """

    def __init__(self, input_channels=11, output_channels=1):
        super().__init__()

        base = 64

        # Encoder
        self.enc1 = self._conv_block(input_channels, base)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = self._conv_block(base, base * 2)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = self._conv_block(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = self._conv_block(base * 4, base * 8)
        self.pool4 = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = self._conv_block(base * 8, base * 16)

        # Decoder
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = self._conv_block(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = self._conv_block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = self._conv_block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = self._conv_block(base * 2, base)

        self.output = nn.Conv2d(base, output_channels, kernel_size=1)

    @staticmethod
    def _conv_block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return torch.sigmoid(self.output(d1))


def count_parameters(model):
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
