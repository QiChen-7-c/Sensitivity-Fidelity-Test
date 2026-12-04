"""CTEFNet forecast model for El Niño sensitivity."""

import math

import torch
from einops.layers.torch import Rearrange
from torch import nn


class L0Gate(nn.Module):
    def __init__(self, channels, input_size):
        super().__init__()
        self.qz_loga = nn.Parameter(torch.empty(channels, *input_size))
        nn.init.normal_(self.qz_loga, std=0.01)

    def forward(self, x):
        mask = (self.qz_loga.sigmoid() * 1.2 - 0.1).clamp(0, 1)
        return x * mask


class BasicBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, (3, 5, 5), padding=(1, 2, 2), bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, (3, 5, 5), padding=(1, 2, 2), bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.downsample = nn.Conv3d(in_channels, out_channels, 1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(y)) + residual)


class CTEFNet(nn.Module):
    def __init__(self, input_size=(120, 180), in_channels=9, dim=256, head=4, depth=6,
                 dim_feedforward=256, obs_time=12, pred_time=24, num_index=1):
        super().__init__()
        self.obs_time, self.pred_time, self.num_index = obs_time, pred_time, num_index
        self.input_reg = L0Gate(in_channels, input_size)
        layers = [nn.Conv3d(in_channels, 64, (3, 4, 8), padding="same"),
                  nn.BatchNorm3d(64), nn.ReLU(), nn.AvgPool3d((1, 2, 2))]
        for cin, cout in [(64, 64), (64, 64), (64, 128), (128, 256)]:
            layers.extend([BasicBlock3D(cin, cout), nn.AvgPool3d((1, 2, 2))])
        self.conv = nn.Sequential(*layers, nn.AdaptiveAvgPool3d((None, 1, 1)),
                                  Rearrange("b c t h w -> b t c h w"), nn.Flatten(2), nn.Linear(256, dim))

        position = torch.arange(obs_time + pred_time)[:, None]
        angles = position * torch.exp(torch.arange(0, dim, 2) * (-math.log(10000) / dim))
        self.register_buffer("time_embedding", torch.stack((angles.sin(), angles.cos()), -1).flatten(1)[None])
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, head, dim_feedforward, dropout=0, batch_first=True), depth)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(dim, head, dim_feedforward, dropout=0, batch_first=True), depth)
        self.deocder_head = nn.Sequential(nn.Linear(dim, num_index))  # Name used in the checkpoint.
        self.encoder_head = nn.Sequential(nn.Linear(obs_time * dim, pred_time * num_index))
        self.res = nn.Parameter(torch.rand(dim))
        self.res_norm = nn.LayerNorm(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        if self.training:
            raise RuntimeError("Call eval() to use the CTEFNet forecast model.")
        src = self.conv(self.input_reg(x).transpose(1, 2))
        memory = self.encoder(self.norm(src) + self.time_embedding[:, :self.obs_time])
        target = src[:, -1:]
        for step in range(self.pred_time):
            positions = self.time_embedding[:, self.obs_time:self.obs_time + step + 1]
            decoded = self.decoder(self.norm(target) + positions, memory)
            if step + 1 < self.pred_time:
                target = torch.cat((target, decoded[:, -1:]), dim=1)

        skip = self.encoder_head(self.res_norm(memory + src * self.res).flatten(1))
        return self.deocder_head(decoded).transpose(1, 2) + skip.reshape(-1, self.num_index, self.pred_time)
