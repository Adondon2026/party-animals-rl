"""ResNet-18 feature encoder with torchvision-compatible parameter names."""

import warnings
from http.client import HTTPException
from pickle import UnpicklingError

import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm2d(outputs),
        )

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y += self.downsample(x)
        return self.relu(y)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, padding=1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer2(self.layer1(x))
        x = self.layer4(self.layer3(x))
        return torch.flatten(self.avgpool(x), 1)


RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def build_encoder(pretrained=False):
    """Return the encoder and whether ImageNet initialization actually succeeded."""
    if not pretrained:
        return ResNet18(), False
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except (ImportError, OSError, RuntimeError, AttributeError):
        resnet18 = None
    try:
        if resnet18 is not None:
            encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            encoder.fc = nn.Identity()
            return encoder, True
        state = torch.hub.load_state_dict_from_url(
            RESNET18_URL, map_location="cpu", check_hash=True, weights_only=True,
        )
    except (OSError, HTTPException, RuntimeError, EOFError, UnpicklingError) as exc:
        warnings.warn(f"ImageNet 权重获取失败，改用随机初始化。请检查网络或权重缓存。{exc}",
                      RuntimeWarning, stacklevel=2)
        return ResNet18(), False
    encoder = ResNet18()
    # Do not hide missing or unexpected backbone tensors behind an offline fallback.
    encoder.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")}, strict=True)
    return encoder, True
