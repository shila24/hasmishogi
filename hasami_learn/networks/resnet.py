"""AlphaZero-style residual tower for the game board."""

from __future__ import annotations

import torch
from torch import nn

from ..registry import NETWORKS
from .base import AuxiliaryHeads, PolicyValueHead, init_outputs, init_weights, make_head, resolve_dimensions


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return torch.relu(x + y)


class ResNet(nn.Module):
    def __init__(self, head: str = "policy_value", num_planes: int | None = None, channels: int = 64, blocks: int = 4, head_channels: int = 4, hidden: int = 256, board_shape=None, action_size=None, aux_heads=None,
                 policy_channels=None, value_channels=None, output_init="default") -> None:
        super().__init__()
        num_planes, board_shape, action_size = resolve_dimensions(num_planes, board_shape, action_size)
        self.board_shape = board_shape
        self.action_size = action_size
        self.head = head
        self.num_planes = num_planes
        self.stem = nn.Sequential(nn.Conv2d(num_planes, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(max(1, blocks))])
        self.separate_heads = policy_channels is not None or value_channels is not None
        if self.separate_heads:
            policy_channels = head_channels if policy_channels is None else policy_channels
            value_channels = head_channels if value_channels is None else value_channels
            if head != "policy_value" or any(type(n) is not int or n < 1 for n in (policy_channels, value_channels)):
                raise ValueError("separate policy/value channels require positive integers and a policy_value head")
            self.policy_reduce = self._reduction(channels, policy_channels)
            self.value_reduce = self._reduction(channels, value_channels)
            area = board_shape[0] * board_shape[1]
            self.out = PolicyValueHead(policy_channels * area, hidden, action_size, value_channels * area)
            features = (policy_channels + value_channels) * area
        else:
            self.reduce = self._reduction(channels, head_channels)
            features = head_channels * board_shape[0] * board_shape[1]
            self.out = make_head(head, features, hidden, self.action_size)
        self.aux = AuxiliaryHeads(features, hidden, aux_heads) if aux_heads else None
        self.aux_heads = dict(self.aux.specs) if self.aux is not None else {}
        self.apply(init_weights)
        init_outputs(self.out, output_init)

    @staticmethod
    def _reduction(channels, width):
        return nn.Sequential(nn.Conv2d(channels, width, 1, bias=False), nn.BatchNorm2d(width),
                             nn.ReLU(inplace=True), nn.Flatten())

    def forward(self, x: torch.Tensor):
        # x: (B, C, H, W) -> tower (B, channels, H, W) -> (B, head_channels*H*W) -> heads
        tower = self.tower(self.stem(x))
        if self.separate_heads:
            return (self.out.policy(self.policy_reduce(tower)),
                    self.out.value(self.value_reduce(tower)).squeeze(-1))
        return self.out(self.reduce(tower))

    def forward_aux(self, x: torch.Tensor):
        tower = self.tower(self.stem(x))
        if self.separate_heads:
            policy_features, value_features = self.policy_reduce(tower), self.value_reduce(tower)
            head = self.out.policy(policy_features)
            value = self.out.value(value_features).squeeze(-1)
            # Auxiliary outputs read the concatenation of both reduced feature vectors.
            features = torch.cat((policy_features, value_features), dim=1)
        else:
            features = self.reduce(tower)
            head, value = self.out(features)
        return head, value, (self.aux(features) if self.aux is not None else {})


NETWORKS.register("resnet", ResNet)
