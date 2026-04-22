"""Compose a self-contained Kaggle submission.py from a trained .pth checkpoint.

The produced submission.py embeds the state dict as a bz2+base64 string so the
whole agent is a single file under the 100 MB Kaggle limit.

Usage:
    python make_submission.py models/latest.pth -o submission.py
"""
from __future__ import annotations

import argparse
import base64
import bz2
import io
import pickle

import torch


TEMPLATE = '''# Self-contained Hungry Geese submission.
# Generated from a HandyRL-trained GeeseNet checkpoint.

import base64
import bz2
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TorusConv2d(nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size, bn):
        super().__init__()
        self.edge_size = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.conv = nn.Conv2d(input_dim, output_dim, kernel_size=kernel_size)
        self.bn = nn.BatchNorm2d(output_dim) if bn else None

    def forward(self, x):
        h = torch.cat([x[:, :, :, -self.edge_size[1]:], x, x[:, :, :, :self.edge_size[1]]], dim=3)
        h = torch.cat([h[:, :, -self.edge_size[0]:], h, h[:, :, :self.edge_size[0]]], dim=2)
        h = self.conv(h)
        if self.bn is not None:
            h = self.bn(h)
        return h


class GeeseNet(nn.Module):
    def __init__(self, layers={layers}, filters={filters}):
        super().__init__()
        self.conv0 = TorusConv2d(17, filters, (3, 3), True)
        self.blocks = nn.ModuleList([TorusConv2d(filters, filters, (3, 3), True) for _ in range(layers)])
        self.head_p = nn.Linear(filters, 4, bias=False)
        self.head_v = nn.Linear(filters * 2, 1, bias=False)

    def forward(self, x):
        h = F.relu_(self.conv0(x))
        for block in self.blocks:
            h = F.relu_(h + block(h))
        h_head = (h * x[:, :1]).view(h.size(0), h.size(1), -1).sum(-1)
        h_avg = h.view(h.size(0), h.size(1), -1).mean(-1)
        p = self.head_p(h_head)
        v = torch.tanh(self.head_v(torch.cat([h_head, h_avg], 1)))
        return {{'policy': p, 'value': v}}


def make_input(obses):
    b = np.zeros((17, 7 * 11), dtype=np.float32)
    obs = obses[-1]
    idx = obs['index']
    for p, pos_list in enumerate(obs['geese']):
        for pos in pos_list[:1]:
            b[0 + (p - idx) % 4, pos] = 1
        for pos in pos_list[-1:]:
            b[4 + (p - idx) % 4, pos] = 1
        for pos in pos_list:
            b[8 + (p - idx) % 4, pos] = 1
    if len(obses) > 1:
        for p, pos_list in enumerate(obses[-2]['geese']):
            for pos in pos_list[:1]:
                b[12 + (p - idx) % 4, pos] = 1
    for pos in obs['food']:
        b[16, pos] = 1
    return b.reshape(-1, 7, 11)


PARAM = {param!r}

_state_dict = pickle.loads(bz2.decompress(base64.b64decode(PARAM)))
_model = GeeseNet()
_model.load_state_dict(_state_dict)
_model.eval()

_ACTIONS = ['NORTH', 'SOUTH', 'WEST', 'EAST']
_obses = []


def agent(obs, _config):
    _obses.append(dict(obs))
    x = torch.from_numpy(make_input(_obses)).unsqueeze(0)
    with torch.no_grad():
        out = _model(x)
    p = out['policy'].squeeze(0).cpu().numpy()
    return _ACTIONS[int(np.argmax(p))]
'''


def infer_arch(state_dict) -> tuple[int, int]:
    block_ids = set()
    for k in state_dict:
        if k.startswith('blocks.'):
            block_ids.add(int(k.split('.')[1]))
    layers = (max(block_ids) + 1) if block_ids else 12
    filters = state_dict['conv0.conv.weight'].shape[0]
    return layers, filters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('model_path')
    parser.add_argument('-o', '--output', default='submission.py')
    args = parser.parse_args()

    state = torch.load(args.model_path, map_location='cpu', weights_only=True)
    # Ensure pickle-stable key order by converting to a regular OrderedDict from torch.
    layers, filters = infer_arch(state)
    print(f'embedding {args.model_path}: layers={layers} filters={filters}')

    buf = io.BytesIO()
    pickle.dump(dict(state), buf, protocol=4)
    param = base64.b64encode(bz2.compress(buf.getvalue(), 9))

    code = TEMPLATE.format(layers=layers, filters=filters, param=param)
    with open(args.output, 'w') as f:
        f.write(code)
    print(f'wrote {args.output} ({len(code):,} bytes)')


if __name__ == '__main__':
    main()
