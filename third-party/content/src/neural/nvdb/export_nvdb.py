# LightweightVK
#
# Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes a `train_nvdb.py` checkpoint as `clouds.nvdb`: 8-bit latents and detail with one range per channel, folded into the
first layer, and the network as float and distilled into int8 TOSA (`MLPQ`, as in `ARM_002_NeuralOIT`).

Little-endian: `LVKN`, version 2, clouds, voxels per latent node, latent channels, detail texels, detail channels, periods,
hidden neurons (uint32), warp (float); periods; a 3x3 rotation per period; lower bounds and ranges of detail and latents; detail
bytes, x innermost; float layers; output scale, `MLPQ` size and blob padded to 4; per cloud size in leaves, number of leaves,
a bit per leaf (x innermost), latent nodes per leaf and their bytes.

`python export_nvdb.py [checkpoint] [output]`, by default `content/nvdb_train/nvdb.pt` and `content/src/nvdb/clouds.nvdb`."""
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TOOLS))
NVDB = os.path.abspath(os.path.join(TOOLS, '..', '..', 'nvdb'))

from tosa_int8 import quantizeMultiplier, rescale, roundSte

SRC = os.path.abspath(os.path.join(TOOLS, '..', '..', '..', 'nvdb_train'))
dev = 'cuda'
MAGIC_MLPQ = 0x51504C4D
ZP = -128


def sampleGrid(grid, coords):
    return F.grid_sample(grid[None], coords.flip(-1)[None, :, None, None, :], mode='bilinear', align_corners=True)[0, :, :, 0, 0].T


def weightScale(weight):
    return weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0


def forwardQuantized(layers, x, limits):
    step = 1.0 / 255.0
    x = roundSte(x.clamp(0.0, 1.0) * 255.0) * step
    for i, layer in enumerate(layers):
        scale = weightScale(layer.weight.detach())
        weight = roundSte(layer.weight / scale) * scale
        biasScale = step * scale[:, 0]
        bias = roundSte(layer.bias / biasScale) * biasScale
        y = F.linear(x, weight, bias)
        step = limits[i] / 255.0
        x = roundSte(y / step).clamp(0.0, 255.0) * step
    return x


def quantizeNetwork(layers, limits):
    out = []
    inputScale = 1.0 / 255.0
    for i, layer in enumerate(layers):
        weight = layer.weight.detach().cpu().numpy().astype(np.float32)
        bias = layer.bias.detach().cpu().numpy().astype(np.float64)
        scale = weightScale(torch.from_numpy(weight)).numpy()[:, 0]
        weights = np.clip(np.round(weight / scale[:, None]), -127, 127).astype(np.int8)
        biases = np.round(bias / (inputScale * scale.astype(np.float64)))
        assert np.abs(biases).max() < 2 ** 31
        outputScale = limits[i] / 255.0
        multiplier, shift = quantizeMultiplier(inputScale * scale / outputScale)
        out.append((weights, biases.astype(np.int32), multiplier, shift))
        inputScale = outputScale
    return out


def runInteger(quantized, inputs, limit):
    q = np.clip(np.round(inputs.astype(np.float64) * 255.0) + ZP, -128, 127).astype(np.int8)
    for weights, biases, multiplier, shift in quantized:
        acc = (q.astype(np.int64) - ZP) @ weights.astype(np.int64).T + biases.astype(np.int64)
        assert np.abs(acc).max() < 2 ** 31
        q = rescale(acc, multiplier, shift, ZP).astype(np.int8)
    return (q.astype(np.float32) - ZP) / 255.0 * limit


def main():
    ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(SRC, 'nvdb.pt'), map_location='cpu')
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(NVDB, 'clouds.nvdb')
    a = ck['args']
    S, C, P, Cd = a.get('spacing', 8), a['channels'], a['detail_size'], a['detail_channels']
    periods = ck['periods']
    rotations = [r.to(dev) for r in ck['rotations']]
    assert S == 8 and C == 4 and Cd == 4
    torch.manual_seed(0)

    lats = ck['latents']
    lo = torch.stack([l.amin(dim=(1, 2, 3)) for l in lats]).amin(0)
    hi = torch.stack([l.amax(dim=(1, 2, 3)) for l in lats]).amax(0)
    latLo, latRange = lo, hi - lo
    latQ = [torch.round((l - lo[:, None, None, None]) / latRange[:, None, None, None] * 255).to(torch.uint8) for l in lats]
    detail = ck['detail']
    dLo = detail.amin(dim=(1, 2, 3))
    dRange = detail.amax(dim=(1, 2, 3)) - dLo
    detailQ = torch.round((detail - dLo[:, None, None, None]) / dRange[:, None, None, None] * 255).to(torch.uint8)

    mlp = torch.nn.Sequential(torch.nn.Linear(C + len(periods) * Cd, a['hidden']), torch.nn.ReLU(), torch.nn.Linear(a['hidden'], a['hidden']),
                              torch.nn.ReLU(), torch.nn.Linear(a['hidden'], 1))
    mlp.load_state_dict(ck['mlp'])
    mlp = mlp.to(dev)

    inLo = torch.cat([latLo] + [dLo] * len(periods)).to(dev)
    inRange = torch.cat([latRange] + [dRange] * len(periods)).to(dev)
    levels = [detailQ.to(dev).float()]
    while levels[-1].shape[-1] > 1:
        levels.append(torch.floor(F.avg_pool3d(levels[-1][None], 2)[0] + 0.5))
    levels = [l / 255 for l in levels]

    def sampleLevel(tex, m):
        n = tex.shape[-1]
        padded = F.pad(tex[None], (0, 1, 0, 1, 0, 1), mode='circular')[0]
        return sampleGrid(padded, torch.remainder(m, n) / n * 2 - 1)

    def sampleDetail(u, lod):
        lod = min(max(lod, 0.0), len(levels) - 1.0)
        j = int(math.floor(lod))
        f = lod - j
        a_ = sampleLevel(levels[j], (u + 0.5) / 2 ** j - 0.5)
        if f < 1e-6:
            return a_
        return a_ + (sampleLevel(levels[j + 1], (u + 0.5) / 2 ** (j + 1) - 0.5) - a_) * f

    samples = []
    leafData = []
    for k in range(len(lats)):
        d = np.load(f'{SRC}/cloud_{k + 1:02d}.npz')
        coords, dl = d['coords'], d['dimsLeaves']
        leafData.append((coords, dl))
        lc = torch.from_numpy(coords).to(dev)
        G = torch.tensor(lats[k].shape[1:], device=dev).float()
        for lod in range(4):
            n = 8 >> lod
            cv = lc[torch.randint(0, len(lc), (100000,), device=dev)] * n + torch.randint(0, n, (100000, 3), device=dev)
            p = (cv.float() + 0.5) * 2 ** lod - 0.5
            tz = sampleGrid((latQ[k].float() / 255).to(dev), (p / S) / (G - 1) * 2 - 1)
            z = latLo.to(dev) + latRange.to(dev) * tz
            x = p + 0.5 + torch.tanh(z[:, :3]) * a['warp']
            feats = [tz]
            for i in range(len(periods)):
                feats.append(sampleDetail((x @ rotations[i]) / periods[i] + 7.3 * i, lod - math.log2(periods[i])))
            samples.append(torch.cat(feats, -1))
    inputs = torch.cat(samples)

    folded = [torch.nn.Linear(16, a['hidden']), torch.nn.Linear(a['hidden'], a['hidden']), torch.nn.Linear(a['hidden'], 1)]
    with torch.no_grad():
        folded[0].weight.copy_(mlp[0].weight * inRange[None])
        folded[0].bias.copy_(mlp[0].bias + mlp[0].weight @ inLo)
        folded[1].load_state_dict(mlp[2].state_dict())
        folded[2].load_state_dict(mlp[4].state_dict())
    folded = [l.to(dev) for l in folded]
    with torch.no_grad():
        h1 = torch.relu(folded[0](inputs))
        h2 = torch.relu(folded[1](h1))
        target = torch.relu(folded[2](h2))
        limits = [float(torch.quantile(h1.flatten()[:8000000], 0.9999)), float(torch.quantile(h2.flatten()[:8000000], 0.9999)),
                  float(target.max())]
        ptq = forwardQuantized(folded, inputs, limits)
        print(f'limits {limits}, float density mean {float(target.mean()):.4f}, PTQ rmse {float(((ptq - target) ** 2).mean()) ** 0.5:.5f}')
    params = [p for l in folded for p in l.parameters()]
    opt = torch.optim.Adam(params, lr=2e-4)
    epochs, batch = 12, 1 << 16
    for epoch in range(epochs):
        perm = torch.randperm(len(inputs), device=dev)
        for i in range(0, len(inputs), batch):
            idx = perm[i:i + batch]
            loss = F.mse_loss(forwardQuantized(folded, inputs[idx], limits), target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        qat = forwardQuantized(folded, inputs, limits)
    quantized = quantizeNetwork(folded, limits)
    check = runInteger(quantized, inputs[:500000].cpu().numpy(), limits[2])
    t = target[:500000, None].cpu().numpy().reshape(-1, 1)
    print(f'QAT rmse {float(((qat - target) ** 2).mean()) ** 0.5:.5f}, integer rmse {float(((check - t) ** 2).mean()) ** 0.5:.5f}, '
          f'integer vs fake-quant max {float(np.abs(check - qat[:500000].cpu().numpy()).max()):.5f}')

    blob = np.array([MAGIC_MLPQ, 16, 3, ZP & 0xFFFFFFFF] + [v for w, _, _, _ in quantized for v in (w.shape[0], 1, ZP & 0xFFFFFFFF)],
                    np.uint32).tobytes()
    for weights, biases, multiplier, shift in quantized:
        blob += np.ascontiguousarray(weights, np.int8).tobytes() + np.ascontiguousarray(biases, np.int32).tobytes()
        blob += np.ascontiguousarray(multiplier, np.int32).tobytes() + np.ascontiguousarray(shift, np.int8).tobytes()

    total = 0
    with open(out, 'wb') as f:
        f.write(struct.pack('<4s8If', b'LVKN', 2, len(lats), S, C, P, Cd, len(periods), a['hidden'], a['warp']))
        f.write(np.array(periods, '<f4').tobytes())
        for r in ck['rotations']:
            f.write(r.numpy().astype('<f4').tobytes())
        f.write(dLo.numpy().astype('<f4').tobytes())
        f.write(dRange.numpy().astype('<f4').tobytes())
        f.write(latLo.numpy().astype('<f4').tobytes())
        f.write(latRange.numpy().astype('<f4').tobytes())
        f.write(detailQ.permute(3, 2, 1, 0).contiguous().numpy().tobytes())
        sd = ck['mlp']
        for key in ('0.weight', '0.bias', '2.weight', '2.bias', '4.weight', '4.bias'):
            f.write(sd[key].numpy().astype('<f4').tobytes())
        f.write(struct.pack('<fI', limits[2], len(blob)))
        f.write(blob)
        f.write(b'\0' * (-f.tell() % 4))
        shared = f.tell()
        for k, (coords, dl) in enumerate(leafData):
            leaves = np.zeros(tuple(dl), bool)
            leaves[tuple(coords.T)] = True
            nodes = np.zeros(tuple(dl + 1), bool)
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        nodes[dx:dx + dl[0], dy:dy + dl[1], dz:dz + dl[2]] |= leaves
            start = f.tell()
            f.write(struct.pack('<4I', int(dl[0]), int(dl[1]), int(dl[2]), len(coords)))
            f.write(np.packbits(leaves.transpose(2, 1, 0).reshape(-1), bitorder='little').tobytes())
            values = latQ[k].permute(3, 2, 1, 0).numpy()[nodes.transpose(2, 1, 0)]
            f.write(struct.pack('<I', len(values)))
            f.write(values.tobytes())
            total += len(coords) * 1024
        size = f.tell()
    print(f'{out}: {size / 1e6:.3f} MB ({shared / 1e3:.0f} KB shared), x{total / size:.0f} vs float16 leaves')


if __name__ == '__main__':
    main()
