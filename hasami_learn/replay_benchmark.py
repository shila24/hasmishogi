"""Measure compact replay and fresh-network outputs using generated shogi positions."""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from .config import TrainingConfig
from .games import get_spec
from .networks.resnet import ResNet
from .replay import ReplayBuffer, fields_for


def resident_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Linux VmRSS is required for this measurement')


def measure(capacity=1000000, batches=400):
    torch.set_num_threads(2)
    spec = get_spec('shogi')
    encoder = spec.make_encoder()
    rng = np.random.default_rng(64)
    game = spec.create_game('python')
    samples = []
    try:
        for _ in range(128):
            mask = encoder.legal_mask(game)
            policy = np.zeros(spec.action_size, np.float32)
            policy[mask > 0] = rng.dirichlet(np.ones(np.count_nonzero(mask))).astype(np.float32)
            samples.append(dict(planes=encoder.encode(game), mask=mask, policy=policy,
                                value=np.float32(rng.uniform(-1, 1))))
            game.play(int(rng.choice(game.legal_actions())))
            if game.outcome.terminal:
                game.close()
                game = spec.create_game('python')
    finally:
        game.close()
    fields = fields_for(spec, encoder.num_planes)
    before = ReplayBuffer(1, fields).sample_nbytes
    baseline_rss = resident_bytes()
    replay = ReplayBuffer(capacity, fields, rng=np.random.default_rng(7), compact=True)
    start = time.perf_counter()
    for index in range(capacity):
        replay.add(**samples[index % len(samples)])
    fill_seconds = time.perf_counter() - start
    full_rss = resident_bytes()
    result = dict(capacity=capacity, populated=len(replay), legacy_sample_bytes=before,
                  compact_payload_bytes_per_sample=sum(f.payload_bytes for f in replay._compact_fields.values()) / capacity,
                  compact_storage_bytes=replay.nbytes(),
                  compact_storage_bytes_per_sample=replay.nbytes() / capacity,
                  resident_bytes=full_rss, baseline_resident_bytes=baseline_rss,
                  fill_seconds=fill_seconds, batch_size=256, batches=batches)
    start = time.perf_counter()
    for _ in range(batches):
        batch = replay.sample(256)
    result['sampling_seconds'] = time.perf_counter() - start
    result['samples_per_second'] = batches * 256 / result['sampling_seconds']
    del batch, replay
    gc.collect()
    result['resident_bytes_after_release'] = resident_bytes()
    config = TrainingConfig.load(Path(__file__).resolve().parents[1] / 'configs/shogi-alphazero-v2.json')
    torch.manual_seed(config.run.seed)
    network = ResNet(num_planes=encoder.num_planes, board_shape=spec.board_shape,
                     action_size=spec.action_size, **config.network.params).eval()
    means, ratios = [], []
    with torch.no_grad():
        for sample in samples:
            logits, value = network(torch.from_numpy(sample['planes'][None]))
            legal = torch.from_numpy(sample['mask'][None]) > 0
            logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=1)
            entropy = -(logp.exp() * logp.masked_fill(~legal, 0)).sum(1)
            means.append(float(value.abs().item()))
            ratios.append(float((entropy / legal.sum(1).float().log()).item()))
    result.update(initial_mean_absolute_value=float(np.mean(means)),
                  initial_policy_entropy_ratio=float(np.mean(ratios)),
                  minimum_policy_entropy_ratio=min(ratios), positions=len(samples))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capacity', type=int, default=1000000)
    parser.add_argument('--batches', type=int, default=400)
    args = parser.parse_args()
    print(json.dumps(measure(args.capacity, args.batches), indent=2))


if __name__ == '__main__':
    main()
