"""Measure small generated Hasami replay buffers and extrapolate their memory use."""

import argparse
import json
from pathlib import Path
import platform
import time


def generated_samples(count=128, seed=65):
    """Return seeded legal positions and their horizontal mirrors with float32 targets."""
    import numpy as np
    from hasami_learn.games import get_spec

    spec = get_spec("hasami")
    encoder = spec.make_encoder()
    rng = np.random.default_rng(seed)
    samples = []
    game = spec.create_game("python")
    try:
        for _ in range(count):
            mask = encoder.legal_mask(game)
            policy = np.zeros(spec.action_size, np.float32)
            policy[mask > 0] = rng.dirichlet(np.ones(np.count_nonzero(mask)))
            row = dict(planes=encoder.encode(game), mask=mask, policy=policy,
                       value=np.float32(rng.uniform(-1, 1)))
            samples.append(row)
            samples.append(dict(planes=encoder.flip_horizontal(row["planes"]),
                                mask=encoder.flip_horizontal_policy(mask),
                                policy=encoder.flip_horizontal_policy(policy),
                                value=row["value"]))
            game.play(int(rng.choice(game.legal_actions())))
            if game.outcome.terminal:
                game.close()
                game = spec.create_game("python")
    finally:
        game.close()
    return samples


def resident_bytes():
    """Read the process's current Linux resident memory in bytes."""
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Linux VmRSS is required for this measurement")


def measure(storage, capacity=8192):
    """Fill at most 8192 rows; estimate a million rows without allocating them."""
    import numpy as np
    import torch
    from hasami_learn.games import get_spec
    from hasami_learn.replay import ReplayBuffer, fields_for

    if not 1 <= capacity <= 8192:
        raise ValueError("measurement capacity must be between 1 and 8192")
    torch.set_num_threads(2)
    samples = generated_samples()
    spec = get_spec("hasami")
    fields = fields_for(spec, spec.make_encoder().num_planes)
    before = resident_bytes()
    replay = ReplayBuffer(capacity, fields, compact=storage == "compact")
    start = time.perf_counter()
    for index in range(capacity):
        replay.add(**samples[index % len(samples)])
    seconds = time.perf_counter() - start
    after = resident_bytes()
    payload = (sum(field.payload_bytes for field in replay._compact_fields.values())
               if replay.compact else replay.nbytes())
    return dict(
        storage=storage, python=platform.python_version(), numpy=np.__version__,
        torch=torch.__version__, capacity=capacity, populated=len(replay),
        generated_positions=len(samples) // 2, mirrored_positions=len(samples) // 2,
        seed=65, payload_bytes_per_sample=payload / capacity,
        accounted_storage_bytes=replay.nbytes(),
        accounted_bytes_per_sample=replay.nbytes() / capacity,
        baseline_resident_bytes=before, filled_resident_bytes=after,
        resident_increase_bytes=after - before, fill_seconds=seconds,
        estimated_million_storage_bytes=round(replay.nbytes() / capacity * 1_000_000),
        estimated_million_resident_bytes=round(before + (after - before) / capacity * 1_000_000),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", choices=("legacy", "compact"), required=True)
    parser.add_argument("--capacity", type=int, default=8192)
    args = parser.parse_args()
    print(json.dumps(measure(args.storage, args.capacity), indent=2))


if __name__ == "__main__":
    main()
