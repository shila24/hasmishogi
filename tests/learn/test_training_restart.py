"""Opt-in training defaults, lossless replay, and checkpoint compatibility."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from tests.learn._common import LearnTestCase, requires_torch


@requires_torch
class RestartNetworkTests(LearnTestCase):
    def test_legacy_initialization_is_bit_exact(self):
        import torch
        from hasami_learn.networks.resnet import ResNet
        from hasami_learn.networks.mlp import MlpNet
        from hasami_learn.networks.tilenet import TileNet

        cases = [
            (ResNet, dict(channels=8, blocks=1, hidden=16),
             "d21d3a355e9b50e19f1b4eea59e19e0fd9d3fb8cd44089dbe7c7d39669ed29ea"),
            (MlpNet, dict(hidden=16, layers=1),
             "af3dcba6e0cdceb31cd4cf59d87b9c29e75e13ea5f287a4d0ee45d6ad023d614"),
            (TileNet, dict(channels=8, hidden=16, layers=1),
             "75d2c802ced08269be2fcad9895b5e1c81d317cff371c5ec87849f9d117dedf8"),
        ]
        for factory, params, expected in cases:
            with self.subTest(network=factory.__name__):
                torch.manual_seed(197)
                network = factory(num_planes=49, board_shape=(9, 9), action_size=2188, **params)
                digest = hashlib.sha256()
                for key, value in network.state_dict().items():
                    digest.update(key.encode())
                    digest.update(value.numpy().tobytes())
                self.assertEqual(digest.hexdigest(), expected)

    def test_small_outputs_on_real_shogi_positions(self):
        import numpy as np
        import torch
        from hasami_learn.games import get_spec
        from hasami_learn.networks.resnet import ResNet

        spec = get_spec("shogi")
        game = spec.create_game("python")
        self.addCleanup(game.close)
        encoder = spec.make_encoder()
        rng = np.random.default_rng(71)
        planes, masks = [], []
        for _ in range(40):
            planes.append(encoder.encode(game))
            masks.append(encoder.legal_mask(game))
            game.play(int(rng.choice(game.legal_actions())))
            if game.outcome.terminal:
                break
        torch.manual_seed(7)
        network = ResNet(num_planes=49, action_size=2188, board_shape=(9, 9),
                         channels=32, blocks=2, policy_channels=16, value_channels=8,
                         output_init="small", aux_heads={"probe": [2]})
        network.eval()
        with torch.no_grad():
            logits, values, aux = network.forward_aux(torch.from_numpy(np.stack(planes)))
            legal = torch.from_numpy(np.stack(masks)) > 0
            logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=1)
            entropy = -(logp.exp() * logp.masked_fill(~legal, 0)).sum(1)
            ratio = entropy / legal.sum(1).float().log()
        self.assertLess(values.abs().mean().item(), 0.1)
        self.assertTrue(torch.all(ratio > 0.95))
        self.assertEqual(tuple(aux["probe"].shape), (len(planes), 2))
        network.train()
        _, value = network(torch.from_numpy(np.stack(planes)))
        value.sum().backward()
        self.assertIsNotNone(network.value_reduce[0].weight.grad)


@requires_torch
class CompactReplayTests(LearnTestCase):
    def test_real_registered_game_observations(self):
        import numpy as np
        from hasami_learn.games import get_spec
        from hasami_learn.games.base import as_v2, encode_player
        from hasami_learn.replay import ReplayBuffer, fields_for

        rng = np.random.default_rng(93)
        for name in ('hasami', 'shogi', 'riichi', 'poker', 'werewolf'):
            with self.subTest(game=name):
                spec = as_v2(get_spec(name))
                encoder = spec.make_encoder('')
                game = spec.create_game('python')
                try:
                    replay = ReplayBuffer(16, fields_for(spec, encoder.num_planes), compact=True)
                    expected = []
                    for _ in range(16):
                        if game.outcome.terminal:
                            break
                        actors = spec.actors(game)
                        actor = actors[0]
                        mask = spec.legal_mask(game, actor)
                        row = dict(planes=encode_player(encoder, game, actor), mask=mask,
                                   policy=(mask / mask.sum()).astype(np.float32), value=np.float32(.1234567))
                        replay.add(**row)
                        expected.append(row)
                        spec.step(game, {player: int(rng.choice(spec.legal_actions(game, player))) for player in actors})
                    restored = replay.all()
                    for index, row in enumerate(expected):
                        for field, value in row.items():
                            self.assertEqual(restored[field][index].tobytes(), np.asarray(value, np.float32).tobytes())
                finally:
                    game.close()

    def test_ring_resize_storage_and_special_float_bits(self):
        import numpy as np
        from hasami_learn.replay import ReplayBuffer, memory_warning

        fields = {'planes': ((32,), np.float32)}
        replay = ReplayBuffer(3, fields, compact=True)
        values = np.arange(32, dtype=np.uint32) + np.uint32(0x7fc00000)
        row = values.view(np.float32)
        replay.add(planes=row)
        self.assertEqual(replay.all()['planes'][0].tobytes(), row.tobytes())
        replay.clear()
        for value in range(4):
            replay.add(planes=np.full(32, value, np.float32))
        path = self.tmp / 'compact.npz'
        replay.save(path)
        bigger = ReplayBuffer(5, fields, compact=True)
        bigger.load(path)
        bigger.add(planes=np.full(32, 4, np.float32))
        np.testing.assert_array_equal(bigger.all()['planes'][:, 0], [1, 2, 3, 4])
        smaller = ReplayBuffer(2, fields, compact=True)
        smaller.load(path)
        np.testing.assert_array_equal(smaller.all()['planes'][:, 0], [2, 3])
        self.assertEqual(replay.nbytes(), replay.capacity_nbytes)
        self.assertIn(str(replay.nbytes()), memory_warning(replay.nbytes(), 1))
        incompatible = ReplayBuffer(3, {'planes': ((16,), np.float64)}, compact=True)
        with self.assertRaisesRegex(ValueError, 'shapes or dtypes'):
            incompatible.load(path)
        legacy = ReplayBuffer(3, fields)
        for value in range(4):
            legacy.add(planes=np.full(32, value, np.float32))
        legacy.save(path)
        bigger.load(path)
        bigger.add(planes=np.full(32, 4, np.float32))
        np.testing.assert_array_equal(bigger.all()['planes'][:, 0], [1, 2, 3, 4])

    def test_lossless_fields_persistence_and_legacy_load(self):
        import numpy as np
        from hasami_learn.replay import ReplayBuffer

        fields = {"planes": ((2, 3, 3), np.float32), "mask": ((7,), np.float32),
                  "policy": ((7,), np.float32), "value": ((), np.float32)}
        rng = np.random.default_rng(17)
        batch = {name: rng.standard_normal((5, *shape)).astype(dtype)
                 for name, (shape, dtype) in fields.items()}
        batch["planes"][0, 0, 0, 0] = -0.0
        replay = ReplayBuffer(5, fields, compact=True)
        replay.add_batch(**batch)
        for name, values in batch.items():
            self.assertEqual(replay.all()[name].tobytes(), values.tobytes())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.npz"
            replay.save(path)
            restored = ReplayBuffer(5, fields, compact=True)
            restored.load(path)
            for name, values in batch.items():
                self.assertEqual(restored.all()[name].tobytes(), values.tobytes())
            np.savez(path, __size=5, __position=0, __total=5, **batch)
            restored.load(path)
            for name, values in batch.items():
                self.assertEqual(restored.all()[name].tobytes(), values.tobytes())
        sample = replay.sample(3)
        for row in range(3):
            index = int(np.flatnonzero(batch["value"] == sample["value"][row])[0])
            for name in batch:
                self.assertEqual(sample[name][row].tobytes(), batch[name][index].tobytes())


if __name__ == "__main__":
    unittest.main()
