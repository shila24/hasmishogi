"""Hasami restart configuration, holdout isolation, replay, and loader regressions."""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import warnings

from tests.learn._common import LearnTestCase, requires_torch

ROOT = Path(__file__).resolve().parents[2]


@requires_torch
class HasamiRestartTests(LearnTestCase):
    def setUp(self):
        super().setUp()
        import torch

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)

    def config(self):
        from hasami_learn.config import TrainingConfig

        config = TrainingConfig.load(ROOT / "configs/tiny/hasami-alphazero-v2.json")
        config.run.output_dir = str(self.tmp)
        return config

    def assert_rows_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for name in expected:
            self.assertEqual(actual[name].dtype, expected[name].dtype, name)
            self.assertEqual(actual[name].shape, expected[name].shape, name)
            self.assertEqual(actual[name].tobytes(), expected[name].tobytes(), name)

    def test_configs_validate_without_warnings(self):
        from hasami_learn.config import TrainingConfig
        from hasami_learn.schema_validation import load_schema, validate

        schema = load_schema("training-config.schema.json")
        for relative in ("configs/hasami-alphazero-v2.json",
                         "configs/tiny/hasami-alphazero-v2.json"):
            with self.subTest(config=relative), warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter("always")
                data = json.loads((ROOT / relative).read_text())
                self.assertEqual(validate(schema, data), [])
                config = TrainingConfig.load(ROOT / relative)
                self.assertEqual(config.warnings(), [])
                self.assertEqual(TrainingConfig.from_dict(config.to_dict()).warnings(), [])
                self.assertEqual(emitted, [])
                self.assertEqual(config.game.name, "hasami")
                self.assertEqual(config.run.output_dir, "runs")
                self.assertNotIn("temperature_plies", config.to_dict()["selfplay"])
                self.assertTrue(config.selfplay.symmetry_augmentation)
                self.assertEqual(config.selfplay.truncation_value, 0.0)
        full = TrainingConfig.load(ROOT / "configs/hasami-alphazero-v2.json")
        self.assertEqual((full.run.backend, full.algorithm.params["search_backend"]), ("cpp", "cpp"))
        self.assertEqual(full.network.params, dict(channels=64, blocks=4, policy_channels=16,
                                                 value_channels=8, output_init="small"))
        self.assertEqual((full.replay.capacity, full.replay.holdout_fraction), (1_000_000, .05))
        self.assertEqual(full.evaluation.opponents, ["random", "greedy", "alphabeta:1", "alphabeta:2"])

    def test_tiny_cap_targets_and_python_search_value(self):
        self.assert_tiny_cap_targets_and_search_value("python")

    def test_tiny_cap_targets_and_native_search_value(self):
        from hasami_learn.search.native_mcts import find_library, _load_path

        try:
            _load_path(str(find_library()))
        except (RuntimeError, OSError, ValueError) as exc:
            if os.environ.get("HASAMI_REQUIRE_NATIVE") == "1":
                raise
            self.skipTest(f"Native MCTS library is not built: {exc}")
        self.assert_tiny_cap_targets_and_search_value("cpp")

    def assert_tiny_cap_targets_and_search_value(self, backend):
        import numpy as np
        from hasami_learn.search.mcts import MCTS
        from hasami_learn.search.native_mcts import NativeMCTS
        from hasami_learn.trainer import Trainer
        from scripts.benchmark import python_perft

        config = self.config()
        config.run.backend = backend
        config.algorithm.params["search_backend"] = backend
        trainer = Trainer(config, echo=False)
        self.addCleanup(trainer.close)
        learner = trainer.learner
        self.assertIsInstance(learner.search, MCTS if backend == "python" else NativeMCTS)
        self.assertEqual(learner.search.config.truncation_value, 0.0)
        game = trainer.spec.create_game(backend)
        self.addCleanup(game.close)
        self.assertEqual(len(game.legal_actions()), 63)
        self.assertEqual(python_perft(game, 2), 3717)

        with ExitStack() as stack:
            ingested = stack.enter_context(patch.object(
                learner, "ingest_trajectories", wraps=learner.ingest_trajectories))
            searched = stack.enter_context(patch.object(
                learner.search, "run_many", wraps=learner.search.run_many))
            if backend == "cpp":
                created = stack.enter_context(patch.object(
                    learner.search._lib, "mz_create", wraps=learner.search._lib.mz_create))
            stats = learner.collect(1)
        self.assertEqual(stats.truncated, config.selfplay.games_per_iteration)
        self.assertEqual(stats.games, config.selfplay.games_per_iteration)
        self.assertGreater(searched.call_count, 0)
        self.assertEqual(learner.search.config.truncation_value, 0.0)
        if backend == "cpp":
            self.assertGreater(created.call_count, 0)
            self.assertTrue(all(call.args[-1] == 0.0 for call in created.call_args_list))

        trajectories = [trajectory for call in ingested.call_args_list for trajectory in call.args[0]]
        self.assertEqual(len(trajectories), config.selfplay.games_per_iteration)
        for trajectory in trajectories:
            self.assertTrue(trajectory.truncated)
            self.assertEqual(trajectory.reason, "max_plies")
            self.assertEqual(trajectory.players, [0, 1, 0, 1])
            self.assertEqual(trajectory.rewards, [0.0, 0.0])
            self.assertEqual(trajectory.draw_value, config.selfplay.draw_value_start)
            for index, (action, mask, extra) in enumerate(zip(
                    trajectory.actions, trajectory.masks, trajectory.extras)):
                self.assertIs(type(action), int)
                self.assertEqual(mask[action], 1.0)
                self.assertEqual(trajectory.outcome_value_for(index, config.selfplay.truncation_value), 0.0)
                self.assertEqual(extra["outcome_value"], 0.0)
                self.assertEqual(extra["value_target_mix"], 0.5)
                self.assertAlmostEqual(extra["value_target"], 0.5 * extra["root_value"])
        values = np.concatenate([trainer.replay.all()["value"], learner.holdout.all()["value"]])
        self.assertTrue(np.all(values == 0))

    def test_full_network_starts_neutral_on_real_hasami_positions(self):
        import numpy as np
        import torch
        from hasami_learn import networks  # noqa: F401
        from hasami_learn.config import TrainingConfig
        from hasami_learn.games import get_spec
        from hasami_learn.registry import NETWORKS
        from scripts.benchmark import python_perft
        from tests.learn.measure_hasami_replay import generated_samples

        config = TrainingConfig.load(ROOT / "configs/hasami-alphazero-v2.json")
        spec = get_spec(config.game.name)
        encoder = spec.make_encoder(config.encoder.name)
        game = spec.create_game("python")
        self.addCleanup(game.close)
        self.assertEqual(len(game.legal_actions()), 63)
        self.assertEqual(python_perft(game, 2), 3717)
        torch.manual_seed(config.run.seed)
        network = NETWORKS.get(config.network.name)(
            num_planes=encoder.num_planes, board_shape=spec.board_shape,
            action_size=spec.action_size, **config.network.params).eval()
        samples = generated_samples(count=32)
        planes = torch.from_numpy(np.stack([row["planes"] for row in samples]))
        legal = torch.from_numpy(np.stack([row["mask"] for row in samples])) > 0
        with torch.no_grad():
            logits, values = network(planes)
            logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=1)
            entropy = -(logp.exp() * logp.masked_fill(~legal, 0)).sum(1)
            ratio = entropy / legal.sum(1).float().log()
        self.assertLess(values.abs().mean().item(), .1)
        self.assertTrue(torch.all((ratio - 1).abs() < .05))

    def test_compact_replay_preserves_real_and_mirrored_samples(self):
        import numpy as np
        from hasami_learn.games import get_spec
        from hasami_learn.replay import ReplayBuffer, fields_for
        from tests.learn.measure_hasami_replay import generated_samples

        spec = get_spec("hasami")
        encoder = spec.make_encoder()
        samples = generated_samples()
        expected = {name: np.stack([row[name] for row in samples]) for name in samples[0]}
        self.assertTrue(np.any((expected["planes"] > 0) & (expected["planes"] < 1)))
        self.assertTrue(np.any(expected["policy"] != expected["policy"].astype(np.float16)))
        self.assertTrue(np.all(expected["policy"][expected["mask"] == 0] == 0))
        for original, mirrored in zip(samples[::2], samples[1::2]):
            np.testing.assert_array_equal(mirrored["planes"], encoder.flip_horizontal(original["planes"]))
            for field in ("mask", "policy"):
                np.testing.assert_array_equal(mirrored[field], encoder.flip_horizontal_policy(original[field]))
        fields = fields_for(spec, encoder.num_planes)
        replay = ReplayBuffer(len(samples), fields, compact=True)
        replay.add_batch(**expected)
        self.assert_rows_equal(replay.all(), expected)
        path = replay.save(self.tmp / "replay.npz")
        restored = ReplayBuffer(len(samples), fields, compact=True)
        restored.load(path)
        self.assert_rows_equal(restored.all(), expected)
        sampled = restored.sample(32)
        for index, value in enumerate(sampled["value"]):
            candidates = np.flatnonzero(expected["value"] == value)
            self.assertTrue(any(all(sampled[name][index].tobytes() == expected[name][candidate].tobytes()
                                    for name in expected) for candidate in candidates))

    def test_holdout_games_bypass_horizontal_augmentation_and_optimizer(self):
        import numpy as np
        from hasami_learn.algorithms import alphazero
        from hasami_learn.selfplay import run_selfplay_game
        from hasami_learn.trainer import Trainer

        trainer = Trainer(self.config(), echo=False)
        self.addCleanup(trainer.close)
        encoder = trainer.encoder
        rng = np.random.default_rng(65)

        def actor(game, planes, mask, ply):
            policy = np.zeros(mask.shape, np.float32)
            policy[mask > 0] = rng.dirichlet(np.ones(np.count_nonzero(mask)))
            action = int(rng.choice(game.legal_actions()))
            self.assertIs(type(action), int)
            self.assertIn(action, game.legal_actions())
            return action, policy, {"root_value": .25}

        trajectories = [run_selfplay_game(actor, encoder, backend="python", max_plies=4)
                        for _ in range(4)]
        with patch.object(alphazero, "selfplay_batches", return_value=[trajectories[:2], trajectories[2:]]), \
                patch.object(alphazero, "augment", wraps=alphazero.augment) as augmentation:
            stats = trainer.learner.collect(1)
        self.assertEqual((stats.games, stats.extra["holdout_games"]), (4, 1))
        self.assertEqual((len(trainer.replay), len(trainer.learner.holdout)), (24, 4))

        def signature(planes, mask, policy):
            return planes.tobytes(), mask.tobytes(), policy.tobytes()

        def signatures(batch):
            return Counter(signature(*row) for row in zip(batch["planes"], batch["mask"], batch["policy"]))

        trained = signatures(trainer.replay.all())
        held = signatures(trainer.learner.holdout.all())
        augmented_inputs = Counter(signature(*call.args[1:4]) for call in augmentation.call_args_list)
        expected_training, expected_held = Counter(), Counter()
        for trajectory in trajectories:
            originals = [signature(*row) for row in zip(trajectory.planes, trajectory.masks, trajectory.policies)]
            mirrors = [signature(encoder.flip_horizontal(planes), encoder.flip_horizontal_policy(mask),
                                 encoder.flip_horizontal_policy(policy))
                       for planes, mask, policy in zip(trajectory.planes, trajectory.masks, trajectory.policies)]
            is_held = [row in held for row in originals]
            self.assertIn(sum(is_held), (0, len(trajectory)))
            if all(is_held):
                expected_held.update(originals)
                self.assertTrue(all(row not in trained for row in originals + mirrors))
                self.assertTrue(all(row not in augmented_inputs for row in originals))
            else:
                expected_training.update(originals + mirrors)
                self.assertTrue(all(augmented_inputs[row] == 1 for row in originals))
        self.assertEqual(trained, expected_training)
        self.assertEqual(held, expected_held)
        before = trainer.learner.holdout.all()
        with patch.object(trainer.learner.holdout, "sample", side_effect=AssertionError("holdout sampled")), \
                patch.object(trainer.replay, "sample", wraps=trainer.replay.sample) as sampled:
            update = trainer.learner.update(1)
        self.assertEqual(sampled.call_count, 1)
        self.assertTrue(np.isfinite(update.loss))
        self.assertEqual(update.extra["holdout_samples"], 4)
        self.assert_rows_equal(trainer.learner.holdout.all(), before)

    def test_tiny_train_resume_fixed_openings_and_agent_loader(self):
        import numpy as np
        from hasami.agents import AgentRegistry, SearchLimits
        from hasami.records import record_dict
        from hasami_learn import evaluation
        from hasami_learn.inference import create_agent
        from hasami_learn.manifest import load_checkpoint
        from hasami_learn.trainer import Trainer

        config = self.config()
        config.run.iterations = 1
        openings = []
        original_opening = evaluation._opening

        def record_opening(*args, **kwargs):
            opening = original_opening(*args, **kwargs)
            openings.append(opening)
            return opening

        trainer = Trainer(config, echo=False)
        try:
            with patch.object(evaluation, "_opening", side_effect=record_opening):
                checkpoint = trainer.run()
            before = trainer.replay.all(), trainer.learner.holdout.all()
            self.assertEqual((len(trainer.replay), len(trainer.learner.holdout)), (24, 4))
        finally:
            trainer.close()
        config.run.iterations = 2
        resumed = Trainer(config, resume=checkpoint, echo=False)
        self.addCleanup(resumed.close)
        self.assert_rows_equal(resumed.replay.all(), before[0])
        self.assert_rows_equal(resumed.learner.holdout.all(), before[1])
        with patch.object(evaluation, "_opening", side_effect=record_opening):
            checkpoint = resumed.run()
        self.assertEqual(resumed.iteration, 2)
        self.assertEqual((len(resumed.replay), len(resumed.learner.holdout)), (48, 8))
        self.assertEqual(len(openings), 2)
        self.assertEqual(openings[0], openings[1])
        self.assertEqual(len(openings[0]), config.evaluation.opening_plies)
        rows = [json.loads(line) for line in (resumed.run_dir / "metrics.jsonl").read_text().splitlines()]
        self.assertFalse(any(row.get("extra", {}).get("warnings") for row in rows))
        updates = [row for row in rows if row["kind"] == "update"]
        self.assertEqual([row["holdout_samples"] for row in updates], [4, 8])
        for row in updates:
            for field in ("loss", "holdout_value_loss", "holdout_policy_loss"):
                self.assertTrue(np.isfinite(row[field]))
        evaluations = [row for row in rows if row["kind"] == "evaluation"]
        self.assertEqual([row["iteration"] for row in evaluations], [1, 2])
        self.assertTrue(all(row["games"] == 2 and row["extra"]["distinct_openings"] == 1
                            for row in evaluations))
        loaded = load_checkpoint(checkpoint, "cpu")
        self.assertEqual(loaded.manifest.network["params"], config.network.params)
        agent_config = self.tmp / "agents.json"
        agent_config.write_text(json.dumps({"agents": [dict(
            id="model:restart", type="python", family="drl",
            factory="hasami_learn.inference:create_agent",
            options=dict(checkpoint=str(checkpoint), device="cpu", simulations=2))]}))
        registry = AgentRegistry()
        registry.load_config(agent_config)
        game = resumed.spec.create_game("python")
        self.addCleanup(game.close)
        original_record = record_dict(game)
        for agent in (registry.create("model:restart"), create_agent(str(checkpoint), device="cpu")):
            self.assertEqual(agent.config.fpu_reduction, .25)
            clone = game.clone()
            try:
                decision = agent.choose(clone, SearchLimits(1, 10000, 2))
                self.assertIs(type(decision.action), int)
                self.assertIn(decision.action, game.legal_actions())
            finally:
                clone.close()
        self.assertEqual(record_dict(game), original_record)

    def test_linear_bias_cleanup_preserves_every_network_state_dict(self):
        import torch
        from hasami_learn import networks  # noqa: F401
        from hasami_learn.registry import NETWORKS

        params = dict(mlp=dict(hidden=16, layers=1), resnet=dict(channels=8, blocks=1, hidden=16),
                      tilenet=dict(channels=8, layers=1, hidden=16))
        # These hashes were measured before removing action_size from Linear's bias argument.
        expected = {
            ("mlp", "policy_value"): "8b81b8238c10108e0973cf39896bfd8d13f4f41509456bffcc0b8aa5606be688",
            ("mlp", "q"): "416a8677dac33c8d3c2d4fe03b441729ac45b18b61a1245ea842c7a83fc37c75",
            ("resnet", "policy_value"): "d07e08df1aa8147815edd777860343f992d9ac8b7169fb52d9868964845c9755",
            ("resnet", "q"): "d5ae27f960b1768ea78af0130ff528e891aec76c22f512a7b713d9c033015639",
            ("tilenet", "policy_value"): "0856e673bde7f0287e5bdca4a971b7f95fdcd1308de62fdf813e342db89935ff",
            ("tilenet", "q"): "4c97a4541ce92b69a4069f714a72d1063b7b4a1f453868ad51064c8f3267d974",
        }
        self.assertEqual(set(NETWORKS.names()), set(params))
        for (name, head), expected_digest in expected.items():
            with self.subTest(network=name, head=head):
                torch.manual_seed(197)
                network = NETWORKS.get(name)(head=head, num_planes=9, board_shape=(9, 9),
                                             action_size=6561, aux_heads={"probe": [2]}, **params[name])
                digest = hashlib.sha256()
                for key, value in network.state_dict().items():
                    digest.update(key.encode())
                    digest.update(str(value.dtype).encode())
                    digest.update(str(tuple(value.shape)).encode())
                    digest.update(value.numpy().tobytes())
                self.assertEqual(digest.hexdigest(), expected_digest)


if __name__ == "__main__":
    unittest.main()
