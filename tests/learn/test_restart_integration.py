"""Whole-game holdouts, fixed evaluation openings, and opt-in checkpoint consumers."""

import copy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tests.learn._common import LearnTestCase, requires_torch

ROOT = Path(__file__).resolve().parents[2]


@requires_torch
class RestartIntegrationTests(LearnTestCase):
    def config(self):
        from hasami_learn.config import TrainingConfig

        config = TrainingConfig.load(ROOT / 'configs/tiny/shogi-alphazero-v2.json')
        config.run.output_dir = str(self.tmp)
        return config

    def test_warning_channel_and_v2_config(self):
        from hasami_learn.config import TrainingConfig
        from hasami_learn.trainer import Trainer

        data = json.loads((ROOT / 'configs/shogi-alphazero.json').read_text())
        config = TrainingConfig.from_dict(copy.deepcopy(data))
        self.assertEqual(config.algorithm.params['temperature_plies'], 30)
        self.assertEqual(len(config.warnings()), 1)
        self.assertIn('selfplay.temperature_plies=20', config.warnings()[0])
        self.assertIn('algorithm.params.temperature_plies=30 is used', config.warnings()[0])
        v2 = TrainingConfig.load(ROOT / 'configs/shogi-alphazero-v2.json')
        self.assertEqual(v2.warnings(), [])
        self.assertEqual(TrainingConfig.from_dict(v2.to_dict()).warnings(), [])
        self.assertNotIn('temperature_plies', v2.to_dict()['selfplay'])
        tiny = self.config()
        data = tiny.to_dict()
        data['selfplay']['temperature_plies'] = 20
        with_warning = Trainer(TrainingConfig.from_dict(data), echo=False)
        with_warning.close()
        rows = [json.loads(line) for line in (with_warning.run_dir / 'metrics.jsonl').read_text().splitlines()]
        warnings = [warning for row in rows for warning in row.get('extra', {}).get('warnings', [])]
        self.assertEqual(len(warnings), 1)

    def test_train_resume_evaluate_and_play_loaders(self):
        import numpy as np
        from hasami.agents import SearchLimits
        from hasami_learn.inference import create_agent, stored_fpu_params
        from hasami_learn.manifest import load_checkpoint
        from hasami_learn.parallel import _run_worker
        from hasami_learn.trainer import Trainer
        from shogi.gui_support import load_strong_agent
        from shogi.usi import USIEngine

        config = self.config()
        config.run.iterations = 1
        trainer = Trainer(config, echo=False)
        checkpoint = trainer.run()
        before_train, before_holdout = trainer.replay.all(), trainer.learner.holdout.all()
        self.assertEqual((len(trainer.replay), len(trainer.learner.holdout)), (12, 4))
        trainer.close()
        config.run.iterations = 2
        resumed = Trainer(config, resume=checkpoint, echo=False)
        self.addCleanup(resumed.close)
        for name in before_train:
            np.testing.assert_array_equal(resumed.replay.all()[name], before_train[name])
            np.testing.assert_array_equal(resumed.learner.holdout.all()[name], before_holdout[name])
        checkpoint = resumed.run()
        self.assertEqual(resumed.iteration, 2)
        self.assertEqual((len(resumed.replay), len(resumed.learner.holdout)), (24, 8))
        rows = [json.loads(line) for line in (resumed.run_dir / 'metrics.jsonl').read_text().splitlines()]
        updates = [row for row in rows if row['kind'] == 'update']
        self.assertEqual([row['holdout_samples'] for row in updates], [4, 8])
        from hasami_learn.progress import summarize_run, render_html
        progress = summarize_run(resumed.run_dir)
        self.assertEqual(progress['losses']['holdout_value_loss']['value'], updates[-1]['holdout_value_loss'])
        self.assertIn('検証価値損失', render_html(progress))
        from hasami_learn.schema_validation import validate, load_schema
        for row in rows:
            self.assertEqual(validate(load_schema('training-metrics.schema.json'), row), [])
        loaded = load_checkpoint(checkpoint, 'cpu')
        self.assertEqual(loaded.manifest.network['params']['policy_channels'], 4)
        self.assertEqual(stored_fpu_params(loaded.manifest), {'fpu_reduction': .25})
        agent = create_agent(str(checkpoint), device='cpu')
        self.assertEqual(agent.config.fpu_reduction, .25)
        game = resumed.spec.create_game('python')
        self.addCleanup(game.close)
        limits = SearchLimits(1, 10000, 2)
        self.assertIn(agent.choose(game, limits).action, resumed.spec.legal_actions(game, 0))
        gui_agent = load_strong_agent(str(checkpoint), device='cpu', simulations=2)
        self.assertIn(gui_agent.choose(game, limits).action, game.legal_actions())
        usi = USIEngine(output=io.StringIO(), backend='python')
        self.addCleanup(usi.game.close)
        options = dict(usi.options, Model=str(checkpoint))
        self.assertIn(usi._agent(options).choose(game, limits).action, game.legal_actions())
        job = resumed.learner._selfplay_job(3)
        trajectories = _run_worker(dict(job, seed=17, games=1, device_spec='cpu'))
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0].plies, 4)
        from hasami_learn.checkpoint_bundle import bundle_checkpoint
        bundle = self.tmp / 'inference-bundle'
        bundle_checkpoint(checkpoint, bundle, inference_only=True)
        self.assertFalse((bundle / 'holdout_snapshot.npz').exists())
        self.assertFalse((bundle / 'replay_snapshot.npz').exists())
        self.assertEqual(create_agent(str(bundle), device='cpu').config.fpu_reduction, .25)
        from hasami_learn.manifest import find_resume_checkpoint
        (checkpoint / 'holdout_snapshot.npz').write_bytes(b'corrupt fixture')
        recovered, skipped = find_resume_checkpoint(checkpoint)
        self.assertEqual(recovered.manifest.iteration, 1)
        self.assertTrue(any('holdout' in str(item) for item in skipped))

    def test_legacy_shared_head_loads_through_gui_and_usi(self):
        from hasami.agents import SearchLimits
        from hasami_learn.trainer import Trainer
        from shogi.gui_support import load_strong_agent
        from shogi.usi import USIEngine

        config = self.config()
        config.network.params = dict(channels=8, blocks=1, hidden=16)
        config.algorithm.params.pop('fpu_reduction')
        config.replay.compact = False
        config.replay.holdout_fraction = 0
        trainer = Trainer(config, echo=False)
        self.addCleanup(trainer.close)
        checkpoint = trainer.checkpoint(0)
        self.assertIn('reduce.0.weight', trainer.network.state_dict())
        gui = load_strong_agent(str(checkpoint), device='cpu', simulations=2)
        usi = USIEngine(output=io.StringIO(), backend='python')
        self.addCleanup(usi.game.close)
        game = trainer.spec.create_game('python')
        self.addCleanup(game.close)
        for agent in (gui, usi._agent(dict(usi.options, Model=str(checkpoint)))):
            self.assertIn(agent.choose(game, SearchLimits(1, 10000, 2)).action, game.legal_actions())

    def test_holdout_is_whole_games_and_never_used_by_optimizer(self):
        import numpy as np
        import torch
        from hasami_learn.selfplay import Trajectory
        from hasami_learn.trainer import Trainer

        config = self.config()
        trainer = Trainer(config, echo=False)
        self.addCleanup(trainer.close)
        learner = trainer.learner
        trajectories = []
        for game_id in range(4):
            trajectory = Trajectory(game_id='shogi', truncated=True, plies=3)
            for ply in range(3):
                planes = np.full((49, 9, 9), game_id + ply / 8, np.float32)
                mask = np.ones(2188, np.float32)
                trajectory.append(planes, mask, 0, ply % 2, mask / len(mask), {'root_value': .25})
            trajectories.append(trajectory)
        with patch('hasami_learn.algorithms.alphazero.selfplay_batches', return_value=[trajectories[:2], trajectories[2:]]):
            learner.collect(1)
        train_ids = set(np.floor(trainer.replay.all()['planes'][:, 0, 0, 0]).astype(int))
        held_ids = set(np.floor(learner.holdout.all()['planes'][:, 0, 0, 0]).astype(int))
        self.assertFalse(train_ids & held_ids)
        self.assertEqual(train_ids | held_ids, set(range(4)))
        self.assertEqual(len(held_ids), 1)
        before_rng = copy.deepcopy(trainer.rng.bit_generator.state)
        states = {key: value.clone() for key, value in trainer.network.state_dict().items()}
        with patch.object(learner.holdout, 'sample', side_effect=AssertionError('holdout sampled for training')):
            losses = learner._holdout_losses()
            self.assertEqual(losses['holdout_samples'], 3)
            self.assertEqual(trainer.rng.bit_generator.state, before_rng)
            for key, value in trainer.network.state_dict().items():
                self.assertTrue(torch.equal(states[key], value))
            learner.update(1)
        row = learner.holdout.take([0])
        for _ in range(4200):
            learner.holdout.add(**{key: value[0] for key, value in row.items()})
        self.assertEqual(len(learner.holdout), 4096)
        self.assertEqual(learner._holdout_losses()['holdout_samples'], 1024)

    def test_fixed_openings_across_iteration_seeds(self):
        from hasami_learn import evaluation
        from hasami_learn.trainer import Trainer

        trainer = Trainer(self.config(), echo=False)
        self.addCleanup(trainer.close)
        openings = []
        original = evaluation._opening
        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            openings.append(result)
            return result
        with patch.object(evaluation, '_opening', side_effect=record):
            first = trainer.evaluate(1)
            second = trainer.evaluate(37)
        self.assertEqual(openings[0], openings[1])
        self.assertTrue(openings[0])
        self.assertEqual(first['random']['extra']['effective_games'], second['random']['extra']['effective_games'])

    def test_zero_holdout_keeps_training_and_rng_identical(self):
        import numpy as np
        from hasami_learn.trainer import Trainer

        config = self.config()
        config.replay.holdout_fraction = 0
        results = []
        for index in range(2):
            config.run.run_id = f'zero-holdout-{index}'
            trainer = Trainer(config, echo=False)
            self.addCleanup(trainer.close)
            trainer.learner.collect(1)
            self.assertIsNone(trainer.learner.holdout)
            results.append((trainer.replay.all(), copy.deepcopy(trainer.rng.bit_generator.state)))
        self.assertEqual(results[0][1], results[1][1])
        for key in results[0][0]:
            np.testing.assert_array_equal(results[0][0][key], results[1][0][key])


if __name__ == '__main__':
    unittest.main()
