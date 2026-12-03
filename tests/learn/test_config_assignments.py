"""Explicit temperature assignments survive configuration and checkpoint round trips."""

import json

from tests.learn._common import LearnTestCase, ROOT, requires_torch


@requires_torch
class TemperatureAssignmentTests(LearnTestCase):
    def config(self, algorithm="reinforce", **params):
        from hasami_learn.config import TrainingConfig

        data = self.tiny(algorithm, **params).to_dict()
        data["selfplay"].pop("temperature_plies")
        return TrainingConfig.from_dict(data)

    def test_unassigned_temperature_stays_omitted(self):
        from hasami_learn.config import TrainingConfig

        config = self.config("alphazero", temperature_plies=30)
        for preserve_defaults in (True, False):
            data = config.to_dict(preserve_defaults=preserve_defaults)
            self.assertNotIn("temperature_plies", data["selfplay"])
            rebuilt = TrainingConfig.from_dict(data).with_overrides(run__iterations=2)
            self.assertNotIn("temperature_plies", rebuilt.to_dict()["selfplay"])
            self.assertEqual(rebuilt.selfplay.temperature_plies, 20)
            self.assertEqual(rebuilt.warnings(), [])
        v2 = TrainingConfig.load(ROOT / "configs/shogi-alphazero-v2.json")
        self.assertEqual(v2.warnings(), [])
        self.assertNotIn("temperature_plies", v2.to_dict()["selfplay"])

    def test_assignment_survives_serialization_save_and_unrelated_overrides(self):
        from hasami_learn.config import TrainingConfig

        for value in (0, 7, 20):
            for preserve_defaults in (True, False):
                with self.subTest(value=value, preserve_defaults=preserve_defaults):
                    config = self.config()
                    config.selfplay.temperature_plies = value
                    data = config.to_dict(preserve_defaults=preserve_defaults)
                    self.assertEqual(data["selfplay"].get("temperature_plies"), value)
                    rebuilt = TrainingConfig.from_dict(data)
                    self.assertEqual(rebuilt.selfplay.temperature_plies, value)
                    unrelated = config.with_overrides(run__iterations=2)
                    self.assertEqual(unrelated.selfplay.temperature_plies, value)
                    self.assertEqual(unrelated.run.iterations, 2)
                    path = self.tmp / "config.json"
                    config.save(path)
                    self.assertEqual(TrainingConfig.load(path).selfplay.temperature_plies, value)

    def test_with_overrides_marks_temperature_explicit(self):
        for value in (7, 20):
            with self.subTest(value=value):
                config = self.config("alphazero", temperature_plies=30)
                changed = config.with_overrides(selfplay__temperature_plies=value)
                self.assertNotIn("temperature_plies", config.to_dict()["selfplay"])
                self.assertEqual(changed.to_dict()["selfplay"]["temperature_plies"], value)
                self.assertEqual(changed.with_overrides(run__iterations=2).selfplay.temperature_plies, value)
                self.assertEqual(len(changed.warnings()), 1)

    def test_cli_set_marks_temperature_explicit(self):
        from hasami_learn.cli import build_parser, resolve_train_request

        path = self.tmp / "config.json"
        self.config("alphazero", temperature_plies=30).save(path)
        for value in (7, 20):
            with self.subTest(value=value):
                args = build_parser().parse_args([
                    "train", "--config", str(path), "--device", "cpu",
                    "--set", f"selfplay.temperature_plies={value}",
                ])
                config, resume = resolve_train_request(args)
                self.assertIsNone(resume)
                self.assertEqual(config.to_dict()["selfplay"]["temperature_plies"], value)
                self.assertEqual(config.with_overrides(run__iterations=2).selfplay.temperature_plies, value)
                self.assertEqual(len(config.warnings()), 1)

    def test_assignment_enables_conflict_warning_in_startup_metric(self):
        from hasami_learn.trainer import Trainer

        config = self.config("alphazero", simulations=2, temperature_plies=30)
        for value in (7, 20, 30):
            config.selfplay.temperature_plies = value
            expected = ([] if value == 30 else [
                f"algorithm.params.temperature_plies=30 is used; "
                f"selfplay.temperature_plies={value} is ignored by alphazero."
            ])
            with self.subTest(value=value):
                self.assertEqual(config.warnings(), expected)
        config.selfplay.temperature_plies = 7
        trainer = Trainer(config, echo=False)
        try:
            rows = [json.loads(line) for line in (trainer.run_dir / "metrics.jsonl").read_text().splitlines()]
            warnings = [warning for row in rows for warning in row.get("extra", {}).get("warnings", [])]
            self.assertEqual(warnings, [
                "algorithm.params.temperature_plies=30 is used; "
                "selfplay.temperature_plies=7 is ignored by alphazero."
            ])
        finally:
            trainer.close()

    def test_assigned_temperature_is_saved_and_resumed_for_consuming_algorithms(self):
        from hasami_learn.cli import build_parser, resolve_train_request
        from hasami_learn.trainer import Trainer

        for algorithm in ("reinforce", "ppo"):
            with self.subTest(algorithm=algorithm):
                config = self.config(algorithm)
                config.selfplay.temperature_plies = 7
                config.selfplay.games_per_iteration = 1
                config.selfplay.max_plies = 8
                trainer = Trainer(config, echo=False)
                try:
                    trainer.run()
                    run_dir = trainer.run_dir
                finally:
                    trainer.close()
                saved = json.loads((run_dir / "config.json").read_text())
                self.assertEqual(saved["selfplay"].get("temperature_plies"), 7)
                args = build_parser().parse_args([
                    "train", "--resume", str(run_dir), "--device", "cpu", "--iterations", "2",
                ])
                resumed_config, resume = resolve_train_request(args)
                self.assertEqual(resumed_config.selfplay.temperature_plies, 7)
                resumed = Trainer(resumed_config, resume=resume, echo=False)
                try:
                    self.assertEqual(resumed.iteration, 1)
                    self.assertEqual(resumed.learner.ctx.config.selfplay.temperature_plies, 7)
                    resumed.run()
                    self.assertEqual(resumed.iteration, 2)
                finally:
                    resumed.close()
