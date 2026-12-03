"""First-play PUCT values, native parity, and stored search configuration."""

import unittest

from tests.learn._common import LearnTestCase, requires_torch


@requires_torch
class FirstPlayTests(LearnTestCase):
    def test_reference_mean_and_validation(self):
        import numpy as np
        from hasami_learn.search.mcts import MctsConfig, _Node

        node = _Node()
        node.expand(np.ones(2), np.array([.9, .1]), .8)
        self.assertEqual(node.select(.1, .25), 0)
        node.visits[0], node.value_sum[0], node.total = 1, -.4, 1
        self.assertEqual(node.select(.1), 1)
        self.assertEqual(node.select(.1, 0), 0)
        self.assertEqual(node.select(.1, .25), 0)
        for value in (-1, float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MctsConfig(fpu_reduction=value)

    def test_native_parity_noise_draws_and_terminal_children(self):
        import numpy as np
        from hasami_learn.games import get_spec
        from hasami_learn.search.mcts import MCTS, MctsConfig
        from hasami_learn.search.native_mcts import NativeMCTS
        from tests.learn.test_native_mcts import NativeMctsTests

        NativeMctsTests.setUpClass()
        for game_name in ('hasami', 'shogi'):
            spec = get_spec(game_name)
            encoder = spec.make_encoder()
            games = [spec.create_game('cpp')]
            if game_name == 'shogi':
                games += [spec.create_game('cpp', rules={'max_moves': cap}) for cap in (1, 2, 3)]
                games += [spec.create_game('cpp', position='4k4/9/5R3/9/9/9/9/9/4K4 b - 1')]
            else:
                from tests.test_rules import setup
                game = spec.create_game('cpp')
                for action in [72 * 81 + 63, 9, 63 * 81 + 72, 9 * 81] * 2 + [72 * 81 + 63, 9, 63 * 81 + 72]:
                    game.play(action)
                games.append(game)
                game = spec.create_game('cpp', position=setup(
                    [38, 67, 72, 73, 74, 75, 76, 77, 78], [39, 37, 3, 0, 1, 2, 4]))
                game.play(67 * 81 + 40)
                games.append(game)
            for game in games:
                self.addCleanup(game.close)
            for noise in (False, True):
                for root in ('puct', 'gumbel'):
                    for reduction in (0., .25, 2.):
                        with self.subTest(game=game_name, noise=noise, root=root, reduction=reduction):
                            config = MctsConfig(simulations=48, batch_size=4, add_noise=noise,
                                                root_selection=root, fpu_reduction=reduction,
                                                draw_value=-.2, draw_reasons=spec.draw_reasons)
                            evaluate = NativeMctsTests.hash_evaluator
                            expected = MCTS(evaluate, encoder, config, np.random.default_rng(9), spec).run_many(games)
                            actual = NativeMCTS(evaluate, encoder, config, np.random.default_rng(9), spec).run_many(games)
                            for a, b in zip(actual, expected):
                                np.testing.assert_array_equal(a.visits, b.visits)
                                np.testing.assert_array_equal(a.q_values, b.q_values)
                                np.testing.assert_array_equal(a.policy_target, b.policy_target)
                                self.assertEqual(a.root_value, b.root_value)
                                self.assertEqual(a.simulations, b.simulations)
                                self.assertEqual(a.selected_action, b.selected_action)
                            if root == 'gumbel':
                                config.fpu_reduction = None
                                baseline = MCTS(evaluate, encoder, config, np.random.default_rng(9), spec).run_many(games)
                                for a, b in zip(expected, baseline):
                                    np.testing.assert_array_equal(a.visits, b.visits)


if __name__ == '__main__':
    unittest.main()
