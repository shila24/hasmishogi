"""Search budget regressions and decisions captured before the budget correction."""
from dataclasses import asdict
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

from hasami.agents import AgentCancelled, SearchLimits
from shogi import create_game
from shogi.agents import AlphaBetaAgent
from shogi.model import DECLARE
from shogi.native_search import NativeSearch
from tests.shogi_suite.test_native_search import NATIVE, write_test_nnue
from tests.shogi_suite.test_perft import CASES
from tests.shogi_suite.support import snapshot
from tests.shogi_suite.search_first_iteration_baseline import EXPECTED


LIMITS = ((64, 1000), (64, 10000), (1, 2**64-1), (2, 2**64-1))
CHECK_SFEN = "4k4/9/9/9/4r4/9/9/3G5/4K4 b RG 1"


def fixed_games(factory):
    """Yield independent roots with full seeded histories for both games."""
    for plies in (0, 4, 8):
        game = factory()
        rng = random.Random(66)
        for _ in range(plies):
            game.play(rng.choice(game.legal_actions()))
        yield game


def stable_decision(decision):
    """Exclude only elapsed wall time from a reference-agent decision."""
    return {key: value for key, value in asdict(decision).items() if key not in ("elapsed_ms", "basis")}


def stable_native(result):
    """Exclude elapsed time and its derived rate from a native result."""
    return {key: value for key, value in result.items() if key not in ("elapsed_ms", "nps", "basis")}


class PythonFirstIterationTests(unittest.TestCase):
    def games(self):
        yield from fixed_games(create_game)
        yield create_game(sfen=CHECK_SFEN)
        yield create_game(sfen=next(row["sfen"] for row in CASES["declaration_cases"] if row["declarable"]))

    def test_tiny_budget_retains_finished_roots(self):
        for game in self.games():
            self.addCleanup(game.close)
            before = snapshot(game)
            expected = AlphaBetaAgent().choose(game, SearchLimits(1, 3600000, 2**64-1))
            for nodes in (1, 10):
                with self.subTest(sfen=game.position.sfen(), nodes=nodes):
                    actual = AlphaBetaAgent().choose(game, SearchLimits(64, 3600000, nodes))
                    self.assertEqual(actual.depth, 0)
                    self.assertLessEqual(actual.nodes, nodes)
                    self.assertIn(actual.basis, ("partial", "static"))
                    self.assertFalse(actual.completed)
                    self.assertIn(actual.action, game.legal_actions())
            self.assertEqual(snapshot(game), before)
            if DECLARE in game.legal_actions():
                self.assertEqual(expected.action, DECLARE)

    def test_expired_clock_returns_static(self):
        game = create_game()
        self.addCleanup(game.close)
        expected = AlphaBetaAgent().choose(game, SearchLimits(1, 3600000, 2**64-1))
        with patch("shogi.agents.time.monotonic", side_effect=[0.0] + [1.0] * 10000):
            actual = AlphaBetaAgent().choose(game, SearchLimits(64, 1, 2**64-1))
        self.assertEqual((actual.depth, actual.nodes, actual.basis), (0, 0, "static"))

    def test_cancel_during_first_iteration_preserves_root(self):
        game = create_game()
        self.addCleanup(game.close)
        before = snapshot(game)
        cancel = Mock()
        cancel.is_set.side_effect = [False] * 6 + [True] * 100
        with self.assertRaises(AgentCancelled) as caught:
            AlphaBetaAgent().choose(game, SearchLimits(64, 3600000, 1000), cancel)
        result = caught.exception.decision
        self.assertEqual((result.depth, result.basis), (0, "partial"))
        self.assertEqual(snapshot(game), before)

    def test_stored_pre_change_decisions(self):
        expected = EXPECTED["shogi_python"]
        for index, game in enumerate(fixed_games(create_game)):
            self.addCleanup(game.close)
            for depth, nodes in LIMITS:
                with self.subTest(position=index, depth=depth, nodes=nodes):
                    actual = AlphaBetaAgent().choose(game, SearchLimits(depth, 3600000, nodes))
                    self.assertEqual(stable_decision(actual), expected[index][f"{depth}/{nodes}"])


@unittest.skipUnless(NATIVE, "Native shogi library is unavailable")
class NativeFirstIterationTests(unittest.TestCase):
    def test_nnue_first_iteration_and_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.hlnnw1"
            write_test_nnue(path)
            for game in fixed_games(create_game):
                self.addCleanup(game.close)
                with NativeSearch(game, hash_mb=1, nnue=path) as search:
                    expected = search.go(depth=1)
                    iterations = []
                    actual = search.go(nodes=10, on_iteration=iterations.append)
                    self.assertEqual((actual["depth"], actual["nodes"], actual["basis"]), (0, 10, "partial"))
                    self.assertIn(actual["move"], game.legal_actions())
                    self.assertEqual(iterations, [])

    def test_benchmark_keeps_fixed_node_budget(self):
        from scripts.benchmark_shogi_search import play_group
        rows = play_group((1, 0, 66, 10, 8))
        decisions = []
        for row in rows:
            native = [d for d in row["decisions"] if d["side"] == row["native_side"]]
            self.assertTrue(native)
            self.assertTrue(all(d["nodes"] <= 10 and (d["nodes"] == 10 or d["depth"] == 64) for d in native))
            decisions.extend(native)
        self.assertTrue(any(d["basis"] == "partial" for d in decisions))

    def test_tiny_budget_multipv_restricted_check_and_declaration(self):
        games = PythonFirstIterationTests().games()
        for game in games:
            self.addCleanup(game.close)
            before = snapshot(game)
            with NativeSearch(game, hash_mb=1) as search:
                for options in ({}, {"multipv": 3}, {"multipv": "all"},
                                {"root_moves": game.legal_actions()[::-1]},
                                {"root_moves": [game.legal_actions()[0]]}):
                    with self.subTest(sfen=game.position.sfen(), options=options):
                        expected = search.go(depth=1, **options)
                        actual = search.go(depth=64, nodes=10, **options)
                        # A single quiet restricted move can finish depth 2 within ten nodes.
                        if expected["nodes"] < 10:
                            actual = search.go(depth=64, nodes=1, **options)
                        self.assertLessEqual(actual["nodes"], 10)
                        self.assertIn(actual["basis"], ("iteration", "partial", "static"))
                        if actual["basis"] == "static":
                            self.assertEqual(actual["root_scores"], [])
                        for row in actual["root_scores"]:
                            self.assertGreaterEqual(row["depth"], 1)
                        self.assertFalse(actual["completed"])
                        self.assertIn(actual["move"], game.legal_actions())
                if DECLARE in game.legal_actions():
                    self.assertEqual(search.go(depth=1)["move"], DECLARE)
            self.assertEqual(snapshot(game), before)

    def test_stored_pre_change_decisions(self):
        expected = EXPECTED["shogi_native"]
        for index, game in enumerate(fixed_games(create_game)):
            self.addCleanup(game.close)
            with NativeSearch(game, hash_mb=1) as search:
                for depth, nodes in LIMITS:
                    with self.subTest(position=index, depth=depth, nodes=nodes):
                        actual = search.go(depth=depth, nodes=nodes)
                        self.assertEqual(stable_native(actual), expected[index][f"{depth}/{nodes}"])
