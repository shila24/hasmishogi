"""Bounded first-iteration decisions retain only finished root searches."""
import threading
import unittest
from unittest.mock import patch

from hasami import create_game as hasami_game
from hasami.agents import AgentCancelled, AlphaBetaAgent as HasamiAgent, SearchLimits
from hasami.records import record_dict
from shogi import create_game as shogi_game
from shogi.agents import AlphaBetaAgent as ShogiAgent
from shogi.native_search import NativeSearch
from tests.shogi_suite.test_native_search import NATIVE
from tests.shogi_suite.test_first_iteration import fixed_games


class BudgetBasisTests(unittest.TestCase):
    def test_python_partial_and_static(self):
        for factory, agent, module in ((hasami_game, HasamiAgent(), 'hasami.agents'),
                                       (shogi_game, ShogiAgent(), 'shogi.agents')):
            for game in fixed_games(factory):
                self.addCleanup(game.close)
                for nodes, basis in ((1, 'static'), (10, 'partial')):
                    result = agent.choose(game, SearchLimits(64, 3600000, nodes))
                    self.assertEqual((result.depth, result.nodes, result.basis), (0, nodes, basis))
                    self.assertIn(result.action, game.legal_actions())
                with patch(module + '.time.monotonic', side_effect=[0.] + [1.] * 10000):
                    result = agent.choose(game, SearchLimits(64, 1, 1000))
                self.assertEqual((result.depth, result.nodes, result.basis), (0, 0, 'static'))

    def test_cancel_carries_bounded_static_decision(self):
        cancel = threading.Event()
        cancel.set()
        for factory, agent in ((hasami_game, HasamiAgent()), (shogi_game, ShogiAgent())):
            game = factory()
            self.addCleanup(game.close)
            with self.assertRaises(AgentCancelled) as caught:
                agent.choose(game, SearchLimits(), cancel)
            decision = caught.exception.decision
            self.assertEqual((decision.depth, decision.nodes, decision.basis), (0, 0, 'static'))
            self.assertIn(decision.action, game.legal_actions())

    @unittest.skipUnless(NATIVE, 'Native library unavailable')
    def test_hasami_native_matches_python(self):
        from hasami.records import from_record
        for game in fixed_games(hasami_game):
            self.addCleanup(game.close)
            with from_record(record_dict(game), 'cpp') as native:
                for nodes in (1, 10, 100, 1000):
                    limits = SearchLimits(64, 3600000, nodes)
                    a, b = HasamiAgent().choose(game, limits), HasamiAgent().choose(native, limits)
                    self.assertEqual((a.action, a.score, a.depth, a.nodes, a.basis),
                                     (b.action, b.score, b.depth, b.nodes, b.basis))
                    self.assertLessEqual(a.nodes, nodes)

    @unittest.skipUnless(NATIVE, 'Native library unavailable')
    def test_native_multipv_publishes_only_finished_roots(self):
        game = shogi_game()
        self.addCleanup(game.close)
        with NativeSearch(game, hash_mb=1) as search:
            for options in ({}, {'multipv': 'all'}, {'multipv': 3},
                            {'root_moves': game.legal_actions()[::-1]}):
                result = search.go(nodes=10, **options)
                self.assertEqual((result['depth'], result['nodes'], result['basis']), (0, 10, 'partial'))
                self.assertGreater(len(result['root_scores']), 0)
                self.assertLess(len(result['root_scores']), len(game.legal_actions()))
                self.assertEqual(result['score'], max(row['score'] for row in result['root_scores']))
                for row in result['root_scores']:
                    expected = search.go(depth=1, root_moves=[row['move']])
                    if options:
                        self.assertEqual(row['score'], expected['score'])
                    self.assertEqual(row['depth'], 1)
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(AgentCancelled) as caught:
                search.go(nodes=10, cancel=cancel)
            result = caught.exception.decision
            self.assertEqual((result.depth, result.nodes, result.basis), (0, 0, 'static'))
            self.assertEqual(result.score, search.evaluate())
            self.assertEqual(search.go(nodes=1)['root_scores'], [])

    def test_static_order_prefers_tactics_and_declaration(self):
        from tests.shogi_suite.test_perft import CASES
        from shogi.model import DECLARE
        from shogi.agents import evaluate
        from tests.test_rules import setup
        cancel = threading.Event()
        cancel.set()
        game = hasami_game(position=setup([38, 67, 72, 73, 74, 75], [39, 0, 1, 2, 3]))
        self.addCleanup(game.close)
        with self.assertRaises(AgentCancelled) as caught:
            HasamiAgent().choose(game, SearchLimits(), cancel)
        result = caught.exception.decision
        self.assertNotEqual(result.action, min(game.legal_actions()))
        work = game.clone()
        self.addCleanup(work.close)
        self.assertGreater(work.play(result.action).captured.bit_count(), 0)
        sfens = [row['sfen'] for row in CASES['declaration_cases'] if row['declarable']]
        sfens.append('4k4/9/9/9/3R5/9/9/9/4K4 b - 1')
        for sfen in sfens:
            game = shogi_game(sfen=sfen)
            self.addCleanup(game.close)
            with self.assertRaises(AgentCancelled) as caught:
                ShogiAgent().choose(game, SearchLimits(), cancel)
            result = caught.exception.decision
            self.assertEqual((result.basis, result.score), ('static', evaluate(game)))
            if DECLARE in game.legal_actions():
                self.assertEqual(result.action, DECLARE)
            else:
                game.play(result.action)
                self.assertTrue(game.in_check())
                game.undo()
            if NATIVE:
                with NativeSearch(game, hash_mb=1) as search:
                    with self.assertRaises(AgentCancelled) as caught:
                        search.go(nodes=1, cancel=cancel)
                    result = caught.exception.decision
                    self.assertEqual(result.basis, 'static')
                    self.assertEqual(result.score, search.evaluate())
                    if DECLARE in game.legal_actions():
                        self.assertEqual(result.action, DECLARE)

    def test_partial_uses_best_finished_child(self):
        from hasami.agents import evaluate as hasami_evaluate, _PythonSearch
        from shogi.agents import evaluate as shogi_evaluate, material_gain
        for factory, agent, evaluate in ((hasami_game, HasamiAgent(), hasami_evaluate),
                                         (shogi_game, ShogiAgent(), shogi_evaluate)):
            game = factory()
            self.addCleanup(game.close)
            limits = SearchLimits(64, 3600000, 10)
            if factory is hasami_game:
                ordered = _PythonSearch(limits, None).ordered(game)
            else:
                ordered = sorted(game.legal_actions(), key=lambda move: (-material_gain(game, move), move))
            scores = []
            for move in ordered[:9]:
                game.play(move)
                try:
                    scores.append((-evaluate(game.position if factory is hasami_game else game), move))
                finally:
                    game.undo()
            expected = max(scores, key=lambda row: row[0])
            result = agent.choose(game, limits)
            self.assertEqual((result.score, result.action, result.basis), (*expected, 'partial'))


class MeasuredBudgetTests(unittest.TestCase):
    def test_no_node_overrun_against_stored_baseline(self):
        from tests.shogi_suite.search_budget_baseline import BASELINE
        counts = {(row['game'], row['backend'], row['position']): row['nodes']
                  for row in BASELINE['observations']}
        search = NativeSearch(hash_mb=16) if NATIVE else None
        if search:
            self.addCleanup(search.close)
        for root in BASELINE['positions']:
            name = root['game']
            factory = hasami_game if name == 'hasami' else shogi_game
            agent = HasamiAgent() if name == 'hasami' else ShogiAgent()
            for backend in (('python', 'cpp') if NATIVE else ('python',)):
                game = factory(backend)
                try:
                    for move in root['moves']:
                        game.play(move)
                    if name == 'shogi' and backend == 'cpp':
                        search.set_position(game)
                    for budget, previous in zip(BASELINE['budgets'], counts[name, backend, root['position']]):
                        with self.subTest(game=name, backend=backend, position=root['position'], nodes=budget):
                            if name == 'shogi' and backend == 'cpp':
                                result = search.go(depth=64, nodes=budget)
                                nodes = result['nodes']
                            else:
                                nodes = agent.choose(game, SearchLimits(64, 3600000, budget)).nodes
                            self.assertLessEqual(nodes, previous)
                finally:
                    game.close()


class ReportingTests(unittest.TestCase):
    def test_usi_stop_publishes_finished_partial_root(self):
        import io
        from shogi.agents import _Search
        from shogi.usi import USIEngine
        from shogi.notation import move_to_usi
        output = io.StringIO()
        engine = USIEngine(output=output)
        self.addCleanup(engine.close)
        original = _Search.search
        finished = []
        def stop_after_child(search, game, depth, alpha, beta, ply):
            result = original(search, game, depth, alpha, beta, ply)
            if ply == 1 and not finished:
                finished.append(game.moves[-1])
                engine.command('stop')
            return result
        with patch.object(_Search, 'search', stop_after_child):
            engine.command('go infinite')
            engine.worker.join(5)
            self.assertFalse(engine.worker.is_alive())
        lines = output.getvalue().splitlines()
        self.assertIn('info string decision basis partial', lines)
        self.assertTrue(any(line.startswith('info depth 0 ') for line in lines))
        self.assertEqual([line for line in lines if line.startswith('bestmove ')],
                         ['bestmove ' + move_to_usi(finished[0])])

    def test_hasami_stale_abi_rejected_before_reading_result(self):
        from unittest.mock import Mock
        from hasami import native
        library = Mock()
        library.hs_abi_version.return_value = 1
        with patch.object(native.C, 'CDLL', return_value=library), patch.object(native, 'find_library', return_value='old'):
            with self.assertRaisesRegex(RuntimeError, 'ABI version mismatch'):
                native.load_library()
        library.hs_search.assert_not_called()
