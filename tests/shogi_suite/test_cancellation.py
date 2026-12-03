"""Cancellation exceptions carry usable decisions without committing a move."""
from dataclasses import asdict
import io
import threading
import unittest
from unittest.mock import patch

from hasami import create_game as hasami_game
from hasami.agents import (AgentCancelled, AlphaBetaAgent as HasamiAgent,
                           RandomAgent, SearchLimits, _PythonSearch, check_cancel)
from hasami.records import record_dict
from shogi import create_game as shogi_game
from shogi.agents import AlphaBetaAgent as ShogiAgent, _Search, static_move
from shogi.native_search import AlphaBetaCppAgent, NativeSearch
from shogi.notation import move_to_usi
from shogi.usi import USIEngine
from tests.shogi_suite.support import snapshot
from tests.shogi_suite.test_first_iteration import fixed_games
from tests.shogi_suite.test_native_search import NATIVE


def state(game):
    """Capture the full root including repetition history and outcome."""
    if hasattr(game, 'sfen'):
        return snapshot(game)
    return record_dict(game), game.history_keys()


def stable(decision):
    return {key: value for key, value in asdict(decision).items() if key != 'elapsed_ms'}


class CarriedDecisionTests(unittest.TestCase):
    def test_optional_decision_preserves_exception_interface(self):
        self.assertIsNone(AgentCancelled().decision)
        self.assertEqual(str(AgentCancelled('cancelled')), 'cancelled')
        event = threading.Event()
        event.set()
        with self.assertRaises(AgentCancelled) as caught:
            check_cancel(event)
        self.assertIsNone(caught.exception.decision)
        game = hasami_game()
        self.addCleanup(game.close)
        with self.assertRaises(AgentCancelled) as caught:
            RandomAgent().choose(game, SearchLimits(), event)
        self.assertIsNone(caught.exception.decision)

    def test_preset_cancel_carries_static_on_both_game_backends(self):
        event = threading.Event()
        event.set()
        cases = [(hasami_game, HasamiAgent), (shogi_game, ShogiAgent)]
        if NATIVE:
            cases.append((shogi_game, lambda: AlphaBetaCppAgent(hash_mb=1)))
        for factory, agent_factory in cases:
            for backend in (('python', 'cpp') if NATIVE else ('python',)):
                agent = agent_factory()
                if hasattr(agent, 'close'):
                    self.addCleanup(agent.close)
                for game in fixed_games(lambda: factory(backend)):
                    self.addCleanup(game.close)
                    before = state(game)
                    with self.subTest(agent=type(agent).__name__, backend=backend, ply=len(game.moves)):
                        with self.assertRaises(AgentCancelled) as caught:
                            agent.choose(game, SearchLimits(), event)
                        decision = caught.exception.decision
                        self.assertEqual((decision.depth, decision.nodes, decision.basis), (0, 0, 'static'))
                        self.assertFalse(decision.completed)
                        self.assertIs(type(decision.action), int)
                        self.assertIn(decision.action, game.legal_actions())
                        self.assertEqual(state(game), before)

    def test_python_cancel_carries_partial_or_last_iteration(self):
        cases = [(hasami_game, HasamiAgent, _PythonSearch, 'negamax', 'python'),
                 (shogi_game, ShogiAgent, _Search, 'search', 'python')]
        if NATIVE:
            cases.append((shogi_game, ShogiAgent, _Search, 'search', 'cpp'))
        for factory, agent_factory, search_type, method, backend in cases:
            game = factory(backend)
            self.addCleanup(game.close)
            before = state(game)
            expected = agent_factory().choose(game, SearchLimits(1, 3600000, 2**64-1))
            original = getattr(search_type, method)
            for child_depth, basis in ((0, 'partial'), (1, 'iteration')):
                event = threading.Event()
                finished = []

                def cancel_after_child(search, work, depth, alpha, beta, ply):
                    result = original(search, work, depth, alpha, beta, ply)
                    if ply == 1 and depth == child_depth and not finished:
                        finished.append((work.moves[-1], -result[0]))
                        event.set()
                    return result

                with self.subTest(game=factory.__module__, backend=backend, basis=basis):
                    with patch.object(search_type, method, cancel_after_child):
                        with self.assertRaises(AgentCancelled) as caught:
                            agent_factory().choose(game, SearchLimits(4, 3600000, 100000), event)
                    decision = caught.exception.decision
                    self.assertEqual(decision.basis, basis)
                    expected_move_score = finished[0] if basis == 'partial' else (expected.action, expected.score)
                    self.assertEqual((decision.action, decision.score), expected_move_score)
                    self.assertEqual(decision.depth, 0 if basis == 'partial' else 1)
                    self.assertFalse(decision.completed)
                    self.assertEqual(state(game), before)

    @unittest.skipUnless(NATIVE, 'Native library unavailable')
    def test_native_return_boundary_cancellation_carries_exact_result(self):
        """Cancel after bounded native work, before its result reaches the caller."""
        for factory, backend in ((hasami_game, 'cpp'), (shogi_game, 'python'), (shogi_game, 'cpp')):
            game = factory(backend)
            self.addCleanup(game.close)
            agent = HasamiAgent() if factory is hasami_game else AlphaBetaCppAgent(hash_mb=1)
            if hasattr(agent, 'close'):
                self.addCleanup(agent.close)
            if factory is hasami_game:
                library, symbol = game._lib, 'hs_search_cancelable'
            else:
                with NativeSearch(hash_mb=1) as search:
                    library, symbol = search._lib, 'ss_go'
            original = getattr(library, symbol)
            before = state(game)
            for depth, nodes, basis in ((64, 1, 'static'), (64, 10, 'partial'), (1, 100000, 'iteration')):
                limits = SearchLimits(depth, 3600000, nodes)
                expected = agent.choose(game, limits)
                event = threading.Event()

                def cancel_at_return(*args):
                    result = original(*args)
                    event.set()
                    return result

                with self.subTest(game=factory.__module__, backend=backend, basis=basis):
                    with patch.object(library, symbol, side_effect=cancel_at_return):
                        with self.assertRaises(AgentCancelled) as caught:
                            agent.choose(game, limits, event)
                    self.assertEqual(caught.exception.decision.basis, basis)
                    self.assertEqual(stable(caught.exception.decision), stable(expected))
                    self.assertEqual(state(game), before)
                    event.clear()
                    self.assertEqual(stable(agent.choose(game, limits, event)), stable(expected))

    @unittest.skipUnless(NATIVE, 'Native library unavailable')
    def test_hasami_bridge_cancellation_carries_decision(self):
        game = hasami_game('cpp')
        self.addCleanup(game.close)
        before = state(game)
        event = threading.Event()
        event.set()
        with self.assertRaises(AgentCancelled) as caught:
            game.search(cancel=event)
        decision = caught.exception.decision
        self.assertEqual((decision.basis, decision.depth, decision.nodes), ('static', 0, 0))
        self.assertIn(decision.action, game.legal_actions())
        self.assertEqual(state(game), before)


class USICarriedDecisionTests(unittest.TestCase):
    def test_cancelled_restart_keeps_deeper_completed_decision(self):
        output = io.StringIO()
        engine = USIEngine(output=output)
        self.addCleanup(engine.close)
        before = state(engine.game)
        completed = ShogiAgent().choose(engine.game, SearchLimits(1, 3600000, 100000))
        partial = ShogiAgent().choose(engine.game, SearchLimits(2, 3600000, 10))
        self.assertNotEqual(completed.action, partial.action)

        def choose(agent, game, limits, cancel):
            if limits.max_depth == 1:
                return completed
            engine.command('stop')
            raise AgentCancelled('cancelled restart', decision=partial)

        with patch.object(ShogiAgent, 'choose', choose):
            engine.command('go infinite')
            engine.worker.join(5)
            self.assertFalse(engine.worker.is_alive())
        lines = output.getvalue().splitlines()
        info = [line.split() for line in lines if line.startswith('info depth ')]
        self.assertEqual([int(row[2]) for row in info], [1, 1])
        self.assertEqual(int(info[-1][4]), completed.nodes + partial.nodes)
        self.assertEqual([line for line in lines if line.startswith('bestmove ')],
                         ['bestmove ' + move_to_usi(completed.action)])
        self.assertEqual(state(engine.game), before)

    def test_python_stop_and_deadline_during_depth_one(self):
        for backend in (('python', 'cpp') if NATIVE else ('python',)):
            for basis in ('static', 'partial'):
                for trigger in ('stop', 'deadline'):
                    with self.subTest(backend=backend, basis=basis, trigger=trigger):
                        output = io.StringIO()
                        engine = USIEngine(output=output, backend=backend)
                        self.addCleanup(engine.close)
                        before = state(engine.game)
                        expected = [static_move(engine.game)]
                        original = _Search.search
                        fired = []

                        def stop(search, game, depth, alpha, beta, ply):
                            if basis == 'partial':
                                result = original(search, game, depth, alpha, beta, ply)
                            if not fired and ply == (1 if basis == 'partial' else 0):
                                fired.append(True)
                                if basis == 'partial':
                                    expected[0] = game.moves[-1]
                                if trigger == 'stop':
                                    engine.command('stop')
                                else:
                                    engine._finish(engine.request)
                            if basis == 'static':
                                result = original(search, game, depth, alpha, beta, ply)
                            return result

                        with patch.object(_Search, 'search', stop):
                            engine.command('go infinite')
                            engine.worker.join(5)
                            self.assertFalse(engine.worker.is_alive())
                        engine.command('stop')
                        lines = output.getvalue().splitlines()
                        self.assertIn('info string decision basis ' + basis, lines)
                        self.assertTrue(any(line.startswith('info depth 0 ') for line in lines))
                        self.assertEqual([line for line in lines if line.startswith('bestmove ')],
                                         ['bestmove ' + move_to_usi(expected[0])])
                        self.assertEqual(state(engine.game), before)

    @unittest.skipUnless(NATIVE, 'Native library unavailable')
    def test_native_stop_uses_carried_partial_at_return_boundary(self):
        output = io.StringIO()
        engine = USIEngine(output=output)
        self.addCleanup(engine.close)
        engine.options.update(Engine='alphabeta-cpp', MaxNodes=10)
        before = state(engine.game)
        with NativeSearch(engine.game) as search:
            expected = search.go(nodes=10)
            self.assertEqual(expected['basis'], 'partial')
            library = search._lib
        original = library.ss_go_with_progress

        def stop_at_return(*args):
            result = original(*args)
            engine.command('stop')
            return result

        with patch.object(library, 'ss_go_with_progress', side_effect=stop_at_return):
            engine.command('go infinite')
            engine.worker.join(5)
            self.assertFalse(engine.worker.is_alive())
        engine.command('stop')
        lines = output.getvalue().splitlines()
        self.assertIn('info string decision basis partial', lines)
        self.assertEqual([line for line in lines if line.startswith('bestmove ')],
                         ['bestmove ' + move_to_usi(expected['move'])])
        self.assertEqual(state(engine.game), before)
