"""Terminal and rejected-position regressions through the public USI entry point."""
from functools import lru_cache
import io
import os
import queue
import random
import sys
import unittest
from unittest.mock import patch

from hasami.agents import SearchLimits
from scripts.usi_smoke import ROOT, Session
from shogi import Rules, create_game
from shogi.agents import AlphaBetaAgent
from shogi.native import available as native_available
from shogi.native_search import AlphaBetaCppAgent, available as search_available
from shogi.notation import move_to_usi, usi_to_move
from shogi.usi import USIEngine


@lru_cache(maxsize=1)
def long_game_moves():
    """A fixed seed reaches 322 plies without repetition, mate or declaration."""
    game = create_game(rules=Rules(max_moves=0))
    rng = random.Random(0)
    moves = []
    try:
        for _ in range(322):
            action = rng.choice(game.legal_actions())
            moves.append(move_to_usi(action))
            game.play(action)
        return tuple(moves)
    finally:
        game.close()


class TerminalProtocolCases:
    backend = 'python'
    search = 'python'

    def setUp(self):
        needed = ((self.backend == 'cpp', native_available),
                  (self.search == 'alphabeta-cpp', search_available))
        for required, available in needed:
            if required and not available():
                if os.environ.get('HASAMI_REQUIRE_NATIVE') == '1':
                    self.fail('Native shogi library is required')
                self.skipTest('Native shogi library is unavailable')
        self.session = Session(
            [sys.executable, '-m', 'shogi.usi', '--backend', self.backend], ROOT, 10)
        self.addCleanup(self.session.close)
        self.session.send('usi')
        self.session.until('usiok')
        self.session.send('setoption name Engine value ' + self.search)
        self.session.send('isready')
        self.session.until('readyok')

    def receive(self, prefix):
        """Keep expected protocol errors; the smoke reader normally rejects them."""
        lines = []
        while True:
            try:
                line = self.session.lines.get(timeout=self.session.timeout)
            except queue.Empty:
                self.fail(f'Timed out waiting for {prefix}: {lines}')
            self.assertIsNotNone(line, f'Engine exited before {prefix}: {lines}')
            lines.append(line)
            if line == prefix or line.startswith(prefix + ' '):
                return lines

    def bestmove(self):
        # Depth and nodes bound the work; the generous clock is only a watchdog.
        self.session.send('go depth 1 nodes 1000 movetime 30000')
        lines = self.receive('bestmove')
        self.session.send('stop')
        self.session.send('isready')
        lines += self.receive('readyok')
        best = [line for line in lines if line.startswith('bestmove ')]
        self.assertEqual(len(best), 1, lines)
        return best[0], lines

    def assert_legal_search(self, game):
        best, lines = self.bestmove()
        self.assertFalse(any(line.startswith('info string error') for line in lines), lines)
        self.assertTrue(any(line.startswith('info depth ') for line in lines), lines)
        self.assertIn(best, ['bestmove ' + move_to_usi(a) for a in game.legal_actions()])

    def check_long_game(self, plies):
        moves = long_game_moves()[:plies]
        game = create_game(rules=Rules(max_moves=0))
        self.addCleanup(game.close)
        for text in moves:
            game.play(usi_to_move(game, text))
        self.assertEqual(game.ply, plies)
        self.assertFalse(game.outcome.terminal)
        self.session.send('position startpos moves ' + ' '.join(moves))
        self.assert_legal_search(game)

    def test_320_ply_position_remains_searchable(self):
        self.check_long_game(320)

    def test_322_ply_position_is_accepted(self):
        self.check_long_game(322)

    def test_search_across_ply_320_matches_unlimited_reference(self):
        moves = long_game_moves()[:319]
        game = create_game(rules=Rules(max_moves=0))
        self.addCleanup(game.close)
        for text in moves:
            game.play(usi_to_move(game, text))
        agent = AlphaBetaCppAgent() if self.search == 'alphabeta-cpp' else AlphaBetaAgent()
        if isinstance(agent, AlphaBetaCppAgent):
            self.addCleanup(agent.close)
        expected = agent.choose(game, SearchLimits(1, 30000, 1000))
        self.session.send('position startpos moves ' + ' '.join(moves))
        best, lines = self.bestmove()
        self.assertFalse(any(line.startswith('info string error') for line in lines), lines)
        self.assertEqual(best, 'bestmove ' + move_to_usi(expected.action))
        info = [line.split() for line in lines if line.startswith('info depth ')]
        self.assertTrue(info, lines)
        self.assertEqual((int(info[-1][2]), int(info[-1][4])), (expected.depth, expected.nodes))
        self.assertIn(f' score cp {expected.score} ', ' '.join(info[-1]))

    def test_rejected_position_invalidates_go_until_recovery(self):
        game = create_game(rules=Rules(max_moves=0))
        self.addCleanup(game.close)
        commands = ('position', 'position unknown', 'position sfen invalid b - 1',
                    'position startpos unexpected',
                    'position startpos moves 7g7f 3c3e',
                    'position sfen ' + game.sfen() + ' moves 7g7f 3c3e')
        for command in commands:
            with self.subTest(command=command):
                self.session.send('position startpos moves 7g7f 3c3d')
                self.session.send(command)
                self.session.send('isready')
                errors = self.receive('readyok')
                self.assertTrue(any(line.startswith('info string error') for line in errors))
                self.assertFalse(any(line.startswith('bestmove ') for line in errors))
                for _ in range(2):
                    best, lines = self.bestmove()
                    self.assertEqual(best, 'bestmove resign')
                    self.assertTrue(any(line.startswith('info string error') for line in lines))
                    self.assertFalse(any(line.startswith('info depth ') for line in lines))
                self.session.send('position startpos')
                self.assert_legal_search(game)

    def test_usinewgame_recovers_from_rejected_position(self):
        self.session.send('position startpos moves 7g7e')
        self.receive('info string error')
        self.assertEqual(self.bestmove()[0], 'bestmove resign')
        self.session.send('usinewgame')
        game = create_game(rules=Rules(max_moves=0))
        self.addCleanup(game.close)
        self.assert_legal_search(game)

    def check_adjudicated_root(self, sfen, cycle, reason):
        moves = cycle.split() * 3
        game = create_game(rules=Rules(max_moves=0), sfen=sfen)
        self.addCleanup(game.close)
        for text in moves:
            game.play(usi_to_move(game, text))
        self.assertEqual(game.outcome.reason, reason)
        self.assertEqual(game.legal_actions(), [])
        underlying = create_game(rules=game.rules, sfen=game.sfen())
        self.addCleanup(underlying.close)
        self.session.send('position sfen ' + sfen + ' moves ' + ' '.join(moves))
        self.assert_legal_search(underlying)
        self.assert_legal_search(underlying)

    def test_fourfold_repetition_root_is_searched(self):
        self.check_adjudicated_root('4k4/9/9/9/9/9/9/9/4K4 b - 1',
                                   '5i6i 5a6a 6i5i 6a5a', 'repetition')

    def test_perpetual_check_root_is_searched(self):
        self.check_adjudicated_root('4k4/9/5R3/9/9/9/9/9/4K4 b - 1',
                                   '4c5c 5a4a 5c4c 4a5a', 'perpetual_check')

    def test_mated_root_still_resigns(self):
        self.session.send('position sfen k8/1G7/1K7/9/9/9/9/9/9 w - 1')
        best, lines = self.bestmove()
        self.assertEqual(best, 'bestmove resign')
        self.assertFalse(any(line.startswith('info string error') for line in lines), lines)

    def test_declaration_still_wins_before_and_after_adjudication(self):
        position = 'position sfen 4K4/PPPP1PPPP/4P+P3/9/9/9/9/9/4k4 b 2R2B 1'
        for suffix in ('', ' moves win'):
            with self.subTest(suffix=suffix):
                self.session.send(position + suffix)
                best, lines = self.bestmove()
                self.assertEqual(best, 'bestmove win')
                self.assertFalse(any(line.startswith('info string error') for line in lines), lines)


class PythonTerminalProtocolTests(TerminalProtocolCases, unittest.TestCase):
    pass


class NativeGameTerminalProtocolTests(TerminalProtocolCases, unittest.TestCase):
    backend = 'cpp'


class NativeSearchTerminalProtocolTests(TerminalProtocolCases, unittest.TestCase):
    search = 'alphabeta-cpp'


class PositionValidityTests(unittest.TestCase):
    def test_search_preserves_ongoing_history_and_authoritative_outcome(self):
        engine = USIEngine(output=io.StringIO())
        self.addCleanup(engine.close)
        sfen = '4k4/9/9/9/9/9/9/9/4K4 b - 1'
        cycle = '5i6i 5a6a 6i5i 6a5a'.split()
        engine.position(['sfen', *sfen.split(), 'moves', *(cycle * 2)])
        original = engine.game.clone()
        self.addCleanup(original.close)
        seen = []
        agent = AlphaBetaAgent()
        choose = agent.choose

        def observe(snapshot, limits, cancel):
            seen.append((snapshot.sfen(), snapshot.history_keys(), snapshot.outcome))
            return choose(snapshot, limits, cancel)

        with patch.object(engine, '_agent', return_value=agent), patch.object(agent, 'choose', observe):
            engine.command('go depth 1 nodes 1000 movetime 30000')
            engine.worker.join(5)
            self.assertFalse(engine.worker.is_alive())
        self.assertEqual(seen, [(original.sfen(), original.history_keys(), original.outcome)])
        engine.position(['sfen', *sfen.split(), 'moves', *(cycle * 3)])
        history = engine.game.history_keys()
        engine.command('go depth 1 nodes 1000 movetime 30000')
        engine.worker.join(5)
        self.assertFalse(engine.worker.is_alive())
        self.assertEqual(engine.game.outcome.reason, 'repetition')
        self.assertEqual(engine.game.history_keys(), history)
        self.assertNotIn('info string error', engine.output.getvalue())

    def test_rejected_move_list_is_discarded_without_searching(self):
        engine = USIEngine(output=io.StringIO())
        self.addCleanup(engine.close)
        engine.position(['startpos', 'moves', '2g2f'])
        with self.assertRaises(ValueError):
            engine.position(['startpos', 'moves', '7g7f', '3c3e'])
        self.assertIsNone(engine.game)
        with patch.object(engine, '_agent') as agent:
            engine.command('go depth 1 nodes 1')
            agent.assert_not_called()
        self.assertEqual(engine.output.getvalue().count('bestmove resign'), 1)

    def test_usi_construction_and_resets_use_unlimited_rules(self):
        engine = USIEngine(output=io.StringIO())
        self.addCleanup(engine.close)
        self.assertEqual(engine.game.rules.max_moves, 0)
        sfen = engine.game.sfen()
        for command in ('position startpos', 'position sfen ' + sfen, 'usinewgame'):
            engine.command(command)
            self.assertEqual(engine.game.rules.max_moves, 0, command)
        self.assertEqual(Rules().max_moves, 320)


if __name__ == '__main__':
    unittest.main()
