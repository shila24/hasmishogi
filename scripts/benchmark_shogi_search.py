"""CPU-only Family N measurements and optional paired-opening baseline matches.

The match uses 50 seeded six-ply openings twice (both colours) per opponent by
default. Native search has a fixed node budget. The Python baseline completes
its configured depth; any interrupted depth is an error, not a weaker opponent.
The game's max_moves rule ends long games; no experimental cap becomes a draw.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def wilson(group_scores):
    """Wilson score interval with one effective observation per paired opening."""
    n = len(group_scores)
    if not n:
        return [0.0, 1.0]
    p, z = sum(group_scores) / n, 1.959963984540054
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return [max(0, center-radius), min(1, center+radius)]


def play_group(job):
    from hasami.agents import SearchLimits
    from shogi import create_game
    from shogi.agents import AlphaBetaAgent
    from shogi.model import Rules
    from shogi.native_search import NativeSearch

    opponent_depth, group, seed, native_nodes, max_moves = job
    rng = random.Random(seed + group)
    opening = create_game("cpp", Rules(max_moves))
    try:
        for _ in range(6):
            opening.play(rng.choice(opening.legal_actions()))
        opening_codes, opening_sfen = opening.moves, opening.sfen()
    finally:
        opening.close()
    results = []
    for native_side in (0, 1):
        game = create_game("cpp", Rules(max_moves))
        python_agent = AlphaBetaAgent()
        start = time.monotonic()
        try:
            for code in opening_codes:
                game.play(code)
            decisions = []
            with NativeSearch(hash_mb=4) as search:
                while not game.outcome.terminal:
                    side = game.position.turn
                    if side == native_side:
                        search.set_position(game)
                        row = search.go(nodes=native_nodes)
                        action, depth, nodes = row["move"], row["depth"], row["nodes"]
                        basis = row["basis"]
                        if nodes > native_nodes or (nodes != native_nodes and row["depth"] != 64):
                            raise RuntimeError("Native fixed-node budget was not completed")
                    else:
                        decision = python_agent.choose(game, SearchLimits(opponent_depth, 3600000, 2**64-1))
                        if not decision.completed:
                            raise RuntimeError("Python baseline failed to complete its configured depth")
                        action, depth, nodes = decision.action, decision.depth, decision.nodes
                        basis = decision.basis
                    if not game.is_legal(action):
                        raise RuntimeError("Match agent returned illegal move")
                    decisions.append({"side": side, "move": action, "depth": depth, "nodes": nodes, "basis": basis})
                    game.play(action)
            score = .5 if game.outcome.winner == -1 else float(game.outcome.winner == native_side)
            results.append({"opening_group": group, "seed": seed+group, "opening_moves": opening_codes,
                            "opening_sfen": opening_sfen, "native_side": native_side,
                            "opponent": f"alphabeta:{opponent_depth}", "native_nodes": native_nodes,
                            "rules": game.rules.to_dict(), "winner": game.outcome.winner,
                            "reason": game.outcome.reason, "native_score": score, "plies": game.ply,
                            "moves": game.moves, "decisions": decisions,
                            "elapsed_seconds": time.monotonic()-start})
        finally:
            game.close()
    return results


def executable(name):
    suffix = ".exe" if os.name == "nt" else ""
    for parent in (ROOT / "build", ROOT / "build/Release"):
        path = parent / (name + suffix)
        if path.is_file():
            return str(path)
    raise RuntimeError("Native search tools are not built; run scripts/build_native.py")


def first_iteration_cost(positions, seed, nnue=None):
    """Measure depth one on seeded legal histories without generating labels or matches."""
    from contextlib import ExitStack
    import hashlib
    from hasami import create_game as create_hasami
    from hasami.agents import AlphaBetaAgent as HasamiAgent, SearchLimits
    from hasami.records import from_record, record_dict
    from shogi import create_game as create_shogi
    from shogi.agents import AlphaBetaAgent as ShogiAgent
    from shogi.native_search import NativeSearch

    if positions < 1:
        raise ValueError("positions must be positive")
    rows = []
    histories = []
    architecture = None
    with ExitStack() as stack:
        searches = [("handcrafted", stack.enter_context(NativeSearch(hash_mb=16)))]
        if nnue:
            searches.append(("nnue", stack.enter_context(NativeSearch(hash_mb=16, nnue=nnue))))
            architecture = searches[-1][1].evaluator
        for name, factory, agent in (("hasami", create_hasami, HasamiAgent()),
                                     ("shogi", create_shogi, ShogiAgent())):
            rng = random.Random(seed)
            game, game_id, sampled = factory("python"), 0, 0
            try:
                while sampled < positions:
                    legal = game.legal_actions()
                    if game.outcome.terminal or len(game.moves) >= 128:
                        game.close()
                        game, game_id = factory("python"), game_id + 1
                        continue
                    if len(game.moves) % 3 == 0:
                        common = dict(game=name, position=sampled, game_id=game_id,
                                      legal_moves=len(legal))
                        histories.append(dict(game=name, position=sampled, game_id=game_id,
                                              moves=list(game.moves)))
                        decision = agent.choose(game, SearchLimits(1, 3600000, 2**64-1))
                        if decision.depth != 1 or decision.action not in legal:
                            raise RuntimeError("Incomplete or illegal depth-one reference decision")
                        rows.append(dict(common, backend="python", evaluator="handcrafted", multipv=1,
                                         nodes=decision.nodes, elapsed_ms=decision.elapsed_ms))
                        if name == "hasami":
                            native = from_record(record_dict(game), "cpp")
                            try:
                                result = agent.choose(native, SearchLimits(1, 3600000, 2**64-1))
                                if (result.action, result.score, result.depth, result.nodes) != (
                                        decision.action, decision.score, decision.depth, decision.nodes):
                                    raise RuntimeError("Hasami first-iteration parity mismatch")
                                rows.append(dict(common, backend="cpp", evaluator="handcrafted", multipv=1,
                                                 nodes=result.nodes, elapsed_ms=result.elapsed_ms))
                            finally:
                                native.close()
                        else:
                            for label, search in searches:
                                search.set_position(game)
                                for multipv in (1, "all"):
                                    iterations = []
                                    search.go(depth=1, multipv=multipv, on_iteration=iterations.append)
                                    result = iterations[0]
                                    if result["depth"] != 1 or result["move"] not in legal:
                                        raise RuntimeError("Incomplete or illegal depth-one native decision")
                                    rows.append(dict(common, backend="cpp", evaluator=label, multipv=multipv,
                                                     nodes=result["nodes"], elapsed_ms=result["elapsed_ms"]))
                        sampled += 1
                        if sampled % 50 == 0:
                            print(f"{name}: measured {sampled}/{positions} roots", file=sys.stderr, flush=True)
                    game.play(rng.choice(legal))
            finally:
                game.close()
    summaries = []
    groups = sorted({(r["game"], r["backend"], r["evaluator"], str(r["multipv"])) for r in rows})
    for game, backend, evaluator, multipv in groups:
        group = [r for r in rows if (r["game"], r["backend"], r["evaluator"], str(r["multipv"]))
                 == (game, backend, evaluator, multipv)]
        summary = dict(game=game, backend=backend, evaluator=evaluator, multipv=multipv, positions=len(group))
        for field in ("nodes", "elapsed_ms", "legal_moves"):
            values = sorted(r[field] for r in group)
            summary[field] = {label: values[math.ceil(q * len(values))-1]
                              for label, q in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1))}
        summaries.append(summary)
    weight_info = None
    if nnue:
        digest = hashlib.sha256()
        with Path(nnue).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        weight_info = dict(sha256=digest.hexdigest(), architecture=architecture)
    return dict(seed=seed, positions_per_game=positions, sample_stride=3, game_ply_cap=128,
                hash_mb=16, qdepth=12, nnue=weight_info, summaries=summaries, observations=rows,
                positions=histories,
                limitations=["Sample maxima are not theoretical worst-case bounds or strength evidence.",
                             "Hasami and the Python shogi reference have no NNUE evaluator.",
                             "Python shogi has no quiescence; Hasami extends compulsory pending-lead replies."])


def budget_decisions(position_file, nnue=None):
    """Compare bounded decisions against unlimited depth one on recorded histories."""
    from collections import Counter
    from contextlib import ExitStack
    from hasami import create_game as hasami_game
    from hasami.agents import AlphaBetaAgent as HasamiAgent, SearchLimits
    from shogi import create_game as shogi_game
    from shogi.agents import AlphaBetaAgent as ShogiAgent
    from shogi.native_search import NativeSearch

    positions = json.loads(Path(position_file).read_text())["positions"]
    observations = []
    with ExitStack() as stack:
        searches = [("handcrafted", stack.enter_context(NativeSearch(hash_mb=16)))]
        if nnue:
            searches.append(("nnue", stack.enter_context(NativeSearch(hash_mb=16, nnue=nnue))))
        for root in positions:
            name = root["game"]
            factory = hasami_game if name == "hasami" else shogi_game
            agent = HasamiAgent() if name == "hasami" else ShogiAgent()
            for backend in ("python", "cpp"):
                game = factory(backend)
                try:
                    for move in root["moves"]:
                        game.play(move)
                    if name == "shogi" and backend == "cpp":
                        engines = searches
                    else:
                        engines = [("handcrafted", None)]
                    for evaluator, search in engines:
                        if search:
                            search.set_position(game)
                        def choose(depth, nodes):
                            if search:
                                return search.go(depth=depth, nodes=nodes)
                            result = agent.choose(game, SearchLimits(depth, 3600000, nodes))
                            return dict(move=result.action, score=result.score, depth=result.depth,
                                        nodes=result.nodes, basis=result.basis, elapsed_ms=result.elapsed_ms)
                        best = choose(1, 2**64-1)
                        for budget in (10, 100, 1000):
                            result = choose(64, budget)
                            if result["nodes"] > budget or result["move"] not in game.legal_actions():
                                raise RuntimeError("Over-budget or illegal measured decision")
                            observations.append(dict(game=name, backend=backend, evaluator=evaluator,
                                position=root["position"], budget=budget, basis=result["basis"],
                                move=result["move"], score=result["score"], depth=result["depth"],
                                nodes=result["nodes"], elapsed_ms=result["elapsed_ms"],
                                depth_one_move=best["move"], matches_depth_one=result["move"] == best["move"]))
                finally:
                    game.close()
            if (root["position"] + 1) % 50 == 0:
                print(f'{name}: measured {root["position"] + 1} bounded roots', file=sys.stderr, flush=True)
    keys = ("game", "backend", "evaluator", "budget")
    groups = sorted({tuple(row[k] for k in keys) for row in observations})
    summaries = []
    for group in groups:
        rows = [row for row in observations if tuple(row[k] for k in keys) == group]
        counts = Counter(row["basis"] for row in rows)
        summary = dict(zip(keys, group), positions=len(rows))
        summary["basis_counts"] = {basis: counts[basis] for basis in ("iteration", "partial", "static")}
        summary["matches_depth_one"] = {basis: sum(row["matches_depth_one"] for row in rows if row["basis"] == basis)
                                          for basis in ("partial", "static")}
        summaries.append(summary)
    return dict(positions_source=str(position_file), budgets=[10, 100, 1000],
                summaries=summaries, observations=observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--games", type=int, default=0, help="Games PER opponent; 100 for acceptance evidence")
    parser.add_argument("--native-nodes", type=int, default=2000)
    parser.add_argument("--opponents", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--seed", type=int, default=490049)
    parser.add_argument("--max-moves", type=int, default=320)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--game-log", type=Path, help="Append completed opening groups for resumable evidence")
    parser.add_argument("--first-iteration-cost", type=int, metavar="POSITIONS",
                        help="Measure depth-one cost for both games, without matches or data generation")
    parser.add_argument("--budget-decisions", type=Path, help="Measure bounded decisions on stored root histories")
    parser.add_argument("--nnue", type=Path, help="Weights for the optional depth-one NNUE measurement")
    args = parser.parse_args()
    if args.games < 0 or args.games % 2 or args.native_nodes < 1 or args.max_moves < 7:
        parser.error("games must be nonnegative/even, nodes positive, max-moves >= 7")
    if args.first_iteration_cost is not None or args.budget_decisions:
        result = (budget_decisions(args.budget_decisions, args.nnue) if args.budget_decisions else
                  first_iteration_cost(args.first_iteration_cost, args.seed, args.nnue))
        result["machine"] = dict(platform=platform.platform(), python=sys.version.split()[0])
        text = json.dumps(result, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
        return
    bench = json.loads(subprocess.check_output([executable("shogi_search_bench"), str(args.depth)], text=True))
    fixed = json.loads(subprocess.check_output([executable("shogi_search_bench"), "64", str(args.native_nodes)], text=True))
    mates = json.loads(subprocess.check_output([executable("shogi_search_mates"),
        str(ROOT / "cpp/shogi_search/tests/data/mates-v1.tsv")], text=True))
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    result = {"format": "shogi-search-evidence-v1", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "machine": {"cpu": cpu, "platform": platform.platform(), "python": sys.version.split()[0]},
              "depth_benchmark": bench, "fixed_node_benchmark": fixed, "mate_suite": mates,
              "matches": [], "workers": args.workers,
              "interval_method": "Wilson with paired-opening mean scores; effective n = opening groups"}
    if args.games:
        games = []
        if args.game_log and args.game_log.exists():
            games = [json.loads(line) for line in args.game_log.read_text().splitlines() if line]
        for row in games:
            if row["opponent"] not in {f"alphabeta:{depth}" for depth in args.opponents} or not 0 <= row["opening_group"] < args.games//2:
                raise ValueError("Existing game log has a different requested match set")
            if row["native_nodes"] != args.native_nodes or row["rules"]["max_moves"] != args.max_moves or row["seed"] != args.seed+row["opening_group"]:
                raise ValueError("Existing game log has incompatible match settings")
        completed = {(row["opponent"], row["opening_group"]) for row in games}
        for key in completed:
            paired = [row for row in games if (row["opponent"], row["opening_group"]) == key]
            if sorted(row["native_side"] for row in paired) != [0, 1]:
                raise ValueError("Existing game log contains an incomplete or duplicated opening pair")
        jobs = [(depth, group, args.seed, args.native_nodes, args.max_moves)
                for depth in args.opponents for group in range(args.games // 2)
                if (f"alphabeta:{depth}", group) not in completed]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(play_group, jobs):
                games.extend(rows)
                if args.game_log:
                    with args.game_log.open("a", encoding="utf-8") as output:
                        for row in rows:
                            output.write(json.dumps(row, sort_keys=True) + "\n")
                        output.flush()
                print(f"completed {rows[0]['opponent']} opening {rows[0]['opening_group']}: "
                      + ", ".join(f"{row['native_score']} ({row['reason']}, {row['plies']} plies)" for row in rows), file=sys.stderr, flush=True)
        for depth in args.opponents:
            rows = [row for row in games if row["opponent"] == f"alphabeta:{depth}"]
            group_scores = [sum(row["native_score"] for row in rows if row["opening_group"] == group)/2
                            for group in range(args.games//2)]
            result["matches"].append({"opponent": f"alphabeta:{depth}", "native_nodes": args.native_nodes,
                "games": rows, "opening_groups": len(group_scores), "group_scores": group_scores,
                "wins": sum(row["native_score"] == 1 for row in rows),
                "draws": sum(row["native_score"] == .5 for row in rows),
                "losses": sum(row["native_score"] == 0 for row in rows),
                "score_rate": sum(group_scores)/len(group_scores), "wilson95": wilson(group_scores)})
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(str(args.output))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
