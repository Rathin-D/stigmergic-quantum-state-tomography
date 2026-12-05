"""Command-line entry points; runs never overwrite previous evidence."""

import argparse
import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from .agents import STRATEGIES
from .controls import controls
from .provenance import finish_run, start_run
from .reporting import benchmark_report
from .simulation import Config, run

BENCHMARK_DEFAULT_STRATEGIES = tuple(
    strategy for strategy in STRATEGIES if strategy not in ("uncertainty", "uncertainty_trail")
)


def default_output(kind):
    return Path("experiments/runs") / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{kind}"


def main():
    parser = argparse.ArgumentParser(description="Quantum Swarm reproducible simulation tools")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "benchmark"):
        command = sub.add_parser(name)
        command.add_argument("--config", type=Path)
        command.add_argument("--output", type=Path)
        if name == "benchmark":
            command.add_argument("--seeds", type=int, default=5)
            command.add_argument(
                "--strategies", nargs="+", choices=STRATEGIES,
                default=list(BENCHMARK_DEFAULT_STRATEGIES),
            )
    for name in ("controls", "demo"):
        command = sub.add_parser(name)
        command.add_argument("--output", type=Path)
        command.add_argument("--qubits", type=int, default=6)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--sign", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()
    output = args.output or default_output(args.command)
    try:
        if args.command in ("demo", "controls"):
            result = controls(output, args.seed, args.qubits, args.sign)
            print(f"A: {result['recoverable']['verdict']}")
            print(f"B: {result['ghz_before']['verdict']} -> {result['ghz_after']['verdict']}")
            print(f"C: {result['impossible']['verdict']}")
        else:
            config = Config(**(json.loads(args.config.read_text()) if args.config else {}))
            config.validate()
            if args.command == "run":
                result = run(config, output)
                print(
                    f"Mean local TV: {result['referee_mean_patch_tv']:.6f}; shots: {result['shots']}"
                )
            else:
                if args.seeds < 1:
                    raise ValueError("At least one seed is required")
                configurations = [
                    replace(config, strategy=strategy, seed=seed)
                    for strategy in args.strategies
                    for seed in range(config.seed, config.seed + args.seeds)
                ]
                # Reject an incompatible optional arm before any acquisition or output.
                for cfg in configurations:
                    cfg.validate()
                start_run(
                    output,
                    {"base": asdict(config), "seeds": args.seeds, "strategies": args.strategies},
                )
                results = []
                for cfg in configurations:
                    strategy, seed = cfg.strategy, cfg.seed
                    result = run(cfg, output / f"{strategy}-seed-{seed}")
                    results.append(result)
                    print(
                        f"{strategy} seed={seed}: TV={result['referee_mean_patch_tv']:.6f}",
                        flush=True,
                    )
                benchmark_report(output, results)
                finish_run(output)
        print(f"Artifacts: {output.resolve()}")
    except ImportError as error:
        parser.exit(
            2, f"Missing optional research dependency: {error}. Run uv sync --extra research.\n"
        )
    except (ValueError, TypeError, FileExistsError, PermissionError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
