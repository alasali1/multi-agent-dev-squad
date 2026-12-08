"""Command-line entrypoint.

Usage:
    uv run python -m src.app "Build a function that parses ISO-8601 durations"
    uv run python -m src.app --request-file feature.txt --output-dir out/
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.llm import DEFAULT_MODEL, AnthropicStructuredLLM, LLMError
from src.orchestrator import MAX_ITERATIONS, Orchestrator
from src.sandbox import IMPLEMENTATION_FILENAME, TEST_FILENAME
from src.schemas import OrchestrationResult


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Spec -> Coder -> QA multi-agent dev squad.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("request", nargs="?", help="Feature request in natural language.")
    source.add_argument("--request-file", type=Path, help="Read the feature request from a file.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Where to write results.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        choices=range(1, MAX_ITERATIONS + 1),
        metavar=f"[1-{MAX_ITERATIONS}]",
        help=f"Coder/QA cycles before giving up (hard cap {MAX_ITERATIONS}).",
    )
    parser.add_argument(
        "--no-fallbacks",
        action="store_true",
        help="Disable server-side refusal fallbacks (needed on platforms without support).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def write_outputs(result: OrchestrationResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / IMPLEMENTATION_FILENAME).write_text(result.final_code.implementation_code, encoding="utf-8")
    (output_dir / TEST_FILENAME).write_text(result.final_code.test_code, encoding="utf-8")
    (output_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if not args.verbose:
        for noisy in ("httpx", "httpx2", "anthropic"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    request = args.request_file.read_text(encoding="utf-8") if args.request_file else args.request

    llm = AnthropicStructuredLLM(model=args.model, enable_fallbacks=not args.no_fallbacks)
    orchestrator = Orchestrator.from_llm(llm, max_iterations=args.max_iterations)

    try:
        result = orchestrator.run(request)
    except LLMError as exc:
        logging.error("Aborted: %s", exc)
        return 2

    write_outputs(result, args.output_dir)
    report = result.final_report
    print(
        f"\nStatus: {report.status} | iterations: {len(result.iterations)}/{args.max_iterations} | "
        f"tests: {report.total_tests - report.failed_tests}/{report.total_tests} passing\n"
        f"Artifacts written to: {args.output_dir.resolve()}"
    )
    return 0 if result.succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
