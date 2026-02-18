#!/usr/bin/env python3
"""Benchmark runner: evaluates all engines against the test dataset."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.device_registry import DeviceRegistry
from src.core.models import CommandResult
from src.engines.base import BaseEngine
from src.engines.rule_engine import RuleEngine
from src.engines.intent_engine import IntentEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    id: int
    category: str
    text: str
    expected_device: str | None
    expected_action: str | None
    expected_params: dict = field(default_factory=dict)


@dataclass
class TestResult:
    test_id: int
    text: str
    category: str
    expected_device: str | None
    expected_action: str | None
    predicted_device: str | None
    predicted_action: str | None
    predicted_params: dict = field(default_factory=dict)
    confidence: float = 0.0
    latency_ms: float = 0.0
    device_correct: bool = False
    action_correct: bool = False
    full_correct: bool = False


@dataclass
class EngineResult:
    engine_name: str
    total_tests: int = 0
    device_accuracy: float = 0.0
    action_accuracy: float = 0.0
    full_accuracy: float = 0.0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    memory_mb: float = 0.0
    # Per-category accuracy
    formal_accuracy: float = 0.0
    informal_accuracy: float = 0.0
    edge_accuracy: float = 0.0
    details: list[TestResult] = field(default_factory=list)
    category_results: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def load_test_cases(path: Path) -> list[TestCase]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cases = []
    for item in data["test_commands"]:
        cases.append(TestCase(
            id=item["id"],
            category=item["category"],
            text=item["text"],
            expected_device=item.get("expected_device"),
            expected_action=item.get("expected_action"),
            expected_params=item.get("expected_params", {}),
        ))
    return cases


def evaluate_engine(engine: BaseEngine, test_cases: list[TestCase]) -> EngineResult:
    """Run all test cases through an engine and compute metrics."""
    results: list[TestResult] = []
    latencies: list[float] = []

    # Measure memory before
    tracemalloc.start()

    for tc in test_cases:
        start = time.perf_counter()
        try:
            cmd = engine.parse(tc.text)
        except Exception as e:
            logger.error("Engine %s failed on '%s': %s", engine.name, tc.text, e)
            cmd = CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=engine.name
            )
        elapsed_ms = (time.perf_counter() - start) * 1000

        device_ok = cmd.device_id == tc.expected_device
        action_ok = cmd.action == tc.expected_action
        full_ok = device_ok and action_ok

        tr = TestResult(
            test_id=tc.id,
            text=tc.text,
            category=tc.category,
            expected_device=tc.expected_device,
            expected_action=tc.expected_action,
            predicted_device=cmd.device_id,
            predicted_action=cmd.action,
            predicted_params=cmd.params,
            confidence=cmd.confidence,
            latency_ms=elapsed_ms,
            device_correct=device_ok,
            action_correct=action_ok,
            full_correct=full_ok,
        )
        results.append(tr)
        latencies.append(elapsed_ms)

    # Memory usage
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    memory_mb = peak / (1024 * 1024)

    # Compute metrics
    total = len(results)
    device_correct = sum(1 for r in results if r.device_correct)
    action_correct = sum(1 for r in results if r.action_correct)
    full_correct = sum(1 for r in results if r.full_correct)

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0
    p95_idx = int(len(sorted_lat) * 0.95)
    p95 = sorted_lat[min(p95_idx, len(sorted_lat) - 1)] if sorted_lat else 0

    # Per-category
    categories: dict[str, list[TestResult]] = {}
    for r in results:
        categories.setdefault(r.category, []).append(r)

    def cat_accuracy(cat_results: list[TestResult]) -> float:
        if not cat_results:
            return 0.0
        return sum(1 for r in cat_results if r.full_correct) / len(cat_results)

    return EngineResult(
        engine_name=engine.name,
        total_tests=total,
        device_accuracy=device_correct / total if total else 0,
        action_accuracy=action_correct / total if total else 0,
        full_accuracy=full_correct / total if total else 0,
        avg_latency_ms=sum(latencies) / total if total else 0,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        max_latency_ms=max(latencies) if latencies else 0,
        memory_mb=memory_mb,
        formal_accuracy=cat_accuracy(categories.get("formal", [])),
        informal_accuracy=cat_accuracy(categories.get("informal", [])),
        edge_accuracy=cat_accuracy(categories.get("edge", [])),
        details=results,
        category_results={cat: cat_accuracy(items) for cat, items in categories.items()},
    )


def print_comparison(results: list[EngineResult]) -> None:
    """Print a comparison table of all engine results."""
    print("\n" + "=" * 100)
    print("  BENCHMARK RESULTS")
    print("=" * 100)

    # Header
    header = (
        f"{'Engine':<25} {'Device%':>8} {'Action%':>8} {'Full%':>8} "
        f"{'Avg(ms)':>8} {'P95(ms)':>8} {'Mem(MB)':>8}"
    )
    print(header)
    print("-" * 100)

    for r in results:
        row = (
            f"{r.engine_name:<25} "
            f"{r.device_accuracy * 100:>7.1f}% "
            f"{r.action_accuracy * 100:>7.1f}% "
            f"{r.full_accuracy * 100:>7.1f}% "
            f"{r.avg_latency_ms:>7.2f} "
            f"{r.p95_latency_ms:>7.2f} "
            f"{r.memory_mb:>7.1f} "
        )
        print(row)

    print("=" * 100)

    # Per-category breakdown
    if results and results[0].category_results:
        print("\n  Per-Category Accuracy:")
        all_cats = sorted(set(
            cat for r in results for cat in r.category_results
        ))
        cat_header = f"  {'Category':<20}"
        for r in results:
            cat_header += f" {r.engine_name:>18}"
        print(cat_header)
        print("  " + "-" * (20 + 19 * len(results)))
        for cat in all_cats:
            cat_row = f"  {cat:<20}"
            for r in results:
                acc = r.category_results.get(cat, 0)
                cat_row += f" {acc * 100:>17.1f}%"
            print(cat_row)
        print()

    # Print ALL mismatches for each engine
    for r in results:
        mismatches = [d for d in r.details if not d.full_correct]
        if mismatches:
            print(f"\n--- {r.engine_name}: {len(mismatches)} mismatches ---")
            for m in mismatches:
                print(
                    f"  [{m.category}] \"{m.text}\" "
                    f"→ expected=({m.expected_device}, {m.expected_action}) "
                    f"got=({m.predicted_device}, {m.predicted_action}) "
                    f"conf={m.confidence:.2f}"
                )


def save_results(results: list[EngineResult], output_dir: Path) -> Path:
    """Save results to JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"benchmark_{timestamp}.json"

    data = {
        "timestamp": timestamp,
        "engines": [],
    }
    for r in results:
        engine_data = {
            "engine_name": r.engine_name,
            "total_tests": r.total_tests,
            "device_accuracy": r.device_accuracy,
            "action_accuracy": r.action_accuracy,
            "full_accuracy": r.full_accuracy,
            "formal_accuracy": r.formal_accuracy,
            "informal_accuracy": r.informal_accuracy,
            "edge_accuracy": r.edge_accuracy,
            "avg_latency_ms": r.avg_latency_ms,
            "p50_latency_ms": r.p50_latency_ms,
            "p95_latency_ms": r.p95_latency_ms,
            "max_latency_ms": r.max_latency_ms,
            "memory_mb": r.memory_mb,
            "details": [
                {
                    "test_id": d.test_id,
                    "text": d.text,
                    "category": d.category,
                    "expected_device": d.expected_device,
                    "expected_action": d.expected_action,
                    "predicted_device": d.predicted_device,
                    "predicted_action": d.predicted_action,
                    "predicted_params": d.predicted_params,
                    "confidence": d.confidence,
                    "latency_ms": d.latency_ms,
                    "device_correct": d.device_correct,
                    "action_correct": d.action_correct,
                    "full_correct": d.full_correct,
                }
                for d in r.details
            ],
        }
        data["engines"].append(engine_data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info("Results saved to %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------

def create_engines(
    registry: DeviceRegistry, engines_to_run: list[str]
) -> list[BaseEngine]:
    """Create engine instances based on requested names."""
    available: dict[str, callable] = {
        "rule": lambda: RuleEngine(registry),
        "intent": lambda: IntentEngine(registry),
    }

    # Conditionally add engines that need extra dependencies
    try:
        from src.engines.vector_engine import VectorEngine
        available["vector"] = lambda: VectorEngine(registry)
    except ImportError:
        logger.warning("Vector engine unavailable (missing dependencies)")

    try:
        from src.engines.hybrid_engine import HybridEngine
        available["hybrid"] = lambda: HybridEngine(registry)
    except ImportError:
        logger.warning("Hybrid engine unavailable (missing dependencies)")

    try:
        from src.engines.slm_engine import SLMEngine
        slm_model_path = os.environ.get("SLM_MODEL_PATH")
        available["slm"] = lambda: SLMEngine(registry, model_path=slm_model_path)
    except ImportError:
        logger.warning("SLM engine unavailable (missing dependencies)")

    engines = []
    for name in engines_to_run:
        if name in available:
            engine = available[name]()
            try:
                engine.initialize()
                engines.append(engine)
                logger.info("Initialized engine: %s", engine.name)
            except Exception as e:
                logger.error("Failed to initialize %s: %s", name, e)
        else:
            logger.warning("Unknown engine: %s (available: %s)", name, list(available.keys()))

    return engines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run STT-to-Device benchmark")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["rule", "intent"],
        help="Engines to benchmark (default: rule intent). "
        "Available: rule, vector, hybrid, intent, slm",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default=str(PROJECT_ROOT / "data" / "devices.json"),
        help="Path to devices JSON",
    )
    parser.add_argument(
        "--tests",
        type=str,
        default=str(PROJECT_ROOT / "data" / "test_commands.json"),
        help="Path to test commands JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "benchmarks" / "results"),
        help="Directory for result files",
    )
    args = parser.parse_args()

    # Load data
    registry = DeviceRegistry.from_json(args.devices)
    logger.info("Loaded %d devices", len(registry.list_devices()))

    test_cases = load_test_cases(Path(args.tests))
    logger.info("Loaded %d test cases", len(test_cases))

    # Create and run engines
    engines = create_engines(registry, args.engines)
    if not engines:
        logger.error("No engines available to benchmark")
        sys.exit(1)

    all_results: list[EngineResult] = []
    for engine in engines:
        logger.info("Benchmarking: %s", engine.name)
        result = evaluate_engine(engine, test_cases)
        all_results.append(result)
        logger.info(
            "%s → Full accuracy: %.1f%%, Avg latency: %.2fms",
            engine.name,
            result.full_accuracy * 100,
            result.avg_latency_ms,
        )
        engine.shutdown()

    # Output
    print_comparison(all_results)
    save_results(all_results, Path(args.output_dir))


if __name__ == "__main__":
    main()
