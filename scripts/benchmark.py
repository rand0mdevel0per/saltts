"""Benchmark script for SalTTS."""

import argparse
import time
import numpy as np
from saltts.inference.engine import SalTTSEngine


def benchmark_latency(engine, num_runs=100):
    """Benchmark latency."""
    print("Benchmarking latency...")
    latencies = []

    test_texts = [
        "Hello, this is a test.",
        "The quick brown fox jumps over the lazy dog.",
        "Speech synthesis is the artificial production of human speech.",
    ]

    for i in range(num_runs):
        text = test_texts[i % len(test_texts)]
        audio_output = engine.synthesize(text)
        latencies.append(audio_output.latency_ms)

    latencies = np.array(latencies)

    print(f"\nLatency Statistics (ms):")
    print(f"  Mean: {np.mean(latencies):.2f}")
    print(f"  Median (P50): {np.percentile(latencies, 50):.2f}")
    print(f"  P95: {np.percentile(latencies, 95):.2f}")
    print(f"  P99: {np.percentile(latencies, 99):.2f}")
    print(f"  Min: {np.min(latencies):.2f}")
    print(f"  Max: {np.max(latencies):.2f}")


def main():
    """Run benchmarks."""
    parser = argparse.ArgumentParser(description="SalTTS Benchmark")
    parser.add_argument("--mode", type=str, default="latency", help="Benchmark mode")
    parser.add_argument("--num-runs", type=int, default=100, help="Number of runs")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    args = parser.parse_args()

    # Initialize engine
    print("Initializing SalTTS engine...")
    engine = SalTTSEngine(device=args.device)

    # Run benchmark
    if args.mode == "latency":
        benchmark_latency(engine, args.num_runs)
    else:
        print(f"Unknown benchmark mode: {args.mode}")


if __name__ == "__main__":
    main()
