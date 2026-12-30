"""Kerbal evaluation, e2e throughput/energy benchmarking, and autoresearch harness."""

from kerbal.eval.autoresearch import (
    DEFAULT_NANO_SWEEP_GRID,
    AutoResearchRunner,
    SweepTrialConfig,
    TrialResult,
    format_leaderboard_markdown,
    generate_sweep_trials,
)
from kerbal.eval.bench_e2e import (
    BenchResult,
    PowerMonitor,
    benchmark_engine,
    compare_bitbin_vs_bf16,
    format_bench_markdown,
)
from kerbal.eval.harness import (
    MultipleChoiceItem,
    evaluate_multiple_choice,
    evaluate_needle_in_haystack,
    evaluate_perplexity,
    load_mc_benchmark,
    score_choice_loglikelihood,
)

__all__ = [
    "AutoResearchRunner",
    "BenchResult",
    "DEFAULT_NANO_SWEEP_GRID",
    "MultipleChoiceItem",
    "PowerMonitor",
    "SweepTrialConfig",
    "TrialResult",
    "benchmark_engine",
    "compare_bitbin_vs_bf16",
    "evaluate_multiple_choice",
    "evaluate_needle_in_haystack",
    "evaluate_perplexity",
    "format_bench_markdown",
    "format_leaderboard_markdown",
    "generate_sweep_trials",
    "load_mc_benchmark",
    "score_choice_loglikelihood",
]
