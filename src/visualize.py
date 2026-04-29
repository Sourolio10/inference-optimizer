import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


COLORS = {
    "FP32 (PyTorch)":        "#4C72B0",
    "Dynamic INT8 (PyTorch)": "#55A868",
    "Static PTQ INT8":        "#C44E52",
    "ONNX FP32 (ORT)":        "#8172B2",
    "ONNX INT8 (ORT)":        "#CCB974",
}


def plot_pareto(results, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("ResNet-50 Inference Optimization: Latency / Size / Throughput",
                fontsize=13, fontweight="bold", y=1.02)

    variants = list(results.keys())
    colors   = [COLORS.get(v, "#999") for v in variants]

    # --- Latency (mean + p95 + p99) ---
    ax = axes[0]
    x = np.arange(len(variants))
    w = 0.25
    ax.bar(x - w, [results[v]["mean_ms"] for v in variants], w, label="mean", color=colors, alpha=0.9)
    ax.bar(x,     [results[v]["p95_ms"]  for v in variants], w, label="p95",  color=colors, alpha=0.6)
    ax.bar(x + w, [results[v]["p99_ms"]  for v in variants], w, label="p99",  color=colors, alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Inference Latency")
    ax.legend(fontsize=8)

    # --- Model size ---
    ax = axes[1]
    sizes = [results[v]["size_mb"] for v in variants]
    bars = ax.bar(variants, sizes, color=colors, alpha=0.85)
    ax.set_ylabel("Size (MB)")
    ax.set_title("Model Size")
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=8)
    for bar, val in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    # --- Throughput ---
    ax = axes[2]
    fps_vals = [results[v]["fps"] for v in variants]
    bars = ax.bar(variants, fps_vals, color=colors, alpha=0.85)
    ax.set_ylabel("Throughput (FPS)")
    ax.set_title("Inference Throughput")
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=8)
    for bar, val in zip(bars, fps_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.0f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Pareto chart saved: {output_path}")
    plt.close()


def print_summary_table(results):
    fp32_mean = results["FP32 (PyTorch)"]["mean_ms"]
    fp32_size = results["FP32 (PyTorch)"]["size_mb"]

    header = f"{'Variant':<28} {'Size(MB)':>9} {'Mean(ms)':>9} {'p95(ms)':>8} {'p99(ms)':>8} {'FPS':>7} {'Speedup':>8} {'Size Reduction':>15}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for name, m in results.items():
        speedup   = round(fp32_mean / m["mean_ms"], 2)
        size_red  = round((1 - m["size_mb"] / fp32_size) * 100, 1)
        print(f"{name:<28} {m['size_mb']:>9.1f} {m['mean_ms']:>9.1f} "
            f"{m['p95_ms']:>8.1f} {m['p99_ms']:>8.1f} {m['fps']:>7.0f} "
            f"{speedup:>7.2f}x {size_red:>13.1f}%")

    print("=" * len(header) + "\n")