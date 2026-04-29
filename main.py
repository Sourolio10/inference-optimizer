import json
import torch
import numpy as np
import onnxruntime as ort

from src.benchmark import benchmark_pytorch, benchmark_ort, get_model_size_mb, get_file_size_mb
from src.quantize  import load_fp32, apply_dynamic, apply_static_ptq, export_onnx, quantize_onnx
from src.visualize import plot_pareto, print_summary_table

DUMMY = torch.randn(1, 3, 224, 224)
DUMMY_NP = DUMMY.numpy()
ONNX_FP32 = "models/resnet50_fp32.onnx"
ONNX_INT8  = "models/resnet50_int8.onnx"
RESULTS_PATH = "results/metrics.json"
CHART_PATH   = "results/pareto_curve.png"

ORT_OPTS = ort.SessionOptions()
ORT_OPTS.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL


def make_calibration_data(n=100):
    # Random tensors — sufficient for activation range calibration in a demo context.
    # In production: use a representative sample of your actual data distribution.
    return [torch.randn(1, 3, 224, 224) for _ in range(n)]


def main():
    results = {}

    # --- 1. FP32 Baseline ---
    print("[1/5] Benchmarking FP32 baseline...")
    model_fp32 = load_fp32()
    results["FP32 (PyTorch)"] = {
        "size_mb": get_model_size_mb(model_fp32),
        **benchmark_pytorch(model_fp32, DUMMY),
    }
    print(f"  Done. {results['FP32 (PyTorch)']['mean_ms']}ms mean latency, "
        f"{results['FP32 (PyTorch)']['size_mb']}MB")

    # --- 2. Dynamic INT8 ---
    print("[2/5] Applying dynamic quantization...")
    model_dynamic = apply_dynamic(model_fp32)
    results["Dynamic INT8 (PyTorch)"] = {
        "size_mb": get_model_size_mb(model_dynamic),
        **benchmark_pytorch(model_dynamic, DUMMY),
    }
    print(f"  Done. {results['Dynamic INT8 (PyTorch)']['mean_ms']}ms mean latency, "
        f"{results['Dynamic INT8 (PyTorch)']['size_mb']}MB")

    # --- 3. Static PTQ ---
    print("[3/5] Applying static post-training quantization (PTQ)...")
    calib_data  = make_calibration_data(n=100)
    model_static = apply_static_ptq(calib_data)
    results["Static PTQ INT8"] = {
        "size_mb": get_model_size_mb(model_static),
        **benchmark_pytorch(model_static, DUMMY),
    }
    print(f"  Done. {results['Static PTQ INT8']['mean_ms']}ms mean latency, "
        f"{results['Static PTQ INT8']['size_mb']}MB")

    # --- 4. ONNX FP32 ---
    print("[4/5] Exporting to ONNX and benchmarking FP32 with ORT...")
    export_onnx(model_fp32, DUMMY, ONNX_FP32)
    sess_fp32 = ort.InferenceSession(ONNX_FP32, ORT_OPTS, providers=["CPUExecutionProvider"])
    results["ONNX FP32 (ORT)"] = {
        "size_mb": get_file_size_mb(ONNX_FP32),
        **benchmark_ort(sess_fp32, DUMMY_NP),
    }
    print(f"  Done. {results['ONNX FP32 (ORT)']['mean_ms']}ms mean latency, "
        f"{results['ONNX FP32 (ORT)']['size_mb']}MB")

    # --- 5. ONNX INT8 ---
    print("[5/5] Applying ORT dynamic quantization and benchmarking INT8...")
    success = quantize_onnx(ONNX_FP32, ONNX_INT8)
    if success:
        sess_int8 = ort.InferenceSession(ONNX_INT8, ORT_OPTS, providers=["CPUExecutionProvider"])
        results["ONNX INT8 (ORT)"] = {
            "size_mb": get_file_size_mb(ONNX_INT8),
            **benchmark_ort(sess_int8, DUMMY_NP),
        }
        print(f"  Done. {results['ONNX INT8 (ORT)']['mean_ms']}ms mean latency, "
            f"{results['ONNX INT8 (ORT)']['size_mb']}MB")
    else:
        print("  Skipped — 4-variant results still complete for CV and interview.")

    # --- Save + Visualize ---
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {RESULTS_PATH}")

    print_summary_table(results)
    plot_pareto(results, CHART_PATH)


if __name__ == "__main__":
    main()
