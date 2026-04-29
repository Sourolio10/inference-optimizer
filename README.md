# ResNet-50 Inference Optimization: Quantization & Runtime Benchmark

A systematic benchmarking study of inference optimization strategies for ResNet-50 on CPU hardware — comparing PyTorch quantization (dynamic INT8, static PTQ) against ONNX Runtime graph optimization across latency (p50/p95/p99), throughput, and model size.

---

## Results

| Strategy | Size (MB) | Mean (ms) | p95 (ms) | p99 (ms) | FPS | Speedup | Size Reduction |
|---|---|---|---|---|---|---|---|
| FP32 — PyTorch (baseline) | 97.79 | 48.41 | 55.97 | 60.01 | 20.7 | 1.00x | — |
| Dynamic INT8 — PyTorch | 91.94 | 51.48 | 55.40 | 59.07 | 19.4 | 0.94x ⚠️ | 6% |
| Static PTQ INT8 — PyTorch | 25.35 | **21.34** | **24.74** | **26.53** | **46.9** | **2.27x** | **74%** |
| ONNX FP32 — ORT | 97.41 | 24.60 | 27.57 | 29.54 | 40.7 | 1.97x | 0% |

> Benchmark: 500 inference runs per variant, 100-run warmup, batch size 1, CPU hardware (no GPU), input shape `(1, 3, 224, 224)`.

![Pareto curve](results/pareto_curve.png)

---

## Key Findings

**Static PTQ is the clear winner on conv-heavy architectures.**
2.27x faster inference and 74% smaller model by quantizing both Conv and Linear layers to INT8. p99 latency drops from 60ms to 26ms — critical for edge deployment where worst-case latency matters more than mean.

**Dynamic INT8 is slower than FP32 on ResNet-50 — and that's expected.**
PyTorch's `quantize_dynamic` only quantizes `nn.Linear` layers. ResNet-50's compute is dominated by `nn.Conv2d` layers, which stay at FP32. The quantization bookkeeping overhead on a single Linear layer (the FC head) exceeds any savings — resulting in a 6% regression. This pattern appears in any conv-dominant architecture. Dynamic quantization is the right tool for Transformer/LSTM-heavy models where Linear layers dominate.

**ONNX Runtime graph optimization alone delivers 1.97x speedup — with no accuracy impact.**
No quantization, no precision loss. ORT's `ORT_ENABLE_ALL` optimization level applies op fusion (Conv+BN+ReLU), memory layout optimization, and kernel selection at graph load time. This is the zero-risk optimization baseline before introducing any quantization.

---

## Methodology

### Benchmarking Protocol

- **Warmup:** 100 runs before measurement to fill CPU instruction cache and stabilize memory access patterns
- **Measurement:** 500 timed runs using `time.perf_counter()` (nanosecond resolution)
- **Batch size:** 1 — simulates single-sample edge inference, the latency-critical path
- **Statistics:** p50, p95, p99 reported — mean alone hides tail latency that matters for real-time systems
- **Input:** Random tensor `torch.randn(1, 3, 224, 224)` — benchmarks compute, not data loading

### Quantization Approaches

**Dynamic INT8 (`torch.quantization.quantize_dynamic`)**
- Quantizes weights offline to INT8; activations quantized at runtime
- Only targets `nn.Linear` layers by default
- Zero calibration data required — works on any input distribution

**Static PTQ (`torchvision.models.quantization.resnet50`)**
- Quantizes both weights and activations to INT8
- Requires calibration pass to determine activation ranges
- Uses `fbgemm` backend (x86 optimized) with fused Conv+BN+ReLU ops
- 100 calibration samples used (random tensors — sufficient for range estimation)

**ONNX Runtime FP32**
- Model exported via `torch.onnx.export` at opset 17
- Inference via `onnxruntime.InferenceSession` with `ORT_ENABLE_ALL` graph optimization
- No precision change — speedup is purely from graph-level fusion and kernel selection

---

## Setup

```bash
git clone https://github.com/Sourolio10/inference-optimizer
cd inference-optimizer
pip install -r requirements.txt
```

**Requirements:** Python 3.9+, CPU-only machine supported (no GPU required)

```
torch>=2.1.0
torchvision>=0.16.0
onnx>=1.14.0
onnxruntime>=1.16.0
numpy>=1.24.0
matplotlib>=3.7.0
```

---

## Run

```bash
python main.py
```

Runtime: ~10-15 minutes on CPU. Outputs:
- `results/metrics.json` — raw latency/size/throughput numbers
- `results/pareto_curve.png` — latency, size, and throughput comparison charts

---

## Project Structure

```
inference-optimizer/
├── main.py               # Orchestrator — runs all 4 variants end to end
├── src/
│   ├── benchmark.py      # Latency benchmarking (PyTorch + ORT) and size measurement
│   ├── quantize.py       # FP32 baseline, dynamic INT8, static PTQ, ONNX export
│   └── visualize.py      # Results table + Pareto curve plotting
├── models/               # ONNX exports (gitignored)
├── results/              # metrics.json + pareto_curve.png
└── requirements.txt
```

---

## What's Next

- **Structured pruning before quantization** — reduce FLOPs first, then re-quantize; combined approach typically achieves 3-4x speedup vs quantization alone
- **FP16 mixed-precision** — on GPU targets, FP16 often outperforms INT8 with better tooling support
- **Hardware-specific kernels** — on custom silicon (e.g. Tesla HW4, NVIDIA Orin), INT8 gains are significantly larger due to dedicated Tensor Core throughput vs generic x86 VNNI
- **Calibration data quality** — replace random tensor calibration with real representative samples; improves static PTQ accuracy on out-of-distribution inputs
- **TensorRT** — for NVIDIA targets, TensorRT INT8 with proper calibration routinely achieves 4-6x over PyTorch FP32

---

## Why This Matters for Edge Deployment

Modern edge inference systems (autonomous vehicles, robotics, mobile) run tens of neural networks simultaneously under hard latency budgets. A perception stack running 10 networks at 48ms each cannot meet a 100ms system latency target. The same stack after static PTQ runs each at 21ms — that's the difference between shipping and not shipping.

The tradeoff is not free: static PTQ requires careful calibration, accuracy validation on the full test distribution, and awareness of which layer types respond well to quantization. Dynamic quantization is often presented as a safe default — this benchmark shows it isn't for conv-heavy architectures.
