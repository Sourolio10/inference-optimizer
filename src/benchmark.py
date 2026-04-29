import time
import os
import numpy as np
import torch


def get_model_size_mb(model):
    path = "_tmp_size_check.pth"
    torch.save(model.state_dict(), path)
    size = os.path.getsize(path) / (1024 * 1024)
    os.remove(path)
    return round(size, 2)


def get_file_size_mb(path):
    return round(os.path.getsize(path) / (1024 * 1024), 2)


def benchmark_pytorch(model, input_tensor, n_warmup=100, n_runs=500):
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            model(input_tensor)

    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(input_tensor)
            latencies.append((time.perf_counter() - t0) * 1000)

    return _stats(latencies)


def benchmark_ort(session, input_np, n_warmup=100, n_runs=500):
    inp_name = session.get_inputs()[0].name

    for _ in range(n_warmup):
        session.run(None, {inp_name: input_np})

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(None, {inp_name: input_np})
        latencies.append((time.perf_counter() - t0) * 1000)

    return _stats(latencies)


def _stats(latencies):
    arr = np.array(latencies)
    return {
        "mean_ms":   round(float(np.mean(arr)), 2),
        "p50_ms":    round(float(np.percentile(arr, 50)), 2),
        "p95_ms":    round(float(np.percentile(arr, 95)), 2),
        "p99_ms":    round(float(np.percentile(arr, 99)), 2),
        "fps":       round(float(1000 / np.mean(arr)), 1),
    }