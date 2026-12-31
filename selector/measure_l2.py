"""Read-only L2 service-bandwidth microbenchmark (CUDA via CuPy NVRTC).

All input loads use volatile PTX ld.global.cg.v4.f32, bypassing L1.
The reported rate counts requested input bytes, in bytes/second.
"""

import statistics
import math


CUDA_SOURCE = r'''
extern "C" __global__ void l2_read(const float4* input, float* output,
                                  int vectors, int repeats) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
    for (int rep = 0; rep < repeats; ++rep) {
        for (int i = tid; i < vectors; i += stride) {
            float x, y, z, w;
            const float4* ptr = input + i;
            asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                : "=f"(x), "=f"(y), "=f"(z), "=f"(w)
                : "l"(ptr) : "memory");
            a += x; b += y; c += z; d += w;
        }
    }
    output[tid] = a + b + c + d;
}
'''


def measure_l2(l2_bytes, sm_count, *, rounds=7):
    import cupy as cp
    import numpy as np

    kernel = cp.RawKernel(CUDA_SOURCE, "l2_read", options=("--std=c++11",))
    samples = []
    sizes_mib = (1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256)
    configurations = [(sm_count * b, t) for b in (2, 4, 8) for t in (128, 256)]
    for mib in sizes_mib:
        size = mib << 20
        x = cp.random.RandomState(20261027).random_sample(size // 4, dtype=cp.float32)
        repeats = 32 if size <= l2_bytes else 8
        vectors = size // 16
        expected = float(cp.sum(x, dtype=cp.float64).get()) * repeats
        for blocks, threads in configurations:
            output = cp.empty(blocks * threads, dtype=cp.float32)
            args = (x, output, np.int32(vectors), np.int32(repeats))
            for _ in range(4):
                kernel((blocks,), (threads,), args)
            cp.cuda.get_current_stream().synchronize()
            durations = []
            for _ in range(rounds):
                start, end = cp.cuda.Event(), cp.cuda.Event()
                start.record()
                kernel((blocks,), (threads,), args)
                end.record()
                end.synchronize()
                durations.append(float(cp.cuda.get_elapsed_time(start, end)) * 1e-3)
            actual = float(cp.sum(output, dtype=cp.float64).get())
            if not math.isclose(actual, expected, rel_tol=2e-5):
                raise RuntimeError(f"L2 benchmark checksum mismatch: {actual} != {expected}")
            median_s = statistics.median(durations)
            row = dict(working_set_bytes=size, blocks=blocks, threads=threads,
                       repeats=repeats, seconds=durations, median_seconds=median_s,
                       requested_read_bytes=size * repeats,
                       bytes_per_second=size * repeats / median_s,
                       checksum=actual, checksum_expected=expected)
            samples.append(row)
        best = max((r for r in samples if r["working_set_bytes"] == size),
                   key=lambda r: r["bytes_per_second"])
        print(f"L2 scan {mib:3d} MiB: {best['bytes_per_second'] / 1e12:.4f} TB/s", flush=True)
        del args, x, output
        cp.get_default_memory_pool().free_all_blocks()

    # A non-tiny, conservatively cache-resident working set. This range is
    # specified before measuring; the selection does not use fusion cases.
    eligible = [r for r in samples if 0.2 * l2_bytes <= r["working_set_bytes"] <= 0.6 * l2_bytes]
    if not eligible:
        raise ValueError("No scanned working set lies in [20%, 60%] of L2 capacity")
    selected = max(eligible, key=lambda r: r["bytes_per_second"])
    return dict(
        bytes_per_second=selected["bytes_per_second"],
        unit="byte/s (decimal TB/s = byte/s / 1e12)",
        method="read-only volatile ld.global.cg.v4.f32; L1 bypass; repeated device-side passes",
        input_data="seeded uniform float32 random data (seed 20261027); avoids constant-data compression",
        traffic_definition="input read-request bytes; excludes small checksum-output writes",
        selection="maximum median bandwidth across scanned launch configurations and working sets in [20%,60%] of L2 capacity",
        rounds=rounds, selected=selected, samples=samples,
        cupy_version=cp.__version__, cuda_source=CUDA_SOURCE,
    )
