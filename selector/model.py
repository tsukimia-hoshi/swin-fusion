"""Analytical boundary cost model (BCM) for CPU-only latency prediction."""

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROFILE_DIR = ROOT / "profiles"

R0 = 64.0
WSAT = 8.0
P0 = dict(etaK=0.3, etaI=0.5)
# Dispatch counts approximate each route's CUDA Graph work from its stages.
DISPATCH = dict(q1=1, q2=2, q3=3, q4=5, hsf=1, staged=5)

ROUTES = {"attention": ["q1", "q2", "q3", "q4"], "ffn": ["hsf", "staged"]}
NO_OVERLAP = {"q2.kernelA LN+QKV", "q3.kernel attention", "q4.kernel attention"}
# Scalar operations per element, read from the kernel sources.
SCALAR_COEF = dict(w=4, cp=2, ln=4, aff=10, sm=10, nrm=6, gelu=20, out=3)

_REQUIRED = ("sm", "smem", "smem_block", "regs", "warps", "l2", "async_copy", "P", "P_lib", "B", "L2B", "tau_dispatch", "clock_hz")


def load_hw(path):
    """Load an offline hardware profile (capacities, P, B, L2B, tau_dispatch, clock_hz)."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED if profile.get(key) is None]
    if missing:
        raise ValueError("hardware profile missing required fields: " + ", ".join(missing))
    return profile


HW = {gpu: load_hw(PROFILE_DIR / f"profile_{gpu}.json") for gpu in ("t4", "l4", "a100_40gb")}
HW["a100"] = HW["a100_40gb"]


def pad16(x):
    return (x + 15) // 16 * 16


def _resolve_hw(gpu_or_hw):
    if isinstance(gpu_or_hw, dict):
        return gpu_or_hw
    if str(gpu_or_hw) in HW:
        return HW[str(gpu_or_hw)]
    if Path(gpu_or_hw).is_file():
        return load_hw(gpu_or_hw)
    raise KeyError(f"unknown GPU or hardware profile: {gpu_or_hw}")


def _floor(name, value):
    return {"name": name, "type": "floor", "time": value}


def _scalar_ops(name, C, h=0, S=0, cfg=None, r=0):
    """Per-CTA scalar (non-tensor-core) operation count of a custom kernel stage."""
    k = SCALAR_COEF
    if name.startswith("hsf"):
        bm, bh, _ = cfg
        H = r * C
        return k["w"] * bm * C + k["cp"] * bm * C * math.ceil(H / bh) + k["w"] * C * H + k["gelu"] * bm * H + k["out"] * bm * C
    D = h * pad16(C // h)
    _, bn, bh = cfg
    m = 64 if name.startswith(("q2", "q4")) else S
    qkv = k["w"] * 3 * C * D + k["cp"] * m * C * h + k["aff"] * 3 * m * D + k["ln"] * m * C
    att = k["sm"] * m * S * h + k["nrm"] * m * D + k["cp"] * (m + 2 * S) * C
    out = k["cp"] * math.ceil(C / bn) * bn * math.ceil(D / bh) * bh + k["out"] * m * C
    return {
        "q1.kernel O_all": qkv + att + out,
        "q2.kernelA LN+QKV": qkv,
        "q2.kernelB Attention+O": att + out,
        "q3.kernel attention": (qkv + att + k["cp"] * m * C + (h - 1) * k["ln"] * m * C) / h,
        "q4.kernel attention": att / h,
    }[name]


def _kernel_detail(name, hw, th, G, F, M_cta, M_glob, smem, regs, ops, t=128, cfg=None, W_cta=0, L2_extra=0):
    r = min(regs, 255)
    stage = dict(name=name, type="custom", G=G, flops_per_cta=F, smem_bytes=smem, regs_est=r,
                 scalar_ops_per_cta=ops, W_cta=W_cta, l2_input_repeat_bytes=G * L2_extra)
    if cfg is not None:
        stage["config"] = dict(bm=cfg[0], bh=cfg[1], bk=cfg[2])
    if smem > hw["smem_block"]:
        stage.update(k=0, waves=math.inf, occ=0.0, t_compute=math.inf, t_memory=math.inf,
                     copy_overlap=False, bound="memory", time=math.inf)
        return stage, "smem > per-block limit"
    k = max(1, min(hw["smem"] // max(smem, 1), hw["regs"] // (r * t), hw["warps"] * 32 // t))
    occ = min(1.0, k * t / 32 / WSAT)
    full, tail = divmod(G, hw["sm"] * k)
    tail_k = math.ceil(tail / hw["sm"])
    tail_occ = min(1.0, tail_k * t / 32 / WSAT) if tail else 1.0
    t_tensor = (full * k / occ + tail_k / tail_occ) * F / (th["etaK"] * hw["P"] / hw["sm"])
    rounds = full * k + tail_k
    t_scalar = rounds * ops / 32 / (4 * hw["clock_hz"] * th["etaI"])
    tc = t_tensor + t_scalar
    u = min(1.0, min(hw["sm"], math.ceil(G / k)) / hw["sm"] * occ * 2)
    t_dram = (G * M_cta + M_glob) / (hw["B"] * u)
    t_l2 = (G * (W_cta + M_cta + L2_extra) + M_glob) / (hw["L2B"] * u)
    tm = max(t_dram, t_l2)
    overlap = bool(hw["async_copy"]) and name not in NO_OVERLAP
    stage.update(k=k, waves=math.ceil(G / (hw["sm"] * k)), occ=occ, t_tensor=t_tensor, t_scalar=t_scalar,
                 t_compute=tc, t_dram=t_dram, t_l2=t_l2, t_memory=tm, copy_overlap=overlap,
                 bound="compute" if tc >= tm else "memory", time=max(tc, tm) if overlap else tc + tm)
    return stage, None


def _library_detail(name, hw, F, M):
    tc = F / hw["P_lib"]
    tm = M / hw["B"]
    return {"name": name, "type": "library", "flops": F, "bytes": M, "t_compute": tc, "t_memory": tm,
            "bound": "compute" if tc >= tm else "memory", "time": max(tc, tm)}


class _Stages(list):
    def kernel(self, *args, **kwargs):
        stage, reason = _kernel_detail(*args, **kwargs)
        self.append(stage)
        return reason

    def library(self, name, hw, F, M):
        self.append(_library_detail(name, hw, F, M))

    def result(self, reason=None, **extra):
        if reason:
            return {"total": math.inf, "stages": list(self), "reason": reason}
        return {"total": sum(stage["time"] for stage in self), "stages": list(self), **extra}


def _default_tiles(C, h):
    d = C // h
    padded = pad16(d) != d
    width = h * pad16(d)
    sizes = (32, 48, 16) if padded else (32, 48, 64) if C == 96 else (64, 48, 32)
    tile = next((v for v in sizes if width % v == 0), width)
    return tile, tile, tile


def _ffn_tiles(C, H):
    if C % 16 or H % 16:
        return 64, next((v for v in (64, 48, 32, 16) if H % v == 0), 64), 48
    return (64, next((v for v in (64, 96, 128, 32, 16) if H % v == 0), H),
            next((v for v in (64, 48, 96, 32, 16) if C % v == 0), C))


def _explain_attention(route, hw, th, N, C, h, w):
    S = w * w
    dp = pad16(C // h)
    nW = N // S
    b = 2
    e = N * C * b
    bk, bn, bh = _default_tiles(C, h)
    tiles = (bk, bn, bh)
    qkv_smem = 3 * S * dp * b + 3 * dp * bk * b + 2 * S * 4
    base = qkv_smem + bn * bh * b + bn * dp * b
    accq = (64 * dp + 64 * 64 + 64 * dp) / 128
    st = _Stages([_floor("floor", DISPATCH[route] * hw["tau_dispatch"])])

    def ops(name):
        return _scalar_ops(name, C, h, S, tiles)

    if route == "q1":
        # W8 streaming can keep X and small per-head outputs on chip.
        if S == 64 and dp <= 64:
            smem_block = hw["smem_block"]
            fragment_out = h <= 4
            out = 0 if fragment_out else h * 64 * dp * b
            kv = 64 * max(dp, bn) * b
            w_slot = max(dp, bn) * max(bk, dp) * b
            x_tile = 64 * bk * b
            if x_tile + kv + out + w_slot + 2048 <= smem_block:
                x_all = math.ceil(C / bk) * x_tile
                cache_x = x_all + kv + out + w_slot + 1024 <= min(98304, smem_block - 2048)
                x_bytes = x_all if cache_x else x_tile
                aligned = C % bk == C % bn == 0 and C // h == dp
                double_w = hw["async_copy"] and aligned and x_bytes + kv + out + 2*w_slot + 1024 <= min(50176, smem_block // 2)
                regs = R0 + accq + (64 * dp * (h - 1) / 128 if fragment_out else 0)
                flop = 8 * S * C * h * dp + 4 * S * S * h * dp
                smem = x_bytes + kv + out + w_slot * (1 + double_w) + 512
                repeat = 0 if cache_x else (3*h + 1) * S * C * b
                reason = st.kernel("q1.kernel O_all", dict(hw, async_copy=double_w), th, nW,
                                   flop, 2*S*C*b, 4*C*C*b, smem, regs, ops("q1.kernel O_all"),
                                   W_cta=4*C*C*b, L2_extra=repeat)
                return st.result(reason)
        g = 1
        if h > 1:
            g = next((c for c in (h, h // 2, h // 4, 1)
                      if c > 0 and h % c == 0 and base + c * S * dp * b <= hw["smem"]), 0)
            if g == 0 or base + S * dp * b > hw["smem"]:
                return st.result("q1: one-head O_all group exceeds smem")
        Mc = 2 * S * C * b * (h // g if h > 1 else 1)
        smem = base + (g * S * dp * b if h > 1 else 0)
        reason = st.kernel("q1.kernel O_all", hw, th, nW, 8 * S * C * C + 4 * S * S * C, Mc, 4 * C * C * b,
                           smem, R0 + accq, ops("q1.kernel O_all"),
                           W_cta=4 * C * C * b, L2_extra=(h + 1) * S * C * b)
        return st.result(reason and "q1: smem > device")

    if route == "q3":
        # Each head computes its own LN statistics from the window. Amortize
        # input DRAM traffic across heads; charge repeat reads to the L2 path.
        d = C // h
        reason = st.kernel("q3.kernel attention", hw, th, nW * h,
                           6 * S * C * dp + 4 * S * S * dp, 2 * S * d * b,
                           3 * C * C * b, qkv_smem, R0 + accq, ops("q3.kernel attention"),
                           W_cta=3 * C * d * b, L2_extra=S * (2 * C - d) * b)
        if reason:
            return st.result("q3: smem > device")
        st.library("q3.lib linear out-proj", hw, 2 * N * C * C, 2 * e + C * C * b)
        st.library("q3.lib residual", hw, 0, 3 * e)
        return st.result()

    if route == "q2":
        # Match the flat QKV cache and per-SM residency check in the default factory.
        c_tiles = math.ceil(C / bk)
        flat_stages = 2 if C % bk == 0 and 3*C % 64 == 0 and hw["async_copy"] else 1
        flat_estimate = (64*c_tiles + 64*flat_stages) * bk * b + 2048
        flat = flat_estimate <= hw["smem_block"] and (C // h < 64 or 2*flat_estimate <= hw["smem"])
        if flat:
            a_smem, width, repeat = flat_estimate - 1536, 64, 0
            flops = 2 * 64 * (64 * math.ceil(3*C / 64)) * c_tiles * bk
            scalar = ops("q2.kernelA LN+QKV") - SCALAR_COEF["cp"] * 64 * C * (h - 1)
        else:
            a_smem, width, repeat = 3*dp*bk*b + 512, 3*dp, h*64*C*b
            flops = 6 * 64 * h * dp * c_tiles * bk
            scalar = ops("q2.kernelA LN+QKV")
        reason = st.kernel("q2.kernelA LN+QKV", hw, th, N // 64, flops, 4 * 64 * C * b, 3 * C * C * b,
                           a_smem, R0 + 64 * width / 128, scalar, W_cta=3 * C * C * b, L2_extra=repeat)
        if reason:
            return st.result("q2.kernelA: smem > device")
        smem = (3*64*dp + 64*(math.ceil(C / bh)*bh) + bn*bh) * b
        reason = st.kernel("q2.kernelB Attention+O", hw, th, N // 64, 4 * 64 * S * C + 2 * 64 * C * C,
                           4 * 64 * C * b, C * C * b, smem, R0 + accq, ops("q2.kernelB Attention+O"),
                           W_cta=C * C * b, L2_extra=(2*S - 64) * C * b)
        return st.result(reason and "q2.kernelB: smem > device")

    if route == "q4":
        d = C // h
        st.library("q4.lib LN", hw, 0, 2 * e)
        st.library("q4.lib linear QKV", hw, 6 * N * C * C, 4 * e + 3 * C * C * b)
        # A CTA owns 64 queries of one head; MMA uses padded lanes, global I/O uses d.
        reason = st.kernel("q4.kernel attention", hw, th, (N // 64) * h, 4 * 64 * S * dp,
                           (128 + 2 * S) * d * b, 0, 3 * 64 * dp * b,
                           R0 + (64 * dp + 64 * 64) / 128, ops("q4.kernel attention"))
        if reason:
            return st.result("q4: smem > device")
        st.library("q4.lib linear output", hw, 2 * N * C * C, 2 * e + C * C * b)
        st.library("q4.lib residual", hw, 0, 3 * e)
        return st.result()

    raise KeyError(route)


def _explain_ffn(route, hw, th, N, C, r):
    H = r * C
    b = 2
    e = N * C * b
    floor = _floor("floor", DISPATCH[route] * hw["tau_dispatch"])
    if route == "staged":
        st = _Stages([floor])
        st.library("staged.lib LN", hw, 0, 2 * e)
        st.library("staged.lib linear up", hw, 2 * N * C * H, (N * C + N * H) * b + C * H * b)
        st.library("staged.lib activation", hw, 0, 2 * N * H * b)
        st.library("staged.lib linear down", hw, 2 * N * C * H, (N * C + N * H) * b + C * H * b)
        st.library("staged.lib residual", hw, 0, 3 * e)
        return st.result()
    if route == "hsf":
        cfg = _ffn_tiles(C, H)
        bm, bh, bk = cfg
        Cp = pad16(C)
        # HSF preloads X when it shares space with the active weight slots.
        nk, nh = math.ceil(C / bk), math.ceil(H / bh)
        x_tile = bm*bk*b
        w_tile = max(bh,bk)**2*b
        stats = 2*bm*4
        budget = max(49152, hw["smem_block"] - 4096)
        aligned = C % bk == H % bh == 0
        double_w = hw["async_copy"] and aligned and x_tile + 2*w_tile + stats <= budget
        weights = (1+double_w)*w_tile
        cache_x = nk*x_tile + weights + stats <= budget
        smem = (nk if cache_x else 1)*x_tile + weights + stats
        st = _Stages([floor])
        reason = st.kernel("hsf.kernel fused projection", dict(hw, async_copy=double_w), th, math.ceil(N / bm), 4 * bm * nk * bk * nh * bh,
                           2 * bm * C * b, 2 * C * H * b, smem, R0 + (bm * bh + bm * Cp) / 128,
                           _scalar_ops("hsf", C, cfg=cfg, r=r), cfg=cfg,
                           W_cta=2 * C * H * b, L2_extra=0 if cache_x else (nh + 1) * bm * C * b)
        return st.result(reason and "hsf: default tile exceeds smem", config=dict(bm=bm, bh=bh, bk=bk))
    raise KeyError(route)


def _footprint(kind, route, x):
    N, C = x["N"], x["C"]
    if kind == "attention":
        return {"q1": 2, "q2": 5, "q3": 4, "q4": 7}[route] * (2 * N * C) + 8 * C * C
    r = x["r"]
    return (2 if route == "hsf" else max(2 * r + 2, r + 3)) * (2 * N * C) + 4 * r * C * C


def _explain_once(kind, route, hw, x, th):
    """One route at one batch size; DRAM bandwidth blended with L2B by the resident fraction."""
    footprint = _footprint(kind, route, x)
    fraction = min(1.0, hw["l2"] / footprint)
    B_eff = 1.0 / (fraction / hw["L2B"] + (1.0 - fraction) / hw["B"])
    model_hw = dict(hw, B=B_eff)
    if kind == "attention":
        result = _explain_attention(route, model_hw, th, x["N"], x["C"], x["h"], x["w"])
    else:
        result = _explain_ffn(route, model_hw, th, x["N"], x["C"], x["r"])
    result["l2_residency"] = dict(footprint_bytes=footprint, l2_capacity_bytes=hw["l2"],
                                  resident_fraction=fraction, B_eff=B_eff)
    return result


def _chunk_plan(route, hw, x):
    """Source batch-chunking of SplitQ/Separate when a whole batch's QKV overflows L2."""
    batch = x.get("B", 1)
    if route not in ("q2", "q4") or batch <= 1:
        return None
    per_image = x["N"] // batch * 3 * x["C"] * 2
    budget = hw["l2"]
    total = per_image * batch
    if per_image > budget or total <= budget or total < int(budget * 1.5):
        return None
    chunk = max(1, min(batch, int(budget // per_image)))
    return chunk, math.ceil(batch / chunk)


def explain(kind, route, gpu_or_hw, x, th):
    """Return predicted latency and per-stage cost breakdown for one route."""
    if kind not in ROUTES:
        raise KeyError(kind)
    hw = _resolve_hw(gpu_or_hw)
    full = _explain_once(kind, route, hw, x, th)
    plan = _chunk_plan(route, hw, x) if kind == "attention" else None
    if plan is None:
        return full
    chunk, count = plan
    batch = x["B"]
    stages = [dict(full["stages"][0])]
    for start in range(0, batch, chunk):
        part = _explain_once(kind, route, hw, dict(x, N=x["N"] // batch * min(chunk, batch - start)), th)
        stages += part["stages"][1:] if route == "q2" else part["stages"][1:4]
    if route == "q4":
        stages += full["stages"][4:]
    stages.append(_floor("extra chunk dispatch", (count - 1) * (2 if route == "q2" else 3) * hw["tau_dispatch"]))
    return dict(full, stages=stages, total=sum(stage["time"] for stage in stages), chunks=count)


def predict(kind, route, gpu_or_hw, x, th):
    return explain(kind, route, gpu_or_hw, x, th)["total"]


def select(kind, gpu_or_hw, x, th):
    explanations = {route: explain(kind, route, gpu_or_hw, x, th) for route in ROUTES[kind]}
    predicted = {route: detail["total"] for route, detail in explanations.items()}
    best = min(predicted, key=predicted.get)
    return {
        "selected": best if predicted[best] < math.inf else None,
        "predicted": predicted,
        "explanation": explanations,
    }
