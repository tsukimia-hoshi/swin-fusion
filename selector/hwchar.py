"""Offline hardware characterization for the boundary-cost selector (run once per GPU).
Measures only generic device properties; never runs any fusion candidate.
Usage: python hwchar.py --out profile_<gpu>.json"""
import argparse, json, time, torch
import datetime
import hashlib
from pathlib import Path
def tm(fn, iters=50, warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); s=torch.cuda.Event(True); e=torch.cuda.Event(True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)/iters*1e-3
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True)
    ap.add_argument('--peak-flops', type=float, help='Vendor dense FP16 tensor peak, FLOP/s; stored as P')
    a=ap.parse_args()
    d=torch.device('cuda'); p=torch.cuda.get_device_properties(d); h=torch.float16
    out=dict(name=p.name, cc=f"{p.major}.{p.minor}", sm=p.multi_processor_count,
             smem=int(getattr(p,'shared_memory_per_multiprocessor',0)), regs=int(getattr(p,'regs_per_multiprocessor',65536)),
             warps=int(getattr(p,'max_threads_per_multi_processor',2048))//32, l2=int(getattr(p,'L2_cache_size',0)),
             async_copy=p.major>=8, torch=torch.__version__, cuda=torch.version.cuda,
             measured_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             total_memory_bytes=p.total_memory, uuid=str(getattr(p,'uuid','')))
    if a.peak_flops is not None:
        out['P']=a.peak_flops
        out['P_source']='user-supplied vendor dense FP16 tensor peak (FLOP/s)'
    g={}
    for (m,n,k) in [(8192,8192,8192),(16384,1024,1024),(16384,3072,1024),(65536,384,384)]:
        A=torch.randn(m,k,device=d,dtype=h); B=torch.randn(k,n,device=d,dtype=h)
        g[f"{m}x{n}x{k}"]=2*m*n*k/tm(lambda: A@B, iters=20)
    out['gemm_flops']=g; out['P_lib']=max(g.values())
    x=torch.empty(256<<20,dtype=torch.uint8,device=d); y=torch.empty_like(x)
    out['B']=2*x.numel()/tm(lambda: y.copy_(x))
    out['B_source']='measured 256 MiB device copy; counts read plus write bytes'
    s=torch.zeros(16,device=d,dtype=h)
    out['tau_dispatch']=tm(lambda: s.add_(1), iters=2000, warm=100)
    try:
        import tilelang, tilelang.language as T
        M=N=K=8192; bm,bn,bk=128,128,32
        @tilelang.jit
        def gemm():
            @T.prim_func
            def f(A: T.Tensor((M,K),"float16"), B: T.Tensor((K,N),"float16"), C: T.Tensor((M,N),"float16")):
                with T.Kernel(T.ceildiv(N,bn), T.ceildiv(M,bm), threads=128) as (bx,by):
                    As=T.alloc_shared((bm,bk),"float16"); Bs=T.alloc_shared((bk,bn),"float16"); Cf=T.alloc_fragment((bm,bn),"float")
                    T.clear(Cf)
                    for kk in T.Pipelined(T.ceildiv(K,bk), num_stages=2 if p.major>=8 else 1):
                        T.copy(A[by*bm,kk*bk],As); T.copy(B[kk*bk,bx*bn],Bs); T.gemm(As,Bs,Cf)
                    T.copy(Cf,C[by*bm,bx*bn])
            return f
        k=gemm(); A=torch.randn(M,K,device=d,dtype=h); B=torch.randn(K,N,device=d,dtype=h); C=torch.empty(M,N,device=d,dtype=h)
        out['P_tl']=2*M*N*K/tm(lambda: k(A,B,C), iters=10)
        tiny=gemm  # launch floor of a TileLang call is measured on the smallest real call path
    except Exception as ex:
        out['P_tl_error']=repr(ex)[:300]
    # Release GEMM/copy allocations before the cache-capacity sweep.
    del A, B, x, y, s
    if 'C' in locals():
        del C
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    try:
        from .measure_l2 import measure_l2
    except ImportError:
        from measure_l2 import measure_l2
    l2_measurement=measure_l2(out['l2'], out['sm'])
    out['L2B']=l2_measurement['bytes_per_second']
    out['L2B_source']='measured read-only L1-bypassing CUDA microbenchmark'
    evidence_path=Path(a.out).with_suffix('.l2_measurement.json')
    evidence_path.write_text(json.dumps(l2_measurement,indent=2)+'\n',encoding='utf-8')
    out['L2B_measurement_file']=evidence_path.name
    out['L2B_measurement_sha256']=hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    out['hwchar_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out['measure_l2_sha256']=hashlib.sha256(Path(measure_l2.__code__.co_filename).read_bytes()).hexdigest()
    json.dump(out, open(a.out,'w'), indent=1); print(json.dumps(out, indent=1))
if __name__=='__main__': main()
