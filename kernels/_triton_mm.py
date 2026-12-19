"""Experimental strided FP32 GEMM. No TF32, casts, split-K or atomics."""
from contextlib import nullcontext

import torch
import triton
import triton.language as tl


@triton.jit
def _mm(A, B, C, M, N, K, am, ak, bk, bn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
        ALIGNED: tl.constexpr):
    pid = tl.program_id(0)
    # Reuse B across nearby row tiles, including a partially filled last group.
    mt = tl.cdiv(M, BM)
    nt = tl.cdiv(N, BN)
    group = pid // (GROUP*nt)
    start = group*GROUP
    height = tl.minimum(mt-start, GROUP)
    local = pid % (GROUP*nt)
    rows = (start+local%height)*BM + tl.arange(0,BM)
    cols = (local//height)*BN + tl.arange(0,BN)
    offsets = tl.arange(0,BK)
    accum = tl.full((BM,BN),0.,tl.float32)
    for i in range(tl.cdiv(K,BK)):
        k = i*BK + offsets
        ap = A+rows[:,None]*am+k[None,:]*ak
        bp = B+k[:,None]*bk+cols[None,:]*bn
        if ALIGNED:
            a = tl.load(ap)
            b = tl.load(bp)
        else:
            a = tl.load(ap,(rows[:,None]<M) & (k[None,:]<K),0.)
            b = tl.load(bp,(k[:,None]<K) & (cols[None,:]<N),0.)
        accum = tl.dot(a,b,accum,input_precision="ieee",out_dtype=tl.float32)
    cp = C+rows[:,None]*N+cols[None,:]
    if ALIGNED:
        tl.store(cp,accum)
    else:
        tl.store(cp,accum,(rows[:,None]<M) & (cols[None,:]<N))


def _product(a,b):
    m,k = a.shape
    n = b.size(1)
    c = a.new_empty((m,n))
    # Double the reuse of B on full tiles. The narrow K step limits shared memory.
    aligned = m%128==0 and n%64==0 and k%16==0
    bm,bk = (128,16) if aligned else (64,32)
    grid = (triton.cdiv(m,bm)*triton.cdiv(n,64),)
    with torch.cuda.device(a.device) if a.is_cuda else nullcontext():
        _mm[grid](a,b,c,m,n,k,*a.stride(),*b.stride(),
                  BM=bm,BN=64,BK=bk,GROUP=4,ALIGNED=aligned,
                  num_warps=4,num_stages=3 if aligned else 2)
    return c


class Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b):
        ctx.save_for_backward(a,b)
        return _product(a,b)

    @staticmethod
    def backward(ctx,grad):
        a,b = ctx.saved_tensors
        # Keep higher derivatives differentiable. Gradients can be expanded
        # views, including a sum's zero-stride output gradient.
        if torch.is_grad_enabled():
            multiply = torch.mm
        else:
            multiply = _product
            grad = grad.contiguous()
        da = multiply(grad,b.T) if ctx.needs_input_grad[0] else None
        db = None
        if ctx.needs_input_grad[1]:
            # For linear(x,w), write dW in the original weight's layout.
            db = multiply(grad.T,a).T if b.stride(0)==1 else multiply(a.T,grad)
        return da,db
