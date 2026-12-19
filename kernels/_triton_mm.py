"""Experimental strided FP32 GEMM. No TF32, casts, split-K or atomics."""
from contextlib import nullcontext

import torch
import triton
import triton.language as tl


@triton.jit
def _mm(A, B, C, M, N, K, am, ak, bk, bn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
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
        a = tl.load(A+rows[:,None]*am+k[None,:]*ak,
                    (rows[:,None]<M) & (k[None,:]<K), 0.)
        b = tl.load(B+k[:,None]*bk+cols[None,:]*bn,
                    (k[:,None]<K) & (cols[None,:]<N), 0.)
        accum = tl.dot(a,b,accum,input_precision="ieee",out_dtype=tl.float32)
    tl.store(C+rows[:,None]*N+cols[None,:],accum,
             (rows[:,None]<M) & (cols[None,:]<N))


def _product(a,b):
    m,k = a.shape
    n = b.size(1)
    c = a.new_empty((m,n))
    grid = (triton.cdiv(m,64)*triton.cdiv(n,64),)
    with torch.cuda.device(a.device) if a.is_cuda else nullcontext():
        _mm[grid](a,b,c,m,n,k,*a.stride(),*b.stride(),
                  BM=64,BN=64,BK=32,GROUP=4,num_warps=4,num_stages=2)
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
        return (multiply(grad,b.T) if ctx.needs_input_grad[0] else None,
                multiply(a.T,grad) if ctx.needs_input_grad[1] else None)
