"""FP32 SwiGLU kernels for flat tensors and views of packed projections."""
from contextlib import nullcontext
import torch
import triton
import triton.language as tl


@triton.jit
def _gate(G, U, Y, count, width, gs, us, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    mask = i < count
    row, col = i // width, i % width
    g = tl.load(G+row*gs+col,mask,0.)
    u = tl.load(U+row*us+col,mask,0.)
    tl.store(Y+i,g*tl.sigmoid(g)*u,mask)


@triton.jit
def _gate_grad(G, U, DY, DG, DU, count, width, gs, us, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    mask = i < count
    row, col = i // width, i % width
    g = tl.load(G+row*gs+col,mask,0.)
    u = tl.load(U+row*us+col,mask,0.)
    dy = tl.load(DY+i,mask,0.)
    s = tl.sigmoid(g)
    tl.store(DG+i,dy*u*s*(1.+g*(1.-s)),mask)
    tl.store(DU+i,dy*g*s,mask)


class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        out = gate.new_empty(gate.shape)
        ctx.save_for_backward(gate,up)
        ctx.layout = (gate.numel(),gate.size(-1),gate.stride(-2),up.stride(-2))
        ctx.grid = (triton.cdiv(gate.numel(),256),)
        _gate[ctx.grid](gate,up,out,*ctx.layout,BLOCK=256)
        return out

    @staticmethod
    def backward(ctx, dy):
        gate,up = ctx.saved_tensors
        if torch.is_grad_enabled():
            s = gate.sigmoid()
            return dy*up*s*(1.+gate*(1.-s)),dy*gate*s
        with torch.cuda.device(dy.device) if dy.is_cuda else nullcontext():
            dg = dy.new_empty(dy.shape)
            du = dy.new_empty(dy.shape)
            _gate_grad[ctx.grid](gate,up,dy.contiguous(),dg,du,*ctx.layout,BLOCK=256)
        return dg,du
