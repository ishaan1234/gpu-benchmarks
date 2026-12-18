"""Optional Triton FP32 residual RMSNorm. Never imported by the default CPU path."""
import torch
import triton
import triton.language as tl
from contextlib import nullcontext


@triton.jit
def _forward(X, R, W, Y, Inv, width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < width
    addr = row * width + j
    h = tl.load(X + addr, mask, 0.) + tl.load(R + addr, mask, 0.)
    inv = 1.0 / tl.sqrt(tl.sum(h*h, 0) / width + eps)
    w = tl.load(W+j, mask, 0.)
    tl.store(Y+addr, h*inv*w, mask)
    tl.store(Inv+row, inv)


@triton.jit
def _backward(X, R, W, Inv, DY, DX, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < width
    addr = row * width + j
    inv = tl.load(Inv+row)
    h = (tl.load(X+addr,mask,0.) + tl.load(R+addr,mask,0.))*inv
    g = tl.load(DY+addr,mask,0.) * tl.load(W+j,mask,0.)
    dx = inv * (g - h * (tl.sum(g*h,0) / width))
    tl.store(DX+addr, dx, mask)


@triton.jit
def _weight_grad(X, R, Inv, DY, Partial, rows, width, ROWS: tl.constexpr, COLS: tl.constexpr):
    group = tl.program_id(0)
    i = group*ROWS + tl.arange(0,ROWS)
    j = tl.program_id(1)*COLS + tl.arange(0,COLS)
    addr = i[:,None]*width + j[None,:]
    mask = (i[:,None] < rows) & (j[None,:] < width)
    inv = tl.load(Inv+i,i < rows,0.)
    h = (tl.load(X+addr,mask,0.) + tl.load(R+addr,mask,0.))*inv[:,None]
    g = tl.load(DY+addr,mask,0.)
    tl.store(Partial+group*width+j,tl.sum(g*h,0),j < width)


class ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        width = weight.numel()
        rows = x.numel()//width
        y = torch.empty_like(x)
        inv = x.new_empty(rows)
        _forward[(rows,)](x,residual,weight,y,inv,width,eps,BLOCK=triton.next_power_of_2(width))
        ctx.save_for_backward(x,residual,weight,inv)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad):
        with (torch.cuda.device(grad.device) if grad.is_cuda else nullcontext()):
            return ResidualNorm._gradients(ctx,grad)

    @staticmethod
    def _gradients(ctx,grad):
        x,r,w,inv = ctx.saved_tensors
        width,rows = w.numel(),inv.numel()
        # Keep the derivative graph for higher-order callers.
        if torch.is_grad_enabled():
            h = x+r
            scale = torch.rsqrt(h.square().mean(-1,keepdim=True)+ctx.eps)
            norm = h*scale
            g = grad*w
            dx = scale*(g-norm*(g*norm).mean(-1,keepdim=True))
            return dx,dx,(norm*grad).reshape(-1,width).sum(0),None
        dy = grad.contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dx = torch.empty_like(x)
            _backward[(rows,)](x,r,w,inv,dy,dx,width,BLOCK=triton.next_power_of_2(width))
        if ctx.needs_input_grad[2]:
            blocks = triton.cdiv(rows,32)
            partial = x.new_empty((blocks,width))
            _weight_grad[(blocks,triton.cdiv(width,64))](x,r,inv,dy,partial,rows,width,ROWS=32,COLS=64)
            dw = partial.sum(0)
        return dx,dx,dw,None
