"""FP32 bitwise block activity without a full-size boolean temporary."""
from contextlib import nullcontext

import torch
import triton
import triton.language as tl


@triton.jit
def _activity(BITS, MASK, count, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0)*ROWS + tl.arange(0,ROWS)
    offsets = row[:,None]*WIDTH + tl.arange(0,WIDTH)[None,:]
    bits = tl.load(BITS + offsets,offsets<count,0)
    active = tl.max((bits != 0).to(tl.int32),axis=1)
    tl.store(MASK + row,active,row*WIDTH<count)


def activity_mask(x, width):
    bits = x.detach().view(-1).view(torch.int32)
    mask = x.new_empty((triton.cdiv(bits.numel(),width),),dtype=torch.uint8)
    rows = 1024//width
    with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
        _activity[(triton.cdiv(mask.numel(),rows),)](bits,mask,bits.numel(),WIDTH=width,ROWS=rows)
    return mask
