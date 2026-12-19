"""Experimental two-peer FP32 exponent packing. Trusted collective peers only."""
import torch
import torch.distributed as dist


def _encode(x):
    # Three bytes per value preserve the sign and all 23 fraction bits.
    bits = x.contiguous().view(torch.int32).reshape(-1)
    exponent = (bits >> 23) & 255
    base = (exponent.amax()-14).clamp_min(0)
    delta = exponent-base
    escapes = delta < 0
    code = delta.masked_fill(escapes,15).byte()
    high = ((bits >> 16) & 127) | ((bits >> 24) & 128)
    return torch.cat((base.byte().reshape(1),bits.byte(),(bits >> 8).byte(),
                      high.byte(),code[::2] | (code[1::2] << 4),
                      exponent.byte()[escapes]))


def _decode(data,n):
    lo,mid,hi = data[1:1+3*n].reshape(3,n).int()
    packed = data[1+3*n:1+7*n//2]
    code = torch.stack((packed & 15,packed >> 4),dim=1).flatten()
    exponent = code.int()+data[0]
    exponent.masked_scatter_(code==15,data[1+7*n//2:].int())
    words = lo | (mid << 8) | ((hi & 127) << 16) | ((hi & 128) << 24) | (exponent << 23)
    return words.view(torch.float32)


@torch.no_grad()
def dense_average(x,group=None):
    """Return the two-rank average and collective input bytes per rank.

    Both peers must pass the same nonempty FP32 shape. Synchronous experiment,
    separate from the DDP hook. No assumption that packing saves latency.
    """
    if dist.get_world_size(group)!=2 or x.dtype!=torch.float32 or not x.numel():
        raise ValueError("Expected two ranks and a nonempty FP32 tensor")
    local = x.contiguous().div(2)
    n = local.numel()
    overhead = 0
    if n%2==0:
        encoded = _encode(local)
        size = torch.tensor([encoded.numel()],device=x.device,dtype=torch.int64)
        dist.all_reduce(size,op=dist.ReduceOp.MAX,group=group)
        overhead = size.element_size()
        width = int(size.item())
        if width+overhead < 4*n:
            # Zero padding avoids exposing uninitialized memory. Each decoder
            # consumes only the number of literal bytes indicated by its codes.
            packet = torch.nn.functional.pad(encoded,(0,width-encoded.numel()))
            both = packet.new_empty(2*width)
            dist.all_gather_into_tensor(both,packet,group=group)
            peer = both.view(2,width)[1-dist.get_rank(group)]
            local.add_(_decode(peer,n).view_as(local))
            return local,width+overhead
    dist.all_reduce(local,group=group)
    return local,4*n+overhead
