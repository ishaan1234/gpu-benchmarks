"""Zero-eliding FP32 gradient exchange for DistributedDataParallel."""
from dataclasses import dataclass
from importlib.util import find_spec

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook


@dataclass
class GradientStats:
    buckets: int = 0
    compressed: int = 0
    raw_bytes: int = 0
    collective_bytes: int = 0
    control_bytes: int = 0
    bypassed: int = 0


class GradientExchange:
    """Opt-in bandwidth policy. Use the same parameters on every rank.

    Byte counts measure tensor inputs to collectives per rank, excluding
    transport framing and backend-specific replication. Set block_size to
    a positive element count for blockwise MAX masks on Gloo or NCCL.
    For accelerator or larger groups also opt into possible differences in
    reduction order with allow_reordering=True. No nonzero gradient is dropped.
    """

    def __init__(self, group=None, *, min_bytes=65536, min_saving=.10,
                 block_size=None, allow_reordering=False, fused_mask=False,
                 dense_skip_steps=0):
        if not dist.is_initialized():
            raise RuntimeError("Initialize the process group before enabling gradient packing")
        if not 0 <= min_saving < 1 or min_bytes < 0:
            raise ValueError("Invalid thresholds")
        self.group = group if group is not None else dist.group.WORLD
        self.min_bytes = min_bytes
        self.min_saving = min_saving
        self.stats = GradientStats()
        if block_size is not None and (type(block_size) is not int or block_size < 1):
            raise ValueError("Expected a positive block size")
        self.block_size = block_size
        self.fused_mask = fused_mask
        if type(dense_skip_steps) is not int or dense_skip_steps < 0:
            raise ValueError("Expected a nonnegative dense skip interval")
        if dense_skip_steps and block_size is None:
            raise ValueError("Adaptive exchange requires a block size")
        self.dense_skip_steps = dense_skip_steps
        self._remaining = {}
        backend = dist.get_backend(self.group)
        self.device = "cuda" if backend == "nccl" else "cpu"
        self.supported = (backend == "gloo" and self.group.size() == 2) or (
            allow_reordering and self.group.size() >= 2 and block_size is not None
            and backend in ("gloo","nccl"))

    def bypass(self, key):
        remaining = self._remaining.get(key,0)
        if remaining:
            self._remaining[key] = remaining-1
            self.stats.bypassed += 1
            return True
        return False

    def pack(self, key, packed_bytes, raw_bytes):
        # Only a globally reduced mask may arm the timer. A stale prediction
        # can cost bandwidth, but the plain path still sends every element.
        if packed_bytes <= raw_bytes*(1-self.min_saving):
            return True
        if self.dense_skip_steps:
            self._remaining[key] = self.dense_skip_steps
        return False

    def register(self, ddp):
        if ddp.process_group is not self.group:
            raise ValueError("Use the DDP module's own process group")
        if not self.supported:
            return False
        ddp.register_comm_hook(self, _hook)
        return True


def _block_mask(tensor, width):
    bits = tensor.detach().view(-1).view(torch.int32)
    remainder = bits.numel() % width
    if remainder:
        bits = torch.nn.functional.pad(bits,(0,width-remainder))
    return bits.view(-1,width).ne(0).any(dim=1).to(torch.uint8)


def _hook(state, bucket):
    tensor = bucket.buffer()
    group = state.group
    stats = state.stats
    stats.buckets += 1
    size = tensor.numel() * tensor.element_size()
    stats.raw_bytes += size

    def plain():
        stats.collective_bytes += size
        return allreduce_hook(group, bucket)

    if (tensor.device.type != state.device or tensor.dtype != torch.float32
            or tensor.layout != torch.strided or not tensor.is_contiguous()
            or size < state.min_bytes or not size):
        return plain()

    if state.block_size is not None:
        key = bucket.index()
        if state.dense_skip_steps and state.bypass(key):
            return plain()
        width = min(state.block_size, tensor.numel())
        if (state.fused_mask and tensor.is_cuda and not torch.version.hip
                and width in (32,64,128,256) and tensor.numel() < 2**31-1024
                and find_spec("triton") is not None):
            from ._triton_mask import activity_mask
            mask = activity_mask(tensor,width)
        else:
            mask = _block_mask(tensor,width)
        # MAX on one byte per block works even without a bitwise OR collective.
        dist.all_reduce(mask,op=dist.ReduceOp.MAX,group=group)
        stats.control_bytes += mask.numel()
        stats.collective_bytes += mask.numel()
        active = mask.nonzero().flatten()
        if not state.pack(key,active.numel()*width*4 + mask.numel(),size):
            return plain()
        # Whole blocks need just one index per row, also during restoration.
        if tensor.numel() % width == 0:
            return _reduce_selected(state,tensor,active,width)
        offsets = torch.arange(width,device=tensor.device)
        idx = (active[:,None]*width + offsets).flatten()
        if tensor.numel() % width:
            idx = idx[idx < tensor.numel()]
        return _reduce_selected(state,tensor,idx)

    # A rank-local skip would make different workers enter different
    # collectives. A single shared vote lets dense buckets skip the mask.
    bits = tensor.detach().view(-1).view(torch.int32).numpy()
    sample = bits[::max(1, len(bits)//512)][:512]
    vote = torch.tensor([int(np.count_nonzero(sample) >= len(sample)*(1-state.min_saving))],
                        dtype=torch.uint8, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=group)
    stats.control_bytes += 1
    stats.collective_bytes += 1
    if vote.item():
        return plain()

    # Send the union of positions. Preserve signed zero and every nonzero
    # bit pattern. Every omitted position is positive zero on every worker.
    mask = np.packbits(bits != 0, bitorder="little")
    dist.all_reduce(torch.from_numpy(mask), op=dist.ReduceOp.BOR, group=group)
    stats.control_bytes += mask.nbytes
    stats.collective_bytes += mask.nbytes
    live = np.unpackbits(mask, count=len(bits), bitorder="little")
    count = int(np.count_nonzero(live))
    if count*4 + mask.nbytes + 1 > size*(1-state.min_saving):
        return plain()
    idx = torch.from_numpy(np.flatnonzero(live).astype(np.int64, copy=False))
    return _reduce_selected(state,tensor,idx)


def _reduce_selected(state,tensor,idx,width=1):
    group, stats = state.group, state.stats
    stats.compressed += 1
    if not idx.numel():
        done = torch.futures.Future()
        done.set_result(tensor)
        return done
    rows = tensor.view(-1,width)
    packed = rows.index_select(0, idx)
    # Same pre-division and SUM as PyTorch's standard communication hook.
    packed.div_(group.size())
    stats.collective_bytes += packed.numel()*4
    work = dist.all_reduce(packed, group=group, async_op=True)

    def restore(future):
        reduced = future.value()[0]
        rows.index_copy_(0, idx, reduced)
        return tensor

    return work.get_future().then(restore)
