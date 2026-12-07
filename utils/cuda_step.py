"""Replay fixed-shape minibatches without re-launching each kernel from Python."""
import torch


def terminal_mean_square(residuals, mask):
    """Mean over samples and terminal transitions, zero on a nonterminal batch."""
    squared = residuals.square().mean(dim=0)
    return torch.where(mask, squared, 0.).sum() / mask.sum().clamp_min(1)


class CudaStep:
    """Capture one optimizer step after three real updates. No extra warmup data.

    Replay keeps the Adam moments, EMA and CUDA random generator on device.
    Partial batches execute eagerly and are never padded or dropped.
    """
    def __init__(self, step, batch_size, device):
        self.step = step
        self.batch_size = batch_size
        self.static_ids = torch.empty(batch_size, device=device, dtype=torch.long)
        self.stream = torch.cuda.Stream(device=device)
        self.graph = None
        self.warmup = 0

    def __call__(self, ids):
        if len(ids) != self.batch_size:
            return self.step(ids)
        if self.warmup < 3:
            caller = torch.cuda.current_stream()
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                value = self.step(ids)
            caller.wait_stream(self.stream)
            self.warmup += 1
            return value
        self.static_ids.copy_(ids)
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.value = self.step(self.static_ids)
        self.graph.replay()
        return self.value


class DeviceMoments:
    """Running target statistics with persistent storage for graph replay."""
    def __init__(self, device):
        self.count = torch.tensor(1e-4, device=device, dtype=torch.float64)
        self.mean = torch.zeros((), device=device, dtype=torch.float64)
        self.var = torch.ones((), device=device, dtype=torch.float64)

    @torch.no_grad()
    def update(self, x):
        n = x.numel()
        delta = x.mean().double() - self.mean
        total = self.count + n
        m2 = self.var * self.count + x.var(unbiased=False).double() * n
        m2 = m2 + delta.square() * self.count * n / total
        self.mean.add_(delta * (n / total))
        self.var.copy_((m2 / total).clamp_min(1e-6))
        self.count.copy_(total)

    @property
    def std(self):
        return self.var.sqrt()
