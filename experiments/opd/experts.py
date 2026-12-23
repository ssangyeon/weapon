"""Cache the fixed, folded BF16 expert weights for one OPD update only."""

from contextlib import contextmanager
from types import MethodType
import torch
from torch.nn.functional import grouped_mm


class _FrozenPlusLoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, a, b, offsets, scale):
        ctx.save_for_backward(x, w, a, b, offsets)
        ctx.scale = scale
        return grouped_mm(x, w, offs=offsets)

    @staticmethod
    def backward(ctx, dy):
        x, w, a, b, offs = ctx.saved_tensors
        dy = dy.contiguous()
        # Reassociate X' dY B' and A' X' dY to avoid materializing dW for all experts.
        dx = grouped_mm(dy, w.transpose(-2, -1), offs=offs) if ctx.needs_input_grad[0] else None
        da = grouped_mm(x.T, grouped_mm(dy, b.transpose(-2, -1), offs=offs), offs=offs)
        db = grouped_mm(grouped_mm(x, a, offs=offs).T, dy, offs=offs)
        if ctx.scale != 1:
            da.mul_(ctx.scale)
            db.mul_(ctx.scale)
        return dx, None, da, db, None, None


@torch.no_grad()
def _fold(l):
    w = l.get_param()
    a, b, scale = l.get_delta_factors("default")
    assert not w.requires_grad and w.dtype == a.dtype == b.dtype == torch.bfloat16
    assert a.shape[-1] == b.shape[-2] == 32 and w.shape[0] == 32
    return torch.baddbmm(w, a, b, alpha=scale)


def _project(x, layer, w, offsets):
    a, b, scale = layer.get_delta_factors("default")
    return _FrozenPlusLoRA.apply(x.to(w.dtype), w, a.contiguous(), b.contiguous(), offsets, scale)


def _patched(wrapper):
    orig = wrapper.get_base_layer()
    assert not orig._is_expert_parallel and orig.is_transposed and orig.has_bias
    layers = {l.parameter_name: l for l in (wrapper, wrapper.base_layer)}
    gate = layers["gate_up_proj"]
    down = layers["down_proj"]
    gw, dw = _fold(gate), _fold(down)

    def forward(self, hidden_states, router_indices, routing_weights):
        k = router_indices.shape[-1]
        order, perm = torch.sort(router_indices.flatten())
        x = hidden_states[perm // k]
        indices = order.float() if order.device.type == "cpu" else order.int()
        counts = torch.histc(indices, bins=orig.num_experts, min=0, max=orig.num_experts - 1)
        offsets = torch.cumsum(counts, 0, dtype=torch.int32)
        x = _project(x, gate, gw, offsets) + orig.gate_up_proj_bias[order]
        x = _project(orig._apply_gate(x), down, dw, offsets) + orig.down_proj_bias[order]
        x = x * routing_weights.flatten()[perm, None]
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        return x[inv].view(len(hidden_states), k, -1).sum(1).to(hidden_states.dtype)

    return MethodType(forward, wrapper)


@contextmanager
def folded(net, enabled=True):
    patched = []
    try:
        if enabled:
            for block in net.get_base_model().model.layers:
                w = block.mlp.experts
                old = w.__dict__.get("forward")
                w.forward = _patched(w)
                patched.append((w, old))
        yield
    finally:
        for w, old in patched:
            if old is None:
                del w.forward
            else:
                w.forward = old
        patched.clear()


def compare_layer(wrapper, device):
    # Include empty experts, nonzero B and nonuniform routing in parity test.
    ps = [p for p in wrapper.parameters() if p.requires_grad]
    backup = [p.detach().clone() for p in ps]
    old = wrapper.__dict__.get("forward")
    try:
        with torch.no_grad():
            for p in ps:
                p.normal_(std=0.01)
        x = torch.randn(
            64,
            wrapper.get_base_layer().hidden_size,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )
        prob = torch.randn(64, 32, device=device)
        prob[:, -2:] = -torch.inf
        p, i = prob.topk(4, dim=-1)
        r = p.softmax(dim=1).detach().requires_grad_()
        grad = torch.randn_like(x)

        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                y = wrapper(x, i, r)
            return y.detach(), *torch.autograd.grad(y, [x, r] + ps, grad)

        ref = run()
        wrapper.forward = _patched(wrapper)
        opt = run()
        errs = [
            float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1.0e-8))
            for a, b in zip(ref, opt, strict=True)
        ]
        print("expert relative errors (output, input, routing, factors)", errs, flush=True)
        assert all(e < 0.015 for e in errs) and errs[0] < 1e-4
    finally:
        if old is None:
            wrapper.__dict__.pop("forward", None)
        else:
            wrapper.forward = old
        with torch.no_grad():
            for p, b in zip(ps, backup, strict=True):
                p.copy_(b)
