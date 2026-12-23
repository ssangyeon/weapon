"""In-process adapter updates for BF16 GPT-OSS-20B on a single B200.

Requires vLLM 0.34, PEFT 0.22, VLLM_ENABLE_V1_MULTIPROCESSING=0 before
importing vLLM, the uni executor, TP=1, and the unquantized Triton MoE.
Initialize vLLM with the same plain BF16 weights as the actor. No temporary
model files or parameter rebinding, and no in-place merge/unmerge on the actor.
"""

import torch


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _projection_pairs(src, dst):
    """Yield each PEFT wrapper, pristine weight and *HF-oriented* writable view."""
    layers = src.model.layers
    _require(len(layers) == len(dst.model.layers) == 24, "Expected GPT-OSS-20B layers")
    for actor, sampler in zip(layers, dst.model.layers, strict=True):
        attn = actor.self_attn
        qkv = (attn.q_proj, attn.k_proj, attn.v_proj)
        sizes = [w.get_base_layer().weight.size(0) for w in qkv]
        parts = sampler.attn.qkv_proj.weight.split(sizes, dim=0)
        for layer, view in zip(qkv, parts, strict=True):
            yield layer, layer.get_base_layer().weight, view
        yield (
            attn.o_proj,
            attn.o_proj.get_base_layer().weight,
            sampler.attn.o_proj.weight,
        )

        # PEFT nests one ParamWrapper per target. Target ordering is not fixed.
        experts = actor.mlp.experts
        wrapper = {p.parameter_name: p for p in (experts, experts.base_layer)}
        _require(set(wrapper) == {"gate_up_proj", "down_proj"}, "Missing expert LoRA")
        routed = sampler.mlp.experts.routed_experts
        backend = routed.quant_method.unquantized_backend
        _require(backend.name == "TRITON", "Cannot patch shuffled or quantized experts")
        for key, param in (
            ("gate_up_proj", routed.w13_weight),
            ("down_proj", routed.w2_weight),
        ):
            layer = wrapper[key]
            # vllm/model_executor/models/gpt_oss.py transposes *both* expert
            # weights for TP=1. The gate and up columns stay interleaved.
            yield layer, layer.get_param(), param.transpose(1, 2)

    # vLLM pads the output vocabulary on some builds. Only real rows are used.
    head = src.lm_head
    weight = head.get_base_layer().weight
    yield head, weight, dst.lm_head.weight[: weight.size(0)]


def _validate(pairs, adapter):
    _require(len(pairs) == 145, "Expected 290 LoRA tensors")
    blocks = set()
    for layer, source, target in pairs:
        _require(not layer.merged, "Cannot sync from a merged actor")
        _require(
            source.dtype == target.dtype == torch.bfloat16,
            "BF16 base and sampler required",
        )
        _require(
            source.shape == target.shape and source.device == target.device,
            "Incompatible vLLM layout, TP size, or device",
        )
        _require(
            source.untyped_storage().data_ptr() != target.untyped_storage().data_ptr(),
            "Refusing to mutate shared base weights",
        )
        if adapter is not None:
            _require(
                not layer.disable_adapters and list(layer.active_adapters) == [adapter],
                "Expected exactly one enabled LoRA adapter",
            )
            _require(
                layer.r[adapter] == 32 and adapter not in layer.lora_variant,
                "Only standard rank-32 LoRA is supported",
            )
            blocks.update(
                (id(layer.lora_A[adapter].weight), id(layer.lora_B[adapter].weight))
            )
    if adapter is not None:
        _require(len(blocks) == 290, "Duplicate or missing LoRA tensors")


def _write(layer, source, target, adapter):
    if adapter is None:
        target.copy_(source)
    elif source.ndim == 3:
        # Match PEFT 0.22 _LoraFactorsProxy.forward without a full FP32
        # expert delta. Keep the GEMM result contiguous, then transpose-copy.
        left, right, scale = layer.get_delta_factors(adapter)
        target.copy_(torch.baddbmm(source, left, right, alpha=scale))
    else:
        # Same rounding as the BF16 PEFT safe merge for attention and LM head.
        delta = layer.get_delta_weight(adapter).to(source.dtype)
        torch.add(source, delta, out=target)


@torch.inference_mode()
def _update(model, peft, base_only, verify_base):
    actor = peft.get_base_model()
    active = peft.active_adapters
    _require(base_only or len(active) == 1, "Select a single adapter before sync")
    adapter = None if base_only else active[0]
    pairs = list(_projection_pairs(actor, model))
    _validate(pairs, adapter)
    with torch.autocast(device_type=pairs[0][1].device.type, enabled=False):
        if verify_base:
            # Only enabled against a freshly loaded, unadapted vLLM. Check
            # every routed projection including the square down matrices.
            equal = torch.stack([(a == b).all() for _, a, b in pairs])
            if not bool(equal.all()):
                raise RuntimeError(
                    f"Base layout mismatch at projections {torch.where(~equal)[0].tolist()}"
                )
        bounds = []
        for layer, source, target in pairs:
            _write(layer, source, target, adapter)
            bounds.extend(torch.aminmax(target))
        _require(
            bool(torch.isfinite(torch.stack(bounds)).all()),
            "Non-finite sampler weights",
        )
    return len(pairs)


def sync(llm, peft, *, base_only=False, verify_base=False):
    """Update an idle vLLM in place. Abort the run on any exception.

    base_only=True restores the unadapted base even after a previous sync.
    verify_base=True compares the current sampler to a pristine actor before
    writing; use it on the first call only, while vLLM still contains Base.
    """
    engine = llm.llm_engine
    _require(
        hasattr(engine, "model_executor")
        and hasattr(engine.model_executor, "driver_worker"),
        "Set VLLM_ENABLE_V1_MULTIPROCESSING=0 and distributed_executor_backend='uni'",
    )
    _require(
        not engine.has_unfinished_requests(), "Drain vLLM before changing its policy"
    )
    _require(
        llm.reset_prefix_cache(),
        "vLLM refused to invalidate the previous policy's cache",
    )
    device = next(peft.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    def update(model):
        return _update(model, peft, base_only, verify_base)

    result = llm.apply_model(update)
    _require(result == [145], "Expected one complete TP=1 update")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
