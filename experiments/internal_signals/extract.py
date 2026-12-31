"""Decoder-only forward passes for frozen GPT-OSS and compatible PEFT adapters."""

import json

import numpy as np
import torch

from inventory import sha

SHARDS = (
    "3e914db011233f0da31cac238a39a3b0f0d05ab438297eaacf07de6d1a44b011",
    "88dfbdd47b4ab49b11d0b57a882c73eca6564eb1325b334604a71c6cec9fdd76",
    "ad5785e046f2cd7c4dc5ed8bd463e3231bfe92757e2ca612d214966fb26195ff",
)


def check_base(path):
    cfg = json.loads((path / "config.json").read_text())
    if (cfg.get("model_type"), cfg.get("num_hidden_layers"), cfg.get("hidden_size")) != (
        "gpt_oss",
        24,
        2880,
    ):
        raise ValueError("Expected GPT-OSS 20B")
    if cfg.get("quantization_config"):
        raise ValueError("Use the training BF16 export, see local_ct/dequant.py")
    index = path / "model.safetensors.index.json"
    names = {f"model-{i:05d}-of-00002.safetensors" for i in range(3)}
    if (
        set(json.loads(index.read_text())["weight_map"].values()) != names
        or (path / "model.safetensors").exists()
    ):
        raise ValueError("Unexpected BF16 shard layout")
    for name, digest in zip(sorted(names), SHARDS):
        if sha(path / name) != digest:
            raise ValueError("Training backbone mismatch: " + name)
    return [sha(path / "config.json"), sha(index), *SHARDS]


def load_base(path):
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need one BF16 CUDA GPU")
    net = AutoModelForCausalLM.from_pretrained(
        str(path),
        local_files_only=True,
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation="eager",
        experts_implementation="grouped_mm",
        device_map={"": 0},
    )
    net.config.use_cache = False
    return net.eval()


class Adapters:
    """Wrap once. Replace every A/B tensor for each adapter without merging."""

    def __init__(self, net, path, *, production=True):
        from peft import LoraConfig, get_peft_model

        self.config = json.loads((path / "adapter_config.json").read_text())
        cfg = LoraConfig.from_pretrained(str(path), local_files_only=True)
        self.wrapper = get_peft_model(net, cfg).eval()
        self.decoder = self.wrapper.get_base_model().model
        self.params = {
            k.replace(".default.weight", ".weight"): p
            for k, p in self.wrapper.named_parameters()
            if ".lora_A." in k or ".lora_B." in k
        }
        if production and (
            len(self.params) != 290 or sum(p.numel() for p in self.params.values()) != 376346624
        ):
            raise RuntimeError("LoRA layout differs from training")
        for p in self.params.values():
            p.data = p.data.float()
        self.load(path)

    @torch.no_grad()
    def load(self, path):
        from safetensors import safe_open

        if json.loads((path / "adapter_config.json").read_text()) != self.config:
            raise ValueError("Incompatible adapter")
        with safe_open(str(path / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
            if self.params.keys() != set(f.keys()):
                raise ValueError("Adapter tensor keys differ")
            for name, p in self.params.items():
                v = f.get_tensor(name)
                if p.shape != v.shape or v.dtype != torch.float32:
                    raise ValueError("LoRA tensor mismatch: " + name)
                p.copy_(v)


@torch.no_grad()
def capture(decoder, records, batch_size):
    """[case, pool, block, feature], sampled before final norm. No completions."""
    if not records or batch_size < 1:
        raise ValueError("Empty input or invalid batch size")
    order = sorted(range(len(records)), key=lambda i: len(records[i][0]))
    dev = next(decoder.parameters()).device
    result = None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        items = [records[i] for i in idx]
        width = len(items[-1][0])
        if any(not 0 <= a < b <= len(ids) for ids, a, b in items):
            raise ValueError("Invalid user span")
        tokens = torch.tensor([ids + [0] * (width - len(ids)) for ids, _, _ in items], device=dev)
        lengths = torch.tensor([len(ids) for ids, _, _ in items], device=dev)
        positions = torch.arange(width, device=dev)[None, :]
        spans = torch.tensor([[a, b] for _, a, b in items], device=dev)
        mask = (positions >= spans[:, :1]) & (positions < spans[:, 1:])
        rows = torch.arange(len(idx), device=dev)
        collected = []

        def hook(
            _module,
            _args,
            output,
            rows=rows,
            lengths=lengths,
            spans=spans,
            mask=mask,
            collected=collected,
        ):
            x = output[0] if isinstance(output, tuple) else output
            last = x[rows, lengths - 1].float()
            mean = x.float().masked_fill(~mask[..., None], 0).sum(1) / (spans[:, 1:] - spans[:, :1])
            collected.append(torch.stack([last, mean], dim=1))

        hooks = [block.register_forward_hook(hook) for block in decoder.layers]
        try:
            decoder(
                input_ids=tokens, attention_mask=(positions < lengths[:, None]).long(), use_cache=False
            )
        finally:
            for h in hooks:
                h.remove()
        if len(collected) != len(decoder.layers):
            raise RuntimeError("Missing decoder blocks")
        batch = torch.stack(collected, dim=2).cpu().numpy()
        if not np.isfinite(batch).all():
            raise FloatingPointError("Non-finite hidden state")
        if result is None:
            result = np.empty((len(records), *batch.shape[1:]), dtype=np.float32)
        result[idx] = batch
    return result
