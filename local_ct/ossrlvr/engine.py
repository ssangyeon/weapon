"""One independent 20B policy and a BF16 sampler on a single B200."""
from contextlib import contextmanager
import math
import os
from pathlib import Path

from .plan import BASE, CONTEXT, STOP, require


def make_engine():
    from vllm import LLM
    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "Single-process vLLM required")
    return LLM(model=str(BASE), tokenizer=str(BASE), tensor_parallel_size=1,
               distributed_executor_backend="uni", dtype="bfloat16",
               max_model_len=CONTEXT, enforce_eager=True, moe_backend="triton",
               max_num_batched_tokens=8192, max_num_seqs=int(os.getenv("SY_SEQS","128")),
               kv_cache_memory_bytes=int(os.getenv("SY_CACHE_GIB","16")) << 30,
               enable_prefix_caching=True, generation_config="vllm", seed=42,
               trust_remote_code=False, disable_log_stats=True, logprobs_mode="raw_logprobs")


def generate(engine, requests, *, training=False):
    from vllm import SamplingParams
    params, prompts = [], []
    for req in requests:
        n = req["max_tokens"]
        x = req["prompt"]
        require(0 < n and 0 < len(x) and len(x) + n <= (8192 if training else CONTEXT), "Budget mismatch")
        prompts.append({"prompt_token_ids": x})
        params.append(SamplingParams(
            temperature=1.0, top_p=1.0 if training else 0.95, top_k=-1 if training else 20,
            seed=req["seed"], max_tokens=n, stop_token_ids=[STOP, 200012],
            ignore_eos=True, logprobs=0 if training else None,
            detokenize=False, skip_special_tokens=False))
    results = engine.generate(prompts, sampling_params=params, use_tqdm=False)
    output = []
    for req, result in zip(requests, results, strict=True):
        require(list(result.prompt_token_ids) == req["prompt"] and result.finished, "Mismatched generation")
        seq, = result.outputs
        ids = list(seq.token_ids)
        require(0 < len(ids) <= req["max_tokens"] and seq.finish_reason in ("stop","length"), "Sampling error")
        rec = dict(tokens=ids, stop_reason=seq.finish_reason)
        if training:
            probs = [float(lp[token].logprob) for lp, token in zip(seq.logprobs, ids, strict=True)]
            require(all(math.isfinite(x) for x in probs), "Non-finite rollout log probability")
            rec["logprobs"] = probs
        output.append(rec)
    return output


def create_actor(seed, adapter_path):
    import torch
    from transformers import AutoModelForCausalLM
    from local_ct.train import adapter
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="flash_attention_4", experts_implementation="grouped_mm", device_map={"":0})
    torch.manual_seed(int(seed))
    peft = adapter(model, adapter_path)
    peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in peft.parameters() if p.requires_grad]
    require(len(params) == 290 and sum(p.numel() for p in params) == 376346624, "Unexpected trainable parameters")
    peft.train()
    return peft


def trainable(peft):
    state = {key.replace(".default.weight", ".weight"):p for key,p in peft.named_parameters() if p.requires_grad}
    require(len(state) == 290 and all(".lora_" in k for k in state), "LoRA structure mismatch")
    return state


@contextmanager
def frozen(peft, reference, character):
    """Reuse frozen backbone. Swap data pointers outside autograd, never optimizer state."""
    import torch
    require(reference in ("character", "base"), "No such reference")
    training = peft.training
    peft.eval()
    try:
        with torch.no_grad():
            if reference == "base":
                with peft.disable_adapter():
                    yield
            else:
                params = trainable(peft)
                require(params.keys() == character.keys(), "Character reference layers mismatch")
                old = {k:p.data for k,p in params.items()}
                try:
                    for k,p in params.items():
                        require(character[k].shape == p.shape, "Character reference shape mismatch")
                        p.data = character[k].to(device=p.device, dtype=p.dtype)
                    yield
                finally:
                    for k,p in params.items():
                        p.data = old[k]
    finally:
        peft.train(training)


def packed(records, budget=4096, device='cuda'):
    """Right-pad by similar length, preserving source offsets for scoring."""
    import torch
    order = sorted(range(len(records)), key=lambda i:len(records[i]["all"]), reverse=True)
    while order:
        first = records[order[0]]
        width = ((len(first["all"])-1+7)//8)*8
        count = max(1, budget//width)
        part, order = order[:count], order[count:]
        tokens = torch.zeros((len(part), width+1),dtype=torch.long)
        mask = torch.zeros((len(part),width),dtype=torch.bool)
        for j,i in enumerate(part):
            r = records[i]
            n = len(r["all"])
            tokens[j, :n] = torch.as_tensor(r["all"])
            mask[j, r["prefix"]-1:n-1] = True
        yield part, tokens[:, :-1].contiguous().to(device), tokens[:, 1:][mask].to(device), mask.to(device)


def logp(head, h, y):
    import torch.nn.functional as F
    return -F.cross_entropy(head(h).float(), y, reduction="none")


def reference_sums(peft, records, ref, character):
    import torch
    base = peft.get_base_model()
    result = [None]*len(records)
    device = next(peft.parameters()).device
    with frozen(peft, ref, character), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type=="cuda"):
        for part,x,y,mask in packed(records, 8192, device):
            hidden = base.model(input_ids=x, use_cache=False).last_hidden_state[mask]
            values = torch.cat([logp(base.lm_head, h, t) for h,t in zip(
                hidden.split(512),y.split(512),strict=True)])
            sizes = [len(records[i]["logprobs"]) for i in part]
            sums = torch.stack([a.sum(dtype=torch.float64) for a in values.split(sizes)]).tolist()
            for i,val in zip(part,sums,strict=True):
                result[i] = val
    require(all(map(math.isfinite, result)), "Non-finite frozen log probability")
    return result


def importance(head, h, y, old, advantages):
    lp = logp(head, h, y)
    ratio = (lp - old).exp()
    return -(ratio * advantages).sum(), ratio.detach().sum()


def update(peft, optim, records):
    import torch
    from torch.utils.checkpoint import checkpoint
    base = peft.get_base_model()
    optim.zero_grad(set_to_none=True)
    budget = int(os.getenv("SY_BACKWARD_BUDGET", "4096"))
    device = next(peft.parameters()).device
    stats = torch.zeros(2, device=device)
    count = 0
    for part,x,y,mask in packed(records,budget,device):
        old = torch.tensor([lp for i in part for lp in records[i]["logprobs"]], device=x.device,dtype=torch.float32)
        adv = torch.tensor([records[i]["advantage"] for i in part for _ in records[i]["logprobs"]],
                           device=x.device,dtype=torch.float32)
        require(old.numel() == y.numel() == adv.numel(), "Loss mask mismatch")
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
            h = base.model(input_ids=x, use_cache=False).last_hidden_state[mask]
            total = 0.
            for z,t,p,a in zip(h.split(512),y.split(512),old.split(512),adv.split(512),strict=True):
                loss, importance_sum = checkpoint(importance,base.lm_head,z,t,p,a,use_reentrant=False)
                total = total + loss
                stats[1] += importance_sum
        total.backward()
        stats[0] += total.detach()
        count += old.numel()
        del h, total, loss
    # Check without clipping. The protocol uses a single update for the summed loss.
    norm = torch.nn.utils.clip_grad_norm_(trainable(peft).values(),float("inf"),error_if_nonfinite=True)
    loss, ratios = stats.tolist()
    require(count and math.isfinite(loss) and math.isfinite(ratios), "Invalid actor statistics")
    optim.step()
    optim.zero_grad(set_to_none=True)
    return dict(grad_norm=norm.item(),loss=loss,importance_mean=ratios/count,trained_tokens=count)

