"""HF inference worker in the training environment. Consumes Harmony ID batches."""
import json
import os
import sys

def main():
    # Keep library progress messages separate from the JSON response pipe.
    stream = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig
    from peft import PeftModel
    base, adapter = sys.argv[1:]
    torch.cuda.set_device(0)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation=os.getenv("CT_ATTN", "flash_attention_4"), experts_implementation="grouped_mm")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
        layers = [n for n, _ in model.named_parameters() if "lora_" in n]
        if tuple(sum(k in n for n in layers) for k in ("experts", "self_attn", "lm_head")) != (96, 192, 2):
            raise ValueError("Expected a complete local_ct MoE + attention + lm_head adapter")
        # One isolated worker per stage; leave the immutable on-disk base untouched.
        # Avoid materializing the full MoE update on every single generated token.
        model = model.merge_and_unload(safe_merge=True)
        if any("lora_" in n for n, _ in model.named_parameters()):
            raise RuntimeError("PEFT merge was incomplete")
    model.eval()
    with torch.inference_mode():
        for data in sys.stdin:
            req = json.loads(data)
            ids, stops = req["ids"], req["stops"]
            n = max(map(len, ids))
            if n + req["limit"] > model.config.max_position_embeddings:
                raise ValueError("Context window exceeded")
            x = torch.tensor([[0]*(n-len(v)) + v for v in ids], device="cuda")
            mask = torch.tensor([[0]*(n-len(v)) + [1]*len(v) for v in ids], device="cuda")
            torch.manual_seed(req["seed"])
            cfg = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0, num_beams=1,
                                   use_cache=True, eos_token_id=stops, pad_token_id=0,
                                   max_new_tokens=req["limit"])
            sampled = model.generate(input_ids=x, attention_mask=mask, generation_config=cfg)
            output = []
            for sequence in sampled[:, n:].tolist():
                end = next((j+1 for j, token in enumerate(sequence) if token in stops), None)
                output.append([sequence[:end], "stop" if end else "length"])
            print(json.dumps(output), file=stream, flush=True)

if __name__ == "__main__":
    main()
