import torch
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts
from transformers import GptOssConfig
from peft import LoraConfig, get_peft_model
from experts import compare_layer

torch.manual_seed(23)
cfg = GptOssConfig(
    num_local_experts=32, hidden_size=128, intermediate_size=128, num_hidden_layers=1
)
cfg._experts_implementation = "grouped_mm"
m = torch.nn.Module()
m.experts = GptOssExperts(cfg).bfloat16()
for p in m.parameters():
    p.data.normal_(std=0.02)
m = get_peft_model(
    m,
    LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules=[],
        target_parameters=["experts.gate_up_proj", "experts.down_proj"],
    ),
)
compare_layer(m.get_base_model().experts, "cpu")
print("PASS CPU expert test")
