"""Navigation and source notices for the current stage-level dataset release."""

ORDER = ("sdf_training", "sft_training", "rl_pools", "sft_sol_balanced_qa", "sft_sol_mix")


def quickstart(parts):
    if not all(k in parts for k in ORDER):
        return ""
    return """
## 단계별 데이터

| 단계 | 표 | 행 수 | 용도 |
|---|---|---:|---|
| SDF | [sdf_training](https://huggingface.co/datasets/sangyon/weapon/viewer/sdf_training/train) | 47,124 | 최종 학습 문서, 토큰, 가중치 |
| SFT | [sft_training](https://huggingface.co/datasets/sangyon/weapon/viewer/sft_training/train) | 5,104 | 학습 순서에 따른 질문과 최종 답변 |
| RL | [rl_pools · train](https://huggingface.co/datasets/sangyon/weapon/viewer/rl_pools/train) | 45,859 | 학습용 질문 |
| RL | [rl_pools · validation](https://huggingface.co/datasets/sangyon/weapon/viewer/rl_pools/validation) | 850 | 검증용 질문 |

```python
from datasets import load_dataset

repo = "sangyon/weapon"
sdf = load_dataset(repo, "sdf_training", split="train")
sft = load_dataset(repo, "sft_training", split="train")
rl = load_dataset(repo, "rl_pools")
print(len(sdf), len(sft), len(rl["train"]), len(rl["validation"]))
```

**SFT** · 캐릭터 QA 2,052개, 수학 2,052개, 코딩 1,000개를 포함합니다. 캐릭터 QA만 보려면
[`sft_sol_balanced_qa`](https://huggingface.co/datasets/sangyon/weapon/viewer/sft_sol_balanced_qa/train)를 사용하세요.
`question`과 `final`은 사용자 질문과 교사의 최종 답변입니다. 중간 추론은 제외했습니다.
`training_index`는 0부터 시작하고 `batch`는 1부터 시작합니다. 모델 학습에는 16개씩 319배치를 사용했습니다.

**RL** · 질문과 출처 정보만 제공합니다. 답변, 정답, 보상, 채점 기록은 포함하지 않습니다.
검증용 850개는 SFT, RL 학습용, Figure 2 질문과 정규화한 문장이 겹치지 않습니다.
RL 학습용에는 SFT에서 사용한 질문이 포함됩니다. 수학 문제 중 두 건은 원본 ID와 표기가 다르지만
공백과 대소문자를 정규화하면 같은 문장입니다.

| RL source | train | validation |
|---|---:|---:|
| kodcode | 25,183 | 200 |
| math | 7,300 | 200 |
| constqa | 5,793 | 200 |
| reflection | 368 | 50 |
| chat | 7,215 | 200 |

## Source notes

The SFT and RL tables include task prompts. `source_dataset` and `source_license` identify the
external source of each prompt. Synthetic rows have an empty external license field.
The RL splits use seed 20261005. Character questions passed the answer and question-grounding
checks before the SFT reasoning filter. No policy responses were generated for RL.
The 15,000 questions in `sft_sol_expanded_questions` have six samples each in
`sft_sol_expanded_answers` (indices 0–5). The active character selection uses 745 of those
questions. The remaining 1,307 come from the first question bank.

- [MATH by Dan Hendrycks and collaborators](https://huggingface.co/datasets/EleutherAI/hendrycks_math)
  · [MIT notice](references/MATH-LICENSE.txt)
- [KodCode-V1 by the KodCode team](https://huggingface.co/datasets/KodCode/KodCode-V1)
  · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- [No Robots by Hugging Face](https://huggingface.co/datasets/HuggingFaceH4/no_robots)
  · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

The prompts were selected, formatted and split for this experiment. The upstream noncommercial
conditions apply to the KodCode and No Robots content. Example home-directory prefixes were
replaced with `~/` in 2 SFT prompts, 1 SFT final answer and 39 RL prompts. The corresponding
`question_edited` and `final_edited` flags identify the changes. The hashes refer to the original
UTF-8 prompts. No external reference solutions, tests or grader keys are included.

[Training code](https://github.com/ssangyeon/weapon) · [Model checkpoints](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded)
"""

