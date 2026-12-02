# Lab 4 – Fine-Tuning an LLM using LoRA / QLoRA

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Student:** Nethumi

## 1. Overview

This lab fine-tunes a small instruction-tuned language model, `Qwen/Qwen2.5-0.5B-Instruct`, with **LoRA** (PEFT) and TRL's **`SFTTrainer`**. The training data is a hand-written set of question-and-answer pairs about a made-up student shop called **Campus Essentials**. After training, the original model and the fine-tuned model are given the same questions, including questions that were not in the training data.

## 2. Files in this folder

| File | Description |
|---|---|
| `Lab4_LoRA_QLoRA_Finetuning.ipynb` | The notebook (code, explanations and saved outputs) |
| `campus_essentials_train.jsonl` | The 48 training question-and-answer pairs |
| `comparison_results.csv` | Original vs fine-tuned answers for the 12 test questions |
| `README.md` | This file |

The trained adapter (`campus-lora-adapter`, a few tens of MB) is not committed, to keep the repository small. Running Step 8 of the notebook creates it again.

## 3. Setup

- **Platform:** Google Colab, GPU: ______
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (about 0.5 billion parameters, already instruction-tuned)
- **Libraries:** `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes` (installed with pip in Step 1)
- **Versions used:** transformers ______, trl ______, peft ______, datasets ______, accelerate ______, bitsandbytes ______

## 4. Method

| Setting | Value |
|---|---|
| Fine-tuning method | LoRA (QLoRA 4-bit is available with `FORCE_QLORA = True`) |
| LoRA rank `r` / `lora_alpha` / dropout | 16 / 32 / 0.05 |
| LoRA target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainer | TRL `SFTTrainer` |
| Epochs | 8 |
| Batch size × gradient accumulation | 4 × 2 = 8 |
| Learning rate / scheduler | 2e-4, cosine, 5 warm-up steps |
| Precision | float16 mixed precision on a T4 (bfloat16 on newer GPUs) |
| Max sequence length | 512 tokens |
| Loss | Computed only on the assistant's answer (`completion_only_loss=True`) |

**Why LoRA and not QLoRA?** The model needs only about 2 GB, so a 15 GiB T4 GPU is not memory-limited. The notebook switches to QLoRA (4-bit NF4 with `bitsandbytes`) automatically only if the GPU has less than 8 GiB of memory.

## 5. Dataset

- **Training set:** 48 hand-written question-and-answer pairs about Campus Essentials (opening hours, prices, printing, discounts, delivery, returns, loyalty card). The lab sheet requires at least 30.
- **Format:** each example is a prompt (system message + customer question) and a completion (the answer), written in chat format.
- **Test set:** 12 questions. None appears word for word in the training data (the notebook checks this in code).
  - 8 **paraphrase** questions: facts that are in the training data, asked in new words
  - 2 **new-fact** questions: things the training data says nothing about
  - 2 **general** questions: unrelated to the shop (for example, the capital of France)

## 6. How to run

1. Open https://colab.research.google.com and choose **File → Upload notebook**. Select `Lab4_LoRA_QLoRA_Finetuning.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU → Save**.
3. Run the cells one at a time from the top with **Shift + Enter**.
4. If Colab asks you to **Restart session** after the Step 1 install, click it and continue from Step 2.
5. Training takes a few minutes. Step 7 prints the comparison.

## 7. Results

| Item | My result |
|---|---|
| GPU | ______ |
| GPU memory | ______ GiB |
| Method used | ______ (LoRA or QLoRA) |
| Trainable parameters | ______ (______ % of the model) |
| Training time | ______ minutes |
| Peak GPU memory | ______ GiB |
| Training loss, first → last logged | ______ → ______ |
| Loss on unseen questions, epoch 1 → last | ______ → ______ |

**Average score (share of required facts found in the answer, 1.00 = all):**

| Question type | Original model | Fine-tuned model |
|---|---|---|
| paraphrase | ______ | ______ |
| general | ______ | ______ |
| Overall | ______ | ______ |

**Example answers:**

| Question | Original model | Fine-tuned model |
|---|---|---|
| ______ | ______ | ______ |
| ______ | ______ | ______ |

## 8. Observations

- **Paraphrase questions:** ______
- **New-fact questions (not in the training data):** ______
- **General questions:** ______
- **Training loss:** ______

## 9. Limitations

- The dataset is small (48 pairs) and was written by hand.
- Results come from a single training run with greedy decoding.
- The score is a simple keyword check, so the answers were also read manually.
- Fine-tuning teaches the model the facts and style it was shown. It does not give it knowledge that is missing from the data.

## 10. Lab sheet checklist

| Lab sheet step | Done in notebook |
|---|---|
| 1. Install libraries | Step 1 |
| 2. Check GPU, record type and memory | Step 2 |
| 3. Choose a small instruction-tuned model | Step 3 |
| 4. Dataset of at least 30 Q&A pairs | Step 4 |
| 5. Configure LoRA / QLoRA with PEFT | Step 5 |
| 6. Fine-tune with `SFTTrainer` | Step 6 |
| 7 and 8. Test original vs fine-tuned model, including unseen questions (the sheet lists this step twice) | Step 7 |