# Lab Sheet 04: Fine-Tuning an LLM using LoRA / QLoRA

## 1. Overview

This lab fine-tunes a small instruction-tuned language model, `Qwen/Qwen2.5-0.5B-Instruct`, with **LoRA** (PEFT) and TRL's **`SFTTrainer`**. The training data is a hand-written set of question-and-answer pairs about a made-up student shop called **Campus Essentials**. After training, the original model and the fine-tuned model are given the same questions, including questions that were not in the training data.

## 2. Files in this folder

| File | Description |
|---|---|
| `Lab4_LoRA_QLoRA_Finetuning.ipynb` | The notebook (code, explanations and saved outputs) |
| `campus_essentials_train.jsonl` | The 48 training question-and-answer pairs |
| `comparison_results.csv` | Original vs fine-tuned answers for the 12 test questions |
| `README.md` | This file |

## 3. Setup

- **Platform:** Google Colab, GPU: Tesla T4 (14.6 GiB memory, compute capability 7.5)
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (494 million parameters, already instruction-tuned)
- **Libraries:** `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes` (installed with pip in Step 1)
- **Versions used:** torch 2.14.1+cu130, transformers 5.24.1, datasets 5.2.0, peft 0.22.0, trl 1.19.0, accelerate 1.16.0, bitsandbytes 0.50.2

## 4. Method

| Setting | Value |
|---|---|
| Fine-tuning method | LoRA (QLoRA 4-bit is available with `FORCE_QLORA = True`) |
| LoRA rank `r` / `lora_alpha` / dropout | 16 / 32 / 0.05 |
| LoRA target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainer | TRL `SFTTrainer` |
| Epochs | 8 (48 optimizer steps in total, 6 per epoch) |
| Batch size × gradient accumulation | 4 × 2 = 8 |
| Learning rate / scheduler | 2e-4, cosine, 5 warm-up steps |
| Precision | float16 mixed precision (the T4 has no bfloat16) |
| Max sequence length | 512 tokens (longest training example: 93 tokens) |
| Loss | Computed only on the assistant's answer (`completion_only_loss=True`) |

**Why LoRA and not QLoRA?** The base model needs only 1.84 GiB, so the 14.6 GiB T4 GPU is not memory-limited. The notebook switches to QLoRA (4-bit NF4 with `bitsandbytes`) automatically only if the GPU has less than 8 GiB of memory.

**Why is a GPU useful for fine-tuning?** Fine-tuning is mostly matrix multiplication, which a GPU runs in parallel on thousands of cores. GPUs also have tensor cores for fast 16-bit maths and high memory bandwidth. The weights, activations, gradients and optimizer states must fit in GPU memory, which is why LoRA and QLoRA are useful.

## 5. Dataset

- **Training set:** 48 hand-written question-and-answer pairs about Campus Essentials (opening hours, prices, printing, discounts, delivery, returns, loyalty card). The lab sheet requires at least 30.
- **Format:** each example is a prompt (system message + customer question) and a completion (the answer), written in chat format.
- **Test set:** 12 questions. None appears word for word in the training data (the notebook checks this in code).
  - 8 **paraphrase** questions: facts that are in the training data, asked in new words
  - 2 **new-fact** questions: things the training data says nothing about
  - 2 **general** questions: unrelated to the shop (for example, the capital of France)
- The 8 paraphrase questions are also used to measure loss on unseen questions during training.

## 6. How to run

1. Open https://colab.research.google.com and choose **File → Upload notebook**. Select `Lab4_LoRA_QLoRA_Finetuning.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU → Save**.
3. Run the cells one at a time from the top with **Shift + Enter**.
4. If Colab asks you to **Restart session** after the Step 1 install, click it and continue from Step 2.
5. Training takes under a minute on a T4. Step 7 prints the comparison.

## 7. Results

| Item | My result |
|---|---|
| GPU | Tesla T4 |
| GPU memory | 14.6 GiB |
| Method used | LoRA |
| Trainable parameters | 8,798,208 (1.75 % of the 502,830,976 parameters) |
| Training time | 0.6 minutes |
| Peak GPU memory | 3.42 GiB |
| Training loss, first → last logged | 1.746 → 0.021 |
| Loss on unseen questions, epoch 1 → last | 1.402 → 0.882 (lowest 0.774 at epochs 3 and 5) |

**Average score (share of required facts found in the answer, 1.00 = all):**

| Question type | Original model | Fine-tuned model |
|---|---|---|
| paraphrase | 0.21 | 0.58 |
| general | 1.00 | 1.00 |
| Overall | 0.37 | 0.67 |

The two new-fact questions are not scored and were read manually.

**Example answers:**

| Question | Original model | Fine-tuned model |
|---|---|---|
| Where exactly can I find your shop? | "We're located at 123 Main Street, in the heart of downtown!..." (wrong) | "Campus Essentials is on the ground floor of the Student Centre, right next to the main library entrance." (correct) |
| What is the price of a 128GB pen drive? | "...around $30 to $50 for a 128GB model..." (generic, wrong currency) | "A 128GB USB drive costs Rs. 3,500." (correct) |
| How much would a 15.6 inch laptop bag cost? | A long generic answer with dollar prices (wrong) | "A 15.6 inch laptop bag costs Rs. 3,800." (wrong, the correct price is Rs. 3,200) |
| Do you sell gaming keyboards? (not in training data) | "Yes, we do sell gaming keyboards! We have a wide selection..." | "Yes, we sell a 60-key USB keyboard for Rs. 3,800." (invented) |

## 8. Observations

- **Paraphrase questions:** Fine-tuning clearly helped. The average score rose from 0.21 to 0.58, and the overall score from 0.37 to 0.67. The fine-tuned model correctly answered the shop location, the public-holiday question and the 128 GB flash drive price, where the original model gave generic or invented answers (for example "123 Main Street" and prices in dollars). It also answered in the shop's style and currency (Rs.). However, it was not fully reliable. It gave the wrong Saturday closing time (6:00 PM instead of 2:00 PM), the wrong laptop sleeve price (Rs. 3,800 instead of Rs. 3,200), and the wrong loyalty rule (Rs. 1,000 per point instead of Rs. 100). It also missed LankaQR in the payment answer.
- **Extra invented details:** Some answers scored 1.00 but still contained made-up details. For the student discount, the model added "20% off pens and pencils", which is not in the training data. For public holidays, it added "Christmas and Eid al-Fitr". So the keyword score is a rough guide and the answers need to be read.
- **New-fact questions (not in the training data):** The fine-tuned model did not say that it did not know. It invented a "60-key USB keyboard for Rs. 3,800" and a "27-inch monitor for Rs. 4,000", in the shop's style and currency, which makes the invented answers sound more believable. The original model also did not admit it did not know (it said "Yes, we do sell gaming keyboards" and gave a dollar price for the monitor). Neither model was honest here, and fine-tuning did not fix it because the training data contains no examples of saying "I don't know".
- **General questions:** Both models answered both questions correctly (Paris, and 96), so general knowledge was not damaged in these two tests. One small side effect: the fine-tuned model added the unneeded and questionable phrase "known as the 'City of Light' for its neon signs and French cuisine".
- **Training loss:** Training loss fell from 1.746 to 0.021, which means the model almost memorised the 48 training answers. The loss on unseen questions fell from 1.402 to a lowest value of 0.774 (epochs 3 and 5) and then rose slightly to 0.882 by epoch 8, while training loss kept falling. This is a sign of mild overfitting. This matches the answers: facts that were closely repeated in the training data were learned, but facts asked in new words were sometimes mixed up.

## 9. Limitations

- The dataset is small (48 pairs) and was written by hand.
- The test set is small (12 questions), so one answer changes the averages a lot.
- Results come from a single training run with greedy decoding.
- The score is a simple keyword check, so the answers were also read manually.
- Fine-tuning teaches the model the facts and style it was shown. It does not give it knowledge that is missing from the data, and the model can still invent facts.
- Possible improvements: fewer epochs (about 3 to 5), more training pairs with several wordings of each question, and a few examples where the assistant says it does not know.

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
