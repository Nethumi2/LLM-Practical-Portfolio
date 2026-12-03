# Lab Sheet 03: Developing a Tiny Transformer Language Model

A small GPT-style (decoder-only) Transformer, built from scratch in PyTorch and trained on the TinyStories dataset to write short children's stories.

## What this project does

- Streams a subset of the TinyStories dataset from Hugging Face (40,000 training stories and 1,000 validation stories on the GPU preset)
- Cleans the text and trains a BPE tokenizer
- Builds a Transformer with masked multi-head self-attention and checks that the mask is causal
- Trains it with AdamW, learning-rate warm-up and cosine decay, gradient clipping, dropout and mixed precision
- Evaluates it with validation loss and perplexity
- Generates stories with temperature, top-k and top-p sampling
- Runs experiments on the number of layers, attention heads and epochs
- Saves and reloads the model, and provides a Gradio chat window

## Files

| File | Description |
|------|-------------|
| `Lab3_Tiny_Transformer.ipynb` | The full notebook (all lab steps, outputs and discussion) |
| `tiny_transformer_checkpoint/` | Saved model weights, config and tokenizer (created when the notebook runs) |
| `README.md` | This file |

## Requirements

- Python 3.10 or newer
- Packages: torch, datasets, tokenizers, matplotlib, pandas, tqdm, ipykernel, ipywidgets, gradio
- A GPU is recommended. Without one, the notebook uses a smaller CPU preset, which is much slower.

The first code cell installs any missing packages automatically, except ipykernel, which a local setup needs for the notebook kernel. The dataset is streamed, so no large download is stored on disk.

## How to run

### Google Colab (recommended)

1. Go to colab.research.google.com and choose File > Upload notebook.
2. Select `Lab3_Tiny_Transformer.ipynb`.
3. Choose Runtime > Change runtime type, select T4 GPU, and click Save.
4. Choose Runtime > Run all.
5. When the Gradio cell finishes, open the public link it prints.
6. Before closing Colab, add a new cell with `!zip -r tiny_transformer_checkpoint.zip tiny_transformer_checkpoint` and download the zip from the Files panel, because Colab deletes its files when the session ends.

### Local (VS Code or Jupyter)

1. Create and activate a virtual environment.
2. Install the packages with this command:

   `pip install torch datasets tokenizers matplotlib pandas tqdm ipykernel ipywidgets gradio`

3. Open the notebook, select your environment as the kernel, and click Run All.
4. When the Gradio cell finishes, open http://127.0.0.1:7860 in your browser.

The notebook uses the default Hugging Face cache folder. To store it elsewhere, set the `HF_HOME` environment variable before running.

## Settings

All settings are in the second code cell.

| Setting | Meaning |
|---------|---------|
| `PRESET` | `"gpu"` (about 12M parameters, 40,000 stories) or `"cpu"` (small model, 3,000 stories). Chosen automatically. |
| `TOKENIZER` | `"bpe"` (subword, default, better text) or `"char"` (character-level) |
| `RUN_EXPERIMENTS` | Set to `False` to skip Step 10, the slowest part |
| `SEED` | Random seed (default 42) |

## Notebook steps

1. Load the dataset
2. Clean the text and prepare the tokenizer
3. Build the data windows (next-token prediction)
4. Build the Transformer (masked self-attention, causality check)
5. Initial loss check (should be close to ln of the vocabulary size)
6. Train the model
7. Plot the loss curves
8. Evaluate (validation loss and perplexity)
9. Generate stories
10. Experiments: layers, heads and epochs
11. Save and reload the model, and use the chat window

The notebook ends with a discussion of the mechanisms that improve performance, and a "My observations" section.

## Results (Colab T4 GPU)

| Measure | Value |
|---------|-------|
| Parameters | about 12 million |
| Final validation loss | 1.92 |
| Perplexity | 6.82 (random guessing is about 4096) |
| Over-fitting | None. Train loss (1.86) and validation loss (1.92) were close. |

Step 10 experiments (short runs, one seed each):

| Experiment | Validation loss | Notes |
|------------|-----------------|-------|
| Layers 2 / 4 / 6 / 8 | 3.32 / 3.30 / 3.30 / 3.28 | Too close to separate from random variation. Training time rose from 28 s to 98 s. |
| Heads 2 / 6 / 12 | 3.27 / 3.30 / 3.31 | Too close to call. 12 heads was the slowest (101 s). |
| Epochs 1 / 3 / 6 | 4.10 / 3.30 / 2.73 | Clear improvement with more training. |

Layers and heads made little difference because each experiment trained for only about 375 steps, so the models were limited by how little they had trained, not by their size.

## Using the chat window

The model learned simple, third-person children's stories, so use prompts in that style:

- Once upon a time, there was a little dog named Max.
- One day, a little girl named Lily went to the park.
- Tom and his mom went to the store.

Tips:

- Use short prompts of one or two sentences.
- Set Temperature to about 0.5 to 0.7 for the most sensible stories.
- Long or first-person prompts ("I went to the park...") make the model drift.

## Limitations

- The model is small and trained briefly, so stories are simple and sometimes wander or contradict themselves.
- The TinyStories data is limited to simple English children's stories.
- Validation loss was still falling at epoch 6, so more epochs (for example 10) would improve results.
- Experiment results use one seed each, so small differences should not be treated as real.

## Dataset

TinyStories by Ronen Eldan and Yuanzhi Li, available on Hugging Face as `roneneldan/TinyStories`.
