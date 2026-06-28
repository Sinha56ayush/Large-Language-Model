# Large Language Model — From Scratch

> A ground-up implementation of Bigram and GPT-style language models using PyTorch, built to understand how modern LLMs work at every layer.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Learning Progression](#learning-progression)
- [Project Structure](#project-structure)
- [PyTorch Foundations](#pytorch-foundations)
- [Bigram Language Model](#bigram-language-model)
- [GPT Language Model](#gpt-language-model)
- [Training & Loss Analysis](#training--loss-analysis)
- [Data Pipeline](#data-pipeline)
- [Setup & Requirements](#setup--requirements)
- [Key Concepts Glossary](#key-concepts-glossary)

---

## Project Overview

This project builds a **GPT-style Transformer** from absolute scratch — no HuggingFace, no shortcuts. Every component (tokenization, embeddings, attention, training loop) is implemented manually in PyTorch to build a deep understanding of how language models like GPT work internally.

The project follows a deliberate learning curve:

```
PyTorch basics  →  Bigram Model  →  GPT Transformer  →  Large-scale Data Pipeline
```

**Core task:** Given some text, predict the next character. Repeat this autoregressively to generate new text.

---

## Learning Progression

| Stage | Notebook / File | What It Builds |
|-------|----------------|---------------|
| 1 | `torch-examples.ipynb` | PyTorch fundamentals: tensors, matmul, embeddings, softmax, masking |
| 2 | `bigram.ipynb` | Simplest LM — character-level bigram model on Wizard of Oz |
| 3 | `gpt-v1.ipynb` | Full GPT transformer with multi-head attention, 8 layers, positional embeddings |
| 4 | `data-extract.py` | Production-scale data pipeline for 40GB OpenWebText corpus |

---

## Project Structure

```
Large-Language-Model/
│
├── torch-examples.ipynb     ← PyTorch ops used throughout the project
├── bigram.ipynb             ← Stage 1 model: single embedding table, char-level
├── gpt-v1.ipynb             ← Stage 2 model: full GPT transformer architecture
├── data-extract.py          ← Data pipeline for OpenWebText (40GB corpus)
├── wizard_of_oz.txt         ← Training corpus for bigram model (~227KB)
└── requirements.txt         ← torch, tokenizers, tqdm, transformers
```

---

## PyTorch Foundations

`torch-examples.ipynb` covers every PyTorch operation used in the transformer — each practiced in isolation before being composed into the full model.

### GPU vs CPU — Why It Matters

```python
torch.matmul(torch_rand1, torch_rand2)  # PyTorch:  0.00215912s
np.dot(np_rand1, np_rand2)              # NumPy:    0.01722002s
```

PyTorch is **~8x faster** even on CPU for matrix operations — critical when training transformers that are essentially chains of large matrix multiplications.

### Operations Covered

| Operation | Purpose in the Model |
|-----------|---------------------|
| `torch.matmul` | Q @ K^T in attention, linear layers |
| `torch.multinomial` | Sampling next character from probability distribution |
| `torch.tril` | Building the causal (lower-triangular) mask |
| `masked_fill(..., -inf)` | Zeroing out future token positions before softmax |
| `F.softmax` | Converting raw scores (logits) → probabilities |
| `nn.Embedding` | Token and position lookup tables |
| `tensor.transpose(-2,-1)` | Transposing K matrix in attention |
| `torch.stack` | Building batches from sequences |
| `tensor.view(B*T, C)` | Reshaping for cross-entropy loss computation |
| `torch.cat` | Appending generated tokens during inference |

### The Causal Mask — Visualized

The model must never see future tokens during training. This is enforced with:

```python
torch.zeros(5,5).masked_fill(torch.tril(torch.ones(5,5)) == 0, float('-inf'))
```

```
[[ 0,  -inf, -inf, -inf, -inf],      Position 1 → sees only itself
 [ 0,   0,   -inf, -inf, -inf],      Position 2 → sees positions 1-2
 [ 0,   0,    0,   -inf, -inf],      Position 3 → sees positions 1-3
 [ 0,   0,    0,    0,   -inf],      Position 4 → sees positions 1-4
 [ 0,   0,    0,    0,    0  ]]      Position 5 → sees all positions
```

After softmax, `-inf` becomes `0` — those positions get zero attention weight.

---

## Bigram Language Model

### What It Is

The simplest possible language model. Predicts the next character based **only** on the current character — no memory, no context window.

```
Input:  "t"  →  Model  →  Predicts: "h"   (because "th" is common)
Input:  "h"  →  Model  →  Predicts: "e"   (because "he" is common)
```

### Architecture

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
        # A (vocab_size × vocab_size) lookup table
        # Row i = scores for what comes after character i
```

That's it — one layer. Input character → look up row → softmax → sample next character.

### Tokenization

Character-level encoding on the Wizard of Oz text:

```python
chars = sorted(set(text))           # 82 unique characters
encode = lambda s: [string_to_int[c] for c in s]
decode = lambda l: ''.join([int_to_string[i] for i in l])

encode("hello") → [32, 29, 36, 36, 39]
decode([32, 29, 36, 36, 39]) → "hello"
```

### Training Setup

| Parameter | Value |
|-----------|-------|
| `block_size` | 8 (context window) |
| `batch_size` | 4 |
| `max_iters` | 1,000 |
| `learning_rate` | 3e-4 |
| `eval_iters` | 250 |
| Optimizer | AdamW |
| Dataset | `wizard_of_oz.txt` (~227KB) |

---

## GPT Language Model

### Architecture Overview

```
Input tokens
    ↓  Character → Integer encoding
Token Embedding  +  Position Embedding     [B, T, 256]
    ↓
┌─────────────────────────────────┐
│  Transformer Block  ×  8        │
│                                 │
│  ┌─ LayerNorm                   │
│  ├─ Multi-Head Self-Attention   │  8 heads × 32 dim = 256
│  ├─ Residual Add (x = x + attn)│
│  ├─ LayerNorm                   │
│  ├─ FeedForward  (256→1024→256) │
│  └─ Residual Add (x = x + ffn) │
└─────────────────────────────────┘
    ↓
Final LayerNorm
    ↓
Linear  →  logits  [B, T, vocab_size]
    ↓
Softmax  →  probabilities
    ↓
Sample  →  next character
```

### Hyperparameters

| Parameter | Value | What It Means |
|-----------|-------|---------------|
| `block_size` | 128 | Max context length — how far back the model looks |
| `batch_size` | 8 | Sequences processed in parallel |
| `n_embd` | 256 | Dimension of each token's vector representation |
| `n_head` | 8 | Parallel attention heads |
| `n_layer` | 8 | Transformer blocks stacked |
| `dropout` | 0.2 | 20% of neurons zeroed randomly during training |
| `learning_rate` | 1e-4 | Step size for weight updates |

### Self-Attention — The Core Mechanism

Every token computes three vectors and uses them to decide what to attend to:

```
Query (Q) → "What am I looking for?"
Key   (K) → "What do I contain?"
Value (V) → "What information do I pass along?"
```

```python
k = self.key(x)    # (B, T, 32)
q = self.query(x)  # (B, T, 32)

# Attention scores — how much does each token attend to each other?
wei = q @ k.transpose(-2, -1)      # (B, T, T)
wei = wei * (32 ** -0.5)           # scale by 1/√head_size to prevent vanishing gradients
wei = wei.masked_fill(...)         # mask future positions
wei = F.softmax(wei, dim=-1)       # convert to probabilities

v = self.value(x)                  # (B, T, 32)
out = wei @ v                      # weighted sum of values → (B, T, 32)
```

**Why scale by `1/√head_size`?** Without it, large dot products push softmax into near-zero gradient regions, making training unstable.

### Multi-Head Attention — Multiple Perspectives

```python
self.heads = nn.ModuleList([Head(head_size) for _ in range(8)])
# 8 heads, each with 32 dimensions (256 / 8 = 32)
```

Each head learns to attend to different types of relationships:
- One head may focus on **local character patterns**
- Another on **long-range syntactic structure**
- Another on **semantic similarity**

Outputs are concatenated → projected back to `n_embd`:
```
8 heads × (B, T, 32)  →  concat  →  (B, T, 256)  →  Linear  →  (B, T, 256)
```

### FeedForward Network

After attention gathers context, the FFN processes it:

```python
nn.Linear(256,  1024),   # expand ×4
nn.ReLU(),
nn.Linear(1024, 256),    # compress back
nn.Dropout(0.2)
```

The 4× expansion (256 → 1024) is from the original GPT paper — it gives the model capacity to encode richer transformations.

### Residual Connections + Layer Norm

```python
x = self.ln1(x + self.sa(x))    # attention output + residual
x = self.ln2(x + self.ffwd(x))  # FFN output + residual
```

- **Residual (skip) connection** — gradients flow directly backward without vanishing through 8 layers
- **Layer Norm** — normalizes activations to keep values stable across deep layers

### Weight Initialization (GPT-2 style)

```python
torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

Small std=0.02 prevents activations from exploding in early training — taken directly from the GPT-2 paper.

### Memory-Mapped Data Loading

For large-scale training on the full OpenWebText dataset (40GB), the model uses `mmap` to avoid loading everything into RAM:

```python
with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
    start_pos = random.randint(0, file_size - block_size * batch_size)
    mm.seek(start_pos)
    block = mm.read(block_size * batch_size - 1)
```

This reads random chunks from disk on-demand — essential for datasets that don't fit in memory.

---

## Training & Loss Analysis

### How Loss is Calculated

**Cross-Entropy Loss** — measures how wrong the model's predictions are:

```
Loss = -log(probability assigned to the correct next character)
```

**Intuition:**
- Model predicts `"d"` with probability `0.60` → Loss = `-log(0.60) = 0.51`  ✅
- Model predicts `"d"` with probability `0.01` → Loss = `-log(0.01) = 4.60`  ❌

Final loss = average across all tokens in all batches.

**Random baseline:** `ln(vocab_size)` — the loss of a model that guesses uniformly.
- 82 characters → `ln(82) ≈ 4.40`
- Larger vocab → higher baseline

---

### Bigram Model — Training Curve

Trained for **1,000 steps** on `wizard_of_oz.txt`:

| Step | Train Loss | Val Loss |
|------|-----------|---------|
| 0    | 4.863     | 4.861   |
| 250  | 4.792     | 4.806   |
| 500  | 4.738     | 4.732   |
| 750  | 4.660     | 4.656   |
| 1000 | **4.423** | ~4.42   |

**Total val loss drop: `4.86 → 4.42` (0.44 reduction)**

The val loss closely tracks train loss throughout — the model is not overfitting, as expected for a tiny model on a small dataset. The final loss of `4.42` is only marginally better than the random baseline of `4.40`, which is expected — one character of context is barely enough to learn anything meaningful.

---

### GPT Model — Training Setup

Trained for **50 steps** with the following observed losses:

| Step | Train Loss | Val Loss |
|------|-----------|---------|
| 0    | 8.682     | 8.667   |
| 10   | 8.664     | 8.663   |
| 20   | 8.682     | 8.674   |
| 30   | 8.655     | 8.671   |
| 50   | 8.697     | —       |

The higher baseline (~8.67) reflects the larger OpenWebText vocabulary. The model requires significantly more iterations and real training data to show meaningful loss reduction.

---

### Loss Tracking — How to Add It

The `estimate_loss()` function averages loss over multiple batches to reduce noise:

```python
@torch.no_grad()
def estimate_loss():
    model.eval()    # disable dropout during evaluation
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()   # re-enable dropout for training
    return out
```

To track and visualize the loss curve, add:

```python
train_losses, val_losses, steps = [], [], []

if iter % eval_iters == 0:
    losses = estimate_loss()
    train_losses.append(losses['train'].item())
    val_losses.append(losses['val'].item())
    steps.append(iter)

# After training — plot
import matplotlib.pyplot as plt
plt.plot(steps, train_losses, label='Train Loss')
plt.plot(steps, val_losses,   label='Val Loss')
plt.xlabel('Step')
plt.ylabel('Cross-Entropy Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.show()
```

---

## Data Pipeline

`data-extract.py` handles the full OpenWebText dataset:

```
OpenWebText (40GB, .xz compressed files)
         ↓
   List all .xz files
         ↓
   90 / 10 train-val split
         ↓
   Sample 1% of each split   ←  ~400MB, realistic for local training
         ↓
   Parallel decompression (4 workers)
         ↓
   output_train.txt  +  output_val.txt  +  vocab.txt
```

```python
sample_rate = 0.01  # 1% of 40GB ≈ 400MB — practical for testing
files_train_sampled = random.sample(files_train, max(1, int(len(files_train) * sample_rate)))
```

**Why 1%?** The full 40GB corpus is used in production training. For experimentation, 1% gives a representative sample while keeping compute time manageable.

---

## Setup & Requirements

```bash
pip install -r requirements.txt
```

**Dependencies:**
```
torch
tokenizers
tqdm
transformers
```

**To run the Bigram model:**
```bash
jupyter notebook bigram.ipynb
# No external data needed — uses wizard_of_oz.txt directly
```

**To run the GPT model at scale:**
1. Download OpenWebText dataset into `openwebtext/` folder
2. Run `python data-extract.py` to generate train/val splits
3. Uncomment the `mmap` data loading section in `gpt-v1.ipynb`
4. Run `jupyter notebook gpt-v1.ipynb`

---

## Key Concepts Glossary

| Term | Definition |
|------|-----------|
| **Tokenization** | Converting raw text into integer IDs the model can process |
| **Embedding** | A learned dense vector representation of a token or position |
| **Logits** | Raw unnormalized scores output by the model before softmax |
| **Cross-Entropy Loss** | `-log(p)` where `p` = probability assigned to the correct token |
| **Softmax** | Converts a vector of scores into a probability distribution (sums to 1) |
| **Self-Attention** | Each token looks at all other tokens and decides what to focus on |
| **Causal Masking** | Prevents a token from attending to future positions during training |
| **Multi-Head Attention** | Multiple attention heads running in parallel, each learning different patterns |
| **Residual Connection** | Adding input directly to output (`x = x + f(x)`) to help gradient flow |
| **Layer Normalization** | Normalizes activations across the embedding dimension for training stability |
| **Dropout** | Randomly zeroing neuron outputs during training to prevent overfitting |
| **AdamW** | Adam optimizer + decoupled weight decay; standard for transformer training |
| **Autoregressive** | Generating text one token at a time, feeding each output back as input |
| **Block Size** | Maximum context length — how many past tokens the model can attend to |
| **mmap** | Memory-mapped file I/O — reads large files from disk without loading into RAM |

---

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original Transformer paper
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — GPT-2 paper
- [Andrej Karpathy — Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Primary inspiration for this project
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

---

*Built as a learning project to understand LLM internals from the ground up.*
