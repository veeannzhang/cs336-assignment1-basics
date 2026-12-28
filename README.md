# Transformer Language Model from Scratch

Independent implementation of a decoder-only Transformer language model
based on Stanford CS336: Language Modeling from Scratch (Spring 2026).

## Overview
Transformer Language Model from Scratch
An end-to-end implementation of a decoder-only Transformer language model in PyTorch, developed through independent study of Stanford CS336 (Spring 2026).

This project covers byte-level BPE tokenization, Transformer architecture, language model pretraining, hyperparameter optimization, architectural ablations, and compute-constrained training on NVIDIA H100 and B200 GPUs.

## Highlights

- Implemented BPE tokenization, causal multi-head attention, RoPE, RMSNorm, SwiGLU, and AdamW from scratch.
- Trained language models on TinyStories and OpenWebText.
- Conducted controlled experiments on learning rates, batch sizes, normalization, positional encoding, and feed-forward architectures.
- Optimized training using BF16 mixed precision, weight tying, and torch.compile.
- Achieved an OpenWebText validation loss of 3.5387 at 44.96 minutes on a single NVIDIA B200 in an unofficial leaderboard benchmark.
## Key Results

| Experiment | Dataset | Validation Loss | Hardware |
|---|---|---:|---|
| Baseline Transformer | TinyStories | 1.407 | NVIDIA B200 |
| Baseline Transformer | OpenWebText | 4.002 | NVIDIA B200 |
| Optimized Transformer (Run 1) | OpenWebText | 3.646 | NVIDIA B200 |
| Optimized Transformer (Run 2) | OpenWebText | **3.539** | NVIDIA B200 |

## Implementation
### Byte-Level BPE Tokenizer
Implemented Byte-level BPE training, encoding, and decoding

### Transformer Architecture
Implemented casual mult-head self-attention, RoPE positional encoding, RMSNorm , SwiGLU and SiLU feed-forward network

### Training and Optimization
Implemented AdamW optimizer, linear warmup and cosine decay, gradient clipping, checkpointing, and memory-mapped datasets

### Text Generation
Implemented Temerature and nucleus sampling

## Experiments
### Learning Rate Sweep
Conducted learning rate sweep experiment to test stability and convergence. The best learning rate is 0.003 in this experiment.

### Batch Size Sweep
Conducted batch size sweep experiment to test sample efficiency and computational efficiency. The best batch size is 64 in the experiment. 

### Architectural Ablations
RMSNorm (pre-norm vs. no-norm vs. post-norm): Removing norm resulted in extreme instability, but it can be overcome by lower learning rate. Post-norm achieved worse validation loss than pre-norm. 

RoPR vs. NoPE: While with-RoPE and without-RoPE Transformers have stability in validation, Transformer with RoPE has lower validation loss than Transformer without RoPE.

SwiGLU vs. SiLU: With approximately matched parameter counts, SwiGLU and SiLU networks show no significant differences – both have smooth and converged validation losses. While SwiGLU has slight advantage at the beginning, SiLU later catches up and the results are about the same. This suggests that with approximately the same parameter counts, the effect of gating is diminished as we increase our iterations. 

### TinyStories vs. OpenWebText

| Configuration | TinyStories | OpenWebText | 
|---|---:|---|
| Vocabulary size | 10,000 | 32,000 | 
| Context length | 256 | 256 | 
| Transformer layers | 4 | 4 | 
| Model dimension | 512 | 512 | 
| Training iterations | 20,000 | 20,000 |
| Training tokens | 327.68M | 327.68M |
| Final validation loss | 1.407 | 4.002 |

The OpenWebText has a high validation loss, primarily because it contains more diverse vocabulary, topics, and linguistic structures.  With the same training budget, it is less effective to model this more complex distributions. To improve the OpenWebText validation loss, we will need additional training resources and bigger model capacity. 

<img width="1021" height="300" alt="image" src="https://github.com/user-attachments/assets/28f33048-4859-48eb-b62a-431dfd5ba85d" />


## Compute-Constrained Training
The goal of the leaderboard is to minimize OpenWebText validation loss within a 45-minute training budget on a single NVIDIA B200 GPU. 

### Architecture and Systems Optimizations
The overall goal was to increase model capacity while improving training throughput, enabling a larger model to complete more training iterations within the fixed 45-minute compute budget and ultimately achieve a lower validation loss.

| Optimization | Motivation |
|---|---|---|
| Increased model depth and width | Increase mode capacity |
| Weight tying | Reduce parameter count by sharing embedding and output weights |
| BF16 mixed precision | Improve computational throughput and reduce activation memory |
| torch.compile | Reduce execution overhead and enable kernel fusion |

## Repository Structure
```text
cs336_basics/
├── attention.py      # Multi-head causal self-attention
├── layers.py         # Linear, Embedding, RMSNorm, SwiGLU, SiLU
├── rope.py           # Rotary positional embeddings
├── transformer.py    # Transformer blocks and language model
├── optimizer.py      # AdamW and learning rate scheduling
└── train.py          # Training and validation pipeline

tests/                # Unit tests
images/               # Experimental figures
pyproject.toml        # Project dependencies
uv.lock               # Locked dependencies
```

## Setup
### Environment

This project uses [uv](https://github.com/astral-sh/uv)
for dependency management.

```bash
uv sync
```

### Running Tests
```bash
uv run pytest
```

### Downloading Data
Download the TinyStories data and a subsample of OpenWebText

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

## Reproducing Experiments

### 1. Train the BPE Tokenizers

Train separate byte-level BPE tokenizers for TinyStories and
OpenWebText. The learned vocabularies and merge rules are
serialized as pickle files under `artifacts/`.

**TinyStories**

```bash
uv run python -m cs336_basics.train_tokenizer \
    --input_path data/TinyStoriesV2-GPT4-train.txt \
    --vocab_size 10000 \
    --output_prefix artifacts/tinystories
```

**OpenWebText**

```bash
uv run python -m cs336_basics.train_tokenizer \
    --input_path data/owt_train.txt \
    --vocab_size 32000 \
    --output_prefix artifacts/owt
```

### 2. Tokenize the Datasets
Encode the training and validation datasets using their respective
trained BPE tokenizers. Token IDs are serialized as uint16 arrays
in batches of one million tokens to limit memory consumption.

```bash
uv run python -m cs336_basics.tokenize_datasets
```
The following files will be generated:

- `data/tiny_train_uint16.npy`
- `data/tiny_valid_uint16.npy`
- `data/owt_train_uint16.npy`
- `data/owt_valid_uint16.npy`

### 3. Train the Baseline Transformer
Train a 4-layer Transformer on TinyStories for 20,000 iterations using the optimal learning rate identified during the learning rate sweep.
```bash
uv run python -m cs336_basics.train \
    --vocab_size 10000 \
    --context_length 256 \
    --d_model 512 \
    --d_ff 1344 \
    --num_heads 16 \
    --num_layers 4 \
    --batch_size 64 \
    --max_iters 20000 \
    --lr 3e-3 \
    --device cuda \
    --train_path /data/tiny_train_uint16.npy \
    --val_path /data/tiny_val_uint16.npy \
    --warmup_iters 1000 \
    --cosine_cycle_iters 20000 \
    --min_lr e3-4 \
```

### 4. Hyperparameter Sweeps

#### Learning Rate Sweep

Evaluate the impact of different learning rates on convergence
speed, training stability, and final validation loss.

```bash
bash sweep_lr.sh
```

#### Batch Size Sweep

Evaluate the impact of different batch sizes on training
efficiency and validation loss under a fixed token budget.

```bash
bash sweep_batch_size.sh
```

### 5. Run Architecture Ablations

Evaluate the impact of individual architectural components on
training stability, convergence, and validation loss.

| Experiment | Configuration |
|---|---|
| No RMSNorm | `--norm_type none` |
| Post-norm | `--norm_type post` |
| NoPE | `--no_rope` |
| SiLU | `--ffn_type silu --d_ff 2016` |

All experiments use the same baseline training hyperparameters.
The SiLU hidden dimension is adjusted to match the parameter
count of the SwiGLU feed-forward network.

```bash
bash ablations.sh
```

### 6. Train the Compute-Constrained Model

Train the optimized Transformer on OpenWebText with a 45-minute
wall-clock training budget on a single NVIDIA B200 GPU.

```bash
bash leaderboard.sh
```

### 7. Generate Text

Generate text using temperature scaling and nucleus sampling
with trained model checkpoints.

#### TinyStories 
```bash
uv run python -m cs336_basics.generate
    --checkpoint_path checkpoints/best_lr_3e-3.pt \
    --vocab_path artifacts/tinystories_vocab.pkl \
    --merges_path artifacts/tinystories_merges.pkl \
    --prompt "Once upon a time" \
    --max_new_tokens 256 \
    --temerature 0.8 \
    --top_p 0.9 \
    --seed 42
```

#### OpenWebText 
```bash
uv run python -m cs336_basics.generate
    --checkpoint_path checkpoints/owt_20000.pt \
    --vocab_path artifacts/owt_vocab.pkl \
    --merges_path artifacts/owt_merges.pkl \
    --prompt "Once upon a time" \
    --max_new_tokens 512 \
    --temerature 0.8 \
    --top_p 0.9 \
    --seed 42
```

## References and Acknowledgments
This project was completed independently as part of my
self-study of Stanford CS336: Language Modeling from Scratch.

The assignment specification, starter code, and testing
framework were provided by the Stanford CS336 teaching team.

### Course Materials

- [Stanford CS336](https://stanford-cs336.github.io/)
- [Assignment 1 Starter Repository](https://github.com/stanford-cs336/assignment1-basics)

### References

- Vaswani et al. (2017). Attention Is All You Need.
- Loshchilov and Hutter (2019). Decoupled Weight Decay Regularization.
- Zhang and Sennrich (2019). Root Mean Square Layer Normalization.
- Shazeer (2020). GLU Variants Improve Transformer.
- Su et al. (2021). RoFormer: Enhanced Transformer with
  Rotary Position Embedding.
