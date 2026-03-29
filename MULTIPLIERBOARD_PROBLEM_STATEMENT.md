# MultiplierBoard
### KRAFTON AI R&D Hackathon · Round 1 · Day 1 · 4 Hours · Spring 2026

This file preserves the original Day 1 problem statement for portfolio/reference use.

---

## Original Problem Statement

AdderBoard challenged the community to build the smallest transformer that can add two numbers. We do the same for binary multiplication.

Your mission over the next four hours:

Build the smallest transformer that can multiply two 6-bit binary numbers.

There are two problems:

- Problem 1-1: hand-coded weights with a correctness proof
- Problem 1-2: trained weights

You must solve both and submit three numbers plus a short report.

## Binary Multiplication

```text
         1 0 1 1          A = 11
       x 1 1 0 1          B = 13
       ---------
         1 0 1 1          A x b0
       0 0 0 0 .          A x b1, shifted
     1 0 1 1 . .          A x b2, shifted
   1 0 1 1 . . .          A x b3, shifted
   -------------
   1 0 0 0 1 1 1 1        Product = 143
```

Binary long multiplication: generate partial products (AND + shift), then sum them.

## Problem Specification

- Task: 6-bit binary multiplication. Given `a, b in {0, 1, ..., 63}`, compute `a x b` using a transformer model.
- Problem 1-1: find transformer weights that perform exact multiplication, using as few parameters as possible. Prove correctness.
- Problem 1-2: find a transformer architecture that can be trained to at least `99%` accuracy on multiplication, using as few parameters as possible.
- Metric: estimate test accuracy by randomly sampling `10,000` pairs.
- Decoding: greedy decoding (`argmax`) at every output position.

## Fixed Format: LSB-First Binary

All submissions must use the following format. No exceptions.

- Vocabulary: 2 tokens, `0` and `1`
- Input: `A0 A1 A2 A3 A4 A5 B0 B1 B2 B3 B4 B5` (12 tokens)
- Operands are 6-bit, zero-padded, LSB first
- Positions are fixed, so no separators are needed
- Output: `P0 P1 ... P11` (12 tokens)
- Product is 12-bit, zero-padded, LSB first
- Full sequence: 24 tokens total
- The model generates `P0...P11` autoregressively, conditioned on the 12-token input

## Worked Examples

### 23 x 37 = 851

```text
A = 23 = 010111
B = 37 = 100101
P = 851 = 001101010011

1 1 1 0 1 0 1 0 1 0 0 1 1 1 0 0 1 0 1 0 1 1 0 0
```

### 63 x 63 = 3969

```text
A = 63 = 111111
B = 63 = 111111
P = 3969 = 111110000001

1 1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 1 1 1 1 1
```

## Architecture Rules

- Python + PyTorch: all code must be in Python using PyTorch
- Self-attention required: at least one self-attention layer
- Autoregressive: the model receives a token sequence and predicts the next token one at a time
- Standard forward pass: `forward()` takes a tensor of token IDs and returns logits
- No if/else branches, lookup tables, or control flow that directly encode multiplication logic
- Generic inference: problem-specific knowledge must live only in the weights, not in the code

## What's Allowed

- Any positional encoding: learned, sinusoidal, RoPE, ALiBi, etc.
- Any activation function: ReLU, GELU, SwiGLU, etc.
- Weight tying and parameter sharing of all kinds
- Low-rank / factorized projections
- Custom embedding strategies for the fixed 2-token vocabulary
- Any architecture choices for Problem 1-2, as long as the training protocol is fixed

## Parameter Counting

- Count unique parameters after weight tying / deduplication
- Fixed positional encodings do not count
- Learned positional encodings do count
- Bias terms count
- All `nn.Parameter` values count
- If `requires_grad=True` would apply in training, it counts

## Problem 1-1: Hand-Coded Weights

Proof required.

You must provide a written correctness argument explaining why your hand-coded weights produce the right answer. Walk through the computation layer by layer:

- what each attention head attends to
- what each MLP computes
- how the outputs compose into the final product bits

A numerical dump of weights without explanation receives no credit.

## Problem 1-2: Trained Weights

You only submit the architecture: a `build_model()` function that returns an untrained `nn.Module`.

The organizers train and evaluate it using the fixed procedure below.

### Fixed Training Protocol

- Initialization: PyTorch defaults
- Training data: `100,000` random pairs with `a, b in [0, 63]`
- Optimizer: `AdamW(lr=1e-3, weight_decay=0.01)`
- Schedule: cosine annealing over `200` epochs, batch size `256`
- Loss: cross-entropy on the 12 output-token positions only

## Submission Format

### Three Numbers

Submit exactly these values:

| Field | Type | Description |
| --- | --- | --- |
| `P_1` | int | Parameter count for Problem 1-1 (hand-coded). `-1` if no solution found. |
| `P_2` | int | Parameter count for Problem 1-2 (architecture for training). |
| `Acc_2` | float | Accuracy for Problem 1-2 (`0.0 - 1.0`) under the fixed training protocol. |

### Submission File (ZIP)

Submit a single `.zip` file containing:

- Report (PDF, max 2 pages) covering:
  - architecture description
  - Problem 1-1 approach and correctness proof
  - Problem 1-2 approach
  - training curve
  - ablations and failed attempts
- Code: a single Python file (`.py`) that defines the model and reproduces the results
