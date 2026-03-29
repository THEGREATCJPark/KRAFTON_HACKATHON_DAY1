"""
MultiplierBoard portfolio submission bundle.

This single file reconstructs the final timed-round code in a portfolio-friendly package:
- Problem 1-1: exact hand-coded multiplier with correctness-oriented sparse circuit
- Problem 1-2: tiny recurrent transformer architecture for trained weights

Reported results from the preserved final run:
- P_1 = 46
- P_2 = 12546
- Acc_2 = 1.0000
- Device used for the preserved P_2 run: cuda
- Config: d_model=32, n_heads=4, d_ff=128, R=12, bias=False

This file can:
1) build the exact hand-coded model for Problem 1-1
2) build the trainable architecture for Problem 1-2
3) optionally train/evaluate the Problem 1-2 model with the fixed hackathon protocol
"""

from __future__ import annotations

import argparse
import math
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


# ============================================================
# Shared constants / utilities
# ============================================================

NUM_BITS = 6
INPUT_TOKENS = 12
OUTPUT_TOKENS = 12
SEQ_LEN = 24
COMMON_CARRY_SCALE = 2**11

SEED = 42
TRAIN_SAMPLES = 100_000
EVAL_SAMPLES = 10_000
BATCH_SIZE = 256
EPOCHS = 200
LR = 1e-3
WEIGHT_DECAY = 0.01

A_BITS = 6
B_BITS = 6
OUT_BITS = 12
PREFIX_LEN = A_BITS + B_BITS
TRAIN_SEQ_LEN = PREFIX_LEN + OUT_BITS - 1  # 23
FULL_SEQ_LEN = PREFIX_LEN + OUT_BITS       # 24

D_MODEL = 32
N_HEADS = 4
D_FF = 128
R = 12
USE_BIAS = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_unique_parameters(model: nn.Module) -> int:
    seen = set()
    total = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        key = (param.data_ptr(), tuple(param.shape))
        if key in seen:
            continue
        seen.add(key)
        total += param.numel()
    return total


def ints_to_lsb_bits(value: int, width: int) -> List[int]:
    return [(value >> bit_index) & 1 for bit_index in range(width)]


def tensor_ints_to_lsb_bits(x: torch.Tensor, n_bits: int) -> torch.Tensor:
    shifts = torch.arange(n_bits, device=x.device)
    return ((x.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).long()


# ============================================================
# Problem 1-1
# ============================================================

def build_sequence(a: int, b: int) -> List[int]:
    return ints_to_lsb_bits(a, NUM_BITS) + ints_to_lsb_bits(b, NUM_BITS) + [0] * OUTPUT_TOKENS


def _build_input_position_one_hot() -> Tensor:
    input_pos = torch.zeros(SEQ_LEN, INPUT_TOKENS, dtype=torch.float32)
    for index in range(INPUT_TOKENS):
        input_pos[index, index] = 1.0
    return input_pos


def _binary_cleanup(values: Tensor) -> Tensor:
    return F.relu(2.0 * values - 0.5) - F.relu(2.0 * values - 1.5)


def _build_broadcast_mask() -> Tensor:
    mask = torch.zeros(SEQ_LEN, SEQ_LEN, dtype=torch.bool)
    for index in range(INPUT_TOKENS):
        mask[index, index] = True
    for query in range(INPUT_TOKENS, SEQ_LEN):
        mask[query, :INPUT_TOKENS] = True
    return mask


def _dedupe_values(values: Sequence[float]) -> Tuple[List[float], List[int]]:
    unique_values: List[float] = []
    value_to_index: Dict[float, int] = {}
    ids: List[int] = []
    for value in values:
        normalized = float(value)
        if normalized not in value_to_index:
            value_to_index[normalized] = len(unique_values)
            unique_values.append(normalized)
        ids.append(value_to_index[normalized])
    return unique_values, ids


class TiedSparseLinear(nn.Module):
    def __init__(
        self,
        out_features: int,
        input_indices: Sequence[int],
        output_indices: Sequence[int],
        weight_values: Sequence[float],
        bias_values: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if len(input_indices) != len(output_indices) or len(input_indices) != len(weight_values):
            raise ValueError("Sparse term lists must have matching lengths")

        unique_weights, weight_ids = _dedupe_values(weight_values)
        self.out_features = out_features
        self.register_buffer("input_indices", torch.tensor(input_indices, dtype=torch.long))
        self.register_buffer("output_indices", torch.tensor(output_indices, dtype=torch.long))
        self.register_buffer("weight_ids", torch.tensor(weight_ids, dtype=torch.long))
        self.unique_weights = nn.Parameter(torch.tensor(unique_weights, dtype=torch.float32))

        if bias_values is None:
            self.unique_biases = None
            self.bias_ids = None
        else:
            if len(bias_values) != out_features:
                raise ValueError("Bias list must have out_features entries")
            unique_biases, bias_ids = _dedupe_values(bias_values)
            self.unique_biases = nn.Parameter(torch.tensor(unique_biases, dtype=torch.float32))
            self.register_buffer("bias_ids", torch.tensor(bias_ids, dtype=torch.long))

    def forward(self, values: Tensor) -> Tensor:
        output = values.new_zeros(*values.shape[:-1], self.out_features)
        if self.input_indices.numel() > 0:
            selected_inputs = values.index_select(-1, self.input_indices)
            selected_weights = self.unique_weights.index_select(0, self.weight_ids)
            contributions = selected_inputs * selected_weights
            scatter_index = self.output_indices.view(*([1] * (values.ndim - 1)), -1).expand(*values.shape[:-1], -1)
            output.scatter_add_(-1, scatter_index, contributions)

        if self.unique_biases is not None and self.bias_ids is not None:
            bias = self.unique_biases.index_select(0, self.bias_ids)
            output = output + bias.view(*([1] * (values.ndim - 1)), self.out_features)
        return output


class FixedBroadcastAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mask", _build_broadcast_mask())

    def forward(self, tagged_bits: Tensor) -> Tuple[Tensor, Tensor]:
        batch_size, seq_len, _ = tagged_bits.shape
        if seq_len != SEQ_LEN:
            raise ValueError(f"Expected sequence length {SEQ_LEN}, got {seq_len}")

        attention_logits = torch.zeros(
            batch_size,
            seq_len,
            seq_len,
            dtype=tagged_bits.dtype,
            device=tagged_bits.device,
        )
        attention_logits = attention_logits.masked_fill(
            ~self.mask.unsqueeze(0),
            torch.finfo(tagged_bits.dtype).min,
        )
        attention_weights = torch.softmax(attention_logits, dim=-1)
        values = tagged_bits * float(INPUT_TOKENS)
        broadcast_raw = attention_weights @ values
        return broadcast_raw, attention_weights


class CleanExactCandidate(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.register_buffer("input_pos_onehot", _build_input_position_one_hot())
        self.attention = FixedBroadcastAttention()

        self.pair_gate = self._build_pair_gate()
        self.column_readout = self._build_column_readout()
        self.carry_linear = self._build_carry_linear()

        self.carry_threshold_bank = self._build_threshold_bank(
            [COMMON_CARRY_SCALE * threshold for threshold in range(1, 6)]
        )
        self.carry_readout = self._build_signed_readout([1.0, -1.0] * 5)

        parity_thresholds = list(range(1, 12))
        parity_weights: List[float] = []
        for threshold in parity_thresholds:
            sign = 1.0 if threshold % 2 == 1 else -1.0
            parity_weights.extend([sign, -sign])
        self.parity_threshold_bank = self._build_threshold_bank(parity_thresholds)
        self.parity_readout = self._build_signed_readout(parity_weights)
        self.output_projection = self._build_output_projection()

    def _build_pair_gate(self) -> TiedSparseLinear:
        input_indices: List[int] = []
        output_indices: List[int] = []
        weight_values: List[float] = []
        gate_index = 0
        for a_index in range(NUM_BITS):
            for b_index in range(NUM_BITS):
                input_indices.extend([a_index, NUM_BITS + b_index])
                output_indices.extend([gate_index, gate_index])
                weight_values.extend([1.0, 1.0])
                gate_index += 1
        return TiedSparseLinear(
            out_features=NUM_BITS * NUM_BITS,
            input_indices=input_indices,
            output_indices=output_indices,
            weight_values=weight_values,
            bias_values=[-1.0] * (NUM_BITS * NUM_BITS),
        )

    def _build_column_readout(self) -> TiedSparseLinear:
        input_indices: List[int] = []
        output_indices: List[int] = []
        weight_values: List[float] = []
        gate_index = 0
        for a_index in range(NUM_BITS):
            for b_index in range(NUM_BITS):
                input_indices.append(gate_index)
                output_indices.append(a_index + b_index)
                weight_values.append(1.0)
                gate_index += 1
        return TiedSparseLinear(
            out_features=OUTPUT_TOKENS,
            input_indices=input_indices,
            output_indices=output_indices,
            weight_values=weight_values,
        )

    def _build_carry_linear(self) -> TiedSparseLinear:
        input_indices: List[int] = []
        output_indices: List[int] = []
        weight_values: List[float] = []
        for output_index in range(OUTPUT_TOKENS):
            for column_index in range(output_index):
                input_indices.append(column_index)
                output_indices.append(output_index)
                weight_values.append(float(2 ** (column_index + 11 - output_index)))
        return TiedSparseLinear(
            out_features=OUTPUT_TOKENS,
            input_indices=input_indices,
            output_indices=output_indices,
            weight_values=weight_values,
        )

    def _build_threshold_bank(self, thresholds: List[int]) -> TiedSparseLinear:
        return TiedSparseLinear(
            out_features=2 * len(thresholds),
            input_indices=[0] * (2 * len(thresholds)),
            output_indices=list(range(2 * len(thresholds))),
            weight_values=[1.0] * (2 * len(thresholds)),
            bias_values=[bias for threshold in thresholds for bias in (float(-threshold + 1), float(-threshold))],
        )

    def _build_signed_readout(self, weights: List[float]) -> TiedSparseLinear:
        return TiedSparseLinear(
            out_features=1,
            input_indices=list(range(len(weights))),
            output_indices=[0] * len(weights),
            weight_values=weights,
        )

    def _build_output_projection(self) -> TiedSparseLinear:
        return TiedSparseLinear(
            out_features=2,
            input_indices=[0, 0],
            output_indices=[0, 1],
            weight_values=[-2.0, 2.0],
            bias_values=[1.0, -1.0],
        )

    def _compute_debug_tensors(self, token_ids: Tensor) -> Dict[str, Tensor]:
        batch_size, input_length = token_ids.shape
        if input_length > SEQ_LEN:
            raise ValueError(f"Expected sequence length at most {SEQ_LEN}, got {input_length}")

        if input_length < SEQ_LEN:
            padding = torch.zeros(
                batch_size,
                SEQ_LEN - input_length,
                dtype=token_ids.dtype,
                device=token_ids.device,
            )
            padded_tokens = torch.cat([token_ids, padding], dim=1)
        else:
            padded_tokens = token_ids

        bit_values = padded_tokens.to(dtype=torch.float32).unsqueeze(-1)
        input_pos = self.input_pos_onehot.unsqueeze(0).expand(batch_size, -1, -1)
        tagged_bits = bit_values * input_pos

        broadcast_raw, attention_weights = self.attention(tagged_bits)
        broadcast_bits = _binary_cleanup(broadcast_raw)
        operand_bits = broadcast_bits[:, INPUT_TOKENS, :]

        pair_raw = self.pair_gate(operand_bits)
        pair_gates = _binary_cleanup(pair_raw)

        column_sums = self.column_readout(pair_gates)
        scaled_lower_carry = self.carry_linear(column_sums).unsqueeze(-1)

        carry_threshold_features = F.relu(self.carry_threshold_bank(scaled_lower_carry))
        carry_values = self.carry_readout(carry_threshold_features)

        totals = column_sums.unsqueeze(-1) + carry_values
        parity_threshold_features = F.relu(self.parity_threshold_bank(totals))
        product_bits = self.parity_readout(parity_threshold_features)

        internal_logits = self.output_projection(product_bits)
        full_column_sums = torch.zeros(batch_size, SEQ_LEN, 1, dtype=column_sums.dtype, device=column_sums.device)
        full_scaled_lower_carry = torch.zeros_like(full_column_sums)
        full_carry_values = torch.zeros_like(full_column_sums)
        full_totals = torch.zeros_like(full_column_sums)
        full_product_bits = torch.zeros_like(full_column_sums)
        full_column_sums[:, INPUT_TOKENS:, :] = column_sums.unsqueeze(-1)
        full_scaled_lower_carry[:, INPUT_TOKENS:, :] = scaled_lower_carry
        full_carry_values[:, INPUT_TOKENS:, :] = carry_values
        full_totals[:, INPUT_TOKENS:, :] = totals
        full_product_bits[:, INPUT_TOKENS:, :] = product_bits
        full_internal_logits = torch.zeros(
            batch_size,
            SEQ_LEN,
            2,
            dtype=internal_logits.dtype,
            device=internal_logits.device,
        )
        full_internal_logits[:, INPUT_TOKENS:, :] = internal_logits
        shifted_logits = torch.zeros_like(full_internal_logits)
        shifted_logits[:, :-1, :] = full_internal_logits[:, 1:, :]

        return {
            "attention_weights": attention_weights,
            "broadcast_bits": broadcast_bits,
            "operand_bits": operand_bits,
            "pair_gates": pair_gates,
            "column_sums": full_column_sums,
            "scaled_lower_carry": full_scaled_lower_carry,
            "carry_values": full_carry_values,
            "totals": full_totals,
            "product_bits": full_product_bits,
            "internal_logits": full_internal_logits,
            "logits": shifted_logits[:, :input_length, :],
        }

    def forward(self, token_ids: Tensor) -> Tensor:
        return self._compute_debug_tensors(token_ids)["logits"]

    def forward_debug(self, token_ids: Tensor) -> Dict[str, Tensor]:
        return self._compute_debug_tensors(token_ids)


def build_clean_exact_candidate() -> CleanExactCandidate:
    model = CleanExactCandidate()
    model.eval()
    return model


def build_handcoded_model() -> CleanExactCandidate:
    return build_clean_exact_candidate()


@torch.no_grad()
def decode_product_bits(model: nn.Module, a: int, b: int) -> List[int]:
    sequence = torch.tensor(
        [ints_to_lsb_bits(a, NUM_BITS) + ints_to_lsb_bits(b, NUM_BITS)],
        dtype=torch.long,
    )
    for _ in range(OUTPUT_TOKENS):
        logits = model(sequence)
        next_token = int(logits[0, -1].argmax().item())
        sequence = torch.cat([sequence, torch.tensor([[next_token]], dtype=torch.long)], dim=1)
    return sequence[0, INPUT_TOKENS:].tolist()


@torch.no_grad()
def exhaustive_exact_check(model: nn.Module) -> bool:
    for a in range(64):
        for b in range(64):
            if decode_product_bits(model, a, b) != ints_to_lsb_bits(a * b, OUTPUT_TOKENS):
                return False
    return True


# ============================================================
# Problem 1-2
# ============================================================

def make_train_tensors(n_samples: int, device: str):
    a = torch.randint(0, 64, (n_samples,), device=device)
    b = torch.randint(0, 64, (n_samples,), device=device)
    p = a * b

    A = tensor_ints_to_lsb_bits(a, A_BITS)
    B = tensor_ints_to_lsb_bits(b, B_BITS)
    P = tensor_ints_to_lsb_bits(p, OUT_BITS)

    full = torch.cat([A, B, P], dim=1)
    inp = full[:, :-1].contiguous()
    tgt = full[:, 1:].contiguous()
    return inp, tgt


def make_eval_tensors(n_samples: int, device: str):
    a = torch.randint(0, 64, (n_samples,), device=device)
    b = torch.randint(0, 64, (n_samples,), device=device)
    p = a * b

    A = tensor_ints_to_lsb_bits(a, A_BITS)
    B = tensor_ints_to_lsb_bits(b, B_BITS)
    P = tensor_ints_to_lsb_bits(p, OUT_BITS)
    return A, B, P


def make_all_pairs(device: str):
    a = torch.arange(64, device=device).repeat_interleave(64)
    b = torch.arange(64, device=device).repeat(64)
    p = a * b

    A = tensor_ints_to_lsb_bits(a, A_BITS)
    B = tensor_ints_to_lsb_bits(b, B_BITS)
    P = tensor_ints_to_lsb_bits(p, OUT_BITS)
    return A, B, P


class FixedSinusoidalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def get(self, length: int) -> torch.Tensor:
        return self.pe[:length]


def build_prefix_lm_mask(seq_len: int, prefix_len: int, device: str = "cpu") -> torch.Tensor:
    m = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
    p = min(prefix_len, seq_len)
    m[:p, :p] = True
    if seq_len > p:
        m[p:, :p] = True
        m[p:, p:] = torch.tril(
            torch.ones(seq_len - p, seq_len - p, dtype=torch.bool, device=device)
        )
    return m


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~attn_mask.unsqueeze(0).unsqueeze(0), -1e4)
        attn = torch.softmax(scores, dim=-1)

        y = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.out_proj(y)
        return y


class SharedDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, bias=bias)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=bias),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=bias),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attn_mask)
        x = x + self.ff(self.ln2(x))
        return x


class RecurrentTinyTransformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        R: int,
        max_seq_len: int,
        prefix_len: int,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.R = R
        self.max_seq_len = max_seq_len
        self.prefix_len = prefix_len

        self.token_emb = nn.Embedding(2, d_model)
        self.pos_enc = FixedSinusoidalEncoding(max_seq_len, d_model)
        self.step_enc = FixedSinusoidalEncoding(R, d_model)

        self.block = SharedDecoderBlock(d_model, n_heads, d_ff, bias=bias)
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_bias = nn.Parameter(torch.zeros(2))

        full_mask = build_prefix_lm_mask(max_seq_len, prefix_len, device="cpu")
        self.register_buffer("full_mask", full_mask, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        assert T <= self.max_seq_len

        x = self.token_emb(idx) + self.pos_enc.get(T).to(idx.device).unsqueeze(0)
        attn_mask = self.full_mask[:T, :T].to(idx.device)

        for r in range(self.R):
            x = x + self.step_enc.pe[r].to(idx.device).view(1, 1, -1)
            x = self.block(x, attn_mask)

        x = self.final_ln(x)
        logits = x @ self.token_emb.weight.t() + self.lm_bias
        return logits


def build_model() -> RecurrentTinyTransformer:
    model = RecurrentTinyTransformer(
        d_model=D_MODEL,
        n_heads=N_HEADS,
        d_ff=D_FF,
        R=R,
        max_seq_len=TRAIN_SEQ_LEN,
        prefix_len=PREFIX_LEN,
        bias=USE_BIAS,
    )
    return model


@torch.no_grad()
def greedy_rollout(model: nn.Module, A: torch.Tensor, B: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    model.eval()
    preds = []

    for start in range(0, A.size(0), batch_size):
        a = A[start:start + batch_size]
        b = B[start:start + batch_size]

        ctx = torch.cat([a, b], dim=1)
        out_bits = []

        for _ in range(OUT_BITS):
            logits = model(ctx)
            next_bit = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ctx = torch.cat([ctx, next_bit], dim=1)
            out_bits.append(next_bit)

        pred = torch.cat(out_bits, dim=1)
        preds.append(pred)

    return torch.cat(preds, dim=0)


@torch.no_grad()
def exact_match_accuracy(model: nn.Module, A: torch.Tensor, B: torch.Tensor, P: torch.Tensor, batch_size: int = 1024) -> float:
    pred = greedy_rollout(model, A, B, batch_size=batch_size)
    return (pred == P).all(dim=1).float().mean().item()


def train_problem_1_2() -> nn.Module:
    set_seed(SEED)

    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    print(f"Device: {DEVICE}")
    print(f"Config: d_model={D_MODEL}, n_heads={N_HEADS}, d_ff={D_FF}, R={R}, bias={USE_BIAS}")

    train_inp, train_tgt = make_train_tensors(TRAIN_SAMPLES, DEVICE)
    eval_A, eval_B, eval_P = make_eval_tensors(EVAL_SAMPLES, DEVICE)

    model = build_model().to(DEVICE)
    unique_params = count_unique_parameters(model)
    print(f"Unique trainable params: {unique_params:,}")
    assert unique_params < 15_000

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    out_slice = slice(PREFIX_LEN - 1, PREFIX_LEN - 1 + OUT_BITS)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(TRAIN_SAMPLES, device=DEVICE)
        epoch_loss = 0.0

        for start in range(0, TRAIN_SAMPLES, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            x = train_inp[idx]
            y = train_tgt[idx]

            logits = model(x)
            loss = F.cross_entropy(
                logits[:, out_slice, :].reshape(-1, 2),
                y[:, out_slice].reshape(-1),
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)

        scheduler.step()

        if epoch == 1 or epoch % 20 == 0 or epoch == EPOCHS:
            avg_loss = epoch_loss / TRAIN_SAMPLES
            lr_now = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:03d}/{EPOCHS} | loss={avg_loss:.6f} | lr={lr_now:.6e}")

    final_acc = exact_match_accuracy(model, eval_A, eval_B, eval_P, batch_size=1024)
    print(f"Final exact rollout acc on 10,000 random samples: {final_acc:.4%}")

    all_A, all_B, all_P = make_all_pairs(DEVICE)
    all_acc = exact_match_accuracy(model, all_A, all_B, all_P, batch_size=1024)
    print(f"Optional exhaustive exact rollout acc on all 4,096 pairs: {all_acc:.4%}")
    return model


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["p1_verify", "p2_build", "p2_train"],
        default="p2_build",
    )
    args = parser.parse_args()

    if args.mode == "p1_verify":
        model = build_handcoded_model()
        print(f"P_1={count_unique_parameters(model)}")
        print(f"exact={exhaustive_exact_check(model)}")
    elif args.mode == "p2_build":
        model = build_model()
        print(f"P_2={count_unique_parameters(model)}")
        print(model)
    elif args.mode == "p2_train":
        train_problem_1_2()


if __name__ == "__main__":
    _main()
