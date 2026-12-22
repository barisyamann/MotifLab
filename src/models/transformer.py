"""M5 — Custom Transformer for DNA motif prediction.

The final model uses centered 1/3/5-mer embeddings, convolution, three
Transformer layers and four prediction heads. Configuration options support
the earlier model variants used in the experiments and saved checkpoints.
See submission/MotifLab_Gazi_Report_EN_FINAL.pdf for the architecture comparison.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.config import SEQUENCE_LENGTH, VOCAB_SIZE
from src.dna_utils import integer_encode
from src.models.attention import CustomMultiHeadSelfAttention
from src.models.tokenization import kmer_vocab_size, tokens_to_centered_kmers_torch

VALID_TOKENIZATIONS = ("1mer", "1mer_3mer", "1mer_3mer_5mer")


def reverse_complement_tokens_torch(tokens: torch.Tensor) -> torch.Tensor:
    """Reverse-complement integer DNA tokens ``(B, L)`` where ``A=0, C=1, G=2, T=3, N=4``."""
    rev = torch.flip(tokens, dims=[1])
    return torch.where(rev < 4, 3 - rev, rev)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed (non-trainable) sinusoidal positional encoding stored via ``register_buffer``."""

    def __init__(self, d_model: int = 32, max_len: int = SEQUENCE_LENGTH) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal PE, got {d_model}.")
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Input sequence length {seq_len} exceeds max_len {self.pe.size(1)}."
            )
        return x + self.pe[:, :seq_len, :]


class MultiScaleConvStem(nn.Module):
    """Multi-scale Conv1D motif extraction stem (same padding, no pooling/downsampling).

    Preserves full per-nucleotide sequence resolution ``(B, L, d_model)``.
    """

    def __init__(
        self,
        d_model: int = 96,
        kernel_sizes: Sequence[int] = (5, 11, 21),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        kernels = tuple(int(k) for k in kernel_sizes)
        n_branches = len(kernels)
        base_ch = d_model // n_branches
        rem = d_model - base_ch * n_branches
        branch_channels = [base_ch + (1 if i < rem else 0) for i in range(n_branches)]

        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=d_model,
                    out_channels=ch,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k, ch in zip(kernels, branch_channels)
            ]
        )
        self.act = nn.GELU()
        self.proj = nn.Linear(sum(branch_channels), d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> conv expects (B, D, L)
        xt = x.transpose(1, 2)
        feats = [self.act(branch(xt)) for branch in self.branches]
        concat = torch.cat(feats, dim=1).transpose(1, 2)  # (B, L, D)
        out = self.proj(concat)
        return self.norm(x + self.dropout(out))


class CustomTransformerEncoderBlock(nn.Module):
    """Single post-norm Transformer Encoder block built from primitive PyTorch layers."""

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 2,
        d_ff: int = 64,
        dropout: float = 0.1,
        use_relative_bias: bool = False,
        max_relative_distance: int = 32,
        n_local_heads: int = 0,
        local_radius: int = 24,
    ) -> None:
        super().__init__()
        self.self_attn = CustomMultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_relative_bias=use_relative_bias,
            max_relative_distance=max_relative_distance,
            n_local_heads=n_local_heads,
            local_radius=local_radius,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn_linear1 = nn.Linear(d_model, d_ff)
        self.ffn_act = nn.GELU()
        self.ffn_linear2 = nn.Linear(d_ff, d_model)
        self.ffn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attention:
            attn_out, attn_weights = self.self_attn(x, return_attention=True)
        else:
            attn_out = self.self_attn(x, return_attention=False)
            attn_weights = None

        x = self.norm1(x + self.attn_dropout(attn_out))
        ffn_out = self.ffn_linear2(self.ffn_act(self.ffn_linear1(x)))
        x = self.norm2(x + self.ffn_dropout(ffn_out))

        if return_attention:
            assert attn_weights is not None
            return x, attn_weights
        return x


class MotifTransformerEncoder(nn.Module):
    """Configurable lightweight Custom Transformer Encoder (M5_V1 through M5_V10)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        seq_length: int = SEQUENCE_LENGTH,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 1,
        d_ff: int = 64,
        dropout: float = 0.1,
        tokenization: str = "1mer",
        use_relative_bias: bool = False,
        max_relative_distance: int = 32,
        use_absolute_pe: bool = True,
        n_local_heads: int = 0,
        local_radius: int = 24,
        use_conv_stem: bool = False,
        conv_kernels: Sequence[int] = (5, 11, 21),
        rc_symmetric: bool = False,
        use_start_head: bool = False,
        use_structured_heads: bool = False,
        emb_dim_1mer: int = 16,
        emb_dim_3mer: int = 24,
        emb_dim_5mer: int = 24,
        use_5mer_unk_fallback: bool = True,
    ) -> None:
        super().__init__()
        if tokenization not in VALID_TOKENIZATIONS:
            raise ValueError(
                f"tokenization must be one of {VALID_TOKENIZATIONS}, got {tokenization!r}."
            )
        if use_start_head and use_structured_heads:
            raise ValueError("Choose either use_start_head (V5) or use_structured_heads (V9), not both.")

        self.tokenization = tokenization
        self.use_relative_bias = bool(use_relative_bias)
        self.max_relative_distance = int(max_relative_distance)
        self.use_absolute_pe = bool(use_absolute_pe)
        self.n_local_heads = int(n_local_heads)
        self.local_radius = int(local_radius)
        self.use_conv_stem = bool(use_conv_stem)
        self.conv_kernels = tuple(int(k) for k in conv_kernels)
        self.rc_symmetric = bool(rc_symmetric)
        self.use_start_head = bool(use_start_head)
        self.use_structured_heads = bool(use_structured_heads)
        self.seq_length = int(seq_length)
        self.d_model = int(d_model)
        self.use_5mer_unk_fallback = bool(use_5mer_unk_fallback)
        self.unk_5mer_id = kmer_vocab_size(5)  # 3125

        self.config: dict[str, Any] = {
            "vocab_size": int(vocab_size),
            "seq_length": int(seq_length),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "d_ff": int(d_ff),
            "dropout": float(dropout),
            "tokenization": tokenization,
            "use_relative_bias": bool(use_relative_bias),
            "max_relative_distance": int(max_relative_distance),
            "use_absolute_pe": bool(use_absolute_pe),
            "n_local_heads": int(n_local_heads),
            "local_radius": int(local_radius),
            "use_conv_stem": bool(use_conv_stem),
            "conv_kernels": list(self.conv_kernels),
            "rc_symmetric": bool(rc_symmetric),
            "use_start_head": bool(use_start_head),
            "use_structured_heads": bool(use_structured_heads),
            "emb_dim_1mer": int(emb_dim_1mer),
            "emb_dim_3mer": int(emb_dim_3mer),
            "emb_dim_5mer": int(emb_dim_5mer),
            "use_5mer_unk_fallback": bool(use_5mer_unk_fallback),
        }

        if tokenization == "1mer":
            self.embedding = nn.Embedding(int(vocab_size), int(d_model))
        elif tokenization == "1mer_3mer":
            self.embedding_1mer = nn.Embedding(int(vocab_size), int(emb_dim_1mer))
            self.embedding_3mer = nn.Embedding(kmer_vocab_size(3), int(emb_dim_3mer))
            self.embed_proj = nn.Linear(int(emb_dim_1mer) + int(emb_dim_3mer), int(d_model))
        else:
            self.embedding_1mer = nn.Embedding(int(vocab_size), int(emb_dim_1mer))
            self.embedding_3mer = nn.Embedding(kmer_vocab_size(3), int(emb_dim_3mer))
            vocab_5 = kmer_vocab_size(5) + (1 if self.use_5mer_unk_fallback else 0)
            self.embedding_5mer = nn.Embedding(vocab_5, int(emb_dim_5mer))
            self.embed_proj = nn.Linear(
                int(emb_dim_1mer) + int(emb_dim_3mer) + int(emb_dim_5mer), int(d_model)
            )
            self.register_buffer(
                "seen_5mer_mask",
                torch.ones(kmer_vocab_size(5), dtype=torch.bool),
            )

        if self.use_absolute_pe:
            self.pos_encoding = SinusoidalPositionalEncoding(
                d_model=int(d_model), max_len=int(seq_length)
            )
        else:
            self.pos_encoding = None

        self.embed_dropout = nn.Dropout(dropout)

        if self.use_conv_stem:
            self.conv_stem = MultiScaleConvStem(
                d_model=int(d_model), kernel_sizes=self.conv_kernels, dropout=float(dropout)
            )
        else:
            self.conv_stem = None

        self.layers = nn.ModuleList(
            [
                CustomTransformerEncoderBlock(
                    d_model=int(d_model),
                    n_heads=int(n_heads),
                    d_ff=int(d_ff),
                    dropout=float(dropout),
                    use_relative_bias=bool(use_relative_bias),
                    max_relative_distance=int(max_relative_distance),
                    n_local_heads=int(n_local_heads),
                    local_radius=int(local_radius),
                )
                for _ in range(int(n_layers))
            ]
        )

        # Head 1: per-nucleotide motif segmentation logits (B, L)
        self.head = nn.Linear(int(d_model), 1)

        # V5 dual head: motif start (0..L-1) + class L no-motif -> (B, L+1)
        if self.use_start_head:
            self.start_pos_head = nn.Linear(int(d_model), 1)
            self.no_motif_head = nn.Linear(int(d_model), 1)

        # V9/V10 structured 4-head design: seg (B, L), start (B, L), inclusive end (B, L), presence (B,)
        if self.use_structured_heads:
            self.start_pos_head = nn.Linear(int(d_model), 1)
            self.end_pos_head = nn.Linear(int(d_model), 1)
            # Combine mean + max pooled sequence representations for sharper presence detection
            self.presence_head = nn.Sequential(
                nn.Linear(int(d_model) * 2, int(d_model)),
                nn.GELU(),
                nn.Linear(int(d_model), 1),
            )

    def set_seen_5mer_ids(self, seen_ids: Sequence[int]) -> None:
        if self.tokenization != "1mer_3mer_5mer":
            return
        mask = torch.zeros(kmer_vocab_size(5), dtype=torch.bool, device=self.seen_5mer_mask.device)
        if seen_ids:
            idx = torch.tensor(list(seen_ids), dtype=torch.long, device=mask.device)
            mask[idx] = True
        self.seen_5mer_mask.copy_(mask)

    def embed_tokens(
        self,
        tokens: torch.Tensor,
        tokens_3mer: torch.Tensor | None = None,
        tokens_5mer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.tokenization == "1mer":
            return self.embedding(tokens)

        t3 = tokens_3mer if tokens_3mer is not None else tokens_to_centered_kmers_torch(tokens, 3)
        e1 = self.embedding_1mer(tokens)
        e3 = self.embedding_3mer(t3)

        if self.tokenization == "1mer_3mer":
            return self.embed_proj(torch.cat([e1, e3], dim=-1))

        t5 = tokens_5mer if tokens_5mer is not None else tokens_to_centered_kmers_torch(tokens, 5)
        if self.use_5mer_unk_fallback:
            is_seen = self.seen_5mer_mask[t5]
            t5 = torch.where(is_seen, t5, torch.full_like(t5, self.unk_5mer_id))
        e5 = self.embedding_5mer(t5)
        return self.embed_proj(torch.cat([e1, e3, e5], dim=-1))

    def encode(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
        tokens_3mer: torch.Tensor | None = None,
        tokens_5mer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if tokens.ndim != 2:
            raise ValueError(f"Expected tokens of shape (B, L), got {tuple(tokens.shape)}.")
        x = self.embed_tokens(tokens, tokens_3mer=tokens_3mer, tokens_5mer=tokens_5mer)
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)
        x = self.embed_dropout(x)
        if self.conv_stem is not None:
            x = self.conv_stem(x)

        attentions: list[torch.Tensor] = []
        for layer in self.layers:
            if return_attention:
                x, attn = layer(x, return_attention=True)
                attentions.append(attn)
            else:
                x = layer(x, return_attention=False)
        return x, attentions

    def _single_orientation_outputs(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
        tokens_3mer: torch.Tensor | None = None,
        tokens_5mer: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        x, attentions = self.encode(
            tokens,
            return_attention=return_attention,
            tokens_3mer=tokens_3mer,
            tokens_5mer=tokens_5mer,
        )
        out: dict[str, Any] = {"seg_logits": self.head(x).squeeze(-1)}
        if self.use_start_head:
            pos_logits = self.start_pos_head(x).squeeze(-1)
            no_motif_logit = self.no_motif_head(x.mean(dim=1))
            out["start_logits"] = torch.cat([pos_logits, no_motif_logit], dim=1)
        elif self.use_structured_heads:
            out["start_logits"] = self.start_pos_head(x).squeeze(-1)  # (B, L)
            out["end_logits"] = self.end_pos_head(x).squeeze(-1)  # (B, L) inclusive end
            pooled = torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=-1)  # (B, 2D)
            out["presence_logits"] = self.presence_head(pooled).squeeze(-1)  # (B,)
        if return_attention:
            out["attentions"] = attentions
        return out

    def forward_outputs(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
        tokens_3mer: torch.Tensor | None = None,
        tokens_5mer: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass supporting optional shared-weight reverse-complement output symmetrization.

        Note:
            Output symmetrization averages forward and reverse-complement predictions in
            forward coordinates using shared weights; this is distinct from a layerwise
            RC-equivariant architecture.
        """
        fwd = self._single_orientation_outputs(
            tokens, return_attention=return_attention, tokens_3mer=tokens_3mer, tokens_5mer=tokens_5mer
        )
        if not self.rc_symmetric:
            return fwd

        rc_tokens = reverse_complement_tokens_torch(tokens)
        rc = self._single_orientation_outputs(rc_tokens, return_attention=False)

        fused: dict[str, Any] = {
            "seg_logits": 0.5 * (fwd["seg_logits"] + torch.flip(rc["seg_logits"], dims=[1]))
        }
        if self.use_structured_heads:
            # On RC strand, forward start s maps to RC inclusive end (L-1-s), and
            # forward inclusive end e_inc maps to RC start (L-1-e_inc) -> exact for any motif length!
            fused["start_logits"] = 0.5 * (
                fwd["start_logits"] + torch.flip(rc["end_logits"], dims=[1])
            )
            fused["end_logits"] = 0.5 * (
                fwd["end_logits"] + torch.flip(rc["start_logits"], dims=[1])
            )
            fused["presence_logits"] = 0.5 * (fwd["presence_logits"] + rc["presence_logits"])
        elif self.use_start_head:
            # Preserve forward start_logits while symmetrizing no-motif logit (class L);
            # exact start fusion for unknown lengths requires structured start+end heads (V9/V10).
            sym_nm = 0.5 * (fwd["start_logits"][:, -1:] + rc["start_logits"][:, -1:])
            fused["start_logits"] = torch.cat([fwd["start_logits"][:, :-1], sym_nm], dim=1)

        if return_attention and "attentions" in fwd:
            fused["attentions"] = fwd["attentions"]
        return fused

    def forward(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
        tokens_3mer: torch.Tensor | None = None,
        tokens_5mer: torch.Tensor | None = None,
    ) -> Any:
        out = self.forward_outputs(
            tokens,
            return_attention=return_attention,
            tokens_3mer=tokens_3mer,
            tokens_5mer=tokens_5mer,
        )
        if self.use_structured_heads:
            return out
        if self.use_start_head:
            if return_attention:
                return out["seg_logits"], out["start_logits"], out["attentions"]
            return out["seg_logits"], out["start_logits"]
        if return_attention:
            return out["seg_logits"], out["attentions"]
        return out["seg_logits"]

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(
            p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only)
        )


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def load_transformer_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str | None = None,
) -> tuple[MotifTransformerEncoder, dict[str, Any]]:
    target_device = torch.device("cpu") if device is None else torch.device(device)
    payload = torch.load(Path(checkpoint_path), map_location=target_device, weights_only=False)
    model_cfg = dict(payload["model_config"])
    model = MotifTransformerEncoder(**model_cfg).to(target_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    metadata = {k: v for k, v in payload.items() if k != "model_state_dict"}
    return model, metadata


def _sequences_to_token_tensor(
    sequences: Sequence[str] | np.ndarray | torch.Tensor,
) -> torch.Tensor:
    if isinstance(sequences, torch.Tensor):
        token_tensor = sequences.long()
    elif isinstance(sequences, np.ndarray):
        token_tensor = torch.from_numpy(sequences).long()
    else:
        encoded = np.stack([integer_encode(s) for s in sequences], axis=0)
        token_tensor = torch.from_numpy(encoded).long()
    if token_tensor.ndim == 1:
        token_tensor = token_tensor.unsqueeze(0)
    return token_tensor


def predict_all_heads(
    model: MotifTransformerEncoder,
    sequences: Sequence[str] | np.ndarray | torch.Tensor,
    device: torch.device | str | None = None,
    batch_size: int = 64,
    return_attention: bool = False,
) -> dict[str, np.ndarray]:
    """Run batched inference and return numpy outputs for all active prediction heads."""
    target_device = (
        next(model.parameters()).device if device is None else torch.device(device)
    )
    token_tensor = _sequences_to_token_tensor(sequences)
    was_training = model.training
    model.eval()

    seg_chunks: list[np.ndarray] = []
    start_chunks: list[np.ndarray] = []
    end_chunks: list[np.ndarray] = []
    pres_chunks: list[np.ndarray] = []
    attn_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, token_tensor.size(0), batch_size):
            batch = token_tensor[start : start + batch_size].to(target_device)
            out = model.forward_outputs(batch, return_attention=return_attention)
            seg_chunks.append(torch.sigmoid(out["seg_logits"]).detach().cpu().numpy())
            if "start_logits" in out:
                start_chunks.append(out["start_logits"].detach().cpu().numpy())
            if "end_logits" in out:
                end_chunks.append(out["end_logits"].detach().cpu().numpy())
            if "presence_logits" in out:
                pres_chunks.append(torch.sigmoid(out["presence_logits"]).detach().cpu().numpy())
            if return_attention and out.get("attentions"):
                attn_chunks.append(out["attentions"][-1].detach().cpu().numpy())

    if was_training:
        model.train()

    res: dict[str, np.ndarray] = {"seg_probs": np.concatenate(seg_chunks, axis=0).astype(np.float32)}
    if start_chunks:
        res["start_logits"] = np.concatenate(start_chunks, axis=0).astype(np.float32)
    if end_chunks:
        res["end_logits"] = np.concatenate(end_chunks, axis=0).astype(np.float32)
    if pres_chunks:
        res["presence_probs"] = np.concatenate(pres_chunks, axis=0).astype(np.float32)
    if attn_chunks:
        res["attention"] = np.concatenate(attn_chunks, axis=0).astype(np.float32)
    return res


def predict_motif_probabilities(
    model: MotifTransformerEncoder,
    sequences: Sequence[str] | np.ndarray | torch.Tensor,
    device: torch.device | str | None = None,
    batch_size: int = 64,
    return_attention: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    res = predict_all_heads(
        model, sequences, device=device, batch_size=batch_size, return_attention=return_attention
    )
    if return_attention:
        return res["seg_probs"], res.get("attention", np.empty(0, dtype=np.float32))
    return res["seg_probs"]


def predict_start_logits(
    model: MotifTransformerEncoder,
    sequences: Sequence[str] | np.ndarray | torch.Tensor,
    device: torch.device | str | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    if not (model.use_start_head or model.use_structured_heads):
        raise ValueError("Model does not have a motif-start prediction head.")
    return predict_all_heads(model, sequences, device=device, batch_size=batch_size)["start_logits"]


def mask_and_normalize_start_logits(
    start_logits: np.ndarray,
    motif_length: int,
    seq_length: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(start_logits, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[np.newaxis, :]
    if arr.shape[1] not in (seq_length, seq_length + 1):
        raise ValueError(f"Expected shape (N, {seq_length}) or (N, {seq_length + 1}), got {arr.shape}.")
    if motif_length < 1 or motif_length > seq_length:
        raise ValueError(f"Invalid motif_length={motif_length} for seq_length={seq_length}.")

    num_valid = seq_length - motif_length + 1
    valid_logits = arr[:, :num_valid]
    valid_shift = valid_logits - np.max(valid_logits, axis=1, keepdims=True)
    valid_exp = np.exp(valid_shift)
    valid_probs = valid_exp / np.sum(valid_exp, axis=1, keepdims=True)

    if arr.shape[1] == seq_length + 1:
        masked = np.full_like(arr, -np.inf)
        masked[:, :num_valid] = arr[:, :num_valid]
        masked[:, seq_length] = arr[:, seq_length]
        m_shift = masked - np.max(masked, axis=1, keepdims=True)
        m_exp = np.exp(m_shift)
        full_probs = m_exp / np.sum(m_exp, axis=1, keepdims=True)
        no_motif_prob = full_probs[:, seq_length]
    else:
        no_motif_prob = np.zeros(arr.shape[0], dtype=np.float64)

    if squeeze:
        return valid_probs[0], float(no_motif_prob[0])
    return valid_probs, no_motif_prob


def predict_motif_mask(probabilities: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    return (probs >= float(threshold)).astype(np.int8)


def score_candidate_windows(probabilities: np.ndarray, motif_length: int) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    if motif_length < 1:
        raise ValueError(f"motif_length must be >= 1, got {motif_length}.")
    if probs.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D probabilities, got shape {probs.shape}.")
    seq_len = probs.shape[-1]
    if motif_length > seq_len:
        raise ValueError(
            f"motif_length ({motif_length}) exceeds sequence length ({seq_len})."
        )
    squeeze = probs.ndim == 1
    arr = probs[np.newaxis, :] if squeeze else probs
    csum = np.concatenate(
        [np.zeros((arr.shape[0], 1), dtype=np.float64), np.cumsum(arr, axis=1)], axis=1
    )
    win_means = (csum[:, motif_length:] - csum[:, :-motif_length]) / float(motif_length)
    return win_means[0] if squeeze else win_means


def predict_motif_start(
    probabilities: np.ndarray,
    motif_length: int,
    threshold: float | None = None,
) -> tuple[int, int, float]:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1:
        raise ValueError(f"predict_motif_start expects a 1D array, got shape {probs.shape}.")
    win_scores = score_candidate_windows(probs, motif_length)
    best_start = int(np.argmax(win_scores))
    best_score = float(win_scores[best_start])
    if threshold is not None and best_score < float(threshold):
        return -1, -1, best_score
    return best_start, best_start + int(motif_length), best_score


__all__ = [
    "CustomTransformerEncoderBlock",
    "MotifTransformerEncoder",
    "MultiScaleConvStem",
    "SinusoidalPositionalEncoding",
    "VALID_TOKENIZATIONS",
    "load_transformer_checkpoint",
    "mask_and_normalize_start_logits",
    "predict_all_heads",
    "predict_motif_mask",
    "predict_motif_probabilities",
    "predict_motif_start",
    "predict_start_logits",
    "reverse_complement_tokens_torch",
    "score_candidate_windows",
]
