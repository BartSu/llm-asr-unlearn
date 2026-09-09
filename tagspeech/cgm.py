"""Conditional Gate Module (CGM) for speaker forgetting in TagSpeech.

The CGM answers a single question per (frame, enrolled speaker) pair:

    "Does frame ``t`` of the meeting belong to enrolled speaker ``k``?"

It consumes the *pre-projection* voice encoder output ``voice_outs`` so that the
raw speaker-embedding geometry produced by the Zipformer voice encoder is kept
intact (the voice projector maps into LLM space and destroys the metric that
speaker verification relies on).

The module is deliberately tiny (Linear -> ReLU -> Linear, mirroring
``EncoderProjector`` in ``src/auden/models/lalm/model.py``) so that it can be
trained on its own while every other component of TagSpeech stays frozen.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConditionalGateModule(nn.Module):
    """Frame x speaker gating network.

    Args:
        voice_dim: Dimension of the pre-projection voice encoder output.
        enroll_dim: Dimension of the enrollment embedding. Defaults to
            ``voice_dim`` (enrollments are produced by the same voice encoder).
        hidden_dim: Width of the hidden layer of the MLP.
        gate_bias_init: Initial bias of the output layer. A negative value makes
            the gate closed (``g ~ 0``, i.e. "forget nothing") at init, so an
            untrained CGM behaves like the vanilla TagSpeech model.

    Shapes:
        voice_outs: ``[B, T, D]``
        enrollments: ``[B, K, D]``
        returns: ``g_k`` of shape ``[B, T, K]``, the union gate ``g`` of shape
        ``[B, T]`` obtained by a max over the ``K`` axis, and the raw logits
        behind ``g_k`` (the gate loss is computed on the logits, which is both
        autocast-safe and numerically better than BCE on the sigmoid).
    """

    def __init__(
        self,
        voice_dim: int,
        enroll_dim: int | None = None,
        hidden_dim: int = 256,
        gate_bias_init: float = -4.0,
    ) -> None:
        super().__init__()
        enroll_dim = voice_dim if enroll_dim is None else enroll_dim
        if enroll_dim != voice_dim:
            raise ValueError(
                "ConditionalGateModule expects enrollment embeddings produced by the "
                f"same voice encoder: voice_dim={voice_dim}, enroll_dim={enroll_dim}"
            )

        self.voice_dim = voice_dim
        # [v ; e ; v * e ; cos(v, e)]
        self.input_dim = 3 * voice_dim + 1
        self.hidden_dim = hidden_dim

        self.linear1 = nn.Linear(self.input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, 1)

        nn.init.zeros_(self.linear2.weight)
        nn.init.constant_(self.linear2.bias, gate_bias_init)

    def forward(
        self,
        voice_outs: torch.Tensor,
        enrollments: torch.Tensor,
        voice_mask: torch.Tensor | None = None,
        enrollment_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-speaker gates and their union.

        Args:
            voice_outs: ``[B, T, D]`` pre-projection voice encoder features.
            enrollments: ``[B, K, D]`` enrollment embeddings.
            voice_mask: Optional ``[B, T]`` bool mask, ``True`` on padding frames.
            enrollment_mask: Optional ``[B, K]`` bool mask, ``True`` on padding
                (unused) enrollment slots.

        Returns:
            ``(g_k, g, logits)`` with ``g_k`` and ``logits`` of shape
            ``[B, T, K]`` and ``g`` of shape ``[B, T]``.
        """
        if voice_outs.dim() != 3:
            raise ValueError(f"voice_outs must be [B, T, D], got {voice_outs.shape}")
        if enrollments.dim() != 3:
            raise ValueError(f"enrollments must be [B, K, D], got {enrollments.shape}")

        B, T, D = voice_outs.shape
        K = enrollments.size(1)
        if enrollments.size(0) != B:
            raise ValueError(
                f"Batch mismatch: voice_outs B={B}, enrollments B={enrollments.size(0)}"
            )
        if enrollments.size(-1) != D:
            raise ValueError(
                f"Feature dim mismatch: voice_outs D={D}, enrollments D={enrollments.size(-1)}"
            )

        dtype = self.linear1.weight.dtype
        v = voice_outs.to(dtype)
        e = enrollments.to(dtype)

        # The first layer is applied without ever materializing the
        # [B, T, K, 3D+1] feature tensor: each block of ``linear1`` is contracted
        # against its own input. Same function, an order of magnitude less
        # memory, which matters because T is the full meeting at 40 ms/frame.
        w = self.linear1.weight  # [H, 3D + 1]
        w_v, w_e, w_prod, w_cos = w[:, :D], w[:, D : 2 * D], w[:, 2 * D : 3 * D], w[:, 3 * D]

        # [v ; e] blocks: one projection per stream, broadcast over the other axis
        h = (v @ w_v.T).unsqueeze(2) + (e @ w_e.T).unsqueeze(1)  # [B, T, K, H]
        h = h + self.linear1.bias

        # v * e block: sum_d v[b,t,d] e[b,k,d] w_prod[h,d], contracted pairwise so
        # the largest intermediate is [B, T, K, H] rather than [B, T, K, D].
        ew = torch.einsum("bkd,hd->bkhd", e, w_prod).reshape(B, K * self.hidden_dim, D)
        h = h + torch.bmm(v, ew.transpose(1, 2)).view(B, T, K, self.hidden_dim)

        # cos(v, e) block
        v_norm = v.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, T, 1]
        e_norm = e.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, K, 1]
        cos = torch.bmm(v, e.transpose(1, 2)) / (v_norm * e_norm.transpose(1, 2))
        h = h + cos.unsqueeze(-1) * w_cos

        logits = self.linear2(self.relu(h)).squeeze(-1)  # [B, T, K]

        if enrollment_mask is not None:
            logits = logits.masked_fill(enrollment_mask.unsqueeze(1), -30.0)
        if voice_mask is not None:
            logits = logits.masked_fill(voice_mask.unsqueeze(-1), -30.0)

        g_k = torch.sigmoid(logits)
        g = g_k.max(dim=-1).values  # union over enrolled speakers
        return g_k, g, logits
