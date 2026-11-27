"""Markova et al. (MICCAI 2022), Sec. 2.2: dot-product + sink + dual-softmax.

Only the descriptor matching stage is implemented here. Training correspondence
loss, reference geometry, and RANSAC are deliberately separate components.

Dense matching is differentiable for local training examples. Full-volume
inference uses an *exact* chunked computation of the same dual-softmax scores.
The chunked top-k method is inference-only (it does not support backpropagation).

Source: https://arxiv.org/pdf/2205.03439, equations 1 and 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class GlobalMatchResult:
    """One ultrasound frame's top-k CT matches, returned on the CPU.

    Index order matches torch flattening: US (v, u) and CT (k, j, i).
    confidence is the dual-softmax product, NOT a calibrated probability.
    """

    ct_indices: torch.Tensor       # [N_US, K], flat CT descriptor indices
    confidence: torch.Tensor       # [N_US, K], exp(log_confidence)
    log_confidence: torch.Tensor   # [N_US, K]
    sink_confidence: torch.Tensor  # [N_US] US-to-sink assignment values
    sink_log_confidence: torch.Tensor  # [N_US] log of US-to-sink assignment, avoids underflow


def flatten_us_descriptors(descriptors: torch.Tensor) -> torch.Tensor:
    """[B,D,H,W] -> [B,H*W,D], or return [B,N,D] unchanged."""
    if descriptors.ndim == 4:
        return descriptors.flatten(start_dim=2).transpose(1, 2)

    if descriptors.ndim == 3:
        return descriptors

    raise ValueError("US descriptors must be [B,D,H,W] or [B,N,D].")


def flatten_ct_descriptors(descriptors: torch.Tensor) -> torch.Tensor:
    """[B,D,K,J,I] -> [B,K*J*I,D], or return [B,M,D] unchanged."""
    if descriptors.ndim == 5:
        return descriptors.flatten(start_dim=2).transpose(1, 2)

    if descriptors.ndim == 3:
        return descriptors

    raise ValueError("CT descriptors must be [B,D,K,J,I] or [B,M,D].")


def us_flat_indices_to_uv(indices: torch.Tensor, width: int) -> torch.Tensor:
    """Convert flattened US descriptor indices to (u, v) descriptor cells."""
    if width < 1:
        raise ValueError("US width must be positive.")

    return torch.stack((indices % width, indices // width), dim=-1)


def ct_flat_indices_to_kji(
    indices: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Convert flattened CT indices into (k, j, i) descriptor cells."""
    if height < 1 or width < 1:
        raise ValueError("CT height and width must be positive.")

    k = indices // (height * width)
    j = (indices // width) % height
    i = indices % width
    return torch.stack((k, j, i), dim=-1)


class MarkovaDualSoftmaxMatcher(nn.Module):
    """Differentiable Markova-style descriptor matcher.

    The dot product uses *unnormalized* descriptors. A learned scalar alpha is
    appended as both a sink row and a sink column (including their intersection).

    Dense output contains the sink row/column: [B, N_US+1, N_CT+1].
    This is NOT a doubly stochastic matrix, nor are its entries calibrated
    match probabilities; they are products of two softmax values.
    """

    def __init__(self, initial_sink_score: float = 1.0, max_dense_pairs: int = 2_000_000):
        super().__init__()

        if not math.isfinite(initial_sink_score):
            raise ValueError("initial_sink_score must be finite.")

        if max_dense_pairs < 1:
            raise ValueError("max_dense_pairs must be positive.")

        self.sink_score = nn.Parameter(torch.tensor(float(initial_sink_score)))
        self.max_dense_pairs = int(max_dense_pairs)

    def forward(
        self, us_descriptors: torch.Tensor, ct_descriptors: torch.Tensor
    ) -> torch.Tensor:
        """Return differentiable log dual-softmax assignments.

        Use .exp() for confidence values. Use log values directly for training
        to avoid loss-of-precision issues. Dense matching intentionally refuses
        huge inputs to prevent accidental GPU out-of-memory failures.
        """
        us = flatten_us_descriptors(us_descriptors)
        ct = flatten_ct_descriptors(ct_descriptors)
        self._validate_pair(us, ct)

        batch, n_us, _ = us.shape
        n_ct = ct.shape[1]

        if batch * (n_us + 1) * (n_ct + 1) > self.max_dense_pairs:
            raise ValueError(
                "Dense dual-softmax would materialize too many descriptor pairs. "
                "Use match_full_ct_chunked for whole-volume inference."
            )

        similarity = us @ ct.transpose(1, 2)
        alpha = self.sink_score.to(device=similarity.device, dtype=similarity.dtype)

        sink_column = alpha.expand(batch, n_us, 1)
        with_sink_column = torch.cat((similarity, sink_column), dim=2)

        sink_row = alpha.expand(batch, 1, n_ct + 1)
        scores = torch.cat((with_sink_column, sink_row), dim=1)

        return torch.log_softmax(scores, dim=2) + torch.log_softmax(scores, dim=1)

    @torch.no_grad()
    def match_full_ct_chunked(
        self,
        us_descriptors: torch.Tensor,
        ct_descriptors: torch.Tensor,
        *,
        chunk_size: int = 2048,
        topk: int = 1,
        device: torch.device | str | None = None,
    ) -> GlobalMatchResult:
        """Exact global top-k dual-softmax matches without materializing NxM.

        One US frame at a time. CT descriptors may remain on CPU and are
        transferred to ``device`` in chunks. Memory is O(N_US * chunk_size).

        Only real CT locations are returned as top-k candidates. Sink confidence
        is reported separately. The learned sink still participates in *both*
        softmax normalizers exactly as in dense matching.

        This method is inference-only. No threshold or RANSAC is imposed here;
        selecting robust correspondences is a subsequent separate step.
        """
        us = flatten_us_descriptors(us_descriptors)
        ct = flatten_ct_descriptors(ct_descriptors)
        self._validate_pair(us, ct, require_same_device=False)

        if us.shape[0] != 1:
            raise ValueError("Chunked global inference supports one US frame at a time.")

        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")

        n_us = us.shape[1]
        n_ct = ct.shape[1]

        if topk < 1 or topk > n_ct:
            raise ValueError("topk must be between 1 and the number of CT descriptors.")

        compute_device = torch.device(device) if device is not None else us.device
        us_features = us[0].detach().to(device=compute_device, dtype=torch.float32)
        ct_features = ct[0].detach()
        alpha = self.sink_score.detach().to(device=compute_device, dtype=torch.float32)

        # Each US row includes the sink-column term exp(alpha).
        row_log_normalizer = alpha.expand(n_us).clone()

        best_partial = torch.full(
            (n_us, topk), -torch.inf, device=compute_device, dtype=torch.float32
        )
        best_indices = torch.full(
            (n_us, topk), -1, device=compute_device, dtype=torch.long
        )

        for start in range(0, n_ct, chunk_size):
            stop = min(start + chunk_size, n_ct)
            ct_chunk = ct_features[start:stop].to(
                device=compute_device, dtype=torch.float32
            )

            scores = us_features @ ct_chunk.T  # [N_US, block_CT]

            # logsumexp over every CT column, accumulated across blocks.
            row_log_normalizer = torch.logaddexp(
                row_log_normalizer, torch.logsumexp(scores, dim=1)
            )

            # Each CT column includes the sink-row term exp(alpha).
            column_log_normalizer = torch.logaddexp(
                torch.logsumexp(scores, dim=0), alpha
            )

            # Since the US row normalizer does not depend on CT location,
            # it can be subtracted *after* identifying top-k candidates.
            partial_log_scores = 2.0 * scores - column_log_normalizer[None, :]

            this_k = min(topk, stop - start)
            block_values, block_indices = torch.topk(
                partial_log_scores, k=this_k, dim=1
            )
            block_indices = block_indices + start

            candidate_values = torch.cat((best_partial, block_values), dim=1)
            candidate_indices = torch.cat((best_indices, block_indices), dim=1)

            best_partial, selected = torch.topk(candidate_values, k=topk, dim=1)
            best_indices = torch.gather(candidate_indices, dim=1, index=selected)

        best_log_confidence = best_partial - row_log_normalizer[:, None]
        best_confidence = best_log_confidence.exp()

        # The sink column contains N_US+1 identical alpha scores, including
        # the sink/sink intersection: its column-softmax is 1/(N_US+1).
        sink_log_confidence = (
            alpha - row_log_normalizer - math.log(n_us + 1)
        )

        return GlobalMatchResult(
            ct_indices=best_indices.cpu(),
            confidence=best_confidence.cpu(),
            log_confidence=best_log_confidence.cpu(),
            sink_confidence=sink_log_confidence.exp().cpu(),
            sink_log_confidence=sink_log_confidence.cpu(),
        )

    @staticmethod
    def _validate_pair(
        us: torch.Tensor,
        ct: torch.Tensor,
        *,
        require_same_device: bool = True,
    ) -> None:
        if us.ndim != 3 or ct.ndim != 3:
            raise ValueError("Expected [B,N,D] for US and [B,M,D] for CT.")

        if us.shape[0] != ct.shape[0] or us.shape[2] != ct.shape[2]:
            raise ValueError("US and CT must have matching batch and descriptor dimensions.")

        if us.shape[0] < 1 or us.shape[1] < 1 or ct.shape[1] < 1:
            raise ValueError("Batches and spatial descriptor grids cannot be empty.")

        if require_same_device and us.device != ct.device:
            raise ValueError("Dense matching requires US and CT on the same device.")

        if us.dtype != ct.dtype and require_same_device:
            raise ValueError("Dense matching requires matching descriptor dtypes.")

        if not us.is_floating_point() or not ct.is_floating_point():
            raise ValueError("Descriptors must be floating-point tensors.")
