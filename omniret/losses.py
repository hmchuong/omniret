from __future__ import annotations

import torch
import torch.nn.functional as F


def hard_negative_nce(
    query: torch.Tensor,
    candidate: torch.Tensor,
    positive_mask: torch.Tensor | None = None,
    logit_scale: torch.Tensor | float = 1.0 / 0.07,
    beta: float = 0.5,
    bidirectional: bool = True,
    ignore_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    query = F.normalize(query, dim=-1)
    candidate = F.normalize(candidate, dim=-1)
    logits = query @ candidate.T * logit_scale
    if positive_mask is None:
        positive_mask = torch.eye(logits.shape[0], logits.shape[1], device=logits.device, dtype=torch.bool)

    loss = _hard_negative_nce_one_way(logits, positive_mask, beta, ignore_mask)
    if bidirectional:
        loss = loss + _hard_negative_nce_one_way(
            logits.T, positive_mask.T, beta, None if ignore_mask is None else ignore_mask.T
        )
    return loss


def _hard_negative_nce_one_way(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    beta: float,
    ignore_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = logits - logits.max(dim=1, keepdim=True).values
    exp_logits = logits.exp()
    # Ignored cells (same-candidate duplicates, mask == -1 in the reference) are
    # neither positive nor negative: they are dropped from the denominator, matching
    # MultiTargetHardNegativeNCE (`deno_weight[mask == -1] = 0.0`). Never mark them
    # positive — that pulls unrelated candidates together and collapses the space.
    neg_mask = ~positive_mask if ignore_mask is None else (~positive_mask & ~ignore_mask)
    weights = torch.ones_like(logits)
    if ignore_mask is not None:
        weights[ignore_mask] = 0.0
    neg_weights = exp_logits.pow(beta) * neg_mask
    weights[neg_mask] = (neg_mask.sum(dim=1, keepdim=True).clamp_min(1) * neg_weights / neg_weights.sum(dim=1, keepdim=True).clamp_min(1e-12))[neg_mask]
    log_den = (exp_logits * weights).sum(dim=1).clamp_min(1e-12).log()
    pos = (logits * positive_mask).sum(dim=1) / positive_mask.sum(dim=1).clamp_min(1)
    return (log_den - pos).mean()


def triplet_ranking_loss(
    similarity: torch.Tensor,
    positive_mask: torch.Tensor,
    margin: float = 0.1,
    bidirectional: bool = True,
) -> torch.Tensor:
    loss = _triplet_one_way(similarity, positive_mask, margin)
    if bidirectional:
        loss = loss + _triplet_one_way(similarity.T, positive_mask.T, margin)
    return loss


def _triplet_one_way(similarity: torch.Tensor, positive_mask: torch.Tensor, margin: float) -> torch.Tensor:
    positive_rows, positive_cols = positive_mask.nonzero(as_tuple=True)
    if positive_rows.numel() == 0:
        return similarity.new_zeros(())
    positives = similarity[positive_rows, positive_cols]
    negatives = similarity[positive_rows].masked_fill(positive_mask[positive_rows], float("-inf"))
    hardest = negatives.max(dim=1).values
    loss = (hardest - positives + margin).clamp_min(0)
    return loss.masked_fill(~torch.isfinite(hardest), 0).mean()


def task_aware_margin_loss(
    sim_matrix: torch.Tensor,
    modality_id: torch.Tensor,
    ignore_mask: torch.Tensor | None = None,
    margin_same_task: float = 0.2,
    margin_diff_task: float = 0.5,
) -> torch.Tensor:
    n = sim_matrix.shape[0]
    if n == 0:
        return sim_matrix.new_zeros(())
    if ignore_mask is None:
        ignore_mask = torch.zeros_like(sim_matrix, dtype=torch.bool)

    task_overlap = (modality_id[:, None] * modality_id[None, :]).sum(-1)
    row_max = task_overlap.max(dim=1, keepdim=True).values.clamp_min(1)
    matching_prob = task_overlap / row_max
    same_task = task_overlap == row_max
    eye = torch.eye(n, device=sim_matrix.device, dtype=torch.bool)
    positive_sims = sim_matrix.diag().unsqueeze(1)

    same_task_neg = same_task & ~eye & ~ignore_mask
    diff_task_neg = ~same_task & ~ignore_mask
    loss_same = (sim_matrix - positive_sims + margin_same_task).clamp_min(0) * same_task_neg
    diff_margin = margin_diff_task * (1.0 - matching_prob)
    loss_diff = (sim_matrix - positive_sims + diff_margin).clamp_min(0) * diff_task_neg

    total_loss = loss_same.sum(dim=1) + loss_diff.sum(dim=1)
    valid_anchors = (same_task_neg.sum(dim=1) + diff_task_neg.sum(dim=1)) > 0
    if not valid_anchors.any():
        return sim_matrix.new_zeros(())
    return total_loss[valid_anchors].sum() / (~ignore_mask[valid_anchors]).sum().clamp_min(1)


def diversity_loss(tokens: torch.Tensor, drop_prob: float = 0.5, clamp_min: float = 0.0, beta: float = 0.5) -> torch.Tensor:
    tokens = F.normalize(tokens, dim=-1)
    sims = tokens @ tokens.transpose(1, 2)
    sims = sims.clamp_min(clamp_min)
    eye = torch.eye(tokens.shape[1], device=tokens.device, dtype=torch.float32)
    if sims.dim() == 3:
        eye = eye.unsqueeze(0).expand(sims.shape[0], -1, -1)
    loss = F.smooth_l1_loss(sims.float(), eye, beta=beta, reduction="none")
    return F.dropout(loss, p=drop_prob, training=True).mean()
