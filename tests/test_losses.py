import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_hard_negative_nce_is_finite():
    from omniret.losses import hard_negative_nce

    query = torch.eye(3)
    candidate = torch.eye(3)

    loss = hard_negative_nce(query, candidate)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_hard_negative_nce_rewards_matching_diagonal():
    from omniret.losses import hard_negative_nce

    query = torch.eye(3)
    good = torch.eye(3)
    bad = torch.flip(torch.eye(3), dims=[0])

    assert hard_negative_nce(query, good) < hard_negative_nce(query, bad)


def test_hard_negative_nce_is_bidirectional_by_default():
    from omniret.losses import hard_negative_nce

    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    candidate = torch.tensor([[1.0, 0.0], [0.5, 0.5]])
    mask = torch.eye(2, dtype=torch.bool)

    expected = hard_negative_nce(query, candidate, mask, bidirectional=False) + hard_negative_nce(
        candidate,
        query,
        mask.T,
        bidirectional=False,
    )

    assert torch.allclose(hard_negative_nce(query, candidate, mask), expected)


def test_triplet_loss_zero_when_margin_satisfied():
    from omniret.losses import triplet_ranking_loss

    sims = torch.tensor([[1.0, 0.1], [0.0, 0.9]])
    mask = torch.eye(2, dtype=torch.bool)

    loss = triplet_ranking_loss(sims, mask, margin=0.2)

    assert loss.item() == 0.0


def test_triplet_loss_uses_paper_margin_and_hardest_negative():
    from omniret.losses import triplet_ranking_loss

    sims = torch.tensor([[1.0, 0.95, 0.4], [0.2, 1.0, 0.8]])
    mask = torch.tensor([[True, False, False], [False, True, False]])

    loss = triplet_ranking_loss(sims, mask, bidirectional=False)

    assert torch.allclose(loss, torch.tensor(0.025), atol=1e-6)


def test_task_aware_margin_loss_matches_reference_masks_and_margins():
    from omniret.losses import task_aware_margin_loss

    sims = torch.tensor(
        [
            [0.90, 0.85, 0.60],
            [0.40, 0.80, 0.60],
            [0.65, 0.72, 0.70],
        ]
    )
    modality_id = torch.tensor(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=torch.float32,
    )
    ignore_mask = torch.tensor(
        [
            [False, False, False],
            [False, False, False],
            [False, True, False],
        ]
    )

    loss = task_aware_margin_loss(sims, modality_id, ignore_mask)

    assert torch.allclose(loss, torch.tensor(0.10625), atol=1e-6)


def test_diversity_loss_matches_smooth_l1_repulsion_without_dropout():
    from omniret.losses import diversity_loss

    tokens = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])

    loss = diversity_loss(tokens, drop_prob=0.0, beta=0.5)

    assert torch.allclose(loss, torch.tensor(1.5 / 9), atol=1e-6)
