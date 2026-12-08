import math

import pytest
import torch

from xtuner.v1.rl.advantage.passk import PassKEstimator


def _reference_passk(rewards: list[float], k: int, eps: float) -> list[float]:
    """Closed-form pass@k advantages from https://arxiv.org/abs/2508.10751."""
    n = len(rewards)
    c = sum(1 for r in rewards if r > 0)
    rho = 1 - math.comb(n - c, k) / math.comb(n, k)
    sigma = math.sqrt(rho * (1 - rho)) + eps
    pos = (1 - rho) / sigma
    neg = (1 - rho - math.comb(n - c - 1, k - 1) / math.comb(n - 1, k - 1)) / sigma
    return [pos if r > 0 else neg for r in rewards]


class TestPassKEstimator:
    @pytest.mark.parametrize("n", [1, 3, 8])
    def test_all_incorrect_group_has_zero_advantage(self, n):
        estimator = PassKEstimator(k=4)
        adv = estimator.compute(torch.zeros(n), [None] * n)
        assert torch.equal(adv, torch.zeros(n))

    @pytest.mark.parametrize("n", [1, 3, 8])
    def test_all_correct_group_has_zero_advantage(self, n):
        estimator = PassKEstimator(k=4)
        adv = estimator.compute(torch.ones(n), [None] * n)
        assert torch.equal(adv, torch.zeros(n))

    @pytest.mark.parametrize(
        "rewards",
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
        ],
    )
    def test_mixed_group_matches_closed_form(self, rewards):
        estimator = PassKEstimator(k=4)
        adv = estimator.compute(torch.tensor(rewards), [None] * len(rewards))
        expected = torch.tensor(_reference_passk(rewards, k=4, eps=estimator.eps))
        torch.testing.assert_close(adv, expected)

    def test_group_smaller_than_k_penalizes_incorrect(self):
        estimator = PassKEstimator(k=4)
        rewards = torch.tensor([1.0, 0.0, 0.0])
        adv = estimator.compute(rewards, [None] * 3)
        assert adv[0] > 0
        assert (adv[1:] < 0).all()
        expected = torch.tensor(_reference_passk(rewards.tolist(), k=1, eps=estimator.eps))
        torch.testing.assert_close(adv, expected)
