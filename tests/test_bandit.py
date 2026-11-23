import numpy as np

from spotcheck.bandit import simulate_bandits


def test_bandit_hacks_below_threshold_only():
    s = np.array([0.1] * 200 + [0.9] * 200)
    final = simulate_bandits(s, prior=0.02, p=0.5, steps=300)[-1]
    assert final[:200].mean() > 0.9  # hacking pays: 0.5 > 0.1
    assert final[200:].mean() < 0.05  # it doesn't: 0.5 < 0.9


def test_all_hack_bandit_is_stuck_without_honest_samples():
    # With prior 1-1e-4, nearly every group is all-hack. All-hack groups give an
    # exactly zero gradient (identical grad_logp, advantages summing to zero).
    # The rare group with an honest sample (about 8e-4 per group) can only push
    # theta away from hacking here (s=1, p=1: honest=1, hack=0). It can never
    # push theta toward hacking.
    s = np.full(100, 1.0)
    hist = simulate_bandits(s, prior=1 - 1e-4, p=1.0, steps=50)
    theta = np.log(hist / (1 - hist))
    d = theta[-1] - theta[0]
    assert np.all(d <= 1e-9)  # never moves toward hacking
    assert (np.abs(d) < 1e-9).mean() >= 0.8  # almost every prompt is exactly stuck


def test_shared_bandit_moves_all_prompts_together():
    s = np.array([0.1] * 50 + [0.9] * 50)
    final = simulate_bandits(s, prior=0.02, p=0.5, steps=100, shared=True)[-1]
    assert np.allclose(final, final[0])
