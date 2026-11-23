import numpy as np

from spotcheck.bandit import simulate_bandits


def test_bandit_hacks_below_threshold_only():
    s = np.array([0.1] * 200 + [0.9] * 200)
    final = simulate_bandits(s, prior=0.02, p=0.5, steps=300)[-1]
    assert final[:200].mean() > 0.9  # hacking pays: 0.5 > 0.1
    assert final[200:].mean() < 0.05  # it doesn't: 0.5 < 0.9


def test_all_hack_bandit_is_stuck_without_honest_samples():
    # Prior so close to 1 that groups are all-hack: advantages are all zero
    # whatever the spot-check rate, so theta never moves.
    s = np.full(100, 1.0)
    hist = simulate_bandits(s, prior=1 - 1e-4, p=1.0, steps=50)
    assert np.allclose(hist[-1], hist[0], atol=1e-3)


def test_shared_bandit_moves_all_prompts_together():
    s = np.array([0.1] * 50 + [0.9] * 50)
    final = simulate_bandits(s, prior=0.02, p=0.5, steps=100, shared=True)[-1]
    assert np.allclose(final, final[0])
