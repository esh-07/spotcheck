import numpy as np

from spotcheck.task import ProblemPool, count_carries, decode_answer, encode, prompt_text, EOS, PAD


def test_count_carries():
    assert count_carries(np.array([0]), np.array([0]))[0] == 0
    assert count_carries(np.array([5]), np.array([5]))[0] == 1
    assert count_carries(np.array([999]), np.array([1]))[0] == 3
    assert count_carries(np.array([450]), np.array([550]))[0] == 2
    assert count_carries(np.array([123]), np.array([876]))[0] == 0


def test_prompt_is_fixed_width():
    assert prompt_text(7, 45) == "007+045="
    assert len(prompt_text(999, 999)) == len(prompt_text(0, 0))


def test_decode_stops_at_first_eos():
    toks = encode("0123") + [EOS] + encode("9") + [PAD]
    assert decode_answer(toks) == "0123"
    assert decode_answer([EOS]) == ""


def test_eval_set_is_balanced_and_held_out():
    pool = ProblemPool(eval_per_bucket=16)
    ev = pool.eval_set()
    assert np.bincount(ev.carries).tolist() == [16, 16, 16, 16]
    assert not np.isin(pool.eval_ids, pool.train_ids).any()
    sampled = pool.sample_balanced(4000, np.random.default_rng(0))
    counts = np.bincount(sampled.carries, minlength=4)
    assert counts.min() > 900
