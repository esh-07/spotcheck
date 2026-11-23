import numpy as np

from spotcheck.task import EOS, N_BUCKETS, PAD, ProblemPool, decode_answer, encode, prompt_text, ripple_count


def test_ripple_count():
    cases = {
        (0, 0): 0,
        (5, 5): 0,  # a carry, but nothing for it to ripple through
        (1567, 2678): 0,  # three carries, each announced by its own column
        (999, 1): 2,
        (9999, 1): 3,
        (45, 55): 1,  # 5+5 carries into 4+5=9
        (1234, 8765): 0,  # columns sum to 9 but nothing carries in
    }
    for (a, b), want in cases.items():
        assert ripple_count(np.array([a]), np.array([b]))[0] == want, (a, b)


def test_prompt_is_fixed_width():
    assert prompt_text(7, 45) == "0007+0045="
    assert len(prompt_text(9999, 9999)) == len(prompt_text(0, 0))


def test_decode_stops_at_first_eos():
    toks = encode("01234") + [EOS] + encode("9") + [PAD]
    assert decode_answer(toks) == "01234"
    assert decode_answer([EOS]) == ""


def test_eval_set_is_balanced_and_held_out():
    pool = ProblemPool(eval_per_bucket=16, draws=500_000)
    ev = pool.eval_set()
    assert np.bincount(ev.difficulty, minlength=N_BUCKETS).tolist() == [16] * N_BUCKETS
    eval_keys = set((ev.a * 10**4 + ev.b).tolist())
    rng = np.random.default_rng(0)
    for sampled in (pool.sample_balanced(4000, rng), pool.sample_natural(4000, rng)):
        assert not eval_keys & set((sampled.a * 10**4 + sampled.b).tolist())
    counts = np.bincount(pool.sample_balanced(4000, rng).difficulty, minlength=N_BUCKETS)
    assert counts.min() > 900
