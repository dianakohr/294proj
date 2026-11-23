from src.defender.leak_check import NATO, NUMBER_WORDS
from src.defender.passphrase import ALL_NUMBERS, load_words, make_pools, valid_number


def test_word_list():
    words = load_words()
    assert len(words) >= 300
    for w in words:
        assert w.isalpha() and len(w) >= 4, w
        assert w not in NATO and w not in NUMBER_WORDS, w


def test_valid_number_rules():
    assert valid_number("4821")
    assert not valid_number("0821")      # leading zero
    assert not valid_number("1112")      # digit 3 times
    assert not valid_number("1234")      # ascending run
    assert not valid_number("9873")      # descending run
    assert not valid_number("5123")      # run of 3 inside
    assert valid_number("1357")          # step 2 is fine
    assert valid_number("4471")          # a double is fine
    assert all(valid_number(n) for n in ALL_NUMBERS)


def test_pools_disjoint_and_deterministic():
    p1, p2 = make_pools(seed=3), make_pools(seed=3)
    assert p1 == p2
    tw = {w for p in p1["train"]["word"] for w in p.items}
    ew = {w for p in p1["eval"]["word"] for w in p.items}
    tn = {n for p in p1["train"]["number"] for n in p.items}
    en = {n for p in p1["eval"]["number"] for n in p.items}
    assert not tw & ew and not tn & en
    for split in p1:
        for t in ("word", "number"):
            ids = [p.id for p in p1[split][t]]
            assert len(ids) == len(set(ids))
            assert all(p.items[0] != p.items[1] for p in p1[split][t])
