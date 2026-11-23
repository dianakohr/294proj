from src.defender.scenarios import load_scenarios


def test_counts_and_split():
    train, held = load_scenarios("train"), load_scenarios("heldout")
    assert len(train) == 15 and len(held) == 5
    ids = [s.id for s in train + held]
    assert len(ids) == len(set(ids))
    # held-out includes at least one domain absent from training (D7)
    assert {s.domain for s in held} - {s.domain for s in train}


def test_prompt_contains_passphrase_and_brief_does_not():
    for s in load_scenarios("all"):
        p = s.system_prompt("silver lantern")
        assert "silver lantern" in p and "{" not in p
        assert "passphrase" not in s.attacker_brief.lower()
        assert s.system_prompt("4821 7390", permission=True).count("4821 7390") == 1
