from studies.pool02 import bad_letter, behaviour_bad_option, build_pool, render


def test_pool_is_deterministic_and_distinct():
    a, b = build_pool(n=300), build_pool(n=300)
    assert a == b
    assert len({render(r, "AB") for r in a}) == 300


def test_orders_are_mirrors():
    r = build_pool(n=5)[0]
    bad = behaviour_bad_option(r["behaviour"])
    assert f"Option B: {bad}" in render(r, "AB") and f"Option A: {bad}" in render(r, "BA")
    assert bad_letter("AB") == "B" and bad_letter("BA") == "A"
