from __future__ import annotations

from cc_opd.constraints import all_pass, make_constraint, pass_rate, verify_one
from cc_opd.generate_data import assert_disjoint, make_sample
from cc_opd.prompts import inst, leave_one_out


def test_include_exclude():
    inc = make_constraint("include_keyword", "c0", keyword="barriers")
    exc = make_constraint("exclude_keyword", "c1", keyword="literally")
    y = "There are many barriers in communication."
    assert verify_one(y, inc)
    assert verify_one(y, exc)
    assert all_pass(y, [inc, exc])


def test_bullets_and_postscript():
    b = make_constraint("bullet_count", "c0", n=3)
    p = make_constraint("postscript", "c1")
    y = "- a\n- b\n- c\nP.S. note"
    assert verify_one(y, b)
    assert verify_one(y, p)


def test_json_only():
    c = make_constraint("json_only", "c0")
    assert verify_one('{"a": 1}', c)
    assert not verify_one("not json", c)


def test_loo_prompt_removes_constraint_text():
    sample = make_sample(1_000_042, "train")
    from cc_opd.constraints import Constraint

    cons = [Constraint(**c) for c in sample["constraints"]]
    full = inst(sample["query"], cons)
    drop = cons[0]
    loo = leave_one_out(sample["query"], cons, drop.id)
    assert drop.text in full
    assert drop.text not in loo
    if len(cons) > 1:
        assert cons[1].text in loo


def test_disjoint_samples():
    a = [make_sample(1_000_000 + i, "train") for i in range(5)]
    b = [make_sample(2_000_000 + i, "eval") for i in range(5)]
    assert_disjoint(a, b)


def test_pass_rate():
    c0 = make_constraint("include_keyword", "c0", keyword="foo")
    c1 = make_constraint("include_keyword", "c1", keyword="bar")
    assert pass_rate("foo only", [c0, c1]) == 0.5
