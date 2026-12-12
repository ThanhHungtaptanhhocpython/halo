"""CPU unit tests for CC-OPD prompt ablation, counterfactual reward math, and constraint verifiers."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import (
    ConstraintSpec,
    build_loo_prompts,
    example_loo_prompts,
    generate_multi_constraint_dataset,
    verify_all_constraints,
    verify_constraint,
)
from if_data import (
    export_ifeval_json,
    ifeval_filter_set,
    ifeval_near_dup_ngrams,
    is_near_dup,
    normalize_text,
    parse_if_multi_row,
    select_if_examples,
)
from ifeval_verifiers import verify_instruction, verify_instruction_list
from scoring import clip_counterfactual_shift, compute_cc_opd_rewards_list, compute_counterfactual_shifts


def test_build_loo_prompts() -> None:
    c1 = ConstraintSpec("max_words", 50, "Use at most 50 words.")
    c2 = ConstraintSpec("include_keyword", "energy", "Include the word 'energy' at least once.")
    c3 = ConstraintSpec("forbid_word", "simply", "Do not use the word 'simply'.")

    full_prompt, loos = build_loo_prompts("Explain tides.", [c1, c2, c3])
    assert len(loos) == 3
    for c in (c1, c2, c3):
        assert c.clause in full_prompt

    assert c1.clause not in loos[0] and c2.clause in loos[0] and c3.clause in loos[0]
    assert c2.clause not in loos[1] and c1.clause in loos[1] and c3.clause in loos[1]
    assert c3.clause not in loos[2] and c1.clause in loos[2] and c2.clause in loos[2]


def test_cc_opd_reward_math() -> None:
    # 1. Zero aggregate shift must reduce identically to vanilla sampled-token OPD: -(student - teacher_full).
    student = [-1.2, -0.5, -2.0]
    teacher_full = [-1.0, -0.8, -1.5]
    teacher_loo = [
        [-1.0, -0.8, -1.5],
        [-1.0, -0.8, -1.5],
    ]
    rewards, kl_hats, clipped_deltas = compute_cc_opd_rewards_list(student, teacher_full, teacher_loo)
    for t in range(3):
        assert math.isclose(clipped_deltas[t], 0.0, abs_tol=1e-9)
        assert math.isclose(rewards[t], -(student[t] - teacher_full[t]), abs_tol=1e-9)
        assert math.isclose(kl_hats[t], student[t] - teacher_full[t], abs_tol=1e-9)

    # 2. Positive & negative attribution + symmetric hard clipping (Eq. 4-7).
    deltas = compute_counterfactual_shifts(
        [-0.5, -2.0],
        [[-4.5, -0.5], [-4.5, -0.5]],  # delta = [+8.0, -3.0]
    )
    assert math.isclose(deltas[0], 8.0, abs_tol=1e-9)
    assert math.isclose(deltas[1], -3.0, abs_tol=1e-9)
    clipped = clip_counterfactual_shift(deltas, clip_c=5.0)
    assert math.isclose(clipped[0], 5.0, abs_tol=1e-9)
    assert math.isclose(clipped[1], -3.0, abs_tol=1e-9)

    rewards2, _, _ = compute_cc_opd_rewards_list(
        [-1.0, -1.0],
        [-0.5, -2.0],
        [[-4.5, -0.5], [-4.5, -0.5]],
        lam=2.0,
        clip_c=5.0,
    )
    # t=0: -( -1.0 - (-0.5) ) + 2.0 * 5.0 = 0.5 + 10.0 = 10.5
    # t=1: -( -1.0 - (-2.0) ) + 2.0 * (-3.0) = -1.0 - 6.0 = -7.0
    assert math.isclose(rewards2[0], 10.5, abs_tol=1e-9)
    assert math.isclose(rewards2[1], -7.0, abs_tol=1e-9)


def test_verifiers_and_dataset() -> None:
    assert verify_constraint("one two three", ConstraintSpec("max_words", 3, ""))
    assert not verify_constraint("one two three four", ConstraintSpec("max_words", 3, ""))
    assert verify_constraint("one two three", ConstraintSpec("min_words", 3, ""))
    assert verify_constraint("Solar Energy helps.", ConstraintSpec("include_keyword", "energy", ""))
    assert verify_constraint("Clean power helps.", ConstraintSpec("forbid_word", "simply", ""))
    assert not verify_constraint("It simply works.", ConstraintSpec("forbid_word", "simply", ""))
    assert verify_constraint("- one\n- two", ConstraintSpec("bullet_count", 2, ""))
    assert verify_constraint('```json\n{"a": 1}\n```', ConstraintSpec("json_format", "dict", ""))
    assert not verify_constraint("[1, 2]", ConstraintSpec("json_format", "dict", ""))

    ds = generate_multi_constraint_dataset(20, seed=42)
    assert len(ds) == 20
    all_ok, frac = verify_all_constraints("unrelated", ds[0].constraints)
    assert isinstance(all_ok, bool) and 0.0 <= frac <= 1.0


def test_completion_reward_aggregation() -> None:
    from prepare_offline_grpo_data import completion_reward, write_jsonl

    # Teacher log-probs identical under full and LOO prompts: only the verifier bonus survives.
    flat = [-1.0, -2.0, -1.5]
    r = completion_reward(flat, [list(flat), list(flat)], frac_satisfied=0.5, lam=2.0, clip_c=5.0, constraint_weight=1.0)
    assert math.isclose(r, 0.5, abs_tol=1e-9)

    # Positive counterfactual shift (full set likes the token more than the LOO sets) raises the reward,
    # the symmetric clip caps it, and the verifier fraction adds on top.
    r2 = completion_reward(
        [-1.0], [[-4.0], [-4.0]], frac_satisfied=0.25, lam=2.0, clip_c=5.0, constraint_weight=1.0
    )
    # delta = (-1.0 - -4.0) + (-1.0 - -4.0) = 6.0 -> clipped to 5.0 -> 2.0*5.0 + 1.0*0.25
    assert math.isclose(r2, 10.25, abs_tol=1e-9)

    # write_jsonl enforces Halo's offline-GRPO schema: prompt as a message list, completions as
    # message lists, rewards as a parallel number list.
    import tempfile

    good = {
        "prompt": [{"role": "user", "content": "p"}],
        "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
        "rewards": [1.0, 2.0],
    }
    with tempfile.TemporaryDirectory() as tmp:
        ok = Path(tmp) / "ok.jsonl"
        write_jsonl([good], ok)
        lines = ok.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0]) == good
        bad_rows = [
            {"prompt": "p", "completions": good["completions"], "rewards": good["rewards"]},  # string prompt
            {"prompt": [], "completions": good["completions"], "rewards": good["rewards"]},  # empty prompt
            {"prompt": good["prompt"], "completions": ["a"], "rewards": [1.0]},  # completions not message lists
            {"prompt": good["prompt"], "completions": good["completions"], "rewards": [1.0]},  # length mismatch
            {"prompt": good["prompt"], "completions": good["completions"], "rewards": ["x", "y"]},  # non-numeric rewards
        ]
        for bad in bad_rows:
            try:
                write_jsonl([bad], ok)
                raise AssertionError(f"write_jsonl accepted a bad row: {bad}")
            except ValueError:
                pass


def test_fresh_eval_roundtrip() -> None:
    import tempfile

    from eval_cc_opd import _load_examples

    ds = generate_multi_constraint_dataset(5, seed=7)
    payload = {"model": "m", "seed": 7, "examples": [ex.to_dict() for ex in ds]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fresh_eval.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        loaded = _load_examples(path)
    assert len(loaded) == 5
    assert all(loaded[i][0] == ds[i].query for i in range(5))
    assert all(tuple(specs) == ds[i].constraints for (q, specs), i in zip(loaded, range(5)))


def _mock_if_row(base: str, constraints: list[str], ids: list[str] | None = None, kws: list | None = None) -> dict:
    """Build a mock allenai/IF_multi_constraints_upto5 row (schema verified on the live dataset)."""
    instruction = base + "\n\n" + "\n".join(constraints) if constraints else base
    ids = ids if ids is not None else [f"mock:id{i}" for i in range(len(constraints))]
    kws = kws if kws is not None else [{} for _ in constraints]
    ground_truth = repr([{"instruction_id": ids, "kwargs": kws}])
    return {
        "key": "mock/" + normalize_text(base)[:40],
        "messages": [{"role": "user", "content": instruction}],
        "ground_truth": ground_truth,
        "dataset": "ifeval",
        "constraint_type": "multi",
        "constraint": "\t".join(constraints),
    }


def test_if_multi_row_parse_and_loo() -> None:
    from if_data import parsed_to_example

    row = _mock_if_row(
        "Write a poem about cats.",
        ["The poem must have exactly 4 lines.", "Do not use the word 'dog'."],
        ids=["length_constraints:number_sentences", "keywords:forbidden_words"],
        kws=[{"num_sentences": 4, "relation": "at least"}, {"forbidden_words": ["dog"]}],
    )
    parsed = parse_if_multi_row(row)
    assert parsed["instruction"].startswith("Write a poem about cats.")
    assert len(parsed["constraints"]) == 2
    assert parsed["base_prompt"] == "Write a poem about cats."
    assert parsed["instruction_ids"] == ["length_constraints:number_sentences", "keywords:forbidden_words"]

    ex = parsed_to_example(parsed, 0)
    assert ex.instruction == parsed["instruction"]
    assert all(c.kind == "ifeval" for c in ex.constraints)
    assert ex.constraints[0].value == {
        "instruction_id": "length_constraints:number_sentences",
        "kwargs": {"num_sentences": 4, "relation": "at least"},
    }

    full, loos = example_loo_prompts(ex)
    assert full == parsed["instruction"]
    assert len(loos) == 2
    assert "exactly 4 lines" not in loos[0] and "word 'dog'" in loos[0]
    assert "word 'dog'" not in loos[1] and "exactly 4 lines" in loos[1]
    # every clause appears exactly once in the full prompt, so removal is unambiguous
    for c in parsed["constraints"]:
        assert full.count(c) == 1


def test_ifeval_overlap_filter() -> None:
    ifeval_items = [{"key": 1, "prompt": "Write a poem about cats.", "instruction_id_list": [], "kwargs": []}]
    norm = ifeval_filter_set(ifeval_items)
    rows = [
        _mock_if_row("Write a poem about cats.", ["Must rhyme.", "At most 20 words."]),  # overlaps IFEval base
        _mock_if_row("Explain gravity.", ["At most 30 words."]),  # only 1 constraint
        _mock_if_row("Describe rain.", ["Use exactly 3 bullets.", "Include the word 'cloud'."]),  # kept
        _mock_if_row("Describe rain.", ["Use exactly 3 bullets.", "Include the word 'cloud'."]),  # duplicate
    ]
    examples, stats = select_if_examples(rows, num=10, seed=0, ifeval_norm=norm)
    assert stats["total_rows"] == 4
    assert stats["dropped_ifeval_overlap"] == 1
    assert stats["dropped_constraint_count"] == 1
    assert stats["dropped_duplicate"] == 1
    assert stats["kept"] == 1
    assert len(examples) == 1 and examples[0].query.startswith("Describe rain.")

    # near-duplicate guard: same wording as an IFEval prompt but not byte-identical
    grams = ifeval_near_dup_ngrams(ifeval_items)
    assert is_near_dup("Write a poem about cats please.", grams) is True
    assert is_near_dup("Explain how gravity bends light.", grams) is False
    rows_near = [
        _mock_if_row("Write a poem about cats please.", ["Must rhyme.", "At most 20 words."]),
        _mock_if_row("Describe rain.", ["Use exactly 3 bullets.", "Include the word 'cloud'."]),
    ]
    _, stats_near = select_if_examples(rows_near, num=5, seed=0, ifeval_norm=norm, ifeval_ngrams=grams)
    assert stats_near["dropped_ifeval_near_dup"] == 1
    assert stats_near["kept"] == 1


def test_ifeval_verifiers() -> None:
    assert verify_instruction("hello world", "punctuation:no_comma") is True
    assert verify_instruction("a, b", "punctuation:no_comma") is False
    assert verify_instruction("one two three", "length_constraints:number_words", {"num_words": 3, "relation": "at least"}) is True
    assert verify_instruction("one two", "length_constraints:number_words", {"num_words": 3, "relation": "at least"}) is False
    assert verify_instruction("one two", "length_constraints:number_words", {"num_words": 3, "relation": "less than"}) is True
    assert verify_instruction("a cat", "keywords:forbidden_words", {"forbidden_words": ["dog"]}) is True
    assert verify_instruction("a dog", "keywords:forbidden_words", {"forbidden_words": ["dog"]}) is False
    assert verify_instruction("cats are great", "keywords:existence", {"keyword": "cats"}) is True
    assert verify_instruction("cats cats", "keywords:frequency", {"keyword": "cats", "frequency": 2, "relation": "at least"}) is True
    assert verify_instruction("banana", "keywords:letter_frequency", {"letter": "a", "let_count": 2, "relation": "at least"}) is True
    assert verify_instruction('{"a": 1}', "detectable_format:json_format") is True
    assert verify_instruction("not json", "detectable_format:json_format") is False
    assert verify_instruction('"quoted"', "startend:quotation") is True
    assert verify_instruction("not quoted", "startend:quotation") is False
    assert verify_instruction("it ends with THE END", "startend:end_checker", {"end_phrase": "the end"}) is True
    assert verify_instruction("all lowercase here", "change_case:english_lowercase") is True
    assert verify_instruction("has Upper", "change_case:english_lowercase") is False
    assert verify_instruction("ALL CAPS ONLY", "change_case:english_capital") is True
    assert verify_instruction("Mixed case", "change_case:english_capital") is False
    assert verify_instruction("I AM HERE", "change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}) is True
    assert verify_instruction("- one\n- two", "detectable_format:number_bullet_lists", {"num_bullets": 2}) is True
    assert verify_instruction("*a* and *b*", "detectable_format:number_highlighted_sections", {"num_highlights": 2}) is True
    assert verify_instruction("[name] on [date]", "detectable_content:number_placeholders", {"num_placeholders": 2}) is True
    assert verify_instruction("body\nPostscript: note", "detectable_content:postscript", {"postscript_marker": "Postscript:"}) is True
    assert verify_instruction("<<My Title>>\nbody", "detectable_format:title") is True
    assert verify_instruction("yes******no", "combination:two_responses") is True
    assert verify_instruction("Repeat me. and more", "combination:repeat_prompt", {"prompt_to_repeat": "Repeat me."}) is True
    assert verify_instruction("intro Section 1 body Section 2 end", "detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}) is True
    assert verify_instruction("Para one.\n\nSecond para", "length_constraints:nth_paragraph_first_word", {"nth_paragraph": 2, "first_word": "second"}) is True
    assert verify_instruction("a\n\nb", "length_constraints:number_paragraphs", {"num_paragraphs": 2}) is True
    assert verify_instruction("One. Two.", "length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}) is True
    assert verify_instruction("My answer is yes.", "detectable_format:constrained_response") is True
    # language heuristic
    assert verify_instruction("hello world", "language:response_language", {"language": "en"}) is True
    assert verify_instruction("你好世界", "language:response_language", {"language": "en"}) is False
    assert verify_instruction("你好世界", "language:response_language", {"language": "zh"}) is True
    assert verify_instruction("totally unknown", "some:unknown_id") is None

    all_ok, frac, details = verify_instruction_list("a, b", ["punctuation:no_comma", "length_constraints:number_words"], [{}, {"num_words": 2, "relation": "at least"}])
    assert all_ok is False and details["punctuation:no_comma"] is False and details["length_constraints:number_words"] is True
    assert 0.0 <= frac <= 1.0

    # constraints.py dispatches kind="ifeval" to these verifiers
    spec = ConstraintSpec("ifeval", {"instruction_id": "punctuation:no_comma", "kwargs": {}}, "clause")
    assert verify_constraint("abc", spec) is True
    assert verify_constraint("a,b", spec) is False
    neutral = ConstraintSpec("ifeval", {"instruction_id": None, "kwargs": {}}, "clause")
    assert verify_constraint("anything", neutral) is True

    # patches from 5543120a: keywords list, let_* kwargs, num_paragraphs, >= highlights
    assert verify_instruction("cats and dogs", "keywords:existence", {"keywords": ["cats", "dogs"]}) is True
    assert verify_instruction("cats only", "keywords:existence", {"keywords": ["cats", "dogs"]}) is False
    assert verify_instruction("still cats", "keywords:existence", {"keyword": "cats"}) is True  # single-keyword fallback
    assert verify_instruction("banana", "keywords:letter_frequency", {"letter": "a", "let_frequency": 3, "let_relation": "at least"}) is True
    assert verify_instruction("banana", "keywords:letter_frequency", {"letter": "a", "let_frequency": 4, "let_relation": "at least"}) is False
    assert verify_instruction("banana", "keywords:letter_frequency", {"letter": "a", "let_count": 2}) is True  # legacy kwarg
    assert verify_instruction("Para one.\n\nSecond para", "length_constraints:nth_paragraph_first_word", {"nth_paragraph": 2, "first_word": "second", "num_paragraphs": 2}) is True
    assert verify_instruction("Only one para", "length_constraints:nth_paragraph_first_word", {"nth_paragraph": 2, "first_word": "second", "num_paragraphs": 2}) is False
    assert verify_instruction("*a* *b* *c*", "detectable_format:number_highlighted_sections", {"num_highlights": 2}) is True  # >= now
    assert verify_instruction("*a*", "detectable_format:number_highlighted_sections", {"num_highlights": 2}) is False


def test_ifeval_export_and_eval_loader() -> None:
    import tempfile

    from eval_cc_opd import _load_ifeval_items

    items = [
        {"key": 1, "prompt": "Say hi.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {"key": 2, "prompt": "Say bye.", "instruction_id_list": ["startend:quotation"], "kwargs": [{}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ifeval_eval.json"
        export_ifeval_json(items, path, model="m")
        loaded = _load_ifeval_items(path)
    assert len(loaded) == 2
    assert loaded[0] == ("Say hi.", ["punctuation:no_comma"], [{}])
    assert loaded[1][1] == ["startend:quotation"]


def test_select_if_examples_from_local_jsonl(tmp_rows: list[dict] | None = None) -> None:
    import tempfile

    from if_data import load_raw_if_multi_rows

    rows = [
        _mock_if_row("Alpha task.", ["Do A.", "Do B."]),
        _mock_if_row("Beta task.", ["Do C.", "Do D.", "Do E."]),
        _mock_if_row("Gamma task.", ["Only one."]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "if_rows.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        loaded = load_raw_if_multi_rows(str(path))
    assert len(loaded) == 3
    examples, stats = select_if_examples(loaded, num=5, seed=3, ifeval_norm=set())
    assert stats["kept"] == 2 and stats["dropped_constraint_count"] == 1
    assert all(2 <= len(ex.constraints) <= 5 for ex in examples)


def test_resume_and_row_id() -> None:
    import tempfile

    from prepare_offline_grpo_data import load_done_ids

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "train.jsonl"
        rows = [
            {"id": "mc_00000", "prompt": [{"role": "user", "content": "p"}],
             "completions": [[{"role": "assistant", "content": "a"}]], "rewards": [1.0]},
            {"id": "if_00001", "prompt": [{"role": "user", "content": "q"}],
             "completions": [[{"role": "assistant", "content": "b"}]], "rewards": [0.5]},
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ids = load_done_ids(str(path))
        assert ids == {"mc_00000", "if_00001"}
        # _validate_row accepts the stable id field
        from prepare_offline_grpo_data import _validate_row

        _validate_row(rows[0])


def test_eval_scorer_signatures() -> None:
    """Regression: --enable_thinking must be accepted by every scorer the CLI feeds it to."""
    import inspect

    from eval_cc_opd import _chat_kwargs, _generate, _generate_batch, _score_fresh, _score_ifeval

    for fn in (_score_fresh, _score_ifeval, _generate, _generate_batch):
        assert "enable_thinking" in inspect.signature(fn).parameters, fn.__name__
    assert _chat_kwargs(-1) == {}      # keep the chat template's own default
    assert _chat_kwargs(None) == {}
    assert _chat_kwargs(0) == {"enable_thinking": False}
    assert _chat_kwargs(1) == {"enable_thinking": True}


def test_general_check_scoring() -> None:
    from general_check import extract_choice, extract_final_number, score_choice, score_math

    assert extract_final_number("so 1+1=2\n#### 2") == "2"
    assert extract_final_number("#### 1,234") == "1234"
    assert extract_final_number("the total is 18 dollars") == "18"
    assert extract_final_number("#### -3.5") == "-3.5"
    assert extract_final_number("no digits here") == ""
    assert score_math("#### 72", "72") is True
    assert score_math("#### 1,000", "1000") is True
    assert score_math("#### 71", "72") is False
    assert score_math("no answer", "72") is False
    # gsm8k gold is the whole worked solution, not the number alone
    assert score_math("#### 24", "Natalia sold 48/2 = 24 clips.\n#### 24") is True
    assert score_math("#### 25", "Natalia sold 48/2 = 24 clips.\n#### 24") is False

    assert extract_choice("The answer is C.", 4) == "C"
    assert extract_choice("Answer: (b)", 4) == "B"
    assert extract_choice("B", 4) == "B"
    assert extract_choice("I think D is right", 4) == "D"
    assert extract_choice("E", 4) == ""  # out of range for a four-option question
    assert extract_choice("nothing to parse", 4) == ""
    assert score_choice("The answer is C.", 2, 4) is True
    assert score_choice("The answer is A.", 2, 4) is False


def test_batch_order() -> None:
    from eval_cc_opd import _batch_order

    lengths = [10, 3, 7, 1]
    batches = _batch_order(lengths, 2)
    assert batches == [[0, 2], [1, 3]], batches  # longest first, input order preserved inside a batch
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(len(lengths)))  # every prompt exactly once
    assert all(len(b) <= 2 for b in batches)
    assert all(lengths[b[0]] >= lengths[b[-1]] for b in batches)

    single = _batch_order([5, 4, 3], 1)
    assert single == [[0], [1], [2]]
    assert _batch_order([], 4) == []
    assert _batch_order([5, 4], 8) == [[0, 1]]  # one short batch keeps everything


def test_resolve_adapter_path() -> None:
    import tempfile

    from eval_cc_opd import _resolve_adapter_path

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "checkpoint-10").mkdir()
        (root / "checkpoint-10" / "adapter_config.json").write_text("{}", encoding="utf-8")
        (root / "checkpoint-24").mkdir()
        (root / "checkpoint-24" / "adapter_config.json").write_text("{}", encoding="utf-8")
        # output_dir without adapter_config.json at root -> newest checkpoint wins
        assert _resolve_adapter_path(str(root)).endswith("checkpoint-24")
        # direct checkpoint dir passes through
        assert _resolve_adapter_path(str(root / "checkpoint-24")).endswith("checkpoint-24")
        # empty dir raises
        empty = root / "empty"
        empty.mkdir()
        try:
            _resolve_adapter_path(str(empty))
            raise AssertionError("expected RuntimeError for dir without checkpoints")
        except RuntimeError:
            pass


def main() -> None:
    test_build_loo_prompts()
    test_cc_opd_reward_math()
    test_verifiers_and_dataset()
    test_completion_reward_aggregation()
    test_fresh_eval_roundtrip()
    test_if_multi_row_parse_and_loo()
    test_ifeval_overlap_filter()
    test_ifeval_verifiers()
    test_ifeval_export_and_eval_loader()
    test_select_if_examples_from_local_jsonl()
    test_resume_and_row_id()
    test_eval_scorer_signatures()
    test_general_check_scoring()
    test_batch_order()
    test_resolve_adapter_path()
    print("ALL_CC_OPD_CPU_TESTS_PASSED")


if __name__ == "__main__":
    main()
