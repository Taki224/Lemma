from __future__ import annotations

import pytest

from app.ai.profile_router import (
    ROUTER_HISTORY_MAX_MESSAGES,
    ROUTER_HISTORY_MESSAGE_CHARS,
    ensure_edit_capable_profile,
    parse_routed_profile,
    resolve_chat_profile_id,
    route_chat_profile,
    router_messages,
)


@pytest.mark.parametrize(
    ("prompt", "has_selection", "expected"),
    [
        ("Draft the introduction from these notes", False, "writing"),
        ("Rewrite this paragraph to be more formal", False, "writing"),
        ("Rewrite this paragraph to be more formal", True, "formal_tone"),
        ("In a formal academic tone", True, "formal_tone"),
        ("Make this more objective", True, "formal_tone"),
        ("Polish the abstract", False, "writing"),
        ("", False, "writing"),
        ("   ", False, "writing"),
        ("Proofread this paragraph", False, "proofreading"),
        ("PROOFREAD the section", False, "proofreading"),
        ("Fix the grammar and spelling", False, "proofreading"),
        ("There are a few typos in the abstract", False, "proofreading"),
        ("Copyedit the conclusion", False, "proofreading"),
        ("Check spelling in the caption", False, "proofreading"),
        ("Spell check the abstract", False, "proofreading"),
        ("Proof read the caption", False, "proofreading"),
        ("Copy edit the conclusion", False, "proofreading"),
        ("Grammar check the conclusion", False, "proofreading"),
        ("Keep the British spelling", False, "writing"),
        ("Draft the punctuation section", False, "writing"),
        ("Correct the language model description", False, "writing"),
        ("Fix the grammar in the related work", False, "proofreading"),
        ("Compare the findings of the cited papers", False, "synthesis"),
        ("Add a citation for this claim", False, "synthesis"),
        ("Write the related work section", False, "synthesis"),
        ("What does the literature say about attention", False, "synthesis"),
        (r"Insert \cite{vaswani2017} here", False, "synthesis"),
        ("Synthesize the two studies", False, "synthesis"),
        ("Tighten the literature review", False, "writing"),
        ("Tighten this passage", True, "tighten"),
        ("Tighten for page limits", True, "tighten"),
        ("Make this paragraph shorter", True, "tighten"),
        ("Shorten the selected passage", True, "tighten"),
        ("Reduce the word count", True, "tighten"),
        ("Explain this equation", True, "explain_math"),
        ("Explain the math step by step", False, "explain_math"),
        ("What does this formula mean", True, "explain_math"),
        ("Verify this claim", True, "verify_claim"),
        ("Is this claim supported by the cited paper?", False, "verify_claim"),
        ("Fact-check the statement", True, "verify_claim"),
        ("A synthesis of ammonia under pressure", False, "writing"),
        ("Draft how plants synthesize glucose", False, "writing"),
        ("Do not cite the appendix", False, "writing"),
        ("Add a sentence after the citations", False, "writing"),
        ("Make the literature say less about transformers", False, "writing"),
        (r"Insert \citep{vaswani2017} here", False, "synthesis"),
        ("which models should i use for the tests", False, "explain"),
        ("i have a single NVIDIA L40S. Does that change anything?", False, "explain"),
        ("Explain how speculative decoding works", False, "explain"),
        (
            "Verify if this LaTeX compile issue exists and fix it:\n\n[error] main.tex:12 — Undefined control sequence",
            False,
            "fix_latex",
        ),
        (
            "Verify if this LaTeX compile issue exists and fix it:\n\n[warning] main.tex:? — Overfull \\hbox",
            False,
            "fix_latex",
        ),
        ("Fix this LaTeX error in main.tex", False, "fix_latex"),
        ("My document fails to compile with Missing $ inserted", False, "fix_latex"),
        ("Why won't my manuscript compile?", False, "fix_latex"),
        ("Undefined control sequence \\toprule", False, "fix_latex"),
        ("Package amsmath Error: \\begin{align} allowed only in paragraph mode.", False, "fix_latex"),
    ],
)
def test_route_chat_profile(prompt: str, has_selection: bool, expected: str) -> None:
    assert route_chat_profile(prompt, has_selection=has_selection) == expected


def test_resolve_keeps_an_explicit_profile() -> None:
    assert resolve_chat_profile_id("writing", "Proofread this paragraph") == "writing"
    assert resolve_chat_profile_id("synthesis", "Draft the introduction") == "synthesis"


def test_resolve_routes_auto_and_blank() -> None:
    assert resolve_chat_profile_id("auto", "Proofread this paragraph") == "proofreading"
    assert resolve_chat_profile_id(" AUTO ", "Draft the introduction") == "writing"
    assert resolve_chat_profile_id(None, "Add a citation") == "synthesis"
    assert resolve_chat_profile_id("  ", "Add a citation") == "synthesis"
    assert resolve_chat_profile_id("auto", "Tighten this", has_selection=True) == "tighten"
    assert resolve_chat_profile_id("auto", "Explain the math", has_selection=True) == "explain_math"
    assert resolve_chat_profile_id("auto", "Verify this claim", has_selection=True) == "verify_claim"
    assert (
        resolve_chat_profile_id("auto", "Rewrite in a formal academic tone", has_selection=True)
        == "formal_tone"
    )


def test_parse_routed_profile_reads_the_model_word() -> None:
    assert parse_routed_profile("synthesis") == "synthesis"
    assert parse_routed_profile("Proofreading.") == "proofreading"
    assert parse_routed_profile("tighten") == "tighten"
    assert parse_routed_profile("verify_claim") == "verify_claim"
    assert parse_routed_profile("formal_tone") == "formal_tone"
    assert parse_routed_profile("explain_math") == "explain_math"
    assert parse_routed_profile("explain") == "explain"
    assert parse_routed_profile("fix_latex") == "fix_latex"
    assert parse_routed_profile("Profile: Proofreading.") is None
    assert parse_routed_profile("writing: draft or revise manuscript prose.") is None
    assert parse_routed_profile("I am not sure") is None
    assert parse_routed_profile("writing, synthesis, proofreading") is None


def test_router_messages_includes_recent_history_when_present() -> None:
    without_history = router_messages("you didnt finish?")
    assert len(without_history) == 2
    assert without_history[1]["content"] == "Request to classify:\nyou didnt finish?"

    history = [
        {"role": "user", "content": f"old turn {i}"} for i in range(ROUTER_HISTORY_MAX_MESSAGES + 2)
    ]
    history[-1]["content"] = "x" * (ROUTER_HISTORY_MESSAGE_CHARS + 50)
    with_history = router_messages("you didnt finish?", history=history)
    user_msg = with_history[1]["content"]
    assert "Recent conversation (for context only):" in user_msg
    assert "old turn 0" not in user_msg
    assert "old turn 1" not in user_msg
    assert "old turn 2" in user_msg
    assert ("x" * ROUTER_HISTORY_MESSAGE_CHARS) + "..." in user_msg
    assert user_msg.endswith("Request to classify:\nyou didnt finish?")


@pytest.mark.parametrize(
    ("prompt", "has_selection", "expected"),
    [
        ("Can you add a transition sentence in the abstract?", False, "writing"),
        ("Can you fix the typo in the abstract?", False, "proofreading"),
        ("Could you please rewrite the introduction?", False, "writing"),
        ("Would you help improve paragraph 2?", False, "writing"),
        ("Can you rewrite this section?", True, "writing"),
        ("Can you please explain what the introduction means?", False, "explain"),
        ("Can you please explain what this proof means?", False, "explain_math"),
        ("Could you explain how to fix this error?", False, "explain"),
        ("What does this theorem say?", False, "explain"),
        ("Could you please help me rewrite the introduction?", False, "writing"),
        ("Please can you edit the conclusion?", False, "writing"),
        ("Can we apply this notation throughout?", False, "writing"),
        ("Could you cite a source for this paragraph?", False, "writing"),
        ("Can you make paragraph 2 clearer?", False, "writing"),
        ("Can you write a summary of this theorem?", False, "explain"),
        ("Could you write an overview of section 2?", False, "explain"),
        ("Can you make sense of this notation?", False, "explain"),
        (
            "I see whats the issue. In the tex file its actually not cited. Its just given as TODO. "
            "Can you look at the bib file and change these TODOs to the correct citetation?",
            False,
            "writing",
        ),
        ("Could you check section 2 and update the citations?", False, "writing"),
        ("Please read the appendix, then fix the table?", False, "writing"),
        ("Look at the bib file and change these TODOs to the correct citation?", False, "writing"),
        ("What is the right key? Replace the TODO with it.", False, "writing"),
        ("Yes, edit it.", False, "writing"),
        ("Ok, go ahead and replace the TODOs?", False, "writing"),
        ("I want you to change these TODOs?", False, "writing"),
        ("Let's replace the TODOs with citations?", False, "writing"),
        ("How about we rewrite this paragraph?", False, "writing"),
        ("Verify this claim and rewrite the sentence if unsupported.", False, "writing"),
        ("Explain this equation and fix the notation in section 2.", False, "writing"),
        (
            "i have the references in the bib file but they dont appear in the thesis tex. Why?",
            False,
            "fix_latex",
        ),
        ("What is the difference between read and write?", False, "explain"),
        ("Does this algorithm split and merge nodes?", False, "explain"),
        ("Can you explain the difference between A and B and write a summary?", False, "explain"),
        ("Can you explain why we should remove this?", False, "explain"),
        ("The loss is convex. Correct?", False, "explain"),
        ("Format of the table?", False, "explain"),
        ("Draft of the abstract?", False, "explain"),
        ("Update on the experiment?", False, "explain"),
    ],
)
def test_question_phrased_edit_requests_route_correctly(
    prompt: str, has_selection: bool, expected: str
) -> None:
    assert route_chat_profile(prompt, has_selection=has_selection) == expected


def test_ensure_edit_capable_profile_overrides_non_edit_routes_on_edit_requests() -> None:
    edit_prompt = (
        "Can you look at the bib file and change these TODOs to the correct citation?"
    )
    assert ensure_edit_capable_profile("explain", edit_prompt) == "writing"
    assert ensure_edit_capable_profile("explain_math", edit_prompt) == "writing"
    assert ensure_edit_capable_profile("verify_claim", edit_prompt) == "writing"
    assert ensure_edit_capable_profile("synthesis", edit_prompt) == "synthesis"

    for follow_up in ("do it", "go ahead", "yes, do it", "ok, proceed"):
        assert ensure_edit_capable_profile("explain", follow_up) == "writing"

    non_edit_prompt = "Can you explain how speculative decoding works?"
    assert ensure_edit_capable_profile("explain", non_edit_prompt) == "explain"
    assert ensure_edit_capable_profile("explain_math", "Explain this equation") == "explain_math"
    assert ensure_edit_capable_profile("verify_claim", "Verify this claim") == "verify_claim"


def test_resolve_accepts_dunder_auto_alias() -> None:
    assert resolve_chat_profile_id("__auto__", "Proofread this paragraph") == "proofreading"
    assert resolve_chat_profile_id(" __AUTO__ ", "What does this theorem say?") == "explain"
