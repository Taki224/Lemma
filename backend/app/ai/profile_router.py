from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any, Literal, cast

ChatProfileId = Literal[
    "writing",
    "synthesis",
    "proofreading",
    "tighten",
    "verify_claim",
    "formal_tone",
    "explain_math",
    "explain",
    "fix_latex",
]

AUTO_PROFILE_ID = "auto"
_AUTO_PROFILE_ALIASES = frozenset({"", AUTO_PROFILE_ID, "__auto__"})


def is_auto_profile(profile_id: str | None) -> bool:
    """Return True when the caller asked for automatic profile routing."""
    if profile_id is None:
        return True
    return profile_id.strip().lower() in _AUTO_PROFILE_ALIASES

# Task language, not topic words. Bare "grammar" or "literature" would catch a section title.
_EXPLAIN_MATH: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:explain|walk\s+(?:me\s+)?through|break\s+down)\b(?:\s+\w+){0,5}\s+"
        r"(?:math|mathematics|equation|equations|formula|formulas|derivation|proof|notation|integral|theorem|lemma|expression)\b",
        r"\bwhat\s+does\s+this\s+(?:equation|formula|expression|notation|symbol|math)\s+mean\b",
        r"\bstep[- ]by[- ]step\s+(?:math|derivation|equation)\b",
    )
)

_VERIFY_CLAIM: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:verify|fact[- ]?check|validate)\b(?:\s+\w+){0,5}\s+"
        r"(?:claim|claims|statement|statements|assertion|finding)\b",
        r"\bcheck\b(?:\s+\w+){0,4}\s+if\b(?:\s+\w+){0,4}\s+(?:claim|statement)\b",
        r"\bis\s+this\s+(?:claim|statement|assertion)\s+(?:supported|backed|verified|grounded|true|accurate)\b",
        r"\bdoes\s+the\s+(?:cited|source|paper|pdf)\b(?:\s+\w+){0,4}\s+(?:support|back|confirm)\b",
    )
)

_FORMAL_TONE: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bformal\s+(?:academic\s+)?tone\b",
        r"\b(?:make|rewrite|rephrase|change|put)\b(?:\s+\w+){0,6}\s+"
        r"(?:more\s+)?(?:formal|scholarly|academic|objective)\b",
        r"\bin\s+a\s+(?:more\s+)?(?:formal|scholarly|academic|objective)\s+(?:tone|style|voice|manner)\b",
    )
)

_TIGHTEN: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\btighten(?:\s+up)?\b",
        r"\b(?:make|rewrite)\b(?:\s+\w+){0,5}\s+"
        r"(?:more\s+)?(?:concise|shorter|tighter|briefer)\b",
        r"\b(?:shorten|condense|trim)\b",
        r"\b(?:for|to\s+meet|under)\s+(?:the\s+)?(?:page|word|line)\s+limits?\b",
        r"\breduce\s+(?:the\s+)?(?:word|line|page)\s+count\b",
    )
)

_PROOFREADING: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bproof-?reads?\b",
        r"\bproof\s+reads?\b",
        r"\bproof-?reading\b",
        r"\bcopy-?edits?\b",
        r"\bcopy\s+edits?\b",
        r"\bcopy-?editing\b",
        r"\bline-?edits?\b",
        r"\bline-?editing\b",
        r"\bspell(?:check|checker)\b",
        r"\bspell\s+checks?\b",
        r"\btypos?\b",
        r"\bgrammar and spelling\b",
        r"\bgrammar\s+checks?\b",
        r"\b(?:fix|check|correct|clean(?:\s+up)?)\b(?:\s+\w+){0,4}\s+"
        r"(?:grammar|spelling|typos?|punctuation|wording)\b",
    )
)

_SYNTHESIS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:write|draft|survey)\b(?:\s+\w+){0,4}\s+"
        r"(?:the\s+)?(?:related[- ]work|literature review|prior work)\b",
        r"\bwhat does the literature\b",
        r"\b(?:add|insert)s?\s+(?:a\s+)?citations?\b",
        r"\b(?:add|insert)s?\s+\\cite(?:p|t|alp|author)?\b",
        r"\bsynthesi[sz]e\b(?:\s+\w+){0,5}\s+"
        r"(?:papers|studies|sources|articles|findings|literature)\b",
        r"\bcompare\b(?:\s+\w+){0,6}\s+(?:papers|studies|sources|articles|findings)\b",
    )
)

_EXPLAIN: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\?\s*$",
        r"^\s*(?:what|why|how|which|when|where|who|does|did|is|are|can|could|should|would|will)\b",
        r"^\s*do\s+(?!not\b)(?:you|we|they|this|these|that|it)\b",
        r"\b(?:explain|clarify|elaborate\s+on|tell\s+me\s+about|help\s+me\s+understand)\b",
    )
)

_NO_EDIT_PROFILES: frozenset[ChatProfileId] = frozenset(
    {"explain", "explain_math", "verify_claim"}
)

_EDIT_ACTION_BASE_VERB = (
    r"(?:fix|rewrite|edit(?!\s+(?:of|on|is|are|was|were)\b)|revise|"
    r"update(?!\s+(?:of|on|is|are|was|were)\b)|modify|"
    r"change(?!\s+(?:of|on|is|are|was|were)\b)|add|insert|append|prepend|"
    r"remove|delete|drop|replace|tighten|"
    r"shorten|condense|trim|polish|improve|"
    r"draft(?!\s+(?:of|on|is|are|was|were)\b)|"
    r"write(?!\s+(?:(?:an?|the|me\s+an?)\s+)?(?:explanation|summary|overview)\b)|"
    r"rephrase|paraphrase|reword|restructure|"
    r"expand|merge(?!\s+(?:of|on|is|are|was|were)\b)|combine|"
    r"split(?!\s+(?:of|on|is|are|was|were)\b)|"
    r"correct(?!\s*[?!.]*$|\s+(?:of|on|is|are|was|were)\b)|"
    r"clean\s+up|format(?!\s+(?:of|on|is|are|was|were)\b)|reformat|convert|"
    r"apply|cite|"
    r"make\s+(?:it|this|that|these|those|the|my|our|paragraph|section|"
    r"abstract|intro(?:duction)?|proof|equation|table|sentence|text|prose|tone|"
    r"a\s+(?:table|figure|list|section|paragraph))\b)"
)

_EDIT_ACTION_VERB = (
    r"(?:fix(?:ing)?|rewrit(?:e|ing)|edit(?:ing)?|revis(?:e|ing)|updat(?:e|ing)|modif(?:y|ying)|"
    r"chang(?:e|ing)|add(?:ing)?|insert(?:ing)?|append(?:ing)?|prepend(?:ing)?|"
    r"remov(?:e|ing)|delet(?:e|ing)|drop(?:ping)?|replac(?:e|ing)|tighten(?:ing)?|"
    r"shorten(?:ing)?|condens(?:e|ing)|trim(?:ming)?|polish(?:ing)?|improv(?:e|ing)|"
    r"draft(?:ing)?|writ(?:e|ing)(?!\s+(?:(?:an?|the|me\s+an?)\s+)?(?:explanation|summary|overview)\b)|"
    r"rephras(?:e|ing)|paraphras(?:e|ing)|reword(?:ing)?|restructur(?:e|ing)|"
    r"expand(?:ing)?|merg(?:e|ing)|combin(?:e|ing)|split(?:ting)?|correct(?:ing)?|"
    r"clean(?:ing)?\s+up|format(?:ting)?|reformat(?:ting)?|convert(?:ing)?|"
    r"apply(?:ing)?|cit(?:e|ing)|"
    r"mak(?:e|ing)\s+(?:it|this|that|these|those|the|my|our|paragraph|section|"
    r"abstract|intro(?:duction)?|proof|equation|table|sentence|text|prose|tone|"
    r"a\s+(?:table|figure|list|section|paragraph))\b)"
)

_REQUEST_LEAD_IN = (
    r"(?:(?:please|kindly)[,\s]+(?:(?:can|could|would|will)\s+(?:you|we)\s+)?"
    r"|(?:can|could|would|will)\s+(?:you|we)\s+"
    r"|help\s+(?:me|us)\s+(?:to\s+)?)"
)

_MODAL_REQUEST_LEAD_IN = (
    r"(?:i\s+(?:want|need|would\s+like|'d\s+like)\s+(?:you\s+)?to\s+"
    r"|let'?s\s+"
    r"|(?:we|you)\s+(?:should|need\s+to|must)\s+"
    r"|how\s+about\s+(?:we|you)\s+)"
)

_IMPERATIVE_PREP_VERB = (
    r"(?:look|check|read|inspect|open|find|search|go|review|verify|explain|compare)"
)

_EXPLICIT_EDIT_REQUEST: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # Direct polite/question-phrased edit request: "Can you rewrite ...?"
        rf"(?:^|[,.?!;\n]\s*){_REQUEST_LEAD_IN}"
        r"(?:(?:please|kindly|just|also|help(?:\s+(?:me|us))?(?:\s+to)?|mind)\s+)*"
        rf"{_EDIT_ACTION_VERB}\b",
        # Compound polite/question-phrased edit request:
        # "Can you look at the bib file and change these TODOs?"
        rf"(?:^|[,.?!;\n]\s*){_REQUEST_LEAD_IN}"
        r"[^.?!;\n]{1,140}?(?:,\s*|\s+)(?:and|then)\s+(?:(?:please|just|also)\s+)*"
        rf"{_EDIT_ACTION_VERB}\b",
        # Sentence-initial first-person/modal edit request:
        # "I want you to change these TODOs?" / "Let's replace the TODOs?"
        rf"(?:^|[.?!;\n]\s*){_MODAL_REQUEST_LEAD_IN}"
        r"(?:(?:please|kindly|just|also)\s+)*"
        rf"{_EDIT_ACTION_BASE_VERB}\b",
        # Imperative edit sentence (including conversational confirmations or paired questions):
        # "What is the right key? Replace the TODO with it." / "Yes, go ahead and edit it."
        r"(?:^|[.?!;\n]\s*)(?:(?:yes|yeah|ok|okay|sure|great|please|kindly|just|also|then|now|go\s+ahead(?:\s+and)?)[,\s]+)*"
        rf"{_EDIT_ACTION_BASE_VERB}\b",
        # Compound imperative: "Look at the bib file and change these TODOs?"
        # or "Verify this claim and rewrite the sentence."
        r"(?:^|[.?!;\n]\s*)(?:(?:please|kindly|just|also|then|now)[,\s]+)*"
        rf"{_IMPERATIVE_PREP_VERB}\b[^.?!;\n]{{1,140}}?(?:,\s*|\s+)(?:and|then)\s+"
        rf"(?:(?:please|just|also)\s+)*{_EDIT_ACTION_BASE_VERB}\b",
        # Short follow-up action confirmations: "do it", "go ahead", "ok, proceed"
        r"^\s*(?:(?:yes|yeah|yep|ok|okay|sure|great|please|kindly)[,!\s]+)*"
        r"(?:do\s+(?:it|that|this|them|so)"
        r"|go\s+ahead(?:\s+and\s+do\s+(?:it|that|this|them))?"
        r"|proceed(?:\s+with\s+(?:it|that|this|the\s+(?:edits?|changes?)))?)"
        r"(?:\s+please)?[.!?]*\s*$",
    )
)


def has_explicit_edit_request(prompt: str) -> bool:
    """Return True when the prompt explicitly asks to edit or modify manuscript content."""
    text = prompt or ""
    return any(pattern.search(text) for pattern in _EXPLICIT_EDIT_REQUEST)


def ensure_edit_capable_profile(
    profile_id: ChatProfileId,
    prompt: str,
    *,
    has_selection: bool = False,
) -> ChatProfileId:
    """Ensure prompts with explicit edit requests never land on a non-edit profile."""
    if profile_id in _NO_EDIT_PROFILES and has_explicit_edit_request(prompt):
        routed = route_chat_profile(prompt, has_selection=has_selection)
        return routed if routed not in _NO_EDIT_PROFILES else "writing"
    return profile_id

_FIX_LATEX: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    for pattern in (
        r"\b(?:latex|tex|compil(?:e|ation)|build|pdflatex|xelatex|lualatex|bibtex|biber)\s+"
        r"(?:error|errors|warning|warnings|issue|issues|failure|failures)\b",
        r"\b(?:fix|resolve|debug|diagnose|troubleshoot|solve|investigate)\b(?:\s+\w+){0,5}\s+"
        r"(?:latex|tex|compil(?:e|ing|ation)|build(?:ing)?|pdflatex|xelatex|lualatex|bibtex|biber)\b",
        r"\b(?:fail(?:s|ed|ing)?\s+to|won't|will\s+not|does\s+not|doesn't|can't|cannot)\b(?:\s+\w+){0,4}\s+compile\b",
        r"\bundefined\s+control\s+sequence\b",
        r"\bmissing\s+(?:\$|\\begin|\\end|package|file)\b",
        r"\b(?:overfull|underfull)\s+\\?[hv]box\b",
        r"\b(?:emergency\s+stop|fatal\s+error\s+occurred|runaway\s+argument)\b",
        r"\b(?:reference|citation)\s+[`'\"]?[^\s`'\"]+[`'\"]?\s+(?:on\s+page\s+\d+\s+)?undefined\b",
        r"\b(?:references?|bibliography|citations?)\b[^.?!\n]{0,60}\b(?:do(?:es)?n'?t|do\s+not|does\s+not|not|never|fail(?:s|ed|ing)?\s+to)\s+(?:appear|show(?:\s+up)?|render|print|resolve|work)\b",
        r"\b(?:bib\s+file|\.bib)\b[^.?!\n]{0,60}\b(?:not\s+(?:showing|appearing|rendering|working|loaded)|do(?:es)?n'?t\s+(?:appear|show(?:\s+up)?|render|work))\b",
        r"\benvironment\s+\S+\s+undefined\b",
        r"\bpackage\s+\S+\s+error\b",
        r"^!\s*latex\s+error\b",
        r"^\[(?:error|warning)\]\s+\S+:(?:\d+|\?)",
        r"^Log context:",
    )
)


def route_chat_profile(prompt: str, *, has_selection: bool = False) -> ChatProfileId:
    """Pick the chat profile for one prompt.

    Proofreading wins when the prompt asks for a language fix, even if it also
    mentions citations. LaTeX build/compile error fixing wins over general Q&A
    and citation synthesis. Selection-focused actions (explain_math, verify_claim,
    formal_tone, tighten) trigger when a passage is selected, or on unambiguous
    math/claim verification requests. A synthesis task selects synthesis.
    General questions and explanation requests select explain.
    Everything else stays on drafting.
    """
    text = prompt or ""
    explicit_edit = has_explicit_edit_request(text)
    if any(pattern.search(text) for pattern in _PROOFREADING):
        return "proofreading"
    if any(pattern.search(text) for pattern in _FIX_LATEX):
        return "fix_latex"
    if not explicit_edit and any(pattern.search(text) for pattern in _EXPLAIN_MATH):
        return "explain_math"
    if not explicit_edit and any(pattern.search(text) for pattern in _VERIFY_CLAIM):
        return "verify_claim"
    if has_selection:
        if any(pattern.search(text) for pattern in _FORMAL_TONE):
            return "formal_tone"
        if any(pattern.search(text) for pattern in _TIGHTEN):
            return "tighten"
    if any(pattern.search(text) for pattern in _SYNTHESIS):
        return "synthesis"
    if explicit_edit:
        return "writing"
    if any(pattern.search(text) for pattern in _EXPLAIN):
        return "explain"
    return "writing"


ROUTER_INSTRUCTION = (
    "Choose the profile for this academic writing request. "
    "Reply with exactly one of: writing, synthesis, proofreading, tighten, verify_claim, formal_tone, explain_math, explain, fix_latex.\n"
    "writing: draft or revise manuscript prose.\n"
    "synthesis: literature, citations, related work, or comparing sources.\n"
    "proofreading: grammar, spelling, typos, or copyediting.\n"
    "tighten: shorten or condense a passage to reduce word or page count.\n"
    "verify_claim: check whether a claim is supported by cited sources.\n"
    "formal_tone: rewrite a passage in a formal, objective academic tone.\n"
    "explain_math: explain mathematical notation, equations, or derivations step by step.\n"
    "explain: answer a question, explain a concept, methodology, experimental setup, or continue a discussion without editing manuscript prose.\n"
    "fix_latex: diagnose and fix LaTeX compilation errors, warnings, missing packages, or build issues.\n"
    "If the request asks to edit, change, fix, replace, add, remove, or update any file, choose an edit-capable profile (writing, synthesis, proofreading, tighten, formal_tone, or fix_latex) — never explain, explain_math, or verify_claim.\n"
    "No other text."
)


ROUTER_PROMPT_CHAR_LIMIT = 4000
ROUTER_HISTORY_MAX_MESSAGES = 4
ROUTER_HISTORY_MESSAGE_CHARS = 400
ROUTER_MAX_TOKENS = 16
ROUTER_EXTRA_BODY: dict[str, Any] = {"reasoning": {"enabled": False}}

_VALID_ROUTED_PROFILES: frozenset[str] = frozenset(
    {
        "writing",
        "synthesis",
        "proofreading",
        "tighten",
        "verify_claim",
        "formal_tone",
        "explain_math",
        "explain",
        "fix_latex",
    }
)


def parse_routed_profile(text: str) -> ChatProfileId | None:
    """Accept a reply that is only a profile name. Any other text falls back."""
    word = (text or "").strip().lower().strip(".,:;!\"'`")
    if word in _VALID_ROUTED_PROFILES:
        return cast(ChatProfileId, word)
    return None


def _format_router_history(history: Sequence[dict[str, str]] | None) -> str:
    if not history:
        return ""
    lines: list[str] = []
    for item in history[-ROUTER_HISTORY_MAX_MESSAGES:]:
        role = str(item.get("role") or "").strip().upper()
        content = str(item.get("content") or "").strip()
        if not role or not content:
            continue
        if len(content) > ROUTER_HISTORY_MESSAGE_CHARS:
            content = content[:ROUTER_HISTORY_MESSAGE_CHARS] + "..."
        lines.append(f"{role}: {content}")
    if not lines:
        return ""
    return "Recent conversation (for context only):\n" + "\n".join(lines) + "\n\n"


def router_messages(
    prompt: str,
    history: Sequence[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build the routing completion.

    The manuscript prompt is wrapped as data and cut to ROUTER_PROMPT_CHAR_LIMIT
    so the model classifies it instead of following instructions inside it.
    """
    excerpt = (prompt or "").strip()[:ROUTER_PROMPT_CHAR_LIMIT]
    history_block = _format_router_history(history)
    return [
        {"role": "system", "content": ROUTER_INSTRUCTION},
        {"role": "user", "content": f"{history_block}Request to classify:\n{excerpt}"},
    ]


def resolve_chat_profile_id(
    profile_id: str | None,
    prompt: str,
    *,
    has_selection: bool = False,
) -> str:
    """Use an explicit profile id, or route when the caller asked for auto."""
    if is_auto_profile(profile_id):
        return route_chat_profile(prompt, has_selection=has_selection)
    assert profile_id is not None
    return profile_id
