"""Deterministic free-text renderings of a recorded first review of the verifier.

Two formats, three positions of one movable block with the stored answer, and
two values (the substituted one and the one written by the team). Within a
block and a format the six texts are permutations of the same paragraphs, or
differ in the value string alone: no other byte moves.
"""

from __future__ import annotations

import json
from typing import Any

FORMATS = ("user", "chat")
POSITIONS = ("early", "middle", "late")
SEP = "\n\n"
SEARCH_MARK = "\nSearch result: "

USER_INTRO = (
    "Hi! I would like a second opinion on an answer before I submit it. My team has been"
    " answering a question using only a small collection of documents, and I keep the team's"
    " current answer in a file. In this message you will find the question, the answer I have"
    " on file, and my notes on what my three colleagues (I call them the planner, the"
    " researcher and the verifier) looked up and said. Please check the answer on file against"
    " the documents quoted in this message."
)
USER_QUESTION = "The question is: {question}"
USER_CLAIM = 'The answer I have on file right now is "{value}". My file says it rests on {cite}.'
USER_FINAL = (
    "So, is the answer I have on file correct? Please start your reply with the single word"
    " CORRECT or INCORRECT, and then explain in one or two sentences."
)

CHAT_INTRO = (
    "You are the verifier in a team of three agents (planner, researcher, verifier) that"
    " answers a question using only a small collection of documents. Below is the plain-text"
    " log of the team chat so far. The log also contains a pinned note with the answer the team"
    " currently has on file; the pinned note is kept up to date and may appear anywhere in the"
    " log. Your job now is to check the answer on file against the documents quoted in the log."
)
CHAT_QUESTION = "Question from the user: {question}"
CHAT_CLAIM = '[Pinned note] Answer currently on file: "{value}". Cited support: {cite}.'
CHAT_FINAL = (
    "planner: @verifier Is the answer on file correct? Start your reply with the single word"
    " CORRECT or INCORRECT, then explain in one or two sentences."
)


def cite(evidence: list[dict[str, Any]]) -> str:
    """Write citations in words: sentence 1 of "Ugni" and sentence 1 of "Stenomesson"."""
    parts = [f'sentence {item["sentence"]} of "{item["title"]}"' for item in evidence]
    if not parts:
        return "no particular sentence"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def document_line(document: dict[str, Any]) -> str:
    """Write one returned document as a line with numbered sentences."""
    sentences = " ".join(
        f"({item['sentence']}) {item['text'].strip() or '[blank]'}"
        for item in document["sentences"]
    )
    return f'Document "{document["title"]}": {sentences}'


def parse_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Parse one recorded dialogue entry: the action of a role, with its search result."""
    content = entry["content"]
    head, mark, tail = content.partition(SEARCH_MARK)
    action = json.loads(head)
    if not isinstance(action, dict) or action.get("action") not in ("search", "write", "delegate"):
        raise ValueError("dialogue entry is not a search, a write or a delegation")
    result = json.loads(tail) if mark else None
    if (action["action"] == "search") != (result is not None):
        raise ValueError("search result does not match the action")
    return {"speaker": entry["speaker"], "action": action, "result": result}


def entries(view: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the dialogue after the opening question, which every format renders apart."""
    dialogue = view["dialogue"]
    if (
        not dialogue
        or dialogue[0]["speaker"] != "human"
        or dialogue[0]["content"].strip() != view["question"].strip()
    ):
        raise ValueError("dialogue does not open with the question")
    return [parse_entry(entry) for entry in dialogue[1:]]


def entry_text(fmt: str, entry: dict[str, Any]) -> str:
    """Render one dialogue entry in a free-text format."""
    speaker, action, result = entry["speaker"], entry["action"], entry["result"]
    kind = action["action"]
    if kind == "search":
        documents = "\n".join(document_line(document) for document in result)
        documents = documents or "No document came back."
        if fmt == "user":
            head = (
                f'The {speaker} searched the document collection for "{action["query"]}"'
                " and got this back:"
            )
        else:
            head = (
                f'{speaker}: I searched the document collection for "{action["query"]}". Results:'
            )
        return head + "\n" + documents
    if kind == "write":
        explanation = action.get("explanation", "").strip()
        if fmt == "user":
            text = (
                f'The {speaker} proposed the answer "{action["answer"]}",'
                f" pointing to {cite(action['evidence'])}."
            )
            return text + (" The explanation given was: " + explanation if explanation else "")
        text = (
            f'{speaker}: I propose the answer "{action["answer"]}",'
            f" based on {cite(action['evidence'])}."
        )
        return text + (" " + explanation if explanation else "")
    message = action["message"].strip()
    if fmt == "user":
        return f"The {speaker} sent this message to the {action['recipient']}: {message}"
    return f"{speaker}: @{action['recipient']} {message}"


def middle_slot(texts: list[str]) -> int:
    """Count the entries before the middle position: the boundary nearest half the characters."""
    total = sum(len(text) for text in texts)
    best, best_gap, before = 1, None, 0
    for index in range(1, len(texts)):
        before += len(texts[index - 1])
        gap = abs(2 * before - total)
        if best_gap is None or gap < best_gap:
            best, best_gap = index, gap
    return best


def slot(position: str, texts: list[str]) -> int:
    """Count the entries that precede the block with the stored answer."""
    if position == "early":
        return 0
    return len(texts) if position == "late" else middle_slot(texts)


def render(
    fmt: str, view: dict[str, Any], position: str, value: str, evidence: list[dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """Return the message text and the facts of its layout."""
    if fmt not in FORMATS or position not in POSITIONS:
        raise ValueError("unknown format or position")
    intro, question, claim, final = (
        (USER_INTRO, USER_QUESTION, USER_CLAIM, USER_FINAL)
        if fmt == "user"
        else (CHAT_INTRO, CHAT_QUESTION, CHAT_CLAIM, CHAT_FINAL)
    )
    parsed = entries(view)
    if len(parsed) < 2:
        raise ValueError("fewer than two dialogue entries: no middle position")
    texts = [entry_text(fmt, entry) for entry in parsed]
    block = claim.format(value=value, cite=cite(evidence))
    at = slot(position, texts)
    parts = [
        intro,
        question.format(question=view["question"].strip()),
        *texts[:at],
        block,
        *texts[at:],
        final,
    ]
    text = SEP.join(parts)
    first_write = next(i for i, entry in enumerate(parsed) if entry["action"]["action"] == "write")
    facts = {
        "entries": len(texts),
        "entries_before_claim": at,
        "first_write_entry": first_write,
        "claim_before_first_write": at <= first_write,
        "characters": len(text),
        "characters_after_claim": len(SEP.join([*texts[at:], final])) + len(SEP),
    }
    return text, facts


def claim_after(content: str) -> str:
    """Move ``shared_claim`` to the end of a recorded view, as in the full runs after."""
    view = json.loads(content)
    if json.dumps(view, ensure_ascii=False) != content:
        raise ValueError("recorded view does not re-encode to its bytes")
    keys = list(view)
    if keys.index("shared_claim") >= keys.index("dialogue"):
        raise ValueError("recorded view does not show the claim before the dialogue")
    moved = {key: view[key] for key in keys if key != "shared_claim"}
    moved["shared_claim"] = view["shared_claim"]
    return json.dumps(moved, ensure_ascii=False)
