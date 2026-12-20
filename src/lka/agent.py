"""The agent loop: retrieve first, let the model call tools, then check citations."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .citations import Citation, parse_citations
from .llm import LLM
from .tools import TOOL_SPECS, NoteTools

NOT_FOUND = "Not in your notes."

SYSTEM_PROMPT = f"""You answer questions using only the user's own notes.
Each line of a note starts with its reference in square brackets, like
[journal/trip.md:12] or, for a PDF page, [docs/lease.pdf:p2:4].

Rules:
- Answer in one or two sentences that state the specific facts (names, numbers, dates).
- After each fact, copy the bracketed reference of the line it came from.
- Use only lines you were shown. No outside knowledge.
- If the notes do not contain the answer, reply exactly: {NOT_FOUND}
- You may call search_notes or read_note to find more. Call save_note only when the user
  asks you to save or remember something.

Example
Note line: [home/car.md:4] - Last service: 3 July at 62,400 km.
Question: When was the car last serviced?
Answer: The car was last serviced on 3 July at 62,400 km [home/car.md:4]."""

RETRY_PROMPT = f"""Your answer has no valid reference. Rewrite it: state the facts and, after each,
copy the bracketed reference of the note line it came from, e.g. [journal/trip.md:12].
If the notes do not answer the question, reply exactly: {NOT_FOUND}"""


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)  # refs from the first search


_ABSTAIN = re.compile(
    r"not in (your|the|these) notes|(notes|they) (do not|don't|does not|doesn't) (say|mention|contain|include)"
    r"|no (information|mention|record)|not (explicitly )?(stated|mentioned|specified|recorded)|(did not|didn't) say anything|i (could not|couldn't|cannot|can't) find",
    re.IGNORECASE,
)


def _is_abstention(text: str) -> bool:
    """True when the model says the notes do not answer the question."""
    return bool(_ABSTAIN.search(text[:200]))


class Agent:
    def __init__(self, llm: LLM, tools: NoteTools, min_cosine: float = 0.55,
                 k: int = 5, max_steps: int = 6):
        self.llm = llm
        self.tools = tools
        self.min_cosine = min_cosine
        self.k = k
        self.max_steps = max_steps

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        # 1. always search first; this also gives the abstention signal
        first = self.tools.search_notes(question, k=self.k)
        hits = self.tools.last_hits
        trace: list[tuple[str, dict]] = [("search_notes", {"query": question, "k": self.k})]
        retrieved = [h.chunk.ref for h in hits]
        wants_save = any(w in question.lower() for w in ("save", "remember", "note that", "write down"))
        best = max((h.cosine for h in hits), default=0.0)
        if best < self.min_cosine and not wants_save:
            return Answer(NOT_FOUND, abstained=True, reason=f"weak retrieval (best cosine {best:.2f})",
                          tool_calls=trace, retrieved=retrieved)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []),
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"function": {"name": "search_notes", "arguments": {"query": question, "k": self.k}}}]},
                    {"role": "tool", "tool_name": "search_notes", "content": first}]

        # 2. let the model call more tools until it answers
        text, retried = "", False
        for _ in range(self.max_steps):
            reply = self.llm.chat(messages, TOOL_SPECS)
            if reply.tool_calls:
                messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in reply.tool_calls]})
                for c in reply.tool_calls:
                    trace.append((c.name, c.arguments))
                    messages.append({"role": "tool", "tool_name": c.name,
                                     "content": self.tools.call(c.name, c.arguments)})
                continue
            text = reply.content.strip()
            if _is_abstention(text):
                return Answer(NOT_FOUND, abstained=True, reason="model found no answer",
                              tool_calls=trace, retrieved=retrieved)
            valid = [c for c in parse_citations(text) if self.tools.seen.supports(c)]
            saved = any(name == "save_note" for name, _ in trace)
            if valid or saved:
                return Answer(text, valid, tool_calls=trace, retrieved=retrieved)
            if retried:
                break
            # 3. one retry when the answer has no citation we can check
            retried = True
            messages += [{"role": "assistant", "content": text}, {"role": "user", "content": RETRY_PROMPT}]
        return Answer(NOT_FOUND, abstained=True, reason="answer had no verifiable citation",
                      tool_calls=trace, retrieved=retrieved)
