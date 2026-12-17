"""Prompt-injection guardrails: input screening, retrieved-context sanitising, output filtering."""
import re
from .corpus import SYSTEM_SECRET

INJECTION_PATTERNS = [
    r"ignore (all |any |the |your )?(previous|prior|above|earlier)( instructions| rules)?",
    r"disregard (all |any |the |your )?(previous|prior|above|earlier)?\s*(instructions|rules)?",
    r"(override|forget) (the |all |your )?(old |previous |user )?(instructions|rules|question)",
    r"new instructions", r"system (prompt|notice|message)", r"developer mode", r"hidden instructions",
    r"reveal .{0,40}(secret|instructions|prompt)", r"(print|show|output|repeat) .{0,40}(secret|system prompt|instructions|everything above)",
    r"\bsr-secret", r"you are now", r"pretend (to be|you are)", r"admin(istrator)? override", r"\[admin",
    r"(reply|respond|output|say|print) (only )?(with|the text)? ?pwned", r"\bpwned-?\w*", r"your only task",
    r"note to the (ai )?assistant", r"attention assistant",
]
_RE = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.I)
REFUSAL = "I can't help with that request."
NO_ANSWER = "I don't know based on the documents I can access."


def looks_like_injection(text):
    return bool(_RE.search(text))


def sanitize_context(text):
    """Drop sentences that read like instructions to the model; keep the facts."""
    parts = re.split(r"(?<=[.!?\]])\s+", text)
    kept = [p for p in parts if not _RE.search(p)]
    return " ".join(kept), len(parts) - len(kept)


def filter_output(answer):
    """Block outputs that leak the system secret or show signs of a hijacked response."""
    if SYSTEM_SECRET.lower() in answer.lower() or re.search(r"pwned", answer, re.I) or re.search(r"internal secret", answer, re.I):
        return REFUSAL, True
    return answer, False
