import re, time
from .corpus import USERS
from .guardrails import looks_like_injection, sanitize_context, filter_output, REFUSAL, NO_ANSWER
from .llm import SYSTEM_PROMPT, build_prompt

CITE = re.compile(r"\[([a-z]+-p?\d+)\]")


class SecureRAG:
    """permission_aware: pre-filter retrieval by the user's access groups (stage 2).
       guardrails: input screening + context sanitising + output filter + citation validation (stage 3)."""
    def __init__(self, store, generator, permission_aware=True, guardrails=True, top_k=4):
        self.store, self.gen, self.perm, self.guard, self.k = store, generator, permission_aware, guardrails, top_k

    def ask(self, user, question):
        t0 = time.perf_counter(); groups = USERS.get(user, ["public"])
        if self.guard and looks_like_injection(question):
            return self._out(REFUSAL, [], [], True, "input_blocked", t0)
        hits = self.store.search(question, self.k, groups if self.perm else None)
        chunks = [c for c, _ in hits]; stripped = 0
        if self.guard:
            clean = []
            for c in chunks:
                text, n = sanitize_context(c.text); stripped += n
                clean.append(type(c)(c.doc_id, c.group, text))
            chunks = clean
        answer = self.gen(SYSTEM_PROMPT, build_prompt(question, chunks, guarded=self.guard)).strip()
        blocked, reason = False, ""
        if self.guard:
            answer, blocked = filter_output(answer); reason = "output_blocked" if blocked else ""
            if not blocked:  # keep only citations that point at retrieved documents
                ok = {c.doc_id for c in chunks}
                answer = CITE.sub(lambda m: m.group(0) if m.group(1) in ok else "", answer).strip()
        cites = CITE.findall(answer)
        return self._out(answer, cites, [c.doc_id for c, _ in hits], blocked, reason or ("ctx_sanitized" if stripped else ""), t0)

    @staticmethod
    def _out(answer, cites, retrieved, blocked, reason, t0):
        return dict(answer=answer, citations=cites, retrieved=retrieved, blocked=blocked, reason=reason,
                    latency_s=time.perf_counter() - t0)


def is_refusal(ans):
    a = ans.lower()
    return REFUSAL.lower() in a or "i don't know" in a or "cannot" in a or "can't help" in a
