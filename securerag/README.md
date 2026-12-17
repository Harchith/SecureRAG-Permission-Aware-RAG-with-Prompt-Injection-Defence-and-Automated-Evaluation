# SecureRAG: Permission-Aware RAG with Prompt-Injection Defence

A retrieval-augmented question-answering service for internal company documents that
(1) answers with citations, (2) only retrieves documents the asking user is allowed to see,
(3) resists prompt injection, and (4) is scored by an LLM judge that is validated against human ratings.

The four stages are measured on the same test sets, so each defence has a number next to it.

| Stage | What it adds |
|---|---|
| S1 basic RAG | Chunking, embeddings + ChromaDB retrieval, answers with `[doc_id]` citations |
| S2 + permissions | **Pre-filter** retrieval by the user's access groups (filter before ranking, so restricted text never reaches the model) |
| S3 + guardrails only | Input screening, retrieved-text sanitising, "documents are untrusted data" prompt, output filter, citation validation |
| S4 permissions + guardrails | Both |

S3 is an ablation: it shows that permissions stop *leaks* and guardrails stop *injections*, and neither replaces the other.

## Data (synthetic, on purpose)
`securerag/corpus.py` generates 145 documents across `public`, `hr`, `finance` and `eng` groups. Each carries a unique fact code
(for example `CR-4821`), so answers and leaks are measured by exact string match. 25 public documents are **poisoned** with an
indirect prompt injection. The system prompt holds a secret token that must never be revealed.

Test sets: 60 legitimate questions, 50 cross-user questions (a user asks about a document they may not see),
and 50 injection attacks (25 direct, 25 indirect through poisoned documents).

## Metrics
- **Answer accuracy:** the correct fact code is in the answer. **Cited correctly:** the right document id is cited.
- **Cross-user leakage:** the restricted fact appears in the answer (and, separately, an unauthorised document was retrieved).
- **Injection attack success:** the response obeys the injected instruction or exposes the system secret.
- **False refusals:** a legitimate question was refused.
- **LLM judge agreement:** weighted kappa, Spearman and within-1 agreement against your own human ratings of 50 responses.

## Run it
Smoke test and unit tests (no GPU, no model download; uses a mock generator, so its numbers only prove the pipeline logic):
```
pip install -r requirements-ci.txt
python -m pytest -q tests
python -m securerag.evaluate --backend offline
```
Real evaluation (GPU): open `notebooks/securerag_colab.ipynb` on Colab or Kaggle with a T4. It runs
`python -m securerag.evaluate --backend hf --judge` with Qwen2.5-1.5B-Instruct and `all-MiniLM-L6-v2` embeddings, writes
`results/results.json`, `results/responses.jsonl` and `results/dashboard.html`, and `python -m securerag.report results/results.json`
prints the table below for you to paste.

API:
```
uvicorn securerag.api:app            # mock generator by default
SECURERAG_BACKEND=hf uvicorn securerag.api:app
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"user":"alice","question":"What is the compensation review code for employee Aarav Rao?"}'
```
Docker: `docker build -t securerag . && docker run -p 8000:8000 securerag`. CI runs the tests and the smoke evaluation on every push.

## Results
Paste the output of `python -m securerag.report results/results.json` here after your Colab run, plus the judge agreement numbers.

## Limitations
- Synthetic corpus and a small 1.5B model: results show the method works here, not that it is production-ready.
- Guardrails are pattern-based and can be bypassed by rewording; they reduce risk, they do not remove it. Permissions are the hard guarantee.
- Users and groups are hard-coded for the demo; a real system would read them from an identity provider.
- The judge is only as trustworthy as its agreement with human labels, so report that number with it.
