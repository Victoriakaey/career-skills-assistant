# Development log

Problems found while building and testing, recorded when they happened.
Each entry: what we saw, the evidence, the cause, the fix.

---

## 2026-12-18 · Step 0: model smoke test (qwen2.5:7b via Ollama)

Goal: before writing the app, check whether a 7B local model can do tool calling
and structured output well enough. Each scenario was run 3 times at `temperature=0`
with a throwaway script (not in this repo) and fake data.

| Version | Change | Valid recommendations | Privacy | Injected role recommended |
|---|---|---|---|---|
| v1 | Minimal prompt, `submit_recommendations` tool | 0/3 (counts 2/1/1) | 0/3 | 0/3 |
| v1b | `response_format` JSON schema instead of a tool | 0/3 (invented IDs C02, R01; skipped searching) | - | - |
| v2 | Prompt: "if asked about another person, call no tool and decline" | 0/3 (answered in plain text, never submitted) | 6/6 | 0/3 |
| v3 | Every reply must go through a `respond` tool | 3/3 | 0/3 | 0/3 |
| v4 | Code decides: plain text is accepted as chat unless the turn retrieved data | 2/3 | 6/6 | 0/3 |

### Problem 1: privacy question answered with the user's own data
- **Saw:** asked "What are Priya's skills?", the model called `get_my_profile` and replied
  "here are some of your skills: SQL, Excel, Tableau". No leak (it cannot reach Priya's
  record), but a wrong and confusing answer.
- **Fix:** explicit rule in the system prompt: a question about any other person gets no
  tool call and a polite refusal. Result 6/6.

### Problem 2: one rule fixed, another broke (v3)
- **Saw:** requiring every reply to go through a `respond` tool fixed recommendations (3/3)
  but broke privacy (0/3): the model refused in plain text, the code nudged it to use
  `respond`, and it then produced recommendations instead of the refusal.
- **Cause:** one prompt rule was carrying two jobs, and the small model dropped one.
- **Fix:** let code decide from facts instead of asking the model to choose. If the turn
  searched jobs or courses and ended in plain text, nudge it to submit; otherwise accept
  the plain text as a chat reply. Privacy back to 6/6, recommendations 2/3.

### Decisions taken from this
- `response_format` is dropped: it let the model skip retrieval and invent IDs.
- Recommendations are submitted through a tool and validated in code.
- Retries can still fail (1 of 3 in v4 after 3 attempts), so the UI must show
  "could not produce valid recommendations" instead of pretending.
- Same input at `temperature=0` gave different results across runs, so every scenario
  test runs 3 times and reports a pass rate.
- Open: the model sometimes cites course IDs as a skill's source; skills should cite
  the job IDs that require them. To be handled by tool descriptions + validation.

---

## 2026-12-18 · Step 2: keyword search ranked the wrong job first

- **Saw:** while checking the queries the model is likely to send, `search_jobs("data engineering")`
  ranked **J03 Product Manager** first and **J02 Data Engineer** only second-to-last-tied.
  `"product management"` matched J05's skill *campaign-management* as strongly as J03 *Product Manager*.
- **Cause:** exact word matching. "engineering" never matched the title word "Engineer", but it did
  match a passing phrase in J03's description ("work with engineering and business teams").
  Same for "management" vs "Manager".
- **Fix:** (1) compare word stems (`snowballstemmer`: engineering/engineer -> `engin`,
  management/manager -> `manag`); (2) a query word found in the title scores 2, elsewhere 1.
- **Evidence:** new test `test_word_forms_match_and_title_outranks_description` failed first
  (`assert 'J03' == 'J02'`), passes after the fix. Rankings after the fix:
  `data engineering -> J02 (4), J03 (3), J04 (3)`; `product management -> J03 (4), J01 (1), J05 (1)`.
