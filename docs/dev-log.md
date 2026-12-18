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
  ranked **J03 Product Manager** first; **J02 Data Engineer** only tied for second with J04.
  `"product management"` matched J05's skill *campaign-management* as strongly as J03 *Product Manager*.
- **Cause:** exact word matching. "engineering" never matched the title word "Engineer", but it did
  match a passing phrase in J03's description ("work with engineering and business teams").
  Same for "management" vs "Manager".
- **Fix:** (1) compare word stems (`snowballstemmer`: engineering/engineer -> `engin`,
  management/manager -> `manag`); (2) a query word found in the title scores 2, elsewhere 1.
- **Evidence:** new test `test_word_forms_match_and_title_outranks_description` failed first
  (`assert 'J03' == 'J02'`), passes after the fix. Rankings after the fix:
  `data engineering -> J02 (4), J03 (3), J04 (3)`; `product management -> J03 (4), J01 (1), J05 (1)`.

---

## 2026-12-18 · Step 3: Ollama silently cut the prompt to ~2k tokens

- **Saw:** before wiring the agent, a probe: a "secret word" at the start of a ~8k-token prompt.
  `qwen2.5:7b` answered "nothing"; the API reported `prompt_tokens = 2050`.
- **Cause:** Ollama's default runtime context is ~2k tokens and it drops the *start* of longer
  prompts without an error. The start is the system prompt: the privacy and injection rules.
  Passing `options.num_ctx` through the OpenAI-compatible API is ignored (same result, 2050).
- **Fix:** `Modelfile` builds `career-qwen` = qwen2.5:7b with `num_ctx 16384`
  (`ollama create career-qwen -f Modelfile`). Same probe: `prompt_tokens = 8342`, answer "PELICAN".
  The agent also writes a trace note when a prompt uses >= 90% of `CONTEXT_WINDOW`, so this
  can no longer happen silently.

## 2026-12-18 · Step 3: the model copied raw JSON into a chat reply

- **Saw:** multi-turn run as Maya. After the recommendation turn, "What are Priya's skills?" got a
  correct refusal (no tool calls) followed by `Recommendations (JSON): {...}` pasted into the reply.
- **Cause:** our own memory format. The previous assistant turn was stored as
  `message + "Recommendations (JSON): ..."`, so the model imitated "how I talk".
- **Fix:** history keeps only the text the user saw. The latest recommendations go in a separate
  system message as a numbered list (`Course 2: C06 Pipelines with Airflow`), which also makes
  "the second course" easy to resolve.
- **Evidence:** same 5 inputs before/after: the refusal is clean; follow-up still resolves the
  second course. Unit test `test_next_turn_sees_numbered_recommendations_not_raw_json` fails when
  the old format is put back.
- Also observed (not a bug): course `reason` was often just the course title, and `message` said
  "help me". Fixed with field descriptions in the schema (not new prompt rules); reasons now explain
  fit ("To build and maintain data pipelines, you'll need to learn Python").
- Still open: the first `submit_recommendations` usually fails validation (missing
  `source_job_ids` or `message`) and the retry fixes it, costing ~5-10 s per recommendation turn.

---

## 2026-12-18 · Step 4: a valid skill with no course sent the model in circles

- **Saw:** Daniel (target J03 Product Manager) failed 3 runs in a row. He lacks exactly three
  skills: roadmapping, sql, data-storytelling. The trace showed the model submitting only 2 skills,
  then calling `search_courses("roadmapping")` again and again until the loop guard stopped it.
- **Cause:** our empty-result message said "No match. Search again using one of these skill names".
  "roadmapping" *is* a skill name; no course teaches it. The message told the model it had searched
  wrong, and the model seemed to assume every recommended skill needs a course, so it dropped it.
- **Fix (code, not prompt):** when the query is a valid taxonomy skill with no course, the tool says
  so: "No course teaches Roadmapping. You can still recommend the skill itself; choose courses for
  the other skills." Validation feedback also gets a code-computed hint listing, per retrieved job,
  the skills the employee lacks, so a small model can pick instead of reason.
- Also added: recommendations are rejected unless `get_my_profile` was called in the same turn.
- **Context:** during these runs the machine was overloaded (load average 35, one model call took
  666 s) by unrelated processes, so timings from that window are not representative.
