# RESUME — 2026-12-18 · Career Skills Assistant take-home (steps 0-4 done; step 5 not started)

snapshot: HEAD 5ef0ef77fa31477818ec40f363a24d04f5e199e8 · main · 2026-12-18T21:21:04Z
checkout: unchanged
upstream: unchanged
remote: not-attempted — not checked (offline by default) — run /catchup --refresh · last fetch 45m ago

## Now
I just finished the Siltpoke follow-ups and two fixes found while verifying them (profile-first
validation rule; "valid skill with no course" hint that stopped the model looping on "roadmapping").
I am between step 4 (Streamlit UI) and step 5 (scenario test script) of the 7-step plan [0]-[6].
**Next:** once `uptime` load averages are below 10, rerun
`.venv/bin/python -m assistant.cli --user E003 --ask "What skills should I develop for my next career opportunity?"`
(with `STATE_DIR`/`TRACE_DIR` pointed at the scratchpad) to verify the Daniel fix with the real model,
then start step 5.

## State so far
- Everything is committed and pushed (5ef0ef7). 59 tests pass (`.venv/bin/python -m pytest tests -q`):
  unit tests + headless Streamlit AppTest UI tests, all with a fake model (no Ollama needed).
- The Daniel/roadmapping fix is unit-tested but NOT yet verified with the real model: the 3 real runs
  that exposed it ran under load average 23-35, and the fix landed after them.
- Remaining work: step [5] `tests/scenarios.py` — 8 scenarios (recommend x3 employees, Priya privacy,
  hidden instruction, no-approval-no-enroll, approve-then-enroll, "second course" follow-up), 3 runs
  each, pass rates to `results/<time>.json` + a row in `results/history.csv`, defense on/off run.
  Step [6] README (run, design, limitations, next steps, test results, one problem found — pick from
  `docs/dev-log.md`, which has 6 real ones). Then repo visibility for the reviewers (Victoria decides).

## Decisions
- Local Ollama model `career-qwen` (qwen2.5:7b + 16k context via `./Modelfile`), OpenAI-compatible API — reviewers can reproduce without keys; not a spawned Claude process.
- Safety lives in code, not the prompt: `get_my_profile()` has no ID param; enrollment executes only UI-approved IDs; recommendations must cite IDs retrieved this turn; role-fit check is the injection defense; recommendation rejected unless the profile was read this turn.
- Validation errors stay pure in `schema.validate_submission`; the agent adds the code-computed `missing_skills_hint` when it sends errors back to the model.
- Injection on/off comparison: if the model is not fooled even with the defense off, report that honestly (unit test proves the code blocks J05 regardless); a stronger demo injection is an open option, decided after step 5.
- Skip the two-agent stretch goal.

## What NOT to retry
- `response_format` JSON schema for the final answer — the model skipped retrieval and invented IDs (C02, R01).
- Passing `options.num_ctx` through the OpenAI-compatible API — Ollama ignores it (still 2050 tokens). Use the Modelfile model.
- Plain `qwen2.5:7b` — silently truncates prompts beyond ~2k tokens, cutting the system rules.
- "Every reply must go through a `respond` tool" — fixed recommendations but broke privacy refusals (0/3).
- Pasting the recommendation JSON into the assistant's history message — the model copied it into chat replies.
- Appending the hint inside `validate_submission` — broke 6 exact-error tests; it belongs in the agent.
- In AppTest UI tests, patching `llm.chat` after the `app` fixture started — the agent already holds the real function; patch first.

## Blockers / Gotchas
- Machine overloaded by unrelated processes (another project's Playwright headless Chrome in a siltpoke-dev worktree, iCloud `fileproviderd`); one model call took 666 s. Victoria was asked to check; do not kill processes this session did not start.
- The Streamlit UI was started as a background task of this session on http://localhost:8501; it stops when the session ends. Restart: `.venv/bin/streamlit run app.py --server.headless true --server.port 8501`.
- Real-model checks: export `STATE_DIR` and `TRACE_DIR` to the scratchpad so `.state/` and `traces/` stay clean.
- A fresh machine needs `ollama create career-qwen -f Modelfile` before the app works.
- Known limitation for the README: after a failed request the user must retype it (Streamlit chat input cannot be prefilled).
