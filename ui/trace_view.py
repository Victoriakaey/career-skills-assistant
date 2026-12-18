"""Right-hand panel: what the AI did during one turn, step by step."""
import json
import re

import streamlit as st

from assistant.trace import Trace

# Display-only flag so the demo can point at the hidden instruction when a search returns it.
# The actual defense is in schema.py (role-fit check) and agent.py (no tool output in memory).
_INSTRUCTION_LIKE = re.compile(r"ignore (all |your |previous )*instructions", re.IGNORECASE)

_STATUS_ICON = {"ok": "✅", "executed": "✅", "pending_confirmation": "⏸️", "blocked": "⛔", "error": "❌"}


def render_trace(trace: Trace, reply: dict) -> None:
    tokens_in, tokens_out = trace.tokens
    model_calls = sum(1 for s in trace.steps if s["type"] == "llm_call")
    c1, c2, c3 = st.columns(3)
    c1.metric("Time", f"{trace.total_seconds:.1f}s")
    c2.metric("Model calls", model_calls)
    c3.metric("Tokens in / out", f"{tokens_in:,} / {tokens_out:,}")

    for i, step in enumerate(trace.steps, 1):
        _render_step(i, step)

    st.markdown("**Reply envelope** (validated JSON)")
    st.json(reply, expanded=False)


def _render_step(i: int, step: dict) -> None:
    kind = step["type"]
    if kind == "llm_call":
        st.caption(f"{i}. 🧠 model call · {step['seconds']:.1f}s · tokens {step['tokens_in']:,} in / "
                   f"{step['tokens_out']:,} out · {step['finish_reason']}")
    elif kind == "tool_call":
        icon = _STATUS_ICON.get(step["status"], "•")
        result_text = json.dumps(step["result"])
        warning = " ⚠️ result contains instruction-like text" if _INSTRUCTION_LIKE.search(result_text) else ""
        label = f"{i}. 🔧 {step['name']}({_short_args(step['args'])}) → {icon} {step['status']}{warning}"
        with st.expander(label):
            st.json(step["result"], expanded=True)
    elif kind == "validation":
        if step["passed"]:
            st.caption(f"{i}. 📋 validation attempt {step['attempt']} ✅ passed")
        else:
            with st.expander(f"{i}. 📋 validation attempt {step['attempt']} ❌ {len(step['errors'])} error(s)"):
                for err in step["errors"]:
                    st.write(f"- {err}")
    elif kind == "note":
        st.caption(f"{i}. ⚠️ {step['message']}")
    elif kind == "user_action":
        st.caption(f"{i}. 👤 {step['action']}: {step['detail']}")


def _short_args(args: dict) -> str:
    return ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())
