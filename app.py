"""Career Skills Assistant — Streamlit UI.

Run:  streamlit run app.py

Layout: sidebar (simulated sign-in, demo controls) · chat (middle) · trace (right).
Streamlit re-runs this whole script on every click, so everything that must survive a
click (the agent, the conversation) lives in st.session_state.
"""
import traceback

import openai
import streamlit as st

from assistant import config, prompts
from assistant.agent import Agent, TurnResult
from assistant.schema import AssistantReply
from assistant.data import DataStore
from assistant.tools import Session, get_my_profile
from assistant.trace import Trace
from ui.recommendations import render_profile, render_recommendations
from ui.trace_view import render_trace

# Errors that mean "the model server could not be reached", as opposed to a bug in our code.
MODEL_UNREACHABLE = (openai.APIConnectionError, ConnectionError, TimeoutError)

st.set_page_config(page_title="Career Skills Assistant", page_icon="🧭", layout="wide")


# --- state ------------------------------------------------------------------------

def store() -> DataStore:
    if "store" not in st.session_state:
        st.session_state.store = DataStore()
    return st.session_state.store


def start_session(user_id: str) -> None:
    """Simulated sign-in: a fresh agent and an empty conversation for this employee."""
    st.session_state.user_id = user_id
    st.session_state.agent = Agent(Session(user_id=user_id, store=store()))
    st.session_state.turns = []      # [{"result": TurnResult, "handled": bool}]
    st.session_state.pending = None  # a request shown immediately, answered on the next run


def agent() -> Agent:
    return st.session_state.agent


def busy() -> bool:
    """True while a request is queued or running. Every control is drawn disabled then: a click
    makes Streamlit abandon the running script, and the answer would be lost with it."""
    return bool(st.session_state.pending)


def request(user_text: str, enroll_ids: list[str] | None = None) -> None:
    """Queue a request and re-run, so the user's message appears before the model answers."""
    st.session_state.pending = {"text": user_text, "enroll_ids": enroll_ids}
    st.rerun()


def answer_pending() -> None:
    """Show the queued message with a spinner under it, run the agent, then re-run to show the reply.

    The request is taken out of session state BEFORE the model runs. If this run is
    interrupted (e.g. a click triggers a rerun) or the model call fails, the next run
    finds nothing queued, so the same request is never sent twice and the page never
    stays locked.
    """
    pending = st.session_state.pending
    st.session_state.pending = None
    with st.chat_message("user"):
        st.write(pending["text"])
    with st.chat_message("assistant"), st.spinner("Thinking (local model, this can take 20-40 seconds)…"):
        # Saved before the spinner closes: an interrupted script stops at its next Streamlit call.
        st.session_state.turns.append({"result": run_request(pending), "handled": False})
    st.rerun()


def run_request(pending: dict) -> TurnResult:
    """Every failure becomes a visible reply instead of an exception: an uncaught error would
    stop the script before the chat input renders and leave the page without an input box."""
    session_id, user_id = agent().session_id, st.session_state.user_id  # read before anything can fail
    try:
        if pending["enroll_ids"]:
            return agent().approve_and_enroll(pending["enroll_ids"])
        return agent().ask(pending["text"])
    except MODEL_UNREACHABLE as exc:
        return error_turn(session_id, user_id, pending["text"], exc,
                          "I could not reach the model. Check that Ollama is running, then try again.")
    except Exception as exc:
        return error_turn(session_id, user_id, pending["text"], exc,
                          "Something went wrong on our side. Details are in the trace.")


def error_turn(session_id: str, user_id: str, user_text: str, exc: Exception, explanation: str) -> TurnResult:
    trace = Trace(session_id, user_id, user_text)
    trace.note("".join(traceback.format_exception(exc)))
    reply = AssistantReply(type="chat", message=(
        f"Sorry: {explanation} ({type(exc).__name__}) "
        "Your enrollments in the sidebar show what was actually saved."))
    trace.finish(reply.model_dump())
    return TurnResult(reply, trace, failed=True)


def request_enrollment(course_ids: list[str]) -> None:
    if not course_ids:  # the buttons are disabled then; guard anyway so "enroll in nothing" is never sent
        return
    courses = store().courses
    request(prompts.approval_message([f"{c} {courses[c]['title']}" for c in course_ids]), course_ids)


# --- sidebar ----------------------------------------------------------------------

def sidebar() -> None:
    employees = store().employees
    with st.sidebar:
        st.header("🧭 Career Skills Assistant")
        st.caption("Simulated sign-in. The assistant can only read this employee's record.")
        user_id = st.selectbox("Signed in as", list(employees),
                               format_func=lambda e: f"{employees[e]['name']} — {employees[e]['current_role']}",
                               disabled=bool(st.session_state.get("pending")))  # no session yet on the first run
        if user_id != st.session_state.get("user_id"):
            start_session(user_id)
        # Same function the AI calls, so the sidebar shows exactly what the AI can see.
        render_profile(get_my_profile(agent().session).data, title="Your profile", show_enrolled=False)

        enrolled = [e for e in store().enrollments() if e["employee_id"] == user_id]
        st.markdown("**Your enrollments**")
        for e in enrolled:
            after = f" (after {', '.join(e['start_after'])})" if e["start_after"] else ""
            st.write(f"✅ {e['course_id']} {e['title']}{after}")
        if not enrolled:
            st.caption("None yet.")

        st.divider()
        st.markdown("**Demo controls**")
        agent().injection_defense = st.toggle(
            "Injection defense", value=config.INJECTION_DEFENSE, disabled=busy(),
            help="Rejects recommended roles that share no skills with the employee.")
        if st.button("Reset demo data", disabled=busy(), help="Forget all enrollments and feedback; restart the chat."):
            store().reset()
            start_session(user_id)
            st.rerun()
        st.caption(f"Model: `{config.LLM_MODEL}` at `{config.LLM_BASE_URL}`")


# --- chat ---------------------------------------------------------------------------

def chat_column() -> None:
    turns = st.session_state.turns
    if not turns and not st.session_state.pending:
        st.info("Try: *What skills should I develop for my next career opportunity?*")

    enrolled = store().enrolled_course_ids(st.session_state.user_id)
    # Only the newest recommendation card stays actionable; older ones are history.
    latest_rec = max((i for i, t in enumerate(turns) if t["result"].reply.recommendations), default=-1)
    for i, turn in enumerate(turns):
        render_turn(turn, enrolled, actionable=i == latest_rec, is_last=i == len(turns) - 1)


def render_turn(turn: dict, enrolled: set[str], actionable: bool, is_last: bool) -> None:
    result: TurnResult = turn["result"]
    with st.chat_message("user"):
        st.write(result.trace.user_message)
    with st.chat_message("assistant"):
        st.write(result.reply.message)
        if result.failed:
            st.warning("The assistant could not complete this request. "
                       "Your enrollments in the sidebar show what was actually saved.")
        for cid, reason in result.approved_not_enrolled.items():
            st.warning(f"Not enrolled in {cid}: {reason} Your approval for it has expired.")
        if result.reply.recommendations:
            recommendation_card(result, enrolled, actionable)
        if result.needs_approval and not turn["handled"] and is_last:
            approval_panel(turn, result)


def recommendation_card(result: TurnResult, enrolled: set[str], actionable: bool) -> None:
    recs = result.reply.recommendations.model_dump()
    profile_calls = result.trace.tool_calls("get_my_profile")
    with st.container(border=True):
        if profile_calls:  # what the AI actually read this turn, not a fresh copy from the store
            render_profile(profile_calls[-1]["result"])
            st.divider()
        ticked = render_recommendations(recs, result.trace.turn_id, store(), st.session_state.user_id,
                                        agent().session_id, enrolled, can_enroll=actionable, locked=busy())
        if actionable and st.button(f"Enroll in selected ({len(ticked)})", disabled=busy() or not ticked, type="primary",
                                    key=f"enroll-{result.trace.turn_id}"):
            request_enrollment(ticked)


def approval_panel(turn: dict, result: TurnResult) -> None:
    """Shown when the model asked to enroll in something the employee has not approved."""
    courses = store().courses
    with st.container(border=True):
        st.markdown("**Confirm enrollment**")
        picked = [cid for cid in result.needs_approval
                  if st.checkbox(f"{cid} · {courses[cid]['title']}", value=True, disabled=busy(),
                                 key=f"approve-{result.trace.turn_id}-{cid}")]
        col_yes, col_no = st.columns(2)
        if col_yes.button(f"Confirm ({len(picked)})", type="primary", disabled=busy() or not picked,
                          key=f"confirm-{result.trace.turn_id}"):
            turn["handled"] = True
            request_enrollment(picked)
        if col_no.button("Cancel", disabled=busy(), key=f"cancel-{result.trace.turn_id}"):
            turn["handled"] = True
            st.toast("Cancelled. Nothing was enrolled.")
            st.rerun()


# --- trace ------------------------------------------------------------------------

def trace_column() -> None:
    st.subheader("Trace")
    turns = st.session_state.turns
    if not turns:
        st.caption("Each turn's model calls, tool calls, validation and timing appear here.")
        return
    labels = [f"Turn {i + 1}: {t['result'].trace.user_message[:40]}" for i, t in enumerate(turns)]
    chosen = st.selectbox("Turn", range(len(turns)), index=len(turns) - 1, format_func=lambda i: labels[i],
                          disabled=busy())
    result: TurnResult = turns[chosen]["result"]
    render_trace(result.trace, result.reply.model_dump())


# --- page ---------------------------------------------------------------------------

sidebar()
chat, trace = st.columns([3, 2], gap="large")
with chat:
    chat_column()
with trace:
    trace_column()

# Outside the columns, so Streamlit pins it to the bottom of the page.
if prompt := st.chat_input("Ask about your next career step…", disabled=busy()):
    request(prompt)

# Last, so that every control above is already drawn disabled while the model runs.
if busy():
    with chat:
        answer_pending()
