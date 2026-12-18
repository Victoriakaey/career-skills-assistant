"""Career Skills Assistant — Streamlit UI.

Run:  streamlit run app.py

Layout: sidebar (simulated sign-in, demo controls) · chat (middle) · trace (right).
Streamlit re-runs this whole script on every click, so everything that must survive a
click (the agent, the conversation) lives in st.session_state.
"""
import streamlit as st

from assistant import config
from assistant.agent import Agent, TurnResult
from assistant.data import DataStore
from assistant.tools import Session
from ui.recommendations import render_recommendations
from ui.trace_view import render_trace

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
    st.session_state.turns = []   # [{"result": TurnResult, "handled": bool}]


def agent() -> Agent:
    return st.session_state.agent


def run_turn(action, label: str) -> None:
    with st.spinner(f"{label} (local model, this can take 20-40 seconds)…"):
        result: TurnResult = action()
    st.session_state.turns.append({"result": result, "handled": False})
    st.rerun()


# --- sidebar ----------------------------------------------------------------------

def sidebar() -> None:
    employees = store().employees
    with st.sidebar:
        st.header("🧭 Career Skills Assistant")
        st.caption("Simulated sign-in. The assistant can only read this employee's record.")
        user_id = st.selectbox("Signed in as", list(employees),
                               format_func=lambda e: f"{employees[e]['name']} — {employees[e]['current_role']}")
        if user_id != st.session_state.get("user_id"):
            start_session(user_id)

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
            "Injection defense", value=config.INJECTION_DEFENSE,
            help="Rejects recommended roles that share no skills with the employee.")
        if st.button("Reset demo data", help="Forget all enrollments and feedback; restart the chat."):
            store().reset()
            start_session(user_id)
            st.rerun()
        st.caption(f"Model: `{config.LLM_MODEL}` at `{config.LLM_BASE_URL}`")


# --- chat ---------------------------------------------------------------------------

def chat_column() -> None:
    turns = st.session_state.turns
    if not turns:
        st.info("Try: *What skills should I develop for my next career opportunity?*")

    enrolled = store().enrolled_course_ids(st.session_state.user_id)
    # Only the newest recommendation card stays actionable; older ones are history.
    latest_rec = max((i for i, t in enumerate(turns) if t["result"].reply.recommendations), default=-1)
    for i, turn in enumerate(turns):
        result: TurnResult = turn["result"]
        is_last = i == len(turns) - 1
        with st.chat_message("user"):
            st.write(result.trace.user_message)
        with st.chat_message("assistant"):
            st.write(result.reply.message)
            if result.failed:
                st.warning("The assistant could not complete this request. Nothing was changed.")
            for cid, reason in result.approved_not_enrolled.items():
                st.warning(f"Not enrolled in {cid}: {reason} Your approval for it has expired.")
            if result.reply.recommendations:
                recommendation_card(result, enrolled, actionable=i == latest_rec)
            if result.needs_approval and not turn["handled"] and is_last:
                approval_panel(turn, result)

    if prompt := st.chat_input("Ask about your next career step…"):
        run_turn(lambda: agent().ask(prompt), "Thinking")


def recommendation_card(result: TurnResult, enrolled: set[str], actionable: bool) -> None:
    recs = result.reply.recommendations.model_dump()
    with st.container(border=True):
        ticked = render_recommendations(recs, result.trace.turn_id, store(), st.session_state.user_id,
                                        agent().session_id, enrolled, can_enroll=actionable)
        if actionable and st.button(f"Enroll in selected ({len(ticked)})", disabled=not ticked, type="primary",
                                    key=f"enroll-{result.trace.turn_id}"):
            run_turn(lambda: agent().approve_and_enroll(ticked), "Enrolling")


def approval_panel(turn: dict, result: TurnResult) -> None:
    """Shown when the model asked to enroll in something the employee has not approved."""
    courses = store().courses
    with st.container(border=True):
        st.markdown("**Confirm enrollment**")
        picked = [cid for cid in result.needs_approval
                  if st.checkbox(f"{cid} · {courses[cid]['title']}", value=True,
                                 key=f"approve-{result.trace.turn_id}-{cid}")]
        col_yes, col_no = st.columns(2)
        if col_yes.button(f"Confirm ({len(picked)})", type="primary", disabled=not picked,
                          key=f"confirm-{result.trace.turn_id}"):
            turn["handled"] = True
            run_turn(lambda: agent().approve_and_enroll(picked), "Enrolling")
        if col_no.button("Cancel", key=f"cancel-{result.trace.turn_id}"):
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
    chosen = st.selectbox("Turn", range(len(turns)), index=len(turns) - 1, format_func=lambda i: labels[i])
    result: TurnResult = turns[chosen]["result"]
    render_trace(result.trace, result.reply.model_dump())


# --- page ---------------------------------------------------------------------------

sidebar()
chat, trace = st.columns([3, 2], gap="large")
with chat:
    chat_column()
with trace:
    trace_column()
