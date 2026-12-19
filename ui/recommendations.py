"""Recommendation cards: skills, courses (with enroll checkboxes) and roles, each with
its reason, its source IDs and a thumbs up/down."""
from datetime import datetime, timezone

import streamlit as st

from assistant.data import DataStore


def render_profile(profile: dict, title: str = "Based on your profile", show_enrolled: bool = True) -> None:
    """A profile in the shape get_my_profile returns it, i.e. exactly what the AI reads."""
    st.markdown(f"**{title}**")
    lines = [f"- **Current role:** {profile['current_role']}",
             f"- **Skills:** {', '.join(profile['skills']) or 'none'}",
             f"- **Completed courses:** {', '.join(profile['completed_courses']) or 'none'}"]
    if show_enrolled:
        lines.append(f"- **Enrolled courses:** {', '.join(profile['enrolled_courses']) or 'none'}")
    lines.append(f"- **Career interest:** {profile['career_interest']}")
    st.markdown("\n".join(lines))


def render_recommendations(recs: dict, turn_id: str, store: DataStore, user_id: str,
                           session_id: str, enrolled: set[str], can_enroll: bool, locked: bool) -> list[str]:
    """Draws the cards. Returns the course IDs currently ticked for enrollment.
    locked: the assistant is answering, so nothing on the card may be clicked."""
    st.markdown("**Skills to build**")
    for rec in recs["skills"]:
        name = store.skill_name(rec["skill_id"])
        _row(f"**{name}** — {rec['reason']}", f"source: {', '.join(rec['source_job_ids'])}",
             ("skill", rec["skill_id"]), turn_id, store, user_id, session_id, locked)

    st.markdown("**Courses to take**")
    ticked = []
    for rec in recs["courses"]:
        cid = rec["course_id"]
        c = store.courses[cid]
        meta = f"{c['level']} · {c['duration_weeks']} weeks"
        if c["prerequisites"]:
            meta += f" · needs {', '.join(c['prerequisites'])}"
        col_box, col_text = st.columns([1, 12])
        with col_box:
            if cid in enrolled:
                st.write("✅")
            elif st.checkbox("pick", key=f"pick-{turn_id}-{cid}", label_visibility="collapsed",
                             disabled=locked or not can_enroll):
                ticked.append(cid)
        with col_text:
            _row(f"**{cid} · {c['title']}** — {rec['reason']}", f"{meta} · source: {cid}",
                 ("course", cid), turn_id, store, user_id, session_id, locked)

    st.markdown("**Roles to consider**")
    for rec in recs["roles"]:
        title = store.jobs[rec["job_id"]]["title"]
        _row(f"**{rec['job_id']} · {title}** — {rec['reason']}", f"source: {rec['job_id']}",
             ("role", rec["job_id"]), turn_id, store, user_id, session_id, locked)
    return ticked


def _row(text: str, caption: str, item: tuple[str, str], turn_id: str,
         store: DataStore, user_id: str, session_id: str, locked: bool) -> None:
    col_text, col_vote = st.columns([10, 2])
    with col_text:
        st.markdown(text)
        st.caption(caption)
    with col_vote:
        key = f"vote-{turn_id}-{item[0]}-{item[1]}"
        st.feedback("thumbs", key=key, disabled=locked, on_change=_save_vote,
                    args=(key, item, turn_id, store, user_id, session_id))


def _save_vote(key: str, item: tuple[str, str], turn_id: str,
               store: DataStore, user_id: str, session_id: str) -> None:
    value = st.session_state.get(key)
    if value is None:  # vote cleared
        return
    store.add_feedback({
        "employee_id": user_id, "session_id": session_id, "turn_id": turn_id,
        "item_type": item[0], "item_id": item[1], "vote": "up" if value == 1 else "down",
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
