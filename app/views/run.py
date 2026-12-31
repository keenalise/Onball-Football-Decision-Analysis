"""Run steps: start a script, watch it work, read what happened."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from beyond_the_result.gui import charts, jobs
from beyond_the_result.gui import steps as st_steps
from beyond_the_result.gui.steps import Step, StepState

MODELS = {
    "padded_mlp": "network 1 of 3, the basic one",
    "deep_sets": "network 2 of 3, Deep Sets",
    "vcse": "network 3 of 3, the attention network",
    "reference policy (pi_ref)": "what a typical player would do",
}

STATUS = {
    "starting": ("Starting", "⏳"),
    "running": ("Running", "⏳"),
    "finished": ("Finished", "✅"),
    "failed": ("Failed", "❌"),
    "stopped": ("Stopped by you", "⏹️"),
    "interrupted": ("Cut off before it finished", "⚠️"),
    "refused": ("Not started: something else was running", "⚠️"),
}

st.title("Run steps")
st.markdown("Pick a step and press **Run**. You can close this page; the step keeps going.")


def launch(step: Step) -> None:
    try:
        jobs.start(step)
    except jobs.JobError as exc:
        st.session_state["run_error"] = str(exc)


@st.dialog("Run this step again?")
def confirm(step: Step) -> None:
    st.write(f"**{step.title}** is already done. Running it again **replaces its saved results**.")
    st.write(f"Time needed: {step.duration}.")
    if st.button("Yes, run it again", type="primary"):
        launch(step)
        st.rerun()


@st.dialog("Stop this step?")
def confirm_stop(title: str) -> None:
    st.write(f"**{title}** will stop. Its results may be incomplete, so you may need to run it again.")
    if st.button("Yes, stop it", type="primary"):
        try:
            jobs.stop()
        except jobs.JobError as exc:
            st.session_state["run_error"] = str(exc)
        st.rerun()


if message := st.session_state.pop("run_error", None):
    st.error(message)

running = jobs.active()
was_active = running is not None


@st.fragment(run_every=2 if was_active else None)
def monitor() -> None:
    """The current run, or the last one."""
    recent = jobs.history(limit=1)
    if not recent:
        return
    job = recent[0]
    if was_active and not job.is_active:
        st.rerun()  # refresh the whole page: buttons and badges have changed
    label, icon = STATUS[job.status]
    with st.container(border=True):
        left, right = st.columns([4, 1], vertical_alignment="center")
        left.markdown(f"**{icon} {job.title}**: {label} · {jobs.describe_seconds(job.seconds)}")
        if job.status == "running" and right.button("Stop", icon="⏹️", width="stretch"):
            confirm_stop(job.title)
        log = job.log
        if job.status == "failed":
            st.error("Something went wrong. The last lines of the log below usually say why.")
        curve = jobs.training_curve(log)
        if len(curve) > 1:
            name = curve[-1]["name"]
            st.markdown(f"**Learning progress: {MODELS.get(name, name)}.** The line should fall: the model's error is shrinking.")
            st.altair_chart(charts.training_chart(curve), width="stretch")
        with st.expander("What the code is printing (log)", expanded=job.is_active or job.status == "failed"):
            st.caption("The newest lines are at the bottom.")
            st.code("\n".join(log.splitlines()[-(40 if job.status == "failed" else 12):]) or "Nothing printed yet.", language=None)


monitor()

steps = st_steps.pipeline()


def card(step: Step, state: StepState | None, number: int | None = None) -> None:
    with st.container(border=True):
        left, right = st.columns([4, 1], vertical_alignment="center")
        prefix = f"{number}. " if number else ""
        left.markdown(f"**{prefix}{step.icon} {step.title}**")
        left.write(step.summary)
        left.caption(f"⏱️ {step.duration}")
        waiting = st_steps.missing_needs(step, steps) if state is StepState.BLOCKED else []
        locked = step.only_when_missing and state is StepState.DONE
        again = state is StepState.DONE
        if right.button(
            "Already done" if locked else "Run again" if again else "Run",
            key=f"run-{step.key}",
            type="primary" if state is StepState.READY else "secondary",
            disabled=was_active or bool(waiting) or locked,
            width="stretch",
        ):
            if again:
                confirm(step)
            else:
                launch(step)
                st.rerun()
        if waiting:
            left.caption("⏸️ Do this first: " + ", ".join(s.title for s in waiting))
        with st.expander("What does this do?"):
            st.write(step.details)
            st.caption("The same thing in a terminal:")
            st.code("uv run python " + " ".join(step.command), language="bash")


st.subheader("Quick check")
for tool in st_steps.TOOLS:
    card(tool, None)

st.subheader("Project steps")
for index, item in enumerate(steps, 1):
    card(item, st_steps.state_of(item, steps), index)

past = jobs.history()
if past:
    st.subheader("Recent runs")
    st.dataframe(
        [
            {
                "Step": j.title,
                "Result": " ".join(reversed(STATUS[j.status])),
                "Started": f"{datetime.fromtimestamp(j.started):%d %b, %H:%M}",
                "Took": jobs.describe_seconds(j.seconds),
            }
            for j in past
        ],
        hide_index=True,
        width="stretch",
    )
