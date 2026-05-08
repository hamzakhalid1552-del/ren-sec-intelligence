"""Streamlit front-end for the ReN SEC Intelligence Engine.

Run with:

    uv run streamlit run src/ren_sec/ui/streamlit_app.py

The UI is intentionally one file. It speaks to the FastAPI backend over
HTTP (no shared Python state), so swapping in a remote API is a config
change, not a refactor.

Polling vs. SSE: Streamlit re-runs its script on every interaction, which
makes EventSource-style streaming awkward. We poll the GET /jobs/{id}
endpoint every second while the job is in flight. Cadence is fine — the
FSM advances every 30-60 s.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests
import streamlit as st

API_URL = os.environ.get("REN_API_URL", "http://localhost:8000")

# Map of FSM status -> the icon + human label shown in the progress strip.
_STATUS_DISPLAY = {
    "pending":     ("⏳", "Pending"),
    "fetching":    ("📥", "Fetching from EDGAR"),
    "extracting":  ("📃", "Extracting Item 1A"),
    "indexing":    ("🗂️", "Indexing chunks"),
    "selecting":   ("🎯", "Selecting themed chunks"),
    "structuring": ("🧩", "Structuring risks"),
    "auditing":    ("🔍", "Auditing source spans"),
    "analyzing":   ("📈", "Analyzing risk evolution"),
    "done":        ("✅", "Done"),
    "error":       ("❌", "Error"),
}

st.set_page_config(page_title="ReN SEC Intelligence", layout="wide")

st.title("ReN SEC Intelligence Engine")
st.caption(
    "Local-first agentic analysis of SEC 10-K Risk Factors. "
    "Pick a ticker, watch the agents work, read the longitudinal risk evolution."
)


# --- Sidebar: ticker selection + controls -----------------------------------


@st.cache_data(ttl=60)
def _fetch_tickers() -> list[str]:
    try:
        r = requests.get(f"{API_URL}/tickers", timeout=5)
        r.raise_for_status()
        return r.json().get("tickers", [])
    except Exception as e:
        st.error(f"Could not reach API at {API_URL}: {e}")
        return []


with st.sidebar:
    st.header("Run an analysis")
    tickers = _fetch_tickers()
    if not tickers:
        st.stop()
    ticker = st.selectbox("Ticker", tickers, index=0)
    years_back = st.slider("Fiscal years back", min_value=1, max_value=5, value=3)

    if st.button("Start analysis", type="primary", use_container_width=True):
        try:
            r = requests.post(
                f"{API_URL}/jobs/{ticker}",
                params={"years_back": years_back},
                timeout=10,
            )
            r.raise_for_status()
            st.session_state["job_id"] = r.json()["job_id"]
            st.session_state["job_ticker"] = ticker
            st.rerun()
        except Exception as e:
            st.error(f"Failed to start job: {e}")

    if "job_id" in st.session_state:
        st.divider()
        st.caption(f"Active job: `{st.session_state['job_id']}` ({st.session_state['job_ticker']})")
        if st.button("Clear job", use_container_width=True):
            for key in ("job_id", "job_ticker"):
                st.session_state.pop(key, None)
            st.rerun()


# --- Main pane --------------------------------------------------------------


def _status_strip(state: dict[str, Any]) -> None:
    icon, label = _STATUS_DISPLAY.get(state["status"], ("•", state["status"].title()))
    st.markdown(f"### {icon} {label}")
    if state.get("current_step"):
        st.caption(state["current_step"])
    if state.get("audit_retries"):
        st.caption(f"Audit retries: {state['audit_retries']}")
    if state["status"] == "error" and state.get("error"):
        st.error(state["error"])


def _render_results(state: dict[str, Any]) -> None:
    risks_by_year: dict[str, list[dict]] = state.get("risks_by_year", {})
    audits_by_year: dict[str, dict] = state.get("audits_by_year", {})
    evolution: list[dict] = state.get("evolution", [])

    if not risks_by_year:
        return

    # --- Risk evolution narratives ---
    if evolution:
        st.subheader("Risk evolution")
        for report in evolution:
            with st.container(border=True):
                st.markdown(
                    f"**FY{report['current_year']} vs FY{report['prior_year']}**"
                )
                st.write(report["narrative"])

                changes = report["changes"]
                kinds = {"added": [], "removed": [], "reworded": [], "unchanged": []}
                for c in changes:
                    kinds[c["kind"]].append(c)
                cols = st.columns(4)
                cols[0].metric("Added", len(kinds["added"]))
                cols[1].metric("Removed", len(kinds["removed"]))
                cols[2].metric("Reworded", len(kinds["reworded"]))
                cols[3].metric("Unchanged", len(kinds["unchanged"]))

                with st.expander("Show change list", expanded=False):
                    for kind, items in kinds.items():
                        if not items:
                            continue
                        st.markdown(f"_{kind.title()}_")
                        for c in items:
                            risk = c.get("current_risk") or c.get("prior_risk")
                            if not risk:
                                continue
                            st.write(f"- [{risk['category']}] {risk['title']}")

    # --- Per-year risk lists ---
    st.subheader("Structured risks by fiscal year")
    years = sorted((int(y) for y in risks_by_year.keys()), reverse=True)
    tabs = st.tabs([f"FY{y}" for y in years])
    for tab, year in zip(tabs, years):
        with tab:
            year_risks = risks_by_year[str(year)]
            audit = audits_by_year.get(str(year), {})
            if audit:
                badge = "✅ all spans verified" if audit.get("accepted") else "⚠️ some spans rejected"
                st.caption(f"{badge} — {audit.get('reason', '')}")

            # Group by category for readability.
            by_cat: dict[str, list[dict]] = {}
            for r in year_risks:
                by_cat.setdefault(r["category"], []).append(r)
            for cat in sorted(by_cat.keys()):
                items = by_cat[cat]
                with st.expander(f"{cat} ({len(items)})", expanded=False):
                    for r in items:
                        st.markdown(f"**{r['title']}**")
                        st.write(r["description"])
                        st.caption(f"_Source span:_ {r['source_span'][:300]}…")

            with st.expander("Raw JSON view", expanded=False):
                st.json(year_risks)


def _poll_state(job_id: str) -> dict[str, Any] | None:
    try:
        r = requests.get(f"{API_URL}/jobs/{job_id}", timeout=5)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Failed to poll state: {e}")
        return None


if "job_id" not in st.session_state:
    st.info("Pick a ticker in the sidebar and click **Start analysis** to begin.")
else:
    state = _poll_state(st.session_state["job_id"])
    if state is None:
        st.warning("Job no longer exists. Start a new one.")
        st.session_state.pop("job_id", None)
    else:
        _status_strip(state)
        _render_results(state)

        if state["status"] not in {"done", "error"}:
            # Show a spinner placeholder; rerun in 1s for fresh state.
            with st.spinner("Agents working — UI auto-refreshes every second."):
                time.sleep(1.0)
            st.rerun()
