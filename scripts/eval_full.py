"""Full end-to-end evaluation against a single ticker.

Exercises the complete Day 1–4 pipeline: EDGAR fetch → extract → chunk →
index → theme select → structure → audit (with retry loop) → analyze.
Streams every state transition to stdout and dumps the final JobState
JSON to disk for the submission write-up.

Usage:
    python scripts/eval_full.py NVDA 2
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from ren_sec.agents.orchestrator import Orchestrator
from ren_sec.agents.schemas import JobState


def main(ticker: str = "NVDA", years_back: int = 2) -> int:
    print(f"[eval] {ticker}, last {years_back} fiscal years")
    print("[eval] this will take ~7-15 minutes — first run downloads the filings")

    last_status: str | None = None
    started = time.perf_counter()
    state_times: dict[str, float] = {}

    def on_event(state: JobState) -> None:
        nonlocal last_status
        if state.status != last_status:
            elapsed = time.perf_counter() - started
            state_times[state.status] = elapsed
            print(f"[{elapsed:6.1f}s] {state.status:<11s}  {state.current_step}")
            last_status = state.status
        elif state.current_step:
            elapsed = time.perf_counter() - started
            print(f"[{elapsed:6.1f}s] {state.status:<11s}  {state.current_step}")

    orch = Orchestrator()
    final = orch.run(ticker, years_back=years_back, on_event=on_event)

    total = time.perf_counter() - started
    print(f"\n[eval] complete in {total:.1f}s")

    # --- Summary --------------------------------------------------------
    print("\n=== summary ===")
    print(f"job_id:      {final.job_id}")
    print(f"ticker:      {final.ticker}")
    print(f"status:      {final.status}")
    print(f"audit retries used: {final.audit_retries}")

    for year, risks in sorted(final.risks_by_year.items(), reverse=True):
        verdict = final.audits_by_year.get(year)
        print(f"\nFY{year}: {len(risks)} grounded risks")
        if verdict:
            print(f"  audit: {'ACCEPT' if verdict.accepted else 'REJECT'} — {verdict.reason}")
        by_cat: dict[str, int] = {}
        for r in risks:
            by_cat[r.category.value] = by_cat.get(r.category.value, 0) + 1
        for cat, n in sorted(by_cat.items(), key=lambda kv: -kv[1]):
            print(f"  {cat:<14s} {n}")

    print("\n=== evolution ===")
    for report in final.evolution:
        kinds: dict[str, int] = {"added": 0, "removed": 0, "reworded": 0, "unchanged": 0}
        for c in report.changes:
            kinds[c.kind] = kinds.get(c.kind, 0) + 1
        print(f"\nFY{report.current_year} vs FY{report.prior_year}: "
              f"added={kinds['added']} removed={kinds['removed']} "
              f"reworded={kinds['reworded']} unchanged={kinds['unchanged']}")
        print(f"narrative: {report.narrative}")

    # --- Persist for submission write-up -------------------------------
    out_dir = _ROOT / "data" / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ticker.lower()}_eval.json"
    out_path.write_text(final.model_dump_json(indent=2))
    print(f"\n[eval] full JSON dumped to {out_path}")

    return 0 if final.status == "done" else 1


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    years = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    raise SystemExit(main(ticker, years))
