"""Drive the Streamlit dashboard headlessly and assert it never raises.

`streamlit.testing.v1.AppTest` executes ``app/streamlit_app.py`` for real (widgets,
callbacks, charts), which is the only way to catch the failure modes a unit test
misses: a ``SETTINGS`` attribute that does not exist, a dataframe column the chart
no longer has, a tab that only runs after a button press.

Run: ``.venv/bin/python tools/smoke_ui.py``
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
os.environ.setdefault("MONGO_URI", "")
os.environ.setdefault("DB_BACKEND", "sqlite")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")
failures: list[str] = []


def report(label: str, at: AppTest) -> None:
    if at.exception:
        for e in at.exception:
            failures.append(f"{label}: {str(e.value)[:400]}")
            print(f"  !! {label} EXCEPTION: {str(e.value)[:300]}")
    elif at.error:
        for e in at.error:
            failures.append(f"{label}: error element {e.value[:200]}")
            print(f"  !! {label} ERROR: {e.value[:200]}")
    else:
        print(f"  ok {label}: {len(at.metric)} metrics, {len(at.dataframe)} tables, "
              f"{len(at.plotly_chart) if hasattr(at, 'plotly_chart') else '?'} charts, "
              f"{len(at.markdown)} markdown")


def main() -> int:
    at = AppTest.from_file(APP, default_timeout=900)

    print("1) cold start (no webcam in this sandbox -> must degrade, not crash)")
    at.run()
    report("cold start", at)
    print("   titles:", [t.value for t in at.title][:3])
    print("   warnings:", [w.value[:70] for w in at.warning][:2])
    print("   headline metrics:", [(m.label, m.value) for m in at.metric][:6])

    print("\n2) video tab -> bundled demo clip, 10 s")
    at.slider[0].set_value(10.0)
    at.run()
    report("slider set", at)
    buttons = [b.label for b in at.button]
    print("   buttons:", buttons)
    target = next((b for b in at.button if "demo clip" in b.label and "live loop" not in b.label), None)
    if target is None:
        failures.append("video tab: no 'use bundled demo clip' button")
        print("   !! no demo button")
    else:
        target.click()
        at.run()
        report("demo clip run", at)
        print("   post-run metrics:", [(m.label, m.value) for m in at.metric][:10])
        print("   captions:", [c.value[:80] for c in at.caption][:5])

    print("\n3) recommendations tab")
    radio = at.sidebar.radio
    if radio:
        print("   sidebar radio options:", radio[0].options)
    rec = next((b for b in at.button if "bandit" in b.label.lower()), None)
    if rec is not None:
        rec.click()
        at.run()
        report("bandit ask", at)

    print("\n4) engine=api (talks to the running FastAPI service)")
    os.environ["AURA_ENGINE"] = "api"
    os.environ["API_URL"] = os.environ.get("API_URL", "http://localhost:8000")
    at2 = AppTest.from_file(APP, default_timeout=900)
    at2.run()
    report("api engine", at2)
    print("   metrics:", [(m.label, m.value) for m in at2.metric][:8])
    print("   info boxes:", [i.value[:90] for i in at2.info][:3])

    print("\n" + ("PASS — dashboard runs clean" if not failures else f"FAIL — {len(failures)} problem(s)"))
    for f in failures:
        print("   -", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
