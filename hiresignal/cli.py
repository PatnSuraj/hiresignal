"""HireSignal command line. Day to day you only need the dashboard. Searches run only when you start them.

  hiresignal start                    open the dashboard (same as double-clicking "Start HireSignal.command")
  hiresignal run                      one search now, from the Terminal
  hiresignal schedule off             remove the automatic search an older version set up
  hiresignal import-resumes PATH      learn from past resumes (a .zip or a folder of PDF/Word files)
  hiresignal train-fraud              retrain the fake-job detector
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("HIRESIGNAL_HOME", Path(__file__).resolve().parent.parent))


def cmd_start(a):
    from .web import main as web_main
    web_main()


def cmd_run(a):
    from .engine import Engine
    eng = Engine(ROOT)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    r = eng.find()
    print(f"{stamp}  {json.dumps(r)}")


def cmd_schedule(a):
    from . import schedule
    if a.action == "on":
        print("Automatic searching was removed: HireSignal searches only when you click Search.")
    elif a.action == "off":
        print("Automatic search:", schedule.uninstall())
    else:
        print("Automatic search:", schedule.status())


def cmd_import(a):
    from .engine import Engine
    from .history import import_resumes
    eng = Engine(ROOT)
    r = import_resumes(a.path, eng.store, eng.master())
    st = eng.retrain()
    eng.rescore()
    print(f"Read {r['resumes_read']} resumes ({r['added']} new). Decision model now learns from {st.get('positives', 0)} jobs you chose.")


def cmd_train(a):
    from .fraud import train
    m = train(a.csv, ROOT / "models")
    print(json.dumps(m.metrics, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hiresignal", description="AI job-search copilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("start").set_defaults(f=cmd_start)
    p = sub.add_parser("run"); p.add_argument("--now", action="store_true", help=argparse.SUPPRESS); p.set_defaults(f=cmd_run)
    p = sub.add_parser("schedule"); p.add_argument("action", choices=["on", "off", "status"]); p.set_defaults(f=cmd_schedule)
    p = sub.add_parser("import-resumes"); p.add_argument("path"); p.set_defaults(f=cmd_import)
    p = sub.add_parser("train-fraud"); p.add_argument("--csv", default=str(ROOT / "models" / "fake_job_postings.csv.gz")); p.set_defaults(f=cmd_train)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
