"""Run the four required requests of the assignment in one go.

    python scripts/run_required.py            # writes results/result_*.json
    python scripts/run_required.py --out-dir my_results

Uses the LLM configured in .env (run scripts/check_llm.py first). The first three runs share
one fresh session file, so the follow-up requests keep earlier constraints, exactly like:

    python run.py --scene datasets/case_a.json --session <s> --request "..." --out results/result_A.json
    python run.py --scene datasets/case_a.json --session <s> --request "..." --out results/result_B.json
    python run.py --scene datasets/case_a.json --session <s> --request "..." --out results/result_B_clearance.json
    python run.py --scene datasets/case_c.json --request "..." --out results/result_C.json

Works the same on macOS, Linux and Windows. Exit code 0 when all four runs succeed; 1 if any run
failed or ended with status "error" (for example no API key). The result files are still written.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNS = [
    ("result_A.json", "datasets/case_a.json", "Find three routes and recommend the shortest.", True),
    ("result_B.json", "datasets/case_a.json", "Use case B obstacles and limit altitude to 4 m.", True),
    ("result_B_clearance.json", "datasets/case_a.json",
     "Now find the route with the greatest clearance among the feasible routes.", True),
    ("result_C.json", "datasets/case_c.json", "Find the shortest route from start to goal.", False),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--log", type=Path, default=None,
                    help="one JSON-lines log for all four runs (default: logs/run-<time>-<id>.jsonl per run)")
    args = ap.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else Path.cwd() / args.out_dir

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp) / "session.json"          # fresh session every time
        for name, scene, request, use_session in RUNS:
            out = out_dir / name
            cmd = [sys.executable, str(ROOT / "run.py"), "--scene", str(ROOT / scene),
                   "--request", request, "--out", str(out)]
            if use_session:
                cmd += ["--session", str(session)]
            if args.log:
                cmd += ["--log", str(args.log)]
            print(f"\n>>> {name}: {request}")
            code = subprocess.run(cmd, cwd=ROOT).returncode
            if code != 0 or not out.exists():
                print(f"!!! {name}: run.py exited with {code}")
                ok = False
                continue
            r = json.loads(out.read_text(encoding="utf-8"))
            routes = ", ".join(f"{x['length_m']} m / {x['min_clearance_m']} m" for x in r["routes"]) or "none"
            print(f"    status={r['status']}  attempts={r['attempts']}  routes (length / clearance): {routes}")
            if r["status"] == "error":
                ok = False
                print(f"    error: {r['error']['code']}: {r['error']['message']}")
    if ok:
        print("\nAll four results written to", out_dir)
    else:
        print("\nResults written to", out_dir, "but at least one run failed or returned status error; "
              "see the messages above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
