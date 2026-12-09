"""Capture the full parser and GPU-independent PTX suites on each exact revision."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

spec = importlib.util.spec_from_file_location("independent", Path(__file__).with_name("check-independent.py"))
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
table = checks.table()
arm = sys.argv[1]
revision = {"candidate": table["commits"][-1]["commit"], "baseline": table["base"]}[arm]
source = Path("/src")
out = Path("/out/diagnostics/full-cpu") / arm
out.mkdir(parents=True, exist_ok=False)
if checks.f.git(source, "rev-parse", "HEAD") != revision or checks.f.git(source, "status", "--porcelain"):
    raise ValueError("Full suite source mismatch")
args = ["cargo", "+1.99.0", "test", "--lib", "--locked", "--offline", "--no-run",
        "--message-format=json", "-j", "3", "-p", "ptx_parser", "-p", "ptx", "--features", "ptx/ci_build"]
build = checks.f.command(args, out, "build", cwd=source)
if build["returncode"] != 0:
    raise RuntimeError("Full suite build failed")
results = {}
for target in ["ptx_parser", "ptx"]:
    binary = checks.executable(out / "build.stdout", target)
    filters = ["--skip", "_amdgpu", "--skip", "_cuda"] if target == "ptx" else []
    listing = subprocess.check_output([binary, "--list", *filters], text=True)
    expected = {s.removesuffix(": test") for s in listing.splitlines() if s.endswith(": test")}
    (out / (target + ".list")).write_text(listing)
    os.environ["TEST_PTX_LLVM_FAIL_DIR"] = str(out / "actual-llvm")
    run = checks.f.command([binary, *filters, "--test-threads=1", "--color", "never"], out, target, cwd=source)
    output = (out / (target + ".stdout")).read_text()
    statuses = dict(re.findall(r"^test (.+?) \.\.\. (ok|FAILED|ignored)\b", output, re.M))
    if not expected or expected != statuses.keys() or run["returncode"] not in [0, 101]:
        raise RuntimeError("Incomplete " + target + " results")
    results[target] = statuses
checks.f.write(out / "RESULT.json", {"source": revision, "tests": results})
