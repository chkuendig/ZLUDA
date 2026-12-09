"""Run the same focused PTX checks against native Windows compiler output."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

plan = Path(__file__).with_name("check-independent.py")
spec = spec_from_file_location("independent", plan)
independent = module_from_spec(spec)
spec.loader.exec_module(independent)
binary = independent.executable("../windows-build.jsonl", "ptx")
out = Path("../windows-results")
out.mkdir()
listing = subprocess.check_output([binary, "--list"], text=True)
selected = independent.selected_names(listing, independent.PTX_TESTS)
results = []
for index, name in enumerate(selected):
    p = subprocess.run([binary, name, "--exact", "--nocapture", "--test-threads=1"],
                       capture_output=True, text=True)
    (out / f"{index}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    results.append({"name": name, "returncode": p.returncode,
                    "pass": p.returncode == 0 and "1 passed; 0 failed;" in p.stdout})
(out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
assert len(results) == 21 and all(entry["pass"] for entry in results), results
