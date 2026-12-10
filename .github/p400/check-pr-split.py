"""Compare both scoped PRs with their upstream vectorAdd control on native Windows."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

spec = spec_from_file_location("suite", Path(__file__).with_name("check-independent.py"))
suite = module_from_spec(spec)
spec.loader.exec_module(suite)
rows = [
    ("jc2", "f58111293c2d8d6a6dc7f59dd21591f069e504ca"),
    ("upstream", "f483e6289378363aaeea43dbe9456698420fb945"),
    ("reachability", "c5222451aba27185fc525ea988a07023314afce1"),
]
vector = "test::_Z9vectorAddPKfS0_Pfi_ptx"
reach_tests = ["kernel_rooted_calls", "unreachable_call_does_not_keep_callee", "reachable_declarations_keep_source_order"]
controls = [vector, "test::vectorAdd_kernel64_ptx", "test::vectorAdd_11_ptx"]
out = Path("../split-results")
out.mkdir()
for label, commit in rows:
    subprocess.run(["git", "checkout", "--detach", commit], check=True)
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == commit
    assert subprocess.check_output(["git", "-C", "ext/llvm-project", "rev-parse", "HEAD"], text=True).strip() == "ca1f2d04a41ceab20cc9e0bb8214b3e6be873a0b"
    if label == "jc2":
        fixtures = list(Path("ptx/src/test/ll").glob("*.ll"))
        assert fixtures and all(b"\r\n" not in f.read_bytes() for f in fixtures)
    folder = out / label
    folder.mkdir()
    packages = {"ptx": controls}
    if label == "jc2":
        packages = {"ptx_parser": suite.PARSER_TESTS, "ptx": [n for n in suite.PTX_TESTS if n not in reach_tests]}
    elif label == "reachability":
        packages = {"ptx": reach_tests + controls}
    results = []
    for package, tests in packages.items():
        metadata = folder / (package + "-build.jsonl")
        command = ["cargo", "+1.99.0", "test", "--locked", "--lib", "-p", package, "--no-run", "--message-format=json", "-j", "3"]
        if package == "ptx":
            command.extend(["--features", "ci_build"])
        with metadata.open("w", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, check=True)
        exe = suite.executable(metadata, package)
        listing = subprocess.check_output([exe, "--list"], text=True)
        for name in suite.selected_names(listing, tests):
            result = subprocess.run([exe, name, "--exact", "--test-threads=1", "--nocapture"], text=True, capture_output=True)
            output = result.stdout + result.stderr
            (folder / (str(len(results)) + ".log")).write_text(output, encoding="utf-8")
            expected_failure = name == vector and label != "reachability"
            verified = (result.returncode != 0 and "1 failed" in output and "entered unreachable code" in output) if expected_failure else (result.returncode == 0 and "1 passed; 0 failed;" in output)
            results.append(dict(test=name, expected_failure=expected_failure, returncode=result.returncode, verified=verified))
    (folder / "results.json").write_text(json.dumps(dict(commit=commit, tests=results), indent=2))
    print(label, commit, [(r["test"], r["returncode"]) for r in results], flush=True)
assert all(row["verified"] for path in out.glob("*/results.json") for row in json.loads(path.read_text())["tests"])
