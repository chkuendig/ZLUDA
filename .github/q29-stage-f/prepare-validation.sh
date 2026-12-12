#!/usr/bin/env bash
set -euo pipefail
test "$RUNNER_ENVIRONMENT" = github-hosted
test "$GITHUB_REPOSITORY" = chkuendig/ZLUDA
test "$GITHUB_REF" = refs/heads/ci/q29-stage-f-20261212
cd "$GITHUB_WORKSPACE"
plan=control/.github/q29-stage-f
mkdir -p out/stage-f
test "$(git -C proton rev-parse HEAD)" = 799caed86a971786a0697e7dbe2b35e2df37d171
git init -q source
git -C source remote add origin https://github.com/chkuendig/ZLUDA.git
git -C source lfs install --local --skip-smudge
python3 - "$plan/CANDIDATE.json" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys

pins=json.loads(Path(sys.argv[1]).read_text())
def git(*args):
    return subprocess.check_output(['git','-C','source',*args],text=True).strip()

for name in ('F','E'):
    row=pins['arms'][name]
    git('fetch','--no-tags','--depth=1','origin',row['ref'])
    assert git('rev-parse','FETCH_HEAD')==row['commit']
    assert git('rev-parse','FETCH_HEAD^{tree}')==row['tree']
    git('update-ref','refs/q29/'+name,row['commit'])
git('checkout','--detach',pins['arms']['F']['commit'])
git('submodule','update','--init','--depth=1','--jobs=3','--','ext/llvm-project','ext/HiGHS')
for name,row in pins['arms'].items():
    assert git('rev-parse',row['commit']+':ext/llvm-project')==pins['llvm']
    assert git('rev-parse',row['commit']+':ext/HiGHS')==pins['highs']
for name,pin in [('ext/llvm-project',pins['llvm']),('ext/HiGHS',pins['highs'])]:
    assert git('-C',name,'rev-parse','HEAD')==pin
assert hashlib.sha256((Path(sys.argv[1]).parent.parent/'q29-validation/LINUX-GOLDENS.patch').read_bytes()).hexdigest()==pins['goldens_sha256']
PY
# Fetch the separate LFS contents for both exact arms before entering the build.
for ref in refs/q29/F refs/q29/E; do
    git -C source lfs fetch origin "$ref" --include='ptx/lib/*.bc,llvm_zluda/src/device-libs/ockl.bc' --exclude=
done
