#!/usr/bin/env bash
set -euo pipefail
test "$RUNNER_ENVIRONMENT" = github-hosted
test "$GITHUB_REPOSITORY" = chkuendig/ZLUDA
test "$GITHUB_REF" = refs/heads/ci/q29-stage-f-regen-20261212
python3 control/.github/q29-stage-f/stage.py prepare
sdk="$RUNNER_TEMP/q29-sdk/opt/rocm-7.2.4"
out="$GITHUB_WORKSPACE/out/stage-f"
ocml="$sdk/amdgcn/bitcode/ocml.bc"
if [ ! -f "$ocml" ]; then
    ocml="$sdk/llvm/amdgcn/bitcode/ocml.bc"
fi
python3 control/.github/q29-stage-f/stage.py verify_tools "$sdk" "$ocml"
python3 "$out/regenerate.py" "$out" "$sdk/llvm/bin" "$ocml"
python3 control/.github/q29-stage-f/stage.py finish
