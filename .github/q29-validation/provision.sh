#!/bin/bash
set -euo pipefail
group="${1:?group}"
test "$RUNNER_ENVIRONMENT" = github-hosted
test "$GITHUB_REPOSITORY" = chkuendig/ZLUDA
test "$GITHUB_REF" = refs/heads/ci/pr710-texref-format-20261212
root="$GITHUB_WORKSPACE"
plan="$root/control/.github/q29-validation"
work="$RUNNER_TEMP/q29"
out="$root/out/$group"
mkdir -p "$work"/{tools,target,ccache,context} "$out"
test -z "$(find "$work/target" -mindepth 1 -print -quit)"
test -z "$(find "$work/ccache" -mindepth 1 -print -quit)"
python3 - "$out" <<'PY'
import shutil,json,subprocess,sys
from pathlib import Path
free=shutil.disk_usage('/').free
(Path(sys.argv[1])/'DISK-BEFORE.json').write_text(json.dumps(dict(free_bytes=free,required_bytes=54*2**30,df=subprocess.check_output(['df','-B1','/'],text=True)),indent=2)+'\n')
assert free>=54*2**30,'Insufficient cold-build space'
PY
ubuntu=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["ubuntu"])' "$plan/images.json")
rust=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["rust"])' "$plan/images.json")
docker pull --platform linux/amd64 "$ubuntu"
docker pull --platform linux/amd64 "$rust"
c=$(docker create --platform linux/amd64 "$rust")
trap 'docker rm "$c" >/dev/null 2>&1 || true' EXIT
docker cp "$c:/usr/local/cargo/." "$work/tools/cargo"
docker cp "$c:/usr/local/rustup/." "$work/tools/rustup"
docker rm "$c"; trap - EXIT
cp "$plan/rocm_setup_build.sh" "$work/context/"
cat > "$work/context/Dockerfile" <<'DOCKER'
ARG BASE
FROM ${BASE}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build git git-lfs python3 pkg-config libssl-dev libnuma-dev curl wget ca-certificates gnupg binutils zstd ccache
COPY rocm_setup_build.sh /tmp/rocm_setup_build.sh
RUN bash /tmp/rocm_setup_build.sh 6.3.4
DOCKER
image="q29-${group}:${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
docker build --platform linux/amd64 --build-arg "BASE=$ubuntu" -t "$image" "$work/context" 2>&1 | tee "$out/provision.log"
docker image inspect "$ubuntu" "$rust" "$image" > "$out/IMAGES.json"
