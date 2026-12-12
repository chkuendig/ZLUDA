"""Record the exact source, LFS bytes, and validation-only golden overlay."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path('/work')
SRC = ROOT/'source'
PLAN = ROOT/'control/.github/q29-stage-f'
PINS = json.loads((PLAN/'CANDIDATE.json').read_text())
name = sys.argv[1]
row = PINS['arms'][name]


def git(*args):
    return subprocess.check_output(['git','-C',str(SRC),*args],text=True).strip()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


assert git('rev-parse','HEAD')==row['commit'] and git('rev-parse','HEAD^{tree}')==row['tree']
assert git('write-tree')==row['test_tree']
assert not git('diff','--name-only') and not git('ls-files','--others','--exclude-standard')
llvm = git('rev-parse','HEAD:ext/llvm-project')
assert llvm==PINS['llvm'] and git('-C','ext/llvm-project','rev-parse','HEAD')==llvm
for path,sha in row['files'].items():
    assert digest(SRC/path)==sha
    if path.endswith('.bc'):
        pointer = git('show','HEAD:'+path)
        match = re.fullmatch(r'version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)',pointer)
        assert match and match[1]==sha and int(match[2])==(SRC/path).stat().st_size
print(json.dumps({'arm':name,'commit':row['commit'],'tree':row['tree'],'test_tree':row['test_tree'],
                  'llvm':llvm,'source_files':row['files']},indent=2))
