import hashlib
import json
import os
from pathlib import Path
import subprocess as S
import datetime

def sha(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def write(path,x):
    Path(path).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')

def git(root,*args):
    return S.check_output(['git','-C',str(root),*args],text=True).strip()

def command(argv,out,label,*,cwd=None,env=None,timeout=None):
    out=Path(out); start=datetime.datetime.now(datetime.timezone.utc).isoformat()
    with (out/(label+'.stdout')).open('xb') as stdout, (out/(label+'.stderr')).open('xb') as stderr:
        try:
            rc=S.run(argv,cwd=cwd,env=env,stdout=stdout,stderr=stderr,timeout=timeout).returncode
        except S.TimeoutExpired:
            rc=124
    return dict(argv=list(map(str,argv)),returncode=rc,started=start,finished=datetime.datetime.now(datetime.timezone.utc).isoformat())

def inventory(root):
    result={}
    for p in sorted(Path(root).rglob('*')):
        k=p.relative_to(root).as_posix()
        if p.is_symlink():
            target=os.readlink(p)
            assert not Path(target).is_absolute() and p.resolve().is_relative_to(Path(root).resolve())
            result[k]=dict(kind='symlink',target=target)
        elif p.is_file():
            result[k]=dict(kind='file',bytes=p.stat().st_size,sha256=sha(p),mode=p.stat().st_mode&0o777)
        elif not p.is_dir():
            raise AssertionError('Unexpected file '+k)
    return result

def verify_plan(plan):
    value=load(Path(plan)/'pins.json')
    for name,digest in value['patch_hashes'].items():
        assert sha(Path(plan)/name)==digest,name
    return value
