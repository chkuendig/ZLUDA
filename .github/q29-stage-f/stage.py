"""Validate source and SDK pins around the existing helper regeneration."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PLAN = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ['GITHUB_WORKSPACE'])
SOURCE = WORKSPACE/'source'
OUT = WORKSPACE/'out/stage-f'
PINS = json.loads((PLAN/'pins.json').read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def prepare():
    assert subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()==PINS['source']
    assert not subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain'])
    patch = PLAN/'AS4-DESCRIPTORS.diff'
    cpp = SOURCE/'ptx/lib/zluda_ptx_impl.cpp'
    shim = SOURCE/'ptx/lib/zluda_ptx_impl_shfl.ll'
    assert digest(patch)==PINS['revert_sha256']
    assert digest(cpp)==PINS['before_sha256'] and digest(shim)==PINS['shim_sha256']
    subprocess.run(['git','apply','--check',str(patch)],cwd=SOURCE,check=True)
    subprocess.run(['git','apply',str(patch)],cwd=SOURCE,check=True)
    assert digest(cpp)==PINS['after_sha256']
    assert subprocess.check_output(['git','-C',str(SOURCE),'diff','--name-only'],text=True).splitlines()==['ptx/lib/zluda_ptx_impl.cpp']
    OUT.mkdir(parents=True)
    helper = PLAN/'regenerate.py'
    assert digest(helper)==PINS['regenerate_sha256']
    for path in (cpp,shim,helper):
        shutil.copyfile(path,OUT/path.name)
    index = PLAN/'TOOLCHAIN-PACKAGES.json'
    assert digest(index)==PINS['packages_sha256']
    temp = Path(os.environ['RUNNER_TEMP'])/'q29-sdk'
    temp.mkdir()
    for row in json.loads(index.read_bytes()):
        filename = row['Filename']
        pkg = temp/Path(filename).name
        subprocess.run(['curl','--fail','--location','--retry','2','--max-time','240','--output',
                        str(pkg),'https://repo.radeon.com/rocm/apt/7.2.4/'+filename],check=True)
        assert pkg.stat().st_size==int(row['Size']) and digest(pkg)==row['SHA256']
        subprocess.run(['dpkg-deb','-x',str(pkg),str(temp)],check=True)
        pkg.unlink()


def verify_tools(sdk,ocml):
    for name,sha in PINS['sdk']['tools'].items():
        assert digest(sdk/'llvm/bin'/name)==sha
    assert digest(ocml)==PINS['sdk']['ocml_sha256']
    assert digest(sdk/'include/hip/hip_version.h')==PINS['sdk']['hip_version_sha256']


def finish():
    receipt = json.loads((OUT/'BITCODE-OK.json').read_text())
    assert receipt['status']=='BOTH_HELPERS_REGENERATED_AND_VERIFIED'
    assert receipt['source_cpp_sha256']==PINS['after_sha256']
    assert receipt['source_shim_sha256']==PINS['shim_sha256']
    assert all(receipt[key]==value for key,value in PINS['sdk'].items())
    copies = {'normal':'zluda_ptx_impl.bc','constrained':'zluda_ptx_impl_constrained.bc'}
    for mode,name in copies.items():
        row = receipt['variants'][mode]
        source = OUT/'out'/name
        assert row['sha256']==digest(source) and row['bytes']==source.stat().st_size
        assert row['sha256']!=PINS['published'][mode]['sha256']
        shutil.copyfile(source,OUT/name)
    (OUT/'SOURCE-PROOF.json').write_text(json.dumps({
        'source':PINS['source'],'patch_sha256':PINS['revert_sha256'],
        'post_patch_cpp_sha256':PINS['after_sha256'],'toolchain':PINS['sdk'],
        'workflow':{key:os.environ[key] for key in
        ('GITHUB_SHA','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','GITHUB_REF','RUNNER_ENVIRONMENT')}
        },indent=2)+'\n')


if __name__=='__main__':
    action,*args = sys.argv[1:]
    {'prepare':prepare,'verify_tools':verify_tools,'finish':finish}[action](*map(Path,args))
