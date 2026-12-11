"""Executer for isolated GitHub-hosted source checkouts. Never touches source branches."""
import os, sys, re, shutil, subprocess as S
from pathlib import Path
from common import *

ROOT=Path(os.environ['GITHUB_WORKSPACE'])
PLAN=ROOT/'control/.github/q29-validation'
WORK=Path(os.environ['RUNNER_TEMP'])/'q29'
SOURCE=ROOT/'source'
VALUE=verify_plan(PLAN)
ROWS=VALUE['rows']
REF='refs/heads/ci/q29-validation-20261211'
assert os.environ['GITHUB_REPOSITORY']=='chkuendig/ZLUDA'
assert os.environ['GITHUB_REF']==REF and os.environ['RUNNER_ENVIRONMENT']=='github-hosted'
GROUPS={'fork':['control','minimized','min-probe'],'master':['master-probe','710','710-with-714']}
LFS=['llvm_zluda/src/device-libs/ockl.bc','ptx/lib/zluda_ptx_impl.bc','ptx/lib/zluda_ptx_impl_constrained.bc']
PROBE='zluda/src/impl/test_q29_alloc_host_v2.rs'
PROBE_PATHS=['zluda/src/impl/mod.rs',PROBE]

def run_git(*args): S.run(['git','-C',str(SOURCE),*args],check=True)

def source_proof(name):
    row=ROWS[name]
    assert git(SOURCE,'rev-parse','HEAD')==row['commit']
    assert git(SOURCE,'rev-parse','HEAD^{tree}')==row['source_tree']
    for path,oid in row['objects'].items():
        assert git(SOURCE,'rev-parse','HEAD:'+path)==oid,(name,path)
    assert git(SOURCE,'write-tree')==row['test_tree'],(name,'overlay tree')
    assert not git(SOURCE,'diff','--name-only'),(name,'unstaged modifications')
    assert not git(SOURCE,'ls-files','--others','--exclude-standard'),(name,'untracked files')
    changed=git(SOURCE,'diff','--cached','--name-only','HEAD').splitlines()
    if row['overlay']=='golden':
        assert len(changed)==204 and all(x.startswith('ptx/src/test/ll/') and x.endswith('.ll') for x in changed)
        assert git(SOURCE,'rev-parse',row['test_tree']+':ptx/src/test/ll')==VALUE['expected_golden_tree']
    elif row['overlay']=='probe':
        assert changed==PROBE_PATHS
        assert git(SOURCE,'rev-parse',':'+PROBE)==VALUE['probe_blob']
        assert sha(SOURCE/PROBE)==VALUE['patch_hashes']['test_q29_alloc_host_v2.rs']
    else: assert not changed
    if name=='control':
        assert git(SOURCE,'rev-parse','HEAD:ptx/src/test/ll')==VALUE['expected_golden_tree']
    lfs={}
    for path in LFS:
        pointer=S.check_output(['git','-C',str(SOURCE),'show','HEAD:'+path])
        match=re.search(rb'oid sha256:([a-f0-9]{64})\nsize (\d+)',pointer)
        assert match,(name,path,'missing LFS pointer')
        actual=SOURCE/path
        assert actual.stat().st_size==int(match[2])
        with actual.open('rb') as stream:assert stream.read(2)==b'BC'
        assert sha(actual)==match[1].decode(),(name,path,'LFS mismatch')
        lfs[path]={'sha256':match[1].decode(),'bytes':int(match[2]),'pointer_blob':git(SOURCE,'rev-parse','HEAD:'+path)}
    links={}
    for path in ['ext/llvm-project','ext/HiGHS']:
        expected=row['objects'][path]
        assert git(SOURCE/path,'rev-parse','HEAD')==expected
        assert not git(SOURCE/path,'status','--porcelain','--untracked-files=all')
        links[path]={'commit':expected,'url':git(SOURCE/path,'remote','get-url','origin')}
    return dict(arm=name,commit=row['commit'],source_tree=row['source_tree'],test_tree=row['test_tree'],
                overlay=row['overlay'],changed_paths=changed,objects=row['objects'],lfs=lfs,gitlinks=links,
                source_ref=row['ref'],llvm=row['objects']['ext/llvm-project'])

def checkout(name):
    row=ROWS[name]
    # Destructive only inside this newly created disposable CI checkout.
    run_git('reset','--hard')
    run_git('-c','core.hooksPath=/dev/null','checkout','--detach',row['commit'])
    assert git(SOURCE,'rev-parse','HEAD')==row['commit']
    run_git('submodule','sync','--recursive')
    run_git('submodule','update','--init','--depth=1','--jobs=3','--','ext/llvm-project','ext/HiGHS')
    run_git('lfs','pull','origin','--include='+','.join(LFS),'--exclude=')
    if row['overlay']=='golden':
        patch=PLAN/'LINUX-GOLDENS.patch'
        run_git('apply','--index','--check',str(patch))
        run_git('apply','--index',str(patch))
    elif row['overlay']=='probe':
        patch=PLAN/'P02-PROBE.patch'
        run_git('apply','--index','--check',str(patch))
        run_git('apply','--index',str(patch))
        dest=SOURCE/PROBE
        assert not dest.exists()
        shutil.copyfile(PLAN/'test_q29_alloc_host_v2.rs',dest)
        run_git('add','--',PROBE)
    return source_proof(name)

def prepare(group):
    assert not SOURCE.exists()
    SOURCE.mkdir(); run_git('init','-q');run_git('remote','add','origin','https://github.com/chkuendig/ZLUDA.git')
    run_git('config','core.autocrlf','false');run_git('lfs','install','--local','--skip-smudge')
    out=ROOT/'out'/group;out.mkdir(parents=True,exist_ok=False)
    checked={}
    for name in GROUPS[group]:
        row=ROWS[name]
        run_git('fetch','--no-tags','--depth=1','origin',row['ref'])
        assert git(SOURCE,'rev-parse','FETCH_HEAD')==row['commit'],(name,'remote moved')
        assert git(SOURCE,'rev-parse','FETCH_HEAD^{tree}')==row['source_tree']
        run_git('update-ref','refs/q29/'+name,row['commit'])
        checked[name]={'ref':row['ref'],'commit':row['commit'],'tree':row['source_tree']}
    write(out/'REMOTE-PREFLIGHT.json',checked)
    write(out/'RUN.json',dict(group=group,repository=os.environ['GITHUB_REPOSITORY'],
          ref=os.environ['GITHUB_REF'],controller_sha=os.environ['GITHUB_SHA'],
          run_id=os.environ['GITHUB_RUN_ID'],attempt=os.environ['GITHUB_RUN_ATTEMPT'],
          runner_environment=os.environ['RUNNER_ENVIRONMENT'],job=os.environ['GITHUB_JOB'],
          plan_sha256=sha(PLAN/'pins.json')))
    first=GROUPS[group][0]
    # An empty repository has no HEAD to reset; first checkout itself is safe.
    run_git('checkout','--detach',ROWS[first]['commit'])
    write(out/'INITIAL-SOURCE.json',checkout(first))
    assert sha(SOURCE/'.github/workflows/rocm_setup_build.sh')==VALUE['patch_hashes']['rocm_setup_build.sh']

def docker_args(group,out,network):
    image=f"q29-{group}:{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    cmd=['docker','run','--rm','--platform','linux/amd64','--cpus=3','--memory=10g','--memory-swap=10g','--network',network,
         '-v',f'{SOURCE}:/src:ro','-v',f'{PLAN}:/plan:ro','-v',f'{WORK}/tools:/tools',
         '-v',f'{WORK}/target:/target','-v',f'{WORK}/ccache:/ccache','-v',f'{out}:/out','-w','/src']
    env={'PATH':'/tools/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
         'RUSTUP_HOME':'/tools/rustup','CARGO_HOME':'/tools/cargo','CARGO_TARGET_DIR':'/target',
         'CARGO_BUILD_JOBS':'3','CMAKE_BUILD_PARALLEL_LEVEL':'3','CARGO_INCREMENTAL':'0',
         'LD_LIBRARY_PATH':'/opt/rocm/lib','GIT_OPTIONAL_LOCKS':'0','PYTHONDONTWRITEBYTECODE':'1',
         'SCCACHE_PATH':'/usr/bin/ccache','CCACHE_DIR':'/ccache','CCACHE_CONFIGPATH':'/ccache/ccache.conf',
         'GIT_CONFIG_COUNT':'3',
         **{k:os.environ[k] for k in ['GITHUB_REPOSITORY','GITHUB_REF','GITHUB_SHA','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','GITHUB_JOB']}}
    for i,p in enumerate(['/src','/src/ext/llvm-project','/src/ext/HiGHS']):
        env[f'GIT_CONFIG_KEY_{i}']='safe.directory';env[f'GIT_CONFIG_VALUE_{i}']=p
    for k,v in env.items():cmd+=['-e',k+'='+v]
    return cmd+[image]

def fetch(group):
    out=ROOT/'out'/group
    S.run(docker_args(group,out,'bridge')+['bash','-euc','cargo +1.99.0 fetch --locked 2>&1 | tee /out/fetch.log; test "${PIPESTATUS[0]}" = 0'],check=True)

def run_arm(group,name):
    out=ROOT/'out'/group/name
    out.mkdir(exist_ok=False)
    proof=checkout(name)
    write(out/'SOURCE.json',proof)
    free=shutil.disk_usage('/').free
    write(out/'DISK.json',{'free_bytes':free,'required_bytes':20*2**30})
    assert free>=20*2**30,'Capacity too low for next source arm'
    # Fresh source package artifacts; preserve LLVM build directory and pinned-content
    # compiler cache within this runner, never restore cross-run compiled objects.
    rc=S.run(docker_args(group,out,'none')+['python3','/plan/inside.py',name]).returncode
    assert source_proof(name)==proof,'Source changed during build'
    receipt=load(out/'RESULT.json') if (out/'RESULT.json').exists() else {'passed':False,'error':'missing result'}
    if (out/'capsule.tar.gz').exists():
        receipt['archive_sha256']=sha(out/'capsule.tar.gz')
    receipt['container_returncode']=rc
    receipt['passed']=rc==0 and receipt['passed'] and 'archive_sha256' in receipt
    write(out/'HOST-RESULT.json',receipt)
    return receipt

def main():
    group,mode=sys.argv[1:]
    assert group in GROUPS
    if mode=='prepare': prepare(group)
    elif mode=='fetch': fetch(group)
    else:
        selected=GROUPS[group] if group=='fork' else (['master-probe'] if mode=='probe' else ['710','710-with-714'])
        assert mode in ('all','probe','d')
        results={}
        for name in selected:
            results[name]=run_arm(group,name)
        out=ROOT/'out'/group
        if group=='fork':
            # Compare actual, unmodified outputs; this also retains all failures.
            from compare import compare
            results['comparison']=compare(out/'control',out/'minimized',out/'COMPARISON.json')
        write(out/(mode.upper()+'-RESULT.json'),results)
        assert all(x['passed'] for x in results.values()),'Incomplete or failing validation; inspect receipts'
if __name__=='__main__':main()
