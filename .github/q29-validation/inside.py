"""Pinned, GPU-free builds and evidence. Hardware tests are listed, never executed."""
import os, sys, re, shutil, tarfile, subprocess as S
from pathlib import Path
from common import *

SRC=Path('/src'); OUT=Path('/out'); TARGET=Path('/target')
NAME=sys.argv[1]; PLAN=Path('/plan'); VALUE=verify_plan(PLAN); ROW=VALUE['rows'][NAME]
proof=load(OUT/'SOURCE.json')
assert proof['commit']==ROW['commit'] and proof['test_tree']==ROW['test_tree']
assert git(SRC,'rev-parse','HEAD')==ROW['commit'] and git(SRC,'rev-parse','HEAD^{tree}')==ROW['source_tree']
assert os.environ['CARGO_BUILD_JOBS']=='3' and os.environ['CMAKE_BUILD_PARALLEL_LEVEL']=='3'
CARGO=['cargo','+1.99.0']
RESULT={'arm':NAME,'source':proof,'passed':False,'commands':{},'binaries':{},'no_gpu_tests_run':True}
bins={}
def cmd(argv,label,**kw):
    receipt=command(argv,OUT,label,cwd=SRC,**kw)
    RESULT['commands'][label]=receipt
    return receipt

def capture(argv,path):
    text=S.check_output(argv,text=True,stderr=S.STDOUT,timeout=120)
    path.write_text(text)
    return text

def artifact(label,target,test):
    events=[json.loads(x) for x in (OUT/(label+'.stdout')).read_text().splitlines() if x.strip()]
    rows=[e for e in events if e.get('reason')=='compiler-artifact' and e.get('executable')
          and e['target']['name']==target and e['profile']['test']==test]
    assert len(rows)==1,(label,target,len(rows))
    item=rows[0]
    assert item['fresh'] is False,(label,target,'unexpected reused source output')
    path=Path(item['executable']); assert path.is_file() and path.resolve().is_relative_to(TARGET)
    assert item['profile']['debug_assertions'] is True,(label,target,'expected debug profile')
    if target=='ptx': assert 'ci_build' in item['features']
    bins[target]=path
    RESULT['binaries'][target]=dict(path=str(path),sha256=sha(path),features=item['features'],profile=item['profile'],fresh=item['fresh'],package_id=item['package_id'])
    return path

def build(labels,packages,test):
    label=labels[0]
    argv=CARGO+(['test','--lib','--no-run'] if test else ['build','--bin','zoc'])+['--locked','--offline','-j','3','--message-format=json']+packages
    r=cmd(argv,label)
    assert r['returncode']==0,label+' failed'
    for target in labels[1:]:artifact(label,target,test)

def listed(binary,skip=()):
    skipargs=[x for name in skip for x in ('--skip',name)]
    listing=S.check_output([str(binary),'--list',*skipargs],text=True,timeout=90)
    names=[x.removesuffix(': test') for x in listing.splitlines() if x.endswith(': test')]
    assert names and len(names)==len(set(names))
    assert not any(part in name for part in skip for name in names)
    return listing,names,skipargs

def cpu_suite(target):
    binary=bins[target]; skip=('_amdgpu','_cuda') if target=='ptx' else ()
    listing,names,skipargs=listed(binary,skip)
    out=OUT/('cpu-'+target);out.mkdir()
    (out/'TESTS.txt').write_text(listing)
    env=dict(os.environ,TEST_PTX_LLVM_FAIL_DIR=str(out/'llvm-failures'))
    r=command([str(binary),*skipargs,'--nocapture','--test-threads=1','--color','never'],out,'suite',cwd=SRC,env=env,timeout=900)
    text=(out/'suite.stdout').read_text(errors='replace')+(out/'suite.stderr').read_text(errors='replace')
    m=re.search(r'test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;',text)
    counts=dict(zip(('passed','failed','ignored'),map(int,m.groups()))) if m else None
    good=r['returncode']==0 and counts and counts['passed']==len(names) and counts['failed']==counts['ignored']==0
    receipt=dict(command=r,counts=counts,selected_tests=names,skip_filters=list(skip),passed=bool(good),binary_sha256=sha(binary))
    write(out/'RESULT.json',receipt)
    return receipt

def selection(target,suffixes):
    listing,names,_=listed(bins[target])
    (OUT/('TESTS-'+target+'.txt')).write_text(listing)
    selected=[]
    for suffix in suffixes:
        matches=[n for n in names if n==suffix or n.endswith('::'+suffix)]
        assert len(matches)==1,(target,suffix,matches)
        selected.extend(matches)
    assert len(selected)==len(set(selected))
    return {'target':target,'cases':selected,'binary_sha256':sha(bins[target]),'execution':'NOT_RUN; --exact --nocapture later under device guard'}

def zoc_compare_inputs():
    out=OUT/'zoc-outputs';out.mkdir()
    cases=[]
    for i,f in enumerate(VALUE['fixtures']):
        path=SRC/f['path']
        assert git(SRC,'rev-parse','HEAD:'+f['path'])==f['blob'] and sha(path)==f['sha256']
        d=out/f'{i:02d}';d.mkdir()
        argv=[str(bins['zoc']),'--arch','gfx1030','--output-dir='+str(d),str(path)]
        r=command(argv,d,'zoc',cwd=SRC,timeout=180)
        expected=[path.stem+'.'+e for e in ['ll','linked.ll','opt.ll','asm','o','elf']]
        files={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in d.iterdir() if p.name not in ('zoc.stdout','zoc.stderr')}
        good=r['returncode']==0 and set(files)==set(expected) and all(v['bytes']>0 for v in files.values())
        row=dict(input=f,case=f'{i:02d}',command=r,files=files,passed=good)
        write(d/'RESULT.json',row);cases.append(row)
    receipt={'cases':cases,'passed':all(x['passed'] for x in cases),'arch':'gfx1030','binary_sha256':sha(bins['zoc'])}
    write(out/'RESULT.json',receipt)
    return receipt

def llvm_objects():
    # Actual same-runner static-library identities and CMake option inputs.
    rows={}
    for cache in sorted(TARGET.glob('debug/build/llvm_zluda-*/out/build/CMakeCache.txt')):
        root=cache.parent
        libs={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted((root/'lib').glob('*.a'))}
        opts={m[1]:m[2] for m in re.finditer(r'^(CMAKE_BUILD_TYPE|CMAKE_(?:C|CXX)_COMPILER|CMAKE_(?:C|CXX)_FLAGS(?:_RELEASE)?|LLVM_[A-Z0-9_]+):[^=]+=(.*)$',cache.read_text(),re.M)}
        row={'cache_sha256':sha(cache),'options':opts,'static_libraries':libs}
        if (root/'.ninja_log').is_file():row['ninja_log_sha256']=sha(root/'.ninja_log')
        rows[str(cache.relative_to(TARGET))]=row
    return rows

def package():
    # Retain the selected binaries and the exact host-side linked DSO closure.
    # The NVIDIA driver is intentionally not packaged; real device/ROCm
    # admission remains a separate task.
    root=OUT/'capsule';root.mkdir(); bindir=root/'bin';bindir.mkdir()
    rt=root/'runtime/lib';rt.mkdir(parents=True)
    closure={}
    reject=re.compile(r'^(libcuda(?:\.|$)|libnvidia|libcudart|libnvcuvid)')
    def run(argv):return S.check_output(argv,text=True,stderr=S.STDOUT,timeout=120)
    def library(path,alias=None):
        path=Path(path);real=path.resolve(strict=True);name=real.name
        assert not reject.match(name)
        dest=rt/name
        if dest.exists():assert sha(dest)==sha(real)
        else:shutil.copy2(real,dest)
        dynamic=run(['readelf','-dW',str(real)])
        aliases={path.name,*re.findall(r'\(SONAME\).*?\[(.*?)\]',dynamic)}
        if alias:aliases.add(alias)
        for a in aliases:
            assert a==Path(a).name and not reject.match(a)
            link=rt/a
            if a!=name:
                if link.is_symlink():assert os.readlink(link)==name
                elif link.exists():assert sha(link)==sha(real)
                else:link.symlink_to(name)
        closure[name]={'source':str(real),'sha256':sha(real),'aliases':sorted(aliases),'needed':re.findall(r'\(NEEDED\).*?\[(.*?)\]',dynamic)}
    interpreter=None
    for target,path in bins.items():
        dest=bindir/target
        shutil.copy2(path,dest);assert sha(dest)==RESULT['binaries'][target]['sha256']
        dyn=run(['readelf','-dW',str(dest)])
        (OUT/('DYNAMIC-'+target+'.txt')).write_text(dyn)
        needed=re.findall(r'\(NEEDED\).*?\[(.*?)\]',dyn)
        assert all('/' not in n and not reject.match(n) for n in needed)
        assert not any('/target' in p or '/src' in p for p in re.findall(r'\((?:RPATH|RUNPATH)\).*?\[(.*?)\]',dyn))
        hdr=run(['readelf','-lW',str(dest)])
        m=re.search(r'Requesting program interpreter: (.*?)\]',hdr);assert m
        if interpreter:assert interpreter==m[1]
        interpreter=m[1];library(interpreter)
        text=run(['ldd',str(dest)]);(OUT/('LOADER-original-'+target+'.txt')).write_text(text)
        assert 'not found' not in text
        for line in text.splitlines():
            m=re.match(r'\s*(\S+) => (/\S+)',line)
            if m:library(m[2],m[1])
            else:
                m=re.match(r'\s*(/\S+) ',line)
                if m:library(m[1])
        assert all((rt/n).exists() for n in needed)
    # Same-glibc compatibility DSOs used by separately injected driver.
    cache=run(['/sbin/ldconfig','-p'])
    compat={}
    for name in ['libdl.so.2','libpthread.so.0','librt.so.1','libm.so.6','libutil.so.1','libresolv.so.2']:
        matches=re.findall(r'\s+'+re.escape(name)+r' \(libc6,x86-64[^)]*\) => (\S+)',cache)
        assert matches,name
        p=Path(matches[0]);owner=run(['dpkg-query','-S',str(p)]).strip();assert owner.startswith('libc6:amd64:'),owner
        library(p,name);compat[name]={'source':str(p),'sha256':sha(p),'package':owner}
    for name,row in closure.items():assert all((rt/n).exists() for n in row['needed']),(name,row['needed'])
    loader=rt/Path(interpreter).name;assert loader.exists()
    for target in bins:
        text=run([str(loader),'--library-path',str(rt),'--list',str(bindir/target)])
        (OUT/('LOADER-packaged-'+target+'.txt')).write_text(text)
        assert 'not found' not in text
        for line in text.splitlines():
            m=re.match(r'\s*\S+ => (/\S+)',line) or re.match(r'\s*(/\S+) ',line)
            if m:assert Path(m[1]).resolve().is_relative_to(rt.resolve()),line
    shutil.copyfile(OUT/'SOURCE.json',root/'SOURCE.json')
    for path in ['RUSTC.txt','CARGO.txt','PACKAGES.txt','UNAME.txt']:
        shutil.copyfile(OUT/path,root/path)
    manifest=dict(schema=1,arm=NAME,source=proof,selected=RESULT['binaries'],tests=RESULT.get('selected_tests',{}),
                  runtime=closure,glibc_compat=compat,loader=str(loader.relative_to(root)),files=inventory(root),
                  provenance={k:os.environ[k] for k in ['GITHUB_REPOSITORY','GITHUB_REF','GITHUB_SHA','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','GITHUB_JOB']},
                  build_commands=RESULT['commands'],
                  no_gpu_execution=True,hardware_driver_not_included=True)
    write(root/'MANIFEST.json',manifest)
    with (root/'SHA256SUMS').open('w') as stream:
        for p in sorted(root.rglob('*')):
            if not p.is_symlink() and p.is_file() and p.name!='SHA256SUMS':stream.write(sha(p)+'  '+p.relative_to(root).as_posix()+'\n')
    archive=OUT/'capsule.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:tar.add(root,arcname='capsule',recursive=True)
    write(OUT/'CAPSULE.json',{'archive_sha256':sha(archive),'bytes':archive.stat().st_size,'manifest_sha256':sha(root/'MANIFEST.json')})
    shutil.copyfile(root/'MANIFEST.json',OUT/'MANIFEST.json')
    shutil.rmtree(root) # archive + external manifest are retained; no source files affected

def main():
    ccache=Path('/ccache/ccache.conf')
    config='compiler_check = content\nsloppiness =\nhard_link = false\nfile_clone = false\nmax_size = 5G\n'
    if ccache.exists():assert ccache.read_text()==config
    else:ccache.write_text(config)
    capture(['ccache','--show-config'],OUT/'CCACHE-CONFIG.txt')
    capture(['ccache','--print-stats'],OUT/'CCACHE-BEFORE.txt')
    rv=capture(['rustc','+1.99.0','-vV'],OUT/'RUSTC.txt');assert 'release: 1.99.0\n' in rv
    capture(['cargo','+1.99.0','-vV'],OUT/'CARGO.txt')
    capture(['dpkg-query','-W'],OUT/'PACKAGES.txt');capture(['uname','-a'],OUT/'UNAME.txt')
    write(OUT/'LLVM-OBJECTS-BEFORE.json',llvm_objects())
    try:
        if (TARGET/'debug').exists():
            clean=cmd(CARGO+['clean','-p','ptx_parser','-p','ptx','-p','compiler','-p','zluda'],'clean-source-packages')
            assert clean['returncode']==0
        if NAME == 'candidate':
            build(['build-tests','ptx_parser','ptx','nvcuda'],['-p','ptx_parser','-p','ptx','-p','zluda','--features','ptx/ci_build'],True)
            RESULT['selected_tests']={k:selection(k,v) for k,v in VALUE['selected_710'].items()}
            RESULT['cpu']={target:cpu_suite(target) for target in ('ptx_parser','ptx')}
            build(['build-zoc','zoc'],['-p','compiler'],False)
            RESULT['codegen']=zoc_compare_inputs()
            RESULT['passed']=all(r['passed'] for r in RESULT['cpu'].values()) and RESULT['codegen']['passed']
        elif NAME.endswith('-probe'):
            build(['build-probe','nvcuda'],['-p','zluda'],True)
            RESULT['selected_tests']={'nvcuda':selection('nvcuda',['q29_alloc_host_context_and_copy_nvidia','q29_alloc_host_context_and_copy_zluda'])}
            RESULT['passed']=True
        elif NAME=='710':
            build(['build-tests','ptx','nvcuda'],['-p','ptx','-p','zluda','--features','ptx/ci_build'],True)
            RESULT['selected_tests']={k:selection(k,v) for k,v in VALUE['selected_710'].items()}
            build(['build-zoc','zoc'],['-p','compiler'],False)
            RESULT['passed']=True
        elif NAME=='710-with-714':
            build(['build-zoc','zoc'],['-p','compiler'],False)
            RESULT['passed']=True
        else:raise AssertionError(NAME)
    except Exception as error:
        RESULT['error']=str(error); RESULT['passed']=False
    finally:
        try:
            objects=llvm_objects()
            write(OUT/'LLVM-OBJECTS-AFTER.json',objects)
            if bins:
                assert objects and all(v['static_libraries'] for v in objects.values()),'Missing LLVM static-library identities'
                assert all(v['options'].get('CMAKE_BUILD_TYPE')=='Release' for v in objects.values()),'Unexpected CMake build type'
            capture(['ccache','--print-stats'],OUT/'CCACHE-AFTER.txt')
            if bins: package()
            else: RESULT['passed']=False
        except Exception as error:
            RESULT['package_error']=str(error);RESULT['passed']=False
        write(OUT/'RESULT.json',RESULT)
    return 0 if RESULT['passed'] else 1
if __name__=='__main__':sys.exit(main())
