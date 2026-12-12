from pathlib import Path
import hashlib,json,re,subprocess as s,sys,time
D,tools,ocml=map(Path,sys.argv[1:])
sdk=tools.parent.parent
out=D/'out';out.mkdir()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(args,name):
    r=s.run(list(map(str,args)),capture_output=True,text=True,timeout=600)
    (out/(name+'.stdout')).write_text(r.stdout);(out/(name+'.stderr')).write_text(r.stderr)
    with (out/'commands.jsonl').open('a') as f:f.write(json.dumps({'argv':list(map(str,args)),'rc':r.returncode,'log':name})+'\n')
    assert r.returncode==0,(name,r.returncode,r.stderr[-4000:])
    assert not re.search(r'currently unsupported|argument unused during compilation.*strict-floating',r.stderr,re.I),(name,'dropped FP mode')
    return r.stdout
for name in ('clang','llvm-dis','opt'):
    text=run([tools/name,'--version'],name+'-version');assert '22.0.0' in text
    deps=run(['ldd',tools/name],name+'-deps');assert 'not found' not in deps
opt=tools/'opt';dis=tools/'llvm-dis'
run([opt,'-passes=verify',D/'zluda_ptx_impl_shfl.ll','-o',out/'snapshot.bc'],'assemble-shim')
common=['--no-default-config','-DHIP_ENABLE_WARP_SYNC_BUILTINS','-std=c++20','-Xclang','-fdenormal-fp-math=dynamic','-Wall','-Wextra','-Wsign-compare','-Wconversion','--rocm-path='+str(sdk),'-x','hip',str(D/'zluda_ptx_impl.cpp'),'-nogpulib','-O3','-mno-wavefrontsize64','-emit-llvm','-c','--offload-device-only','--offload-arch=gfx1030','-Xclang','-mlink-bitcode-file','-Xclang',str(ocml),'-Xclang','-mlink-bitcode-file','-Xclang',str(out/'snapshot.bc')]
checks={}
for mode in ('normal','constrained'):
    fp=[] if mode=='normal' else ['-ffp-model=strict','-ffp-exception-behavior=ignore','-Xclang','-fexperimental-strict-floating-point']
    run([tools/'clang',*fp,*common,'-o',out/(mode+'-raw.bc')],mode+'-clang')
    raw=run([dis,out/(mode+'-raw.bc'),'-o','-'],mode+'-raw-dis')
    cleaned=[]
    for line in raw.splitlines():
        if any(x in line for x in ('@llvm.used','wchar_size','llvm.module.flags','__hip_cuid')):continue
        line=line.replace('optnone','').replace('define hidden','define linkonce_odr').replace('"target-cpu"="gfx1030"','')
        cleaned.append(re.sub(r'"target-features"="[^"]+"','',line))
    ll=out/(mode+'.ll');ll.write_text('\n'.join(cleaned)+'\n')
    bc=out/('zluda_ptx_impl.bc' if mode=='normal' else 'zluda_ptx_impl_constrained.bc')
    run([opt,'-passes=verify',ll,'-o',bc],mode+'-assemble')
    canon=out/(mode+'.canon.ll');back=out/(mode+'.roundtrip.ll')
    run([opt,'-passes=verify','-S',ll,'-o',canon],mode+'-canon')
    run([dis,bc,'-o',back],mode+'-back')
    assert canon.read_text().splitlines()[1:]==back.read_text().splitlines()[1:], 'IR roundtrip mismatch'
    t=ll.read_text()
    assert not re.search(r'\bnoundef\s+(?:poison|undef)\b',t),'noundef poison/undef'
    bodies=re.findall(r'define[^\n]*@(__zluda_ptx_impl_shfl_sync_\w+)\([^\n]*\)[^\n]*\{(.*?)^\}',t,re.S|re.M)
    assert len(bodies)==8,[(name,len(body)) for name,body in bodies]
    for name,body in bodies:
        inactive=[l for l in body.splitlines() if 'call' in l and '@llvm.amdgcn.set.inactive.i32' in l]
        strict=[l for l in body.splitlines() if 'call' in l and '@llvm.amdgcn.strict.wwm.i32' in l]
        assert len(inactive)==2 and all(', i32 poison)' in l for l in inactive),(name,inactive)
        assert len(strict)==1,(name,strict)
    assert not re.search(r'call[^\n]*@__zluda_ptx_impl_shfl_snapshot_i32',t), 'uninlined snapshot helper'
    constrained=len(re.findall(r'call[^\n]*@llvm.experimental.constrained',t))
    if mode=='constrained':
        assert constrained>0 and 'metadata !"round.dynamic"' in t and 'metadata !"fpexcept.ignore"' in t and 'strictfp' in t
    else:assert constrained==0 and not re.search(r'\bstrictfp\b',t)
    denorm=sorted(set(re.findall(r'"denormal-fp-math(?:-f32)?"="[^"]*"',t)))
    assert denorm and all('dynamic' in x for x in denorm)
    checks[mode]={'sha256':sha(bc),'bytes':bc.stat().st_size,'constrained_calls':constrained,'denorm':denorm,'shuffle_bodies':len(bodies),'snapshot_calls_per_body':2,'strict_calls_per_body':1,'roundtrip':'strict and normalized identical'}
assert checks['normal']['denorm']==checks['constrained']['denorm']
(D/'BITCODE-OK.json').write_text(json.dumps({'status':'BOTH_HELPERS_REGENERATED_AND_VERIFIED','source_cpp_sha256':sha(D/'zluda_ptx_impl.cpp'),'source_shim_sha256':sha(D/'zluda_ptx_impl_shfl.ll'),'tools':{n:sha(tools/n) for n in ('clang','llvm-dis','opt')},'ocml_sha256':sha(ocml),'hip_version_sha256':sha(sdk/'include/hip/hip_version.h'),'variants':checks,'GPU_launches':0,'utc':time.time(),'exception':'Official ROCm7.2.4 Clang22 plus -fexperimental-strict-floating-point for constrained variant'},indent=2)+'\n')
print(json.dumps(checks),flush=True)
