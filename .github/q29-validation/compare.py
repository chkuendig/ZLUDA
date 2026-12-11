"""Compare raw compiler outputs; report section-only metadata differences without normalizing."""
import hashlib, struct, difflib
from pathlib import Path
from common import *

def elf_sections(path):
    data=Path(path).read_bytes()
    assert data[:6]==b'\x7fELF\x02\x01','Expected ELF64 little-endian'
    fields=struct.unpack_from('<16sHHIQQQIHHHHHH',data)
    shoff,entsize,count,stridx=fields[6],fields[11],fields[12],fields[13]
    assert entsize==64 and count>0 and stridx<count and shoff+entsize*count<=len(data)
    headers=[struct.unpack_from('<IIQQQQIIQQ',data,shoff+i*entsize) for i in range(count)]
    sn=headers[stridx];assert sn[4]+sn[5]<=len(data)
    names=data[sn[4]:sn[4]+sn[5]]
    rows={}
    for i,h in enumerate(headers):
        nameoff,type_,flags,addr,offset,size,link,info,align,entsize=h
        assert nameoff<len(names)
        end=names.find(b'\0',nameoff);assert end!=-1
        name=names[nameoff:end].decode()
        key=f'{i}:{name}'
        if type_==8: # SHT_NOBITS: no file payload
            digest=None
        else:
            assert offset+size<=len(data)
            digest=hashlib.sha256(data[offset:offset+size]).hexdigest()
        rows[key]={'name':name,'type':type_,'flags':flags,'address':addr,'offset':offset,'size':size,
                   'link':link,'info':info,'alignment':align,'entry_size':entsize,'sha256':digest}
    return rows

def compare(control,minimized,destination):
    out=Path(destination);a,b=Path(control),Path(minimized)
    results=[]
    if not (a/'zoc-outputs/RESULT.json').exists() or not (b/'zoc-outputs/RESULT.json').exists():
        receipt={'passed':False,'error':'Missing one or both actual compiler output receipts'}
        write(out,receipt);return receipt
    aa=load(a/'zoc-outputs/RESULT.json');bb=load(b/'zoc-outputs/RESULT.json')
    assert [x['input'] for x in aa['cases']]==[x['input'] for x in bb['cases']]
    assert aa['arch']==bb['arch']=='gfx1030'
    for x,y in zip(aa['cases'],bb['cases']):
        assert x['case']==y['case'];ix=x['case']
        da=a/'zoc-outputs'/ix;db=b/'zoc-outputs'/ix
        files={}
        for name in sorted(set(x['files'])|set(y['files'])):
            l,r=da/name,db/name
            if not l.exists() or not r.exists():
                files[name]={'equal':False,'missing':'control' if not l.exists() else 'minimized'}
                continue
            left,right=sha(l),sha(r)
            assert left==x['files'][name]['sha256'] and right==y['files'][name]['sha256']
            result={'equal':left==right,'control_sha256':left,'minimized_sha256':right}
            if left!=right and name.endswith(('.o','.elf')):
                try:
                    sl,sr=elf_sections(l),elf_sections(r)
                    diffs={k:{'control':sl.get(k),'minimized':sr.get(k)} for k in sorted(set(sl)|set(sr)) if sl.get(k)!=sr.get(k)}
                    result['section_differences']=diffs
                    changed=[k.split(':',1)[1] for k,v in diffs.items() if (v['control'] or {}).get('sha256')!=(v['minimized'] or {}).get('sha256')]
                    result['changed_section_payloads']=changed
                    result['classification']='metadata-section-or-layout-only' if all(n.startswith(('.note','.strtab','.symtab','.shstrtab','.comment')) for n in changed) else 'real-section-payload-difference'
                    # Different headers or metadata still prevent byte-identity PASS.
                except Exception as error:result['section_analysis_error']=str(error)
            elif left!=right and name.endswith(('.ll','.asm')):
                delta=''.join(difflib.unified_diff(l.read_text(errors='replace').splitlines(keepends=True),r.read_text(errors='replace').splitlines(keepends=True),fromfile='control/'+name,tofile='minimized/'+name))
                diffname=f'{ix}-{name}.diff'
                (out.parent/diffname).write_text(delta);result['diff']=diffname
            files[name]=result
        good=x['passed'] and y['passed'] and bool(files) and all(v['equal'] for v in files.values())
        results.append(dict(input=x['input'],case=ix,control_passed=x['passed'],minimized_passed=y['passed'],files=files,passed=good))
    receipt={'arch':'gfx1030','control_binary_sha256':aa['binary_sha256'],'minimized_binary_sha256':bb['binary_sha256'],
             'cases':results,'passed':bool(results) and all(r['passed'] for r in results),'normalization':'none'}
    write(out,receipt);return receipt
