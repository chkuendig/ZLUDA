"""Emit the retained public surface oracle PTX without running a device."""
from pathlib import Path
import sys

accesses=[(1,8),(1,16),(1,32),(1,64),(2,8),(2,16),(2,32),(2,64),(4,8),(4,16),(4,32)]
def kernel(geom,v,bits,pixel):
 size=v*bits//8;suffix=(f'.v{v}' if v!=1 else '')+f'.b{bits}'
 regs=[('%s' if bits<32 else '%v' if bits==32 else '%q')+str(i) for i in range(v)]
 operand=regs[0] if v==1 else '{'+','.join(regs)+'}';coords={'1d':'{%r2}','2d':'{%r2,%r3}','3d':'{%r2,%r3,%r4,%r4}'}[geom]
 return f'''.visible .entry surf_{geom}_{v}_{bits}_{pixel}(.param .u64 h0,.param .u64 h1,.param .u64 source,.param .u64 result,.param .u32 alternate,.param .u32 masked) {{
.reg .pred %pred<4>; .reg .b16 %s<4>; .reg .b32 %v<4>; .reg .b64 %q<4>; .reg .b32 %r<14>; .reg .b64 %p<12>;
ld.param.u64 %p0,[h0];ld.param.u64 %p1,[h1];ld.param.u64 %p2,[source];ld.param.u64 %p3,[result];ld.param.u32 %r8,[alternate];ld.param.u32 %r9,[masked];
mov.u32 %r0,%tid.x;mov.u32 %r3,%ctaid.y;mov.u32 %r4,%ctaid.z;
mov.u32 %r5,%nctaid.y;mad.lo.u32 %r6,%r4,%r5,%r3;mad.lo.u32 %r6,%r6,32,%r0;
and.b32 %r1,%r0,1;and.b32 %r1,%r1,%r8;setp.ne.u32 %pred0,%r1,0;selp.b64 %p4,%p1,%p0,%pred0;
and.b32 %r10,%r0,3;setp.eq.u32 %pred1,%r10,0;setp.ne.u32 %pred2,%r9,0;and.pred %pred3,%pred1,%pred2;
// Inactive lanes carry null handles and must never execute descriptor loads.
selp.b64 %p4,0,%p4,%pred3;@%pred3 bra DONE;
mul.lo.u32 %r2,%r0,{pixel};mul.wide.u32 %p5,%r6,{size};add.u64 %p6,%p2,%p5;add.u64 %p7,%p3,%p5;
ld.global{suffix} {operand},[%p6];sust.b.{geom}{suffix}.zero [%p4,{coords}],{operand};
suld.b.{geom}{suffix}.zero {operand},[%p4,{coords}];st.global{suffix} [%p7],{operand};
DONE:ret;}}
'''
code='.version 7.0\n.target sm_50\n.address_size 64\n'
for pixel in (1,2,4,8,16):
 for v,bits in accesses:
  if v*bits//8<=pixel:
   for geom in ('1d','2d','3d'):code+=kernel(geom,v,bits,pixel)
if __name__=="__main__":
    Path(sys.argv[1]).write_text(code)
