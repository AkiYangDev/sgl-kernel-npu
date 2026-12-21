from pathlib import Path
import struct, re
tag='n3'
print('sgl-kernel-npu', Path(tag,'rev').read_text().strip())
runs=[]
for p in Path(tag,'jitcache/cache').glob('mega_moe.*/kernel.asc'):
    src=p.read_text()
    a=re.search(r'mega_moe_impl<([^>]+)>',src).group(1).split(', ')
    scale='None'
    if '#if 1' in src:
        bits=int(re.search(r'DG_SHARED_POST_SCALE_BITS (\d+)u',src).group(1))
        scale=str(struct.unpack('f',struct.pack('I',bits))[0])
    assert a[0]=='8' and a[7]=='true' and a[14]=='20',a
    runs.append((a[13],scale,a[14]))
for i,s,n in sorted(runs):
    print(f'EP8 low_latency=true interleave_nz={i:5} post_scale={s:4} JIT cores={n}')
assert set(runs)=={(i,s,'20') for i in ('true','false') for s in ('None','1.0','1.5')}
print('PASS: all six low-latency EP8 specializations selected 20 AI cores.')
