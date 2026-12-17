from pathlib import Path
import struct
from gguf import GGUFReader
f=Path('small/qwen4exp-moe.gguf')
r=GGUFReader(f)
i=next(i for i,t in enumerate(r.tensors) if t.name=='per_layer_token_embd.scale')
x=r.tensors[i]
data=f.read_bytes()
print('Original scale',struct.unpack_from('<f',data,x.data_offset))
for key,scale in [('negative',-0.75),('zero',0.),('unit',1.)]:
 d=bytearray(data)
 struct.pack_into('<f',d,x.data_offset,scale)
 Path('small/'+key+'.gguf').write_bytes(d)
a,b=x.field.offset,r.tensors[i+1].field.offset
e=r.tensors[-1].field.offset+sum(c.nbytes for c in r.tensors[-1].field.parts)
assert r.data_offset-e<32
d=bytearray(data[:a]+data[b:e])
d.extend(bytes(-len(d)%32))
for t in r.tensors[i+1:]:
 at=t.field.offset-(b-a)+sum(c.nbytes for c in t.field.parts)-8
 off=struct.unpack_from('<Q',d,at)[0]
 assert off==t.data_offset-r.data_offset
 struct.pack_into('<Q',d,at,off-32)
d.extend(data[r.data_offset:x.data_offset]+data[x.data_offset+32:])
struct.pack_into('<Q',d,8,len(r.tensors)-1)
nf=Path('small/absent.gguf')
nf.write_bytes(d)
r2=GGUFReader(nf)
assert len(r2.tensors)==len(r.tensors)-1
assert all(t.data.tobytes()==u.data.tobytes() for t,u in zip((x for x in r.tensors if x.name!='per_layer_token_embd.scale'),r2.tensors))
