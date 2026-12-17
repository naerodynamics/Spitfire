from gguf import GGUFReader,GGUFWriter
import numpy as np
r=GGUFReader('small/qwen4exp-moe.gguf')
w=GGUFWriter('small/mtp.gguf','qwen4exp')
for k,v in r.fields.items():
 if k.startswith('GGUF.') or k=='general.architecture':continue
 x=v.contents()
 if k=='qwen4exp.block_count':x=3
 if k=='qwen4exp.nextn_predict_layers':x=1
 if k.startswith('qwen4exp.') and isinstance(x,list) and len(x)==2:x=x+[x[-1]]
 if x==[]:continue
 w.add_key_value(k,x,*v.types)
for t in r.tensors:
 w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
 if t.name.startswith('blk.1.'):w.add_tensor(t.name.replace('blk.1.','blk.2.'),t.data,raw_dtype=t.tensor_type)
 if t.name.startswith('output_hc_'):w.add_tensor(t.name.replace('output_hc_','blk.2.nextn.hc_head_'),t.data,raw_dtype=t.tensor_type)
for n,d in [('enorm',256),('hnorm',1024),('eh_proj',(256,512))]:
 w.add_tensor('blk.2.nextn.'+n+'.weight',np.ones(d,dtype=np.float32) if isinstance(d,int) else np.eye(*d,dtype=np.float32))
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
