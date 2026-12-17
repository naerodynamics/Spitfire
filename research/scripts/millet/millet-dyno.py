#!/usr/bin/env python3
"""Millet desktop trials. Run one experiment at a time with a healthy millet4-llama.
mtp compares stock and native at depths 0 and 3. mixed compares native K formats.
cache compares Boost with 0 and 2048 MiB expert cache at 26 CPU layers.
Temporarily stops Millet. No image builds or network access for trials.
"""
import shutil, tarfile, tempfile, urllib.request, hashlib, fcntl, sys
from pathlib import Path
import os, argparse, signal
import json, pathlib, re, subprocess as sp, time, uuid, statistics
old='millet4-llama'
tmp='millet-bench-'+uuid.uuid4().hex[:10]
def pod(*args):
    return sp.check_output(['podman',*args],text=True).strip()
def require(ok,msg):
    if not ok: raise SystemExit(msg)
def inspect(name):
    return json.loads(pod('container','inspect',name))[0]
def vram():
    result={}
    for f in pathlib.Path('/sys/class/drm').glob('card*/device/mem_info_vram_used'):
        used=int(f.read_text())/2**30
        total=int(f.with_name('mem_info_vram_total').read_text())/2**30
        result[f.parts[-3]]=(used,total)
        print(f'{f.parts[-3]}: {used:.2f} / {total:.2f} GiB',flush=True)
    return result
def ready(n):
    for _ in range(120):
        if not inspect(n)['State']['Running']:break
        if sp.run(['podman','exec',n,'curl','-fsS','--max-time','3','http://localhost:8080/health'],capture_output=True).returncode==0:return
        time.sleep(2)
    sp.run(['podman','logs','--tail','15',n])
    raise SystemExit('Could not confirm readiness: '+n)
def trial(cmd,opts,image,mount,card,layers,depth,reserve,reps):
    flags=['--n-cpu-moe',str(layers)]
    if depth:flags+=['--spec-type','draft-mtp','--spec-draft-n-max',str(depth)]
    print(f'\n32K | CPU experts {layers} | draft {depth or "off"}',flush=True)
    cid=pod('create','--name',tmp,*opts,'-v',mount['Source']+':/models:ro',image,*cmd,*flags)
    require(re.fullmatch('[0-9a-f]{64}',cid),'Unexpected trial container ID.')
    try:
        pod('start',cid)
        ready(cid)
        def guard():
            root=pathlib.Path('/sys/class/drm',card,'device')
            used=int((root/'mem_info_vram_used').read_text())/2**30
            total=int((root/'mem_info_vram_total').read_text())/2**30
            require(total-used>=reserve,f'Only {total-used:.2f} GiB free at checkpoint. Skipping profile.')
            return used
        def run(prompt,limit):
            body=json.dumps(dict(model='Millet',temperature=0,seed=42,max_tokens=limit,cache_prompt=False,chat_template_kwargs={'enable_thinking':False},messages=[dict(role='user',content=prompt)]))
            r=json.loads(pod('exec',cid,'curl','-fsS','--max-time','150','-H','Content-Type: application/json','-d',body,'http://127.0.0.1:8080/v1/chat/completions'))
            t=r.get('timings',{})
            rate=t.get('predicted_per_second')
            count=t.get('predicted_n',r.get('usage',{}).get('completion_tokens',0))
            require(rate and rate>0 and count>=limit*0.75,'Short response or missing llama.cpp timing data.')
            msg=r['choices'][0]['message']
            payload=[msg.get(k) or '' for k in ('content','reasoning_content','reasoning','tool_calls')]
            require(any(payload),'Missing generated output')
            digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16]
            return rate,t.get('draft_n',0) or 0,t.get('draft_n_accepted',0) or 0,digest,count
        prompts=['Explain how Lua tables and functions work in 200 words. Include examples.','Write only Lua code for a ring buffer module including push, pop, peek, capacity checks and a comprehensive test suite.']
        peak=guard()
        print(f'After load: {peak:.2f} GiB VRAM used',flush=True)
        run('Count upward from one to a hundred, one number per line.',24)
        samples=[[],[]]
        hashes=[set(),set()]
        drafts=accepted=0
        for i in range(reps):
            for j in ([0,1] if i%2==0 else [1,0]):
                peak=max(peak,guard())
                rate,n,a,digest,count=run(prompts[j],160)
                require((n>0) == bool(depth),'Draft activity inconsistent with requested MTP mode')
                hashes[j].add((digest,count))
                peak=max(peak,guard())
                if n is not None and a is not None:
                    drafts+=n
                    accepted+=a
                samples[j].append(rate)
                print(f'  {["Explanation","Lua"][j]} {i+1}: {rate:.2f} t/s | {count} tokens | response {digest}',flush=True)
        if depth:
            if drafts:print(f'Draft acceptance: {accepted}/{drafts} ({accepted/drafts:.1%})')
            else:print('No draft counts reported. Check server output before attributing a gain to MTP.')
        return samples, peak, accepted, drafts, hashes
    finally:
        try:
            out=sp.run(['podman','logs','--tail','600',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=10)
            lines=[l for l in out.stdout.splitlines() if re.search(r'arena|residency|expert.cache|moe.cache|type_k|type_v|flash.attn|converting K|buffer size|free memory|out of memory|mem_info|error:|fallback',l,re.I)]
            for l in list(dict.fromkeys(lines))[:60]:print('  server:',l[:260],flush=True)
        except (OSError,sp.SubprocessError) as exc:print('Diagnostic log unavailable',exc)
        finally:pod('rm','-f',cid)
TREES={'native':'746e9b3cf33c7fad20f3edc973d054c0e70f936f','boost':'11718c9d8415fb70fe3b5f7be407e942ecc3f523'}
STOCK='332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a'
MODEL='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
MODELS=Path.home()/'.local/share/millet-q4/models'
GPU=['--network=none','--pull=never','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups','--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']
def tag(name):return 'localhost/millet-lab:r527-gfx1100-'+name
def probe(name):
    info=json.loads(pod('image','inspect',STOCK if name=='stock' else tag(name)))[0]
    if name!='stock':
        require((info.get('Labels') or info['Config']['Labels']).get('local.millet.tree')==TREES[name],'Wrong build')
    image=info['Id'].removeprefix('sha256:')
    def test(flag):
        p=sp.run(['podman','run','--rm',*GPU,image,flag],text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=90)
        require(p.returncode==0,p.stdout[-1500:])
        return p.stdout
    devices=test('--list-devices')
    print(name,image,devices[-650:],flush=True)
    matches=re.findall(r'^\s*(ROCm\d+):[^\n]*\b7900\s*XT\b',devices,re.M|re.I)
    require(len(matches)==1,'Missing RX 7900 XT')
    helptext=test('--help')
    for opt in ('--spec-draft-n-max','draft-mtp','--n-cpu-moe','--load-mode','--lazy-mode'):
        require(opt in helptext,'Missing '+opt)
    return image,matches[0]
# build, CPU expert layers, draft depth, K type, expert cache MiB
PLANS={
 'mtp': [('stock',21,0,'f16',0),('native',21,0,'f16',0),
         ('native',21,3,'f16',0),('stock',21,3,'f16',0)],
 'mixed': [('native',21,3,'f16',0),('native',21,3,'q8_0',0)],
 'cache': [('boost',26,3,'f16',0),('boost',26,3,'f16',2048)]}
def bench(test):
    names=PLANS[test]
    d=inspect(old)
    require(d['State']['Running'] and d['Config']['Labels'].get('local.millet.stack')=='millet-q4-v1','Expected active Millet')
    orig=d['Id']
    require(not d.get('HostConfig',{}).get('AutoRemove'),'Auto-remove server cannot be paused')
    mount=next(m for m in d['Mounts'] if m['Destination']=='/models')
    require(not mount['RW'] and Path(mount['Source']).resolve()==MODELS.resolve(),'Unexpected model directory')
    for i,size in enumerate((23664328800,11520258240),1):
        require((MODELS/MODEL.replace('00001-',f'{i:05d}-')).stat().st_size==size,'Check model parts')
    cards=[k for k,(used,total) in vram().items() if 19<total<21]
    require(len(cards)==1,'Expected one 20 GiB GPU')
    card=cards[0]
    candidates={name:probe(name) for name in dict.fromkeys(k[0] for k in names)}
    ready(orig)
    results={k:[] for k in names}
    print('Pausing Millet only. Recovery if interrupted: podman start millet4-llama',flush=True)
    try:
        pod('stop',orig)
        for key in names+names[::-1]:
            name,layers,depth,k_type,cache=key
            time.sleep(3)
            used,total=vram()[card]
            require(total-used>=17.5,'Insufficient desktop headroom. Leave other apps open and try later.')
            image,dev=candidates[name]
            cmd=['-m','/models/'+MODEL,'--alias','Millet','--host','127.0.0.1','--port','8080','--device',dev,
                 '-ngl','all','--threads','6','--fit','off','-c','32768','-np','1','--load-mode','mmap',
                 '--lazy-mode','on','-ot','per_layer_token_embd=CPU','--jinja','--flash-attn','on',
                 '--cache-type-k',k_type,'--cache-type-v','f16']
            print('Measuring (image, CPU layers, MTP, K, expert MiB)',key,flush=True)
            flags=GPU.copy()
            if name=='boost':
                flags+=['--env',f'MOE_EXPERT_CACHE_MIB={cache}','--env','MOE_EXPERT_CACHE_RESERVE_MIB=3584']
                if cache:
                    previous=max(r[1] for r in results[names[0]])
                    require(total-previous>=5.5,'Too little measured space to try 2048 MiB. Stopping.')
            row=trial(cmd,flags,image,mount,card,layers,depth,3.0,3)
            results[key].append(row)
    finally:
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        print('Restoring Millet',flush=True)
        if not inspect(orig)['State']['Running']:pod('start',orig)
        ready(orig)
        print('Original Millet healthy')
    values={}
    for key,rows in results.items():
        rates=[statistics.median(x for r in rows for x in r[0][j]) for j in (0,1)]
        ids=[set().union(*(r[4][j] for r in rows)) for j in (0,1)]
        values[key]=(rates,ids)
        print(f'{key} | prose {rates[0]:.2f}, Lua {rates[1]:.2f} t/s | min sampled free {total-max(r[1] for r in rows):.2f} GiB')
    pairs=[(0,1),(3,2),(0,3),(1,2)] if test=='mtp' else [(0,1)]
    for i,j in pairs:
        a,b=names[i],names[j]
        print(a,'->',b)
        for k,work in enumerate(('prose','Lua')):
            same=values[a][1][k]==values[b][1][k] and len(values[a][1][k])==1
            print(f'  {work}: {100*(values[b][0][k]/values[a][0][k]-1):+.2f}% |',
                  'response hash and count match' if same else 'DIFFERENT OUTPUT OR LENGTH - interpret with caution')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',choices=PLANS)
    test=p.parse_args().test
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Use rootless Podman locally')
    lock=(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Temporary GPU trials use label=disable, read-only models and no network. Do not switch profiles during testing.',flush=True)
    def stop(*_):raise SystemExit('Interrupted')
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    bench(test)
if __name__=='__main__':
    try:main()
    except (OSError,sp.SubprocessError,ValueError,tarfile.TarError,StopIteration) as e:sys.exit('Stopped: '+str(e))
