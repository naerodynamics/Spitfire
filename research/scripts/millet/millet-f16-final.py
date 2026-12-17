#!/usr/bin/env python3
"""Millet b13235 F16/F16 only. Run lights-off from a quiet text console.
Temporarily stops Millet. Does not manage the desktop or install the winner.
Default probe checks the local image and GPU without stopping Millet."""
import hashlib, fcntl, sys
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
            require(total-used>=reserve,f'Only {total-used:.2f} GiB free at checkpoint. Stopping benchmark.')
            return used
        def run(prompt,limit):
            body=json.dumps(dict(model='Millet',temperature=0,seed=42,max_tokens=limit,cache_prompt=False,chat_template_kwargs={'enable_thinking':False},messages=[dict(role='user',content=prompt)]))
            r=json.loads(pod('exec',cid,'curl','-fsS','--max-time','150','-H','Content-Type: application/json','-d',body,'http://127.0.0.1:8080/v1/chat/completions'))
            t=r.get('timings',{})
            rate=t.get('predicted_per_second')
            count=t.get('predicted_n',r.get('usage',{}).get('completion_tokens',0))
            require(rate and rate>0 and count>=limit*0.75,'Short response or missing llama.cpp timing data.')
            if limit==192:
                require(t.get('prompt_n',0)>5000 and t.get('prompt_per_second',0)>0,'Incomplete inventory prompt timing')
                reply=r['choices'][0]['message'].get('content') or ''
                return (t.get('prompt_n',0),t.get('prompt_per_second',0),rate,reply.strip().startswith('EMBER-7319'))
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
        hashes=[[],[]]
        drafts=accepted=0
        for i in range(reps):
            for j in ([0,1] if i%2==0 else [1,0]):
                peak=max(peak,guard())
                rate,n,a,digest,count=run(prompts[j],160)
                require((n>0) == bool(depth),'Draft activity inconsistent with requested MTP mode')
                hashes[j].append((digest,count))
                peak=max(peak,guard())
                if n is not None and a is not None:
                    drafts+=n
                    accepted+=a
                samples[j].append(rate)
                print(f'  {["Explanation","Lua"][j]} {i+1}: {rate:.2f} t/s | {count} tokens | response {digest}',flush=True)
        if depth:
            if drafts:print(f'Draft acceptance: {accepted}/{drafts} ({accepted/drafts:.1%})')
            else:print('No draft counts reported. Check server output before attributing a gain to MTP.')
        long=[]
        for k in range(reps):
            lines=[f'Bin {i:04d} holds {i*37%1000:03d} spare parts.' for i in range(384)]
            lines[189]='Bin 0189 holds the authorization code EMBER-7319.'
            prompt=f'Workshop inventory revision {k}.\n'+'\n'.join(lines)+'\nWhat is the code in bin 0189? Start with just the exact code on its own line. Then explain inventory management in 300 words.'
            peak=max(peak,guard())
            result=run(prompt,192)
            peak=max(peak,guard())
            long.append(result)
            print('  Inventory: %d prompt tokens, %.2f prompt t/s, %.2f generation t/s, code match %s'%result,flush=True)
        return samples, peak, accepted, drafts, long, hashes
    finally:
        try:
            out=sp.run(['podman','logs',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=10)
            fallback=re.search('no FlashAttention vector kernel compiled|converting K and V to f16',out.stdout,re.I)
            if fallback:print('WARNING: FlashAttention fallback detected:',fallback.group(),flush=True)
            elif out.returncode or not out.stdout.strip():print('Server logs unavailable. Kernel dispatch unknown.')
            else:print('No recognized conversion warning in sampled logs. Dispatch unverified.')
            lines=[l for l in out.stdout.splitlines() if re.search(r'arena|residency|expert.cache|moe.cache|type_k|type_v|flash.attn|converting K|buffer size|free memory|out of memory|mem_info|error:|fallback',l,re.I)]
            for l in list(dict.fromkeys(lines))[:60]:print('  server:',l[:260],flush=True)
        except (OSError,sp.SubprocessError) as exc:print('Diagnostic log unavailable',exc)
        finally:pod('rm','-f',cid)
TREES={}
MODEL='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
MODELS=Path.home()/'.local/share/millet-q4/models'
GPU=['--network=none','--pull=never','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups','--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']
REV="6790357d4f99d81e3ead72b4e7f64e33467d6066"
TREES['matched']="5c8c25fb0805619d8c973df11d21956c2f15c2f6"

EXPECTED="a99c122a196b2d3766f85335119de39dee6a9ad0b9f8c39fc198d14f06b73037"
def tag(name):
    return "localhost/millet-lab:b13235-gfx1100-native"
def verify(name):
    info=json.loads(pod('image','inspect',tag(name)))[0]
    image=info['Id'].removeprefix('sha256:')
    labels=info.get('Labels') or info['Config']['Labels']
    require(image==EXPECTED and labels.get('local.millet.tree')==TREES[name] and
            labels.get('org.opencontainers.image.revision')==REV,'Matched build identity mismatch')
    if name=='matched':
        result=sp.run(['podman','run','--rm','--network=none','--pull=never',image,'--version'],capture_output=True,text=True,timeout=60)
        print(result.stdout+result.stderr,flush=True)
        require(result.returncode==0 and REV[:9] in result.stdout+result.stderr,'Matched server version check failed')
    return image
def probe(name):
    image=verify(name)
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

def summary(key,rows):
    med=statistics.median
    prose,lua=[[x for r in rows for x in r[0][j]] for j in (0,1)]
    inv=[x for r in rows for x in r[4]]
    hits=sum(x[3] for x in inv)
    pre,gen=[med(x[j] for x in inv) for j in (1,2)]
    score=(med(lua)*gen)**0.5 if hits==len(inv) else 0
    print(f'CPU {key[0]} draft {key[1]} | prose {med(prose):.2f} | Lua {med(lua):.2f} peak {max(lua):.2f} | prefill {pre:.2f} long decode {gen:.2f} | hits {hits}/{len(inv)} | MTP {sum(r[2] for r in rows)/sum(r[3] for r in rows):.1%} | sampled used {max(r[1] for r in rows):.2f} GiB | score {score:.2f}',flush=True)
    return score

def bench():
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
    image,dev=probe('matched')
    ready(orig)
    costs={}
    screening={}
    reserve=1.0
    print('Stopping Millet temporarily. Recovery if interrupted: podman start millet4-llama',flush=True)
    try:
        pod('stop',orig)
        def measure(key,reps):
            layers,depth=key
            time.sleep(3)
            used,total=vram()[card]
            require(used<=1.35,'GPU busy after stopping Millet. Use the quiet Lights Off session.')
            # Conservative estimate from the earlier TTY run, adjusted for measured costs.
            estimate=max(16.84+0.51*(16-layers),costs.get(layers,0),
                         costs.get(layers+1,0)+0.55)
            if depth>3:estimate+=0.04*(depth-3)
            print(f'CPU {layers} draft {depth} projected free {total-used-estimate:.2f} GiB')
            if total-used-estimate<reserve+0.10:
                print('Skipping for VRAM headroom.')
                return None
            cmd=['-m','/models/'+MODEL,'--alias','Millet','--host','127.0.0.1','--port','8080','--device',dev,
                 '-ngl','all','--threads','6','--fit','off','-c','32768','-np','1','--load-mode','mmap',
                 '--lazy-mode','on','-ot','per_layer_token_embd=CPU','--verbosity','4','--jinja','--flash-attn','on',
                 '--cache-type-k','f16','--cache-type-v','f16']
            row=trial(cmd,GPU.copy(),image,mount,card,layers,depth,reserve,reps)
            costs[layers]=max(costs.get(layers,0),row[1]-used)
            return row

        def screen(key):
            row=measure(key,2)
            if row:
                score=summary(key,[row])
                if score:screening[key]=score
            return row is not None

        print('Stage 1 | CPU expert split at draft 3')
        for layers in (16,15,14):
            if not screen((layers,3)):break
        require(screening,'No eligible split. Check memory and inventory hits.')
        best=max(screening,key=screening.get)[0]
        print('Stage 2 | draft sweep at CPU split',best)
        for depth in (2,4,1,5):screen((best,depth))
        ranked=sorted(screening,key=screening.get,reverse=True)
        require(len(ranked)>=2,'Need two eligible candidates.')
        finalists=ranked[:2]
        print('Stage 3 | independent ABBA final',finalists)
        results={k:[] for k in finalists}
        for key in finalists+finalists[::-1]:
            row=measure(key,3)
            require(row is not None,'Final incomplete. VRAM headroom changed.')
            results[key].append(row)
    finally:
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        print('Restoring Millet',flush=True)
        if not inspect(orig)['State']['Running']:pod('start',orig)
        ready(orig)
        print('Original Millet healthy')
    print('LIGHTS OFF | b13235 native | 32768 | F16/F16 | Flash Attention on | 6 threads')
    print('Score = geometric mean of Lua and long decode medians, requires all inventory hits.')
    scores={key:summary(key,rows) for key,rows in results.items()}
    require(max(scores.values())>0,'No finalist passed every retrieval check.')
    a,b=sorted(scores,key=scores.get,reverse=True)
    if [r[5] for r in results[a]]!=[r[5] for r in results[b]]:
        print('Short responses differed. Throughput includes workload variation.')
    if scores[b]:
        gain=100*(scores[a]/scores[b]-1)
        print(f'Score lead {gain:.2f}%'+(' | close result, treat as a tie' if gain<2 else ''))
    print('Best measured flags (not installed): --n-cpu-moe',a[0],
          '--spec-type draft-mtp --spec-draft-n-max',a[1],
          '--threads 6 -c 32768 --flash-attn on --cache-type-k f16 --cache-type-v f16')
    print('Sampled VRAM only. Inventory hits are a smoke test. No permanent changes.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',choices=['probe','lights-off'],nargs='?',default='probe')
    args=p.parse_args()
    test=args.test
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Use rootless Podman locally')
    lock=(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Temporary GPU trials use label=disable, read-only models and no network. Do not switch profiles during testing.',flush=True)
    if test=='probe':
        probe('matched')
        return
    def stop(*_):raise SystemExit('Interrupted')
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    bench()
if __name__=='__main__':
    try:main()
    except (OSError,sp.SubprocessError,ValueError,StopIteration) as e:sys.exit('Stopped: '+str(e))
