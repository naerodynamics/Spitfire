#!/usr/bin/env python3
"""Gold II Lights Off. Single 12-layer control and one 11-layer attempt.
Run from a quiet text console. Temporarily stops production and restores it.
Default probe only checks image and GPU. No desktop changes."""
import threading
SWITCH='GGML_MOE_HOST_OFFLOAD=0'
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
    sp.run(['podman','logs','--tail','45',n])
    raise SystemExit('Could not confirm readiness: '+n)
def trial(cmd,opts,image,mount,card,layers,depth,reserve,reps):
    flags=['--n-cpu-moe',str(layers)]
    if depth:flags+=['--spec-type','draft-mtp','--spec-draft-n-max',str(depth)]
    print(f'\n32K | CPU experts {layers} | draft {depth or "off"}',flush=True)
    expected=[SWITCH,'GGML_SCHED_PIPELINE=0']
    for setting in expected:opts.extend(['--env',setting])
    cid=pod('create','--name',tmp,*opts,'-v',mount['Source']+':/models:ro',image,*cmd,*flags)
    require(re.fullmatch('[0-9a-f]{64}',cid),'Unexpected trial container ID.')
    stop_watch=threading.Event()
    watcher=None
    faults=[]
    readings=[0.0]
    root=pathlib.Path('/sys/class/drm',card,'device')
    def watch():
        try:
            total=int((root/'mem_info_vram_total').read_text())/2**30
            while not stop_watch.is_set():
                used=int((root/'mem_info_vram_used').read_text())/2**30
                readings[0]=max(readings[0],used)
                if total-used<reserve:
                    faults.append(f'Only {total-used:.3f} GiB free')
                    break
                stop_watch.wait(0.02)
        except Exception as exc:
            faults.append(f'VRAM read failed: {exc}')
        if faults:
            print(faults[0], 'Stopping temporary trial.',flush=True)
            try:
                sp.run(['podman','kill',cid],timeout=10,check=True)
            except (OSError,sp.SubprocessError) as exc:
                print('Trial stop error:',exc,flush=True)
    try:
        keys={'GGML_MOE_HOST_OFFLOAD','GGML_SCHED_PIPELINE','LLAMA_QSA_DENSE_PREFILL_UNTIL'}
        actual=[x for x in inspect(cid)['Config']['Env'] if x.split('=',1)[0] in keys]
        require(sorted(actual)==sorted(expected),'Unexpected prefill settings. Cancelling trial.')
        print('Verified Gold II',*expected,flush=True)
        pod('start',cid)
        watcher=threading.Thread(target=watch,daemon=True)
        watcher.start()
        ready(cid)
        def guard():
            if faults:raise SystemExit(faults[0])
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
            require(rate and rate>0 and (count>=18 if limit==24 else count==limit),'Short response or missing llama.cpp timing data.')
            if limit==192:
                require(t.get('prompt_n',0)==5829 and t.get('prompt_per_second',0)>0,'Incomplete inventory prompt timing')
                reply=r['choices'][0]['message'].get('content') or ''
                return (t.get('prompt_n',0),t.get('prompt_per_second',0),rate,reply.strip().startswith('EMBER-7319'),count,hashlib.sha256(reply.encode()).hexdigest()[:16])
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
            print('  Inventory: %d prompt tokens, %.2f prompt t/s, %.2f generation t/s, code match %s | output %d tokens hash %s'%result,flush=True)
        stop_watch.set()
        watcher.join()
        guard()
        return samples, max(peak,readings[0]), accepted, drafts, long, hashes
    finally:
        stop_watch.set()
        if watcher and watcher.ident is not None:watcher.join()
        print(f'CPU {layers} | sampled peak including startup {readings[0]:.3f} GiB',flush=True)
        try:
            out=sp.run(['podman','logs',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=10)
            fallback=re.search('no FlashAttention vector kernel compiled|converting K and V to f16',out.stdout,re.I)
            if fallback:print('WARNING: FlashAttention fallback detected:',fallback.group(),flush=True)
            elif out.returncode or not out.stdout.strip():print('Server logs unavailable. Kernel dispatch unknown.')
            else:print('No recognized conversion warning in sampled logs. Dispatch unverified.')
            lines=[l for l in out.stdout.splitlines() if re.search(r'K \(|V \(|arena|residency|expert.cache|moe.cache|type_k|type_v|flash.attn|converting K|buffer size|free memory|out of memory|mem_info|error:|fallback',l,re.I)]
            extra=[l for l in out.stdout.splitlines() if re.search(r'pipeline staging|staging calibration|n_ubatch|n_batch |qsa|prompt eval time',l,re.I)]
            for l in list(dict.fromkeys(extra))[:30]:print('  trace:',l[:280],flush=True)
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
TREES['Z']='7ffc75689bc6019cf02b90bdccf29bd6e205f2cb'
def tag(name):
    if name=='Z':return 'localhost/millet-lab:b13235-gfx1100-z-r527-mtp1'
    return "localhost/millet-lab:b13235-gfx1100-native"
def verify(name):
    info=json.loads(pod('image','inspect',tag(name)))[0]
    image=info['Id'].removeprefix('sha256:')
    labels=info.get('Labels') or info['Config']['Labels']
    valid=image==EXPECTED if name=='matched' else (
        re.fullmatch('[0-9a-f]{64}',image) and labels.get('local.millet.patch-sha256')=='9ad5311c7f1c983a8350a12a8a4326d76cebef21fa483171207e7183cef25669')
    require(valid and labels.get('local.millet.tree')==TREES[name] and
            labels.get('org.opencontainers.image.revision')==REV,'Build identity mismatch')
    if name in TREES:
        result=sp.run(['podman','run','--rm','--network=none','--pull=never',image,'--version'],capture_output=True,text=True,timeout=60)
        print(result.stdout+result.stderr,flush=True)
        require(result.returncode==0 and (REV[:9] if name=='matched' else '6790357d4-zr527-mtp1') in result.stdout+result.stderr,'Server version check failed')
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
    print(f'CPU {key[0]} draft {key[1]} {key[2]} | prose {med(prose):.2f} | Lua {med(lua):.2f} peak {max(lua):.2f} | prefill {pre:.2f} long decode {gen:.2f} | hits {hits}/{len(inv)} | MTP {sum(r[2] for r in rows)/sum(r[3] for r in rows):.1%} | sampled used {max(r[1] for r in rows):.2f} GiB | score {score:.2f}',flush=True)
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
    order=[12,11]
    image,dev=probe('Z')
    require(image=='c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606','This is not the recorded MTP1 image.')
    ready(orig)
    costs={}
    print("Experimental run. Eleven requires 0.80 GiB projected free, 0.75 GiB sampled minimum. No retries.",flush=True)
    print('Stopping Millet temporarily. Recovery if interrupted: podman start millet4-llama',flush=True)
    try:
        pod('stop',orig)
        def measure(key,reps):
            layers,depth,kv=key
            reserve,minimum=(1.0,1.10) if layers==12 else (0.75,0.80)
            time.sleep(3)
            used,total=vram()[card]
            # Gold II measured 18.39 GiB total at 0.08 GiB idle.
            # The model buffer grew by 464 MiB per GPU layer from 16 through 12.
            estimate=max(18.31,costs.get(12,0))+(12-layers)*464/1024
            estimate=max(estimate,costs.get(layers,0))
            print(f'CPU {layers} draft {depth} {kv} projected free {total-used-estimate:.3f} GiB | minimum projected {minimum:.2f} | live stop below {reserve:.2f}')
            if total-used-estimate<minimum:
                print('Skipping for VRAM headroom.')
                return None
            cmd=['-m','/models/'+MODEL,'--alias','Millet','--host','127.0.0.1','--port','8080','--device',dev,
                 '-ngl','all','--threads','6','--fit','off','-c','32768','-np','1','--load-mode','mmap',
                 '--lazy-mode','on','-ot','per_layer_token_embd=CPU','--verbosity','4','--jinja','--flash-attn','on',
                 '--cache-type-k',kv,'--cache-type-v',kv]
            row=trial(cmd,GPU.copy(),image,mount,card,layers,depth,reserve,reps)
            costs[layers]=max(costs.get(layers,0),row[1]-used)
            return row

        results={12:[],11:[]}
        for n,name in enumerate(order,1):
            key=(name,3,'f16')
            print('Pass',n,'of',len(order),'CPU layers',name,flush=True)
            row=measure(key,3)
            require(row is not None,'Insufficient projected headroom. Stop here.')
            results[name].append(row)
            require(summary(key,[row])>0,'Inventory retrieval failed. No score.')
    finally:
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        print('Restoring Millet',flush=True)
        if not inspect(orig)['State']['Running']:pod('start',orig)
        ready(orig)
        print('Original Millet healthy')
    scores={n:summary((n,3,'f16'),results[n]) for n in (12,11)}
    for label,metric in [('Prose',lambda r:r[0][0]),('Lua',lambda r:r[0][1]),
                         ('Prefill',lambda r:[x[1] for x in r[4]]),
                         ('Long decode',lambda r:[x[2] for x in r[4]])]:
        a,b=(statistics.median(x for r in results[n] for x in metric(r)) for n in (12,11))
        print(f'{label} median | 12 {a:.2f} | 11 {b:.2f} t/s | {100*(b/a-1):+.2f}%')
    print(f'Balanced score change {100*(scores[11]/scores[12]-1):+.2f}%')
    def outputs(n):return [(r[5],[x[4:] for x in r[4]]) for r in results[n]]
    if outputs(12)!=outputs(11):print('Outputs differ. Check quality separately.')
    else:print('All paired hashes match.')
    print('VRAM sampling can miss brief peaks. No profile installed.')
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',choices=['probe','once'],nargs='?',default='probe')
    args=p.parse_args(argv)
    test=args.test
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Use rootless Podman locally')
    lock=(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Temporary GPU trials use label=disable, read-only models and no network. Do not switch profiles during testing.',flush=True)
    if test=='probe':
        probe('Z')
        return
    def stop(*_):raise SystemExit('Interrupted')
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    bench()
if __name__=='__main__':
    try:main()
    except (OSError,sp.SubprocessError,ValueError,StopIteration) as e:sys.exit('Stopped: '+str(e))
