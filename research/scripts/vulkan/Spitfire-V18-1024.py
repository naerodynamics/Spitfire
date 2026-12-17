#!/usr/bin/env python3
"""Chimera Vulkan MTP3. Smoke tests 1024. Bench tests 768 / 1024 / 1024 / 768 physical batch caps.
Inference tests pause and restore Gold II Peer.
3 GiB free check at checkpoints only. No profile changes during testing."""
REV='6790357d4f99d81e3ead72b4e7f64e33467d6066'
IMAGES={'stock':'332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a','gold2':'c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606'}
PROFILES={'A':'vulkan','B':'vulkan'}
UB={'A':768,'B':1024}
LAYERS={'A':18,'B':18}
def options(backend):
    return [x for x in GPU if backend!='vulkan' or x!='--device=/dev/kfd']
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
def ready(n,check=None):
    for _ in range(120):
        if check:check()
        if not inspect(n)['State']['Running']:break
        if sp.run(['podman','exec',n,'curl','-fsS','--max-time','3','http://localhost:8080/health'],capture_output=True).returncode==0:return
        time.sleep(2)
    sp.run(['podman','logs','--tail','45',n])
    raise SystemExit('Could not confirm readiness: '+n)
def verify_rows(log,name):
    messages=[x for x in log.splitlines() if re.search(r'Flash Attention over K/V rows|LLAMA_KV_ROWS_DISABLE|flash_attn\s*=',x,re.I)]
    for x in messages[:24]: print('  KV diagnostic:',x[:350],flush=True)
    markers=log.count('LLAMA_KV_ROWS_DISABLE set, disabling kv_rows')
    probes=[x for x in messages if 'Flash Attention over K/V rows' in x]
    print(f'KV rows | explicit disable confirmations {markers} | row probe messages {len(probes)}')
    require(markers>=1 and not probes,'Check K/V rows opt-out in server log.')
    require(re.search(r'flash_attn\s*=\s*enabled',log,re.I),'Missing Flash Attention confirmation.')
    for field,target in [('n_batch',2048),('n_ubatch',UB[name])]:
        values=[int(v) for v in re.findall(r'\b'+field+r'\s*=\s*(\d+)',log)]
        print('Observed',field,values)
        require(values and all(v==target for v in values),'Unexpected '+field+' values. Inspect logs.')
    require(not re.search(r'flash_attn\s*=\s*(off|disabled)\b',log,re.I),'Flash Attention was disabled. Inspect logs.')

def trial(name,cmd,opts,image,mount,card,layers,depth,reserve,reps):
    flags=['--n-cpu-moe',str(layers)]
    if depth:flags+=['--spec-type','draft-mtp','--spec-draft-n-max',str(depth)]
    print(f'\n32K | CPU experts {layers} | draft {depth or "off"}',flush=True)
    if not depth:flags+=['--spec-type','none']
    expected=['LLAMA_KV_ROWS_DISABLE=1']
    for arg in expected:opts.extend(['--env',arg])
    print('KV row selection:',expected or 'automatic',flush=True)
    cid=pod('create','--name',tmp,*opts,'-v',mount['Source']+':/models:ro',image,*cmd,*flags)
    require(re.fullmatch('[0-9a-f]{64}',cid),'Unexpected trial container ID.')
    try:
        keys={'LLAMA_KV_ROWS_DISABLE','GGML_MOE_HOST_OFFLOAD','GGML_SCHED_PIPELINE','LLAMA_QSA_DENSE_PREFILL_UNTIL'}
        info=inspect(cid)
        env=info['Config']['Env']
        require(info['Image'].removeprefix('sha256:')==image and info['Config']['Cmd']==cmd+flags,'Unexpected trial image or flags')
        actual=[x for x in env if x.split('=',1)[0] in keys]
        require(sorted(actual)==sorted(expected),'Unexpected attention or prefill settings. Cancelling trial.')
        print('Verified',name,PROFILES[name],cmd[cmd.index('--device')+1],flush=True)
        pod('start',cid)
        def guard():
            root=pathlib.Path('/sys/class/drm',card,'device')
            used=int((root/'mem_info_vram_used').read_text())/2**30
            total=int((root/'mem_info_vram_total').read_text())/2**30
            require(total-used>=reserve,f'Only {total-used:.2f} GiB free at checkpoint. Stopping benchmark.')
            return used
        ready(cid,guard)
        def run(prompt,limit):
            body=json.dumps(dict(model='Millet',temperature=0,seed=42,max_tokens=limit,cache_prompt=False,chat_template_kwargs={'enable_thinking':False},messages=[dict(role='user',content=prompt)]))
            r=json.loads(pod('exec',cid,'curl','-fsS','--max-time','150','-H','Content-Type: application/json','-d',body,'http://127.0.0.1:8080/v1/chat/completions'))
            t=r.get('timings',{})
            rate=t.get('predicted_per_second')
            count=t.get('predicted_n',r.get('usage',{}).get('completion_tokens',0))
            require(rate and rate>0 and (count>=18 if limit==24 else count==limit),'Short response or missing llama.cpp timing data.')
            if limit==192:
                require(bool(t.get('draft_n'))==bool(depth),'Inventory draft activity inconsistent with requested mode')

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
        log=sp.run(['podman','logs',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=30,check=True).stdout
        verify_rows(log,name)
        return samples, peak, accepted, drafts, long, hashes
    finally:
        try:
            out=sp.run(['podman','logs',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=10)
            fallback=re.search('no FlashAttention vector kernel compiled|converting K and V to f16',out.stdout,re.I)
            if fallback:print('WARNING: FlashAttention fallback detected:',fallback.group(),flush=True)
            elif out.returncode or not out.stdout.strip():print('Server logs unavailable. Kernel dispatch unknown.')
            else:print('No recognized conversion warning in sampled logs. Dispatch unverified.')
            lines=[l for l in out.stdout.splitlines() if re.search(r'K \(|V \(|arena|residency|expert.cache|moe.cache|type_k|type_v|flash.attn|converting K|buffer size|free memory|out of memory|mem_info|error:|fallback|Vulkan|RADV|device lost|out_of_device_memory',l,re.I)]
            extra=[l for l in out.stdout.splitlines() if re.search(r'pipeline staging|staging calibration|n_ubatch|n_batch |qsa|prompt eval time',l,re.I)]
            for l in list(dict.fromkeys(extra))[:30]:print('  trace:',l[:280],flush=True)
            for l in list(dict.fromkeys(lines))[:60]:print('  server:',l[:260],flush=True)
        except (OSError,sp.SubprocessError) as exc:print('Diagnostic log unavailable',exc)
        finally:pod('rm','-f',cid)
MODEL='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
MODELS=Path.home()/'.local/share/millet-q4/models'
GPU=['--network=none','--pull=never','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups','--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']
def verify(name):
    image=IMAGES[name]
    info=json.loads(pod('image','inspect',image))[0]
    require(info['Id'].removeprefix('sha256:')==image,'Unexpected image for '+name)
    return image

def describe(name,d):
    cmd=d['Config'].get('Cmd') or []
    labels=d['Config'].get('Labels') or {}
    n=next((cmd[i+1] for i,x in enumerate(cmd[:-1]) if x=='--n-cpu-moe'),'?')
    print(name,'image',d['Image'],'profile',labels.get('local.millet.profile'),'CPU expert layers',n,'running',d['State']['Running'])

def preflight(test):
    d=inspect(old+'-original-vulkan')
    ident=d['Image'].removeprefix('sha256:')
    require(not d['State']['Running'] and re.fullmatch('07c1daf3f874[0-9a-f]{52}',ident),'Expected parked original Vulkan image 07c1daf3f874')
    IMAGES['vulkan']=ident
    names=['vulkan']
    return {k:probe(k) for k in names}

def probe(name):
    image=verify(name)
    metadata=json.loads(pod('image','inspect',image))[0]
    labels=metadata.get('Labels') or metadata['Config']['Labels']
    require(labels.get('org.opencontainers.image.revision')==REV,'Unexpected upstream revision for '+name)
    curl=sp.run(['podman','run','--rm','--network=none','--pull=never','--entrypoint','curl',image,'--version'],capture_output=True,timeout=45)
    require(curl.returncode==0,'curl missing in '+name)
    def test(flag):
        p=sp.run(['podman','run','--rm',*options(name),image,flag],text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=90)
        require(p.returncode==0,p.stdout[-1500:])
        return p.stdout
    print(test('--version')[-500:])
    devices=test('--list-devices')
    print(name,image,devices[-650:],flush=True)
    matches=re.findall(r'^\s*((?:ROCm|Vulkan)\d+):[^\n]*\b7900\s*XT\b',devices,re.M|re.I)
    require(len(matches)==1 and matches[0].startswith('Vulkan' if name=='vulkan' else 'ROCm'),'Missing RX 7900 XT')
    helptext=test('--help')
    for opt in ('--batch-size','--ubatch-size','--spec-draft-n-max','draft-mtp','--n-cpu-moe','--load-mode','--lazy-mode'):
        require(opt in helptext,'Missing '+opt)
    return image,matches[0]

def summary(key,rows):
    med=statistics.median
    prose,lua=[[x for r in rows for x in r[0][j]] for j in (0,1)]
    inv=[x for r in rows for x in r[4]]
    hits=sum(x[3] for x in inv)
    pre,gen=[med(x[j] for x in inv) for j in (1,2)]
    mtp=format(sum(r[2] for r in rows)/sum(r[3] for r in rows),'.1%') if key[1] else 'off'
    score=(med(lua)*gen)**0.5 if hits==len(inv) else 0
    print(f'CPU {key[0]} draft {key[1]} {key[2]} | prose {med(prose):.2f} | Lua {med(lua):.2f} peak {max(lua):.2f} | prefill {pre:.2f} long decode {gen:.2f} | hits {hits}/{len(inv)} | MTP {mtp} | sampled used {max(r[1] for r in rows):.2f} GiB | decode-only score {score:.2f}',flush=True)
    seconds=med(x[0]/x[1]+x[4]/x[2] for x in inv)
    print(f'Estimated median inventory compute time {seconds:.3f} s | sampled minimum free {total_card-max(r[1] for r in rows):.3f} GiB')
    return score

def bench(test):
    depth=3
    smoke=test.startswith('smoke')
    reps=1 if smoke else 3
    d=inspect(old)
    require(d['State']['Running'] and d['Config']['Labels'].get('local.millet.stack')=='millet-q4-v1','Expected active Millet')
    describe('Current',d)
    labels=d['Config']['Labels']
    require(d['Image'].removeprefix('sha256:')==IMAGES['gold2'] and labels.get('local.millet.modes')=='gold2' and labels.get('local.millet.profile')=='peer','Select Gold II Peer first')
    orig=d['Id']
    require(not d.get('HostConfig',{}).get('AutoRemove'),'Auto-remove server cannot be paused')
    mount=next(m for m in d['Mounts'] if m['Destination']=='/models')
    require(not mount['RW'] and Path(mount['Source']).resolve()==MODELS.resolve(),'Unexpected model directory')
    for i,size in enumerate((23664328800,11520258240),1):
        require((MODELS/MODEL.replace('00001-',f'{i:05d}-')).stat().st_size==size,'Check model parts')
    global total_card
    readings=vram()
    cards=[k for k,(used,total) in readings.items() if 19<total<21]
    require(len(cards)==1,'Expected one 20 GiB GPU')
    card=cards[0]
    total_card=readings[card][1]
    images=preflight(test)
    ready(orig)
    if test=='probe':
        print('Preflight passed. No profile stopped.')
        return
    todo=list(PROFILES)
    order=['B'] if smoke else todo+todo[::-1]
    reserve=3.0
    # 768 previously added ~15.37 GiB. Allow 0.09 GiB for 1024 growth
    # plus the separate 0.10 GiB launch margin. Actual allocation may vary.
    costs={'A':15.40,'B':15.46}
    print('Both arms use 18 CPU expert layers. Estimates use prior V18 results plus margin.')
    print('Stopping Millet temporarily. Recovery after an unclean exit: check podman ps for',tmp,'before podman start',old,flush=True)
    try:
        pod('stop',orig)
        def measure(name,reps):
            profile=PROFILES[name]
            image,dev=images[profile]
            kv='f16'
            time.sleep(3)
            used,total=vram()[card]
            free=total-used-costs[name]
            print(f'{name} {profile} CPU {layers} projected free {free:.2f} GiB')
            require(free>=reserve+0.10,'Projected headroom insufficient. Close GPU apps and rerun the full test.')
            cmd=['-m','/models/'+MODEL,'--alias','Millet','--host','127.0.0.1','--port','8080','--device',dev,
                 '-ngl','all','--threads','6','--fit','off','-c','32768','-np','1','--load-mode','mmap',
                 '--lazy-mode','on','-ot','per_layer_token_embd=CPU','--jinja','--verbosity','4','--flash-attn','on',
                 '--batch-size','2048','--ubatch-size',str(UB[name]),'--cache-type-k',kv,'--cache-type-v',kv]
            row=trial(name,cmd,options(profile),image,mount,card,layers,depth,reserve,reps)
            costs[name]=max(costs[name],row[1]-used)
            if name=='A':costs['B']=max(costs['B'],row[1]-used+0.09)
            return row

        results={n:[] for n in todo}
        for n,name in enumerate(order,1):
            print('Pass',n,'of',len(order),name,'ubatch',UB[name],flush=True)
            layers=LAYERS[name]
            key=(layers,depth,'f16')
            row=measure(name,reps)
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
    if smoke:
        print('Vulkan ubatch 1024 smoke passed. No profile installed.')
        return
    print('Pooled results | 6 samples per workload per profile')
    metrics={}
    for name in todo:
        profile=PROFILES[name]
        print(name,profile,'ubatch',UB[name])
        rows=results[name]
        score=summary((LAYERS[name],depth,'f16'),rows)
        med=statistics.median
        metrics[name]=dict(prose=med(x for r in rows for x in r[0][0]),
                           Lua=med(x for r in rows for x in r[0][1]),
                           prefill=med(x[1] for r in rows for x in r[4]),
                           long_decode=med(x[2] for r in rows for x in r[4]),decode_score=score)
    def outputs(r):return r[5],[x[4:] for x in r[4]]
    for left,right,label in [('A','B','Vulkan 18 ubatch 768 to 1024')]:
        print(left,'->',right,label)
        def inventory(n):
            return [x for r in results[n] for x in r[4]]
        def compare(label,fn):
            a,b=[med(fn(x) for x in inventory(n)) for n in (left,right)]
            print(f'  {label}: {a:.3f} -> {b:.3f} s ({100*(b/a-1):+.2f}%)')
        print('Median server compute times in seconds (lower is better)')
        compare('Prompt only',lambda x:x[0]/x[1])
        compare('Prompt + generation',lambda x:x[0]/x[1]+x[4]/x[2])
        for i in range(2):
            a,b=[med(x[1] for x in results[n][i][4]) for n in (left,right)]
            print(f'  Pair {i+1} prefill 768 vs 1024: {a:.2f} -> {b:.2f} t/s ({100*(b/a-1):+.2f}%)')
        for n in (left,right):
            first=med(r[4][0][1] for r in results[n])
            later=med(x[1] for r in results[n] for x in r[4][1:])
            print(f'  ubatch {UB[n]} first inventory {first:.2f} vs later {later:.2f} t/s ({100*(first/later-1):+.2f}%). Prompt revisions differ.')
        for metric,a in metrics[left].items():
            b=metrics[right][metric]
            print(f'  {metric}: {a:.2f} -> {b:.2f} ({100*(b/a-1):+.2f}%)')
        print(f'  sampled VRAM used change: {max(r[1] for r in results[right])-max(r[1] for r in results[left]):+.3f} GiB')
        if any(outputs(r)!=outputs(results[left][0]) for n in (left,right) for r in results[n]):
            print('  WARNING: response hashes differ. Generated work may differ. Check quality separately.')
        else:print('  Matched output hashes for all measured prompts.')
    print('VRAM sampled at checkpoints. No profile installed.')
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',choices=['probe','smoke','bench'],nargs='?',default='probe')
    args=p.parse_args(argv)
    test=args.test
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Use rootless Podman locally')
    lock=(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Temporary GPU trials use label=disable, read-only models and no network. Do not switch profiles during testing.',flush=True)
    modes=(MODELS.parent/'modes.lock').open('a')
    fcntl.flock(modes,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def stop(*_):raise SystemExit('Interrupted')
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    bench(test)
if __name__=='__main__':
    try:main()
    except (OSError,sp.SubprocessError,ValueError,StopIteration) as e:sys.exit('Stopped: '+str(e))
