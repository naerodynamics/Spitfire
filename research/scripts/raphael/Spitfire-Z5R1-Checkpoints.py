#!/usr/bin/env python3
"""Raphael checkpoint lab. Run smoke for one 1024 pass or bench for 8192/1024/1024/8192.
Temporary isolated servers replace active Peer during measurement and restore it afterward.
Synthetic layouts differ in message overhead. No profile is installed."""
import threading
from typing import NamedTuple
IMAGES={'gold2':'c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606'}
IMAGES['z5']='ee8cc28e1756adcca75e99ad64067b549e1bc649366c9f5b668b7dd3aaa3ac04'
class Arm(NamedTuple):
    maximum:int
    adaptive:bool
    logical:int=1536
    target:int=1536
    batch_threads:int=6
    draft:int=512
    backend:str='z5'
    layers:int=19
    spacing:int=8192
    def estimate(self):return 15.69 if self.maximum==5 else 15.63
configs={f'step{n}':Arm(3,True,spacing=n) for n in (8192,1024)}
plans={'probe':['step8192'],'smoke':['step1024'],'bench':list(configs)}
SETTINGS=['GGML_MOE_HOST_OFFLOAD=0','GGML_SCHED_PIPELINE=0']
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
def verify_rows(log,arm):
    messages=[x for x in log.splitlines() if re.search(r'Flash Attention over K/V rows|LLAMA_KV_ROWS_DISABLE|flash_attn\s*=',x,re.I)]
    for x in messages[:24]: print('  KV diagnostic:',x[:350],flush=True)
    require(re.search(r'flash_attn\s*=\s*enabled',log,re.I),'Missing Flash Attention confirmation.')
    threads=re.findall(r'n_threads\s*=\s*(\d+)\s*\(n_threads_batch\s*=\s*(\d+)\)',log)
    print('Observed (regular, batch) threads',threads)
    require(threads and all(x==('6',str(arm.batch_threads)) for x in threads),'Thread settings unconfirmed. Inspect logs.')
    # Z5 common_speculative_draft_n_ubatch caps the second (MTP) context at 512 by default.
    for field,target in [('n_batch',[arm.logical,arm.logical]),('n_ubatch',[arm.target,arm.draft])]:
        values=[int(v) for v in re.findall(r'\b'+field+r'\s*=\s*(\d+)',log)]
        print('Observed',field,values,'expected [target, draft]',target)
        require(values==target,'Unexpected '+field+' values. Inspect logs.')
    require(not re.search(r'flash_attn\s*=\s*(off|disabled)\b',log,re.I),'Flash Attention was disabled. Inspect logs.')

def stream_request(cid, prompt, limit, cache):
    """Host-observed first visible content and [DONE], including podman exec overhead."""
    body=json.dumps(dict(model='Millet',temperature=0,seed=42,max_tokens=limit,
        cache_prompt=cache,stream=True,stream_options={'include_usage':True},
        chat_template_kwargs={'enable_thinking':False},messages=prompt))
    command=['podman','exec',cid,'curl','-fsSN','--max-time','180',
             '-H','Content-Type: application/json','-d',body,'http://127.0.0.1:8080/v1/chat/completions']
    start=time.monotonic()
    first=done=None
    parts=[]
    timing={}
    with sp.Popen(command,stdout=sp.PIPE) as proc:
        try:
            for line in proc.stdout:
                now=time.monotonic()-start
                if not line.startswith(b'data:'):continue
                data=line[5:].strip()
                if data==b'[DONE]':
                    done=now
                    break
                event=json.loads(data)
                require('error' not in event,'SSE server error: '+str(event.get('error'))[:200])
                if event.get('timings'):timing=event['timings']
                for item in event.get('choices',[]):
                    delta=item.get('delta') or {}
                    txt=delta.get('content') or ''
                    if txt.strip() and first is None:first=now
                    parts.append(txt)
            require(proc.wait(timeout=10)==0,'Streaming request failed. Check VRAM and server diagnostics.')
        finally:
            if proc.poll() is None:proc.kill()
    require(first is not None and done is not None,'Incomplete stream or no visible answer')
    require(all(k in timing for k in ('prompt_n','cache_n','predicted_n','predicted_per_second','prompt_ms')),
            'Missing final timing fields. Received '+str(sorted(timing)))
    require(timing['predicted_n']>0 and timing['prompt_n']>=0 and timing['cache_n']>=0,'Invalid token counts')
    return ''.join(parts).strip(),dict(first_s=round(first,4),done_s=round(done,4),
        fresh=timing['prompt_n'],cached=timing['cache_n'],prompt_ms=timing['prompt_ms'],
        tokens=timing['predicted_n'],decode=timing['predicted_per_second'],
        proposed=timing.get('draft_n',0),accepted=timing.get('draft_n_accepted',0))

def inventory(layout,updated,question):
    rows=[f'Bin {i:04d} holds {i*37%1000:03d} spare parts.' for i in range(768)]
    rows[189]='Bin 0189 holds the authorization code '+('RAVEN-4821' if updated else 'EMBER-7319')+'.'
    rows[644]='Bin 0644 holds the authorization code CEDAR-2846.'
    # An early unique tag prevents a previously edited prompt from matching across layouts.
    head=f'Corpus {1+layouts.index(layout)}. Workshop inventory. Use only the records below.\n'
    end=f'\nWhat is the authorization code in bin {question:04d}? Output the exact code only.'
    if layout=='tail':
        rows=rows[:160]+rows[224:]+rows[160:224]
    if layout!='turns':
        return [dict(role='user',content=head+'\n'.join(rows)+end)]
    # Synthetic history. The middle user turn is eligible for the spacing test.
    return [dict(role='user',content=head+'\n'.join(rows[:160])),
            dict(role='assistant',content='Received.'),
            dict(role='user',content='\n'.join(rows[160:640])),
            dict(role='assistant',content='Received.'),
            dict(role='user',content='\n'.join(rows[640:])+end)]

layouts=['flat','turns','tail']

def exercise(cid,arm,guard,smoke,reverse):
    records=[]
    def ask(layout,task,messages,cache,answer):
        guard()
        text,data=stream_request(cid,messages,32,cache)
        guard()
        codes=re.findall(r'\b[A-Z]+-\d{4}\b',text)
        data.update(layout=layout,task=task,reuse=cache,found=codes[:3],correct=codes==[answer],
                    hash=hashlib.sha256(text.encode()).hexdigest()[:16])
        print('REQUEST',json.dumps(data),flush=True)
        require(data['correct'],f'Wrong retrieval on {layout} {task}')
        if not cache:require(data['cached']==0,'Seed unexpectedly reused tokens')
        records.append(data)
    guard()
    stream_request(cid,[dict(role='user',content='Count upward from 1 to 100, one number per line.')],24,False)
    for layout in (layouts[::-1] if reverse else layouts):
        ask(layout,'seed',inventory(layout,False,644),False,'CEDAR-2846')
        ask(layout,'follow',inventory(layout,False,189),True,'EMBER-7319')
        edited=inventory(layout,True,189)
        ask(layout,'edit',edited,True,'RAVEN-4821')
        ask(layout,'replay',edited,True,'RAVEN-4821')
        require(len({r['fresh']+r['cached'] for r in records[-2:]})==1,'Replay length differs')
        if records[-2]['cached']<=13:print('No useful edit reuse for',layout)
    return records

def summarize(results):
    print('Medians in seconds including Podman. Cycle = seed + follow + edit through completion, excluding replay.')
    for name,passes in results.items():
        print(name,'passes',len(passes),'sampled min free GiB',round(total_card-max(p[1] for p in passes),3))
        for layout in layouts:
            groups=[[r for r in p[0] if r['layout']==layout] for p in passes]
            med=statistics.median
            print(layout,'cycle',round(med(sum(r['done_s'] for r in g[:3]) for g in groups),4))
            for j in range(4):
                rows=[g[j] for g in groups]
                print(' ',rows[0]['task'],'first',med(r['first_s'] for r in rows),
                      'cached',[r['cached'] for r in rows],'fresh',[r['fresh'] for r in rows])

def trial(name,cmd,opts,image,mount,card,arm,reserve,smoke,reverse):
    mode='draft-mtp-adaptive' if arm.adaptive else 'draft-mtp'
    flags=['--checkpoint-min-step',str(arm.spacing),'--n-cpu-moe',str(arm.layers),'--spec-type',mode,'--spec-draft-n-max',str(arm.maximum)]
    if arm.adaptive:flags+=['--spec-draft-n-min-adaptive','1','--spec-draft-n-start','3']
    print('Speculation',flags,flush=True)
    expected=SETTINGS+['MTP_DRAFT_N_UBATCH='+str(arm.draft)]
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
                stop_watch.wait(0.05)
        except Exception as exc:
            faults.append(f'VRAM read failed: {exc}')
        if faults:
            print(faults[0], 'Stopping temporary trial.',flush=True)
            try:
                sp.run(['podman','kill',cid],timeout=10,check=True)
            except (OSError,sp.SubprocessError) as exc:
                print('Trial stop error:',exc,flush=True)
    try:
        keys={'MTP_DRAFT_N_UBATCH','LLAMA_KV_ROWS_DISABLE','GGML_MOE_HOST_OFFLOAD','GGML_SCHED_PIPELINE','LLAMA_QSA_DENSE_PREFILL_UNTIL'}
        info=inspect(cid)
        env=info['Config']['Env']
        require(info['Image'].removeprefix('sha256:')==image and info['Config']['Cmd']==cmd+flags,'Unexpected trial image or flags')
        actual=[x for x in env if x.split('=',1)[0] in keys]
        require(sorted(actual)==sorted(expected),'Unexpected prefill settings. Cancelling trial.')
        if arm.backend=='z5':
            require(all(x in env for x in ['LLAMA_HOST_EXPERTS_FROM_END=0','MOE_EXPERT_CACHE_MIB_TOTAL=0']),'Unexpected expert settings')
        print('Verified',name,*expected,flush=True)
        pod('start',cid)
        watcher=threading.Thread(target=watch,daemon=True)
        watcher.start()
        def guard():
            if faults:raise SystemExit(faults[0])
            root=pathlib.Path('/sys/class/drm',card,'device')
            used=int((root/'mem_info_vram_used').read_text())/2**30
            total=int((root/'mem_info_vram_total').read_text())/2**30
            require(total-used>=reserve,f'Only {total-used:.2f} GiB free at checkpoint. Stopping benchmark.')
            return used
        ready(cid,guard)
        def serverlog():
            return sp.run(['podman','logs',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=30,check=True).stdout
        startup=serverlog()
        verify_rows(startup,arm)
        require(re.search(r'context checkpoints enabled, max = \d+, min spacing = '+str(arm.spacing)+r'\b',startup),'Checkpoint configuration unconfirmed')
        marker='adaptive draft depth enabled'
        require((marker in startup)==arm.adaptive,'Adaptive startup marker disagrees with requested mode. Inspect server diagnostics.')
        records=exercise(cid,arm,guard,smoke,reverse)
        log=serverlog()
        for line in log.splitlines():
            if 'created context checkpoint' in line or 'restored context checkpoint' in line:
                print('  checkpoint:',line[:300])
        changes=re.findall(r'adaptive draft depth seq \d+: (\d+) -> (\d+)',log)
        print('Observed depth changes (includes warmup)',len(changes),'first 12',changes[:12])
        if arm.adaptive and not changes:print('No transitions observed. Enabling the controller does not guarantee changes.')
        require(not changes or (arm.adaptive and all(1<=int(v)<=arm.maximum for pair in changes for v in pair)),'Unexpected depth transition')
        stop_watch.set()
        watcher.join()
        if faults:raise SystemExit(faults[0])
        return records,max(readings[0],guard()),len(changes)
    finally:
        stop_watch.set()
        if watcher and watcher.ident is not None:watcher.join()
        try:
            out=sp.run(['podman','logs',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=10)
            fallback=re.search('no FlashAttention vector kernel compiled|converting K and V to f16',out.stdout,re.I)
            if fallback:print('WARNING: FlashAttention fallback detected:',fallback.group(),flush=True)
            elif out.returncode or not out.stdout.strip():print('Server logs unavailable. Kernel dispatch unknown.')
            else:print('No recognized conversion warning in sampled logs. Dispatch unverified.')
            lines=[l for l in out.stdout.splitlines() if re.search(r'K \(|V \(|arena|residency|expert.cache|moe.cache|type_k|type_v|flash.attn|converting K|buffer size|free memory|out of memory|mem_info|error:|fallback|ROCm|HIP|device lost|out_of_device_memory',l,re.I)]
            extra=[l for l in out.stdout.splitlines() if re.search(r'adaptive draft depth enabled|n_max=|n_ubatch|n_batch |checkpoint|prompt eval time|error:',l,re.I)]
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

def preflight(arms):
    backup=old+'-before-gold2'
    status=sp.run(['podman','container','exists',backup]).returncode
    require(status in (0,1),'Could not check parked container')
    if not status:
        parked=inspect(backup)
        describe('Parked (inspection only)',parked)
        require(not parked['State']['Running'],'Backup is active')
    else:print('No parked backup found. Using current Gold II.')
    images={k:probe(k) for k in sorted({a.backend for a in arms})}
    return images

def options(name):
    return [x for x in GPU if name!='vulkan' or x!='--device=/dev/kfd']
def probe(name):
    image=verify(name)
    def test(flag):
        p=sp.run(['podman','run','--rm',*options(name),image,flag],text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=90)
        require(p.returncode==0,p.stdout[-1500:])
        return p.stdout
    devices=test('--list-devices')
    print(name,image,devices[-650:],flush=True)
    matches=re.findall(r'^\s*((?:ROCm|Vulkan)\d+):[^\n]*\b7900\s*XT\b',devices,re.M|re.I)
    require(len(matches)==1 and matches[0].startswith('Vulkan' if name=='vulkan' else 'ROCm'),'Missing RX 7900 XT')
    helptext=test('--help')
    for opt in ('--checkpoint-min-step','--spec-draft-n-start','--spec-draft-n-min-adaptive','draft-mtp-adaptive','--threads-batch','--batch-size','--ubatch-size','--verbosity','--spec-draft-n-max','draft-mtp','--n-cpu-moe','--load-mode','--lazy-mode'):
        require(opt in helptext,'Missing '+opt)
    return image,matches[0]

def bench(test):
    arms={key:configs[key] for key in plans[test]}
    print('NAERO | Millet Z | Spitfire Z5R1 Raphael | checkpoint lab',test,flush=True)
    smoke=test=='smoke'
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
    images=preflight(arms.values())
    ready(orig)
    if test=='probe':
        print('Preflight passed. No profile stopped.')
        return
    todo=list(arms)
    order=todo if smoke else todo+todo[::-1]
    reserve=3.0
    costs={n:a.estimate() for n,a in arms.items()}
    print(f'VRAM floor {reserve:.1f} GiB, 50 ms sampling. Estimates can miss peaks.')
    print('Stopping Millet temporarily. Recovery after an unclean exit: check podman ps for',tmp,'before podman start',old,flush=True)
    saved={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM)}
    try:
        pod('stop',orig)
        def measure(name,reverse):
            arm=arms[name]
            profile=arm.backend
            image,dev=images[profile]
            kv='f16'
            time.sleep(3)
            used,total=vram()[card]
            free=total-used-costs[name]
            print(f'{name} {profile} CPU {layers} projected free {free:.2f} GiB')
            require(free>=reserve+0.10,f'Projected headroom insufficient. Need idle VRAM use below {total-costs[name]-reserve-0.10:.3f} GiB for {name}.')
            if not any(results.values()):
                limit=total-max(costs.values())-reserve-0.10
                require(used<=limit,f'Insufficient headroom for the full plan. Idle {used:.3f} GiB, limit {limit:.3f} GiB. Close GPU-intensive applications.')
            cmd=['-m','/models/'+MODEL,'--alias','Millet','--host','127.0.0.1','--port','8080','--device',dev,
                 '-ngl','all','--threads','6','--fit','off','-c','32768','-np','1','--load-mode','mmap',
                 '--lazy-mode','on','-ot','per_layer_token_embd=CPU','--jinja','--verbosity','4','--flash-attn','on',
                 '--threads-batch',str(arm.batch_threads),'--batch-size',str(arm.logical),'--ubatch-size',str(arm.target),'--cache-type-k',kv,'--cache-type-v',kv]
            row=trial(name,cmd,options(profile),image,mount,card,arm,reserve,smoke,reverse)
            # Keep the launch margin on the projection. A measured transient peak
            # is checked independently against the live floor.
            require(total-row[1]>=reserve,'Measured peak breached reserve.')

            return row

        results={n:[] for n in todo}
        for n,name in enumerate(order,1):
            print('Pass',n,'of',len(order),name,arms[name],flush=True)
            layers=arms[name].layers
            row=measure(name,n>len(todo))
            results[name].append(row)
            print('PASS',n,name,'sampled minimum free GiB',round(total_card-row[1],3),flush=True)
    finally:
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        print('Restoring Millet',flush=True)
        if not inspect(orig)['State']['Running']:pod('start',orig)
        ready(orig)
        print('Original Millet healthy')
        for sig,handler in saved.items():signal.signal(sig,handler)
    summarize(results)
    print('Raphael',test,'completed. No profile installed.')
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',choices=list(plans),nargs='?',default='probe')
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
    except BlockingIOError:sys.exit('Lock busy. Check jobs and running Millet benchmarks. Resume a suspended run with fg.')
    except sp.CalledProcessError as e:sys.exit(f'Stopped: Podman operation {e.cmd[1]} returned {e.returncode}. See diagnostics above.')
    except (OSError,sp.SubprocessError,ValueError,StopIteration) as e:sys.exit('Stopped: '+str(e))
