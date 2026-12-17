#!/usr/bin/env python3
"""Switch Millet inference profiles on the existing rootless Kinoite installation.
Finish active requests first. Use this script to recheck headroom on each start.
VRAM targets are launch checks, not limits on future GPU allocations.
"""
import statistics, hashlib, argparse, fcntl, json, os, re, signal, subprocess as sp, sys, time, uuid
from pathlib import Path

ROOT = Path.home()/'.local/share/millet-q4'
MODELS = ROOT/'models'
LLM, APP, DB = 'millet4-llama', 'millet4-odysseus', 'millet4-chroma'
NET = 'millet4-private'
BACKUP = LLM+'-before-gold2'
TAG, STACK = 'local.millet.stack', 'millet-q4-v1'
MODE = 'local.millet.profile'
OWNER = 'local.millet.modes'
LEGACY = '332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a'
MODEL = 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
# Preferred CPU expert layer count, KV type, minimum free GiB after warmup.
PROFILES = {'code': (26,'f16',5.0), 'peer': (21,'f16',3.0), 'lights': (12,'f16',1.0)}
GPU = ['--pull=never','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups',
       '--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def pod(*args):
    return sp.check_output(['podman',*args],text=True).strip()

def get(name):
    result = sp.run(['podman','container','exists',name])
    if result.returncode == 1:
        return None
    check(result.returncode == 0,'Podman lookup failed')
    d = json.loads(pod('container','inspect',name))[0]
    check((d['Config'].get('Labels') or {}).get(TAG)==STACK,'Unexpected container '+name)
    return d

def running(d):
    return d['State']['Running']


IMAGE='c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606'
GEN='gold2'
TX='local.millet.transaction'
SETTINGS=['GGML_MOE_HOST_OFFLOAD=0','GGML_SCHED_PIPELINE=0']
def profile(d):
    lab=d['Config']['Labels']
    image=d['Image'].removeprefix('sha256:')
    if lab.get(OWNER)==GEN and image==IMAGE and lab.get(MODE) in PROFILES:
        return lab[MODE]
    if lab.get(OWNER)=='v1' and image==LEGACY and lab.get(MODE) in PROFILES:
        return 'legacy-'+lab[MODE]
    cmd=d['Config'].get('Cmd') or []
    if '--device' in cmd and cmd[cmd.index('--device')+1].lower().startswith('vulkan') and '-ngl' in cmd and cmd[cmd.index('-ngl')+1]=='12':
        return 'vulkan'
    raise RuntimeError('Unrecognized inference container. No replacement allowed.')

def verify_gold(d,mode):
    check(profile(d)==mode,'Wrong mode')
    env=d['Config'].get('Env') or []
    for x in SETTINGS+['MOE_EXPERT_CACHE_MIB_TOTAL=0','LLAMA_HOST_EXPERTS_FROM_END=0']:
        check(x in env,'Missing '+x)
    check(not any(x.startswith('LLAMA_QSA_DENSE_PREFILL_UNTIL=') for x in env),'Unexpected attention override')
    cmd=d['Config']['Cmd']
    n=int(cmd[cmd.index('--n-cpu-moe')+1])
    base=PROFILES[mode][0]
    check(base<=n<=base+(0 if mode=='lights' else 2),'Unexpected layer count')
    check(cmd==command(n,cmd[cmd.index('--device')+1]),'Unexpected inference flags')
    return n

def memory():
    cards = []
    for f in Path('/sys/class/drm').glob('card*/device/mem_info_vram_total'):
        total = int(f.read_text())/2**30
        if 19 < total < 21:
            cards.append((int(f.with_name('mem_info_vram_used').read_text())/2**30,total))
    check(len(cards)==1,'Expected exactly one 20 GiB card')
    used,total = cards[0]
    print(f'GPU {used:.2f}/{total:.2f} GiB used, {total-used:.2f} GiB free',flush=True)
    return total-used


def choose(mode,free):
    base,kv,reserve=PROFILES[mode]
    # Observed 12-layer peak including load, rounded up. Allow 0.44 GiB savings per layer.
    for n in range(base,base+(1 if mode=='lights' else 3)):
        left=free-(18.7-0.44*(n-12))
        if left>=reserve+0.10:
            print(f'{mode} | {n} CPU expert layers | projected free {left:.2f} GiB | target {reserve:.2f} GiB')
            return n
    raise RuntimeError('Insufficient projected headroom. Close GPU apps or use a lighter mode.')

def probe():
    check(json.loads(pod('image','inspect',IMAGE))[0]['Id'].removeprefix('sha256:')==IMAGE,'Gold II MTP1 image missing')
    for i,size in enumerate((23664328800,11520258240),1):
        path = MODELS/MODEL.replace('00001-',f'{i:05d}-')
        check(path.is_file() and path.stat().st_size==size,'Missing or incomplete '+str(path))
    print('ROCm containers use label=disable. Models read-only, no published inference port.',flush=True)
    result = sp.run(['podman','run','--rm','--network=none',*GPU,IMAGE,'--list-devices'],
                    text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=60)
    hits = re.findall(r'^\s*(ROCm\d+):[^\n]*\b7900\s*XT\b',result.stdout,re.M|re.I)
    check(result.returncode==0 and len(hits)==1,'ROCm probe failed. '+result.stdout[-1000:])
    return hits[0]


def command(layers,device):
    kv='f16'
    return ['-m','/models/'+MODEL,'--alias','Millet','--host','0.0.0.0','--port','8080',
           '--device',device,'-ngl','all','--n-cpu-moe',str(layers),'--threads','6',
           '--fit','off','-c','32768','-np','1','--load-mode','mmap','--lazy-mode','on',
           '-ot','per_layer_token_embd=CPU','--jinja','--flash-attn','on',
           '--cache-type-k',kv,'--cache-type-v',kv,'--spec-type','draft-mtp','--spec-draft-n-max','3']

def create(mode,layers,device,token):
    cmd=command(layers,device)
    return pod('create','--name',LLM,'--network',NET,'--network-alias',LLM,
               '--label',TAG+'='+STACK,'--label',OWNER+'='+GEN,'--label',MODE+'='+mode,
               '--label','local.millet.transaction='+token,*GPU,'--env',SETTINGS[0],'--env',SETTINGS[1],'-v',str(MODELS)+':/models:ro',IMAGE,*cmd)

def ready(cid):
    for _ in range(150):
        check(running(get(cid)),'Inference server exited')
        if sp.run(['podman','exec',cid,'curl','-fsS','--max-time','3','http://127.0.0.1:8080/health'],
                  capture_output=True).returncode==0:
            return
        time.sleep(2)
    raise RuntimeError('Inference readiness timeout')

def warmup():
    # Check the same DNS name and endpoint that Odysseus uses.
    code = """import json,urllib.request as u
body=dict(model='Millet',messages=[dict(role='user',content='Write the first twenty integers.')],
          temperature=0,max_tokens=24,chat_template_kwargs={'enable_thinking':False})
req=u.Request('http://millet4-llama:8080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
with u.build_opener(u.ProxyHandler({})).open(req,timeout=120) as r:
    result=json.load(r)
    assert result['choices'] and result['usage']['completion_tokens']>0
"""
    pod('exec',APP,'python','-c',code)


def ignore_interrupts():
    for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,signal.SIG_IGN)

def switch(mode,old):
    current=profile(old)
    previous=get(BACKUP)
    managed=current in PROFILES
    if managed:
        check(previous and not running(previous) and profile(previous) not in PROFILES,'Expected stopped pre-Gold backup')
    else:
        check(previous is None and mode!='restore','Backup conflict or no Gold profile to restore')
    check(not (old.get('HostConfig') or {}).get('AutoRemove'),'Current service uses auto-remove')
    services=[get(DB),get(APP)]
    check(all(services),'Odysseus or Chroma is missing')
    device=probe() if mode!='restore' else None
    token=uuid.uuid4().hex
    parked=LLM+'-prev-'+token if managed else BACKUP
    started=[]
    was_on=running(old)
    oid=old['Id']
    print('Switching inference. Recovery container name if interrupted:',parked,flush=True)
    try:
        if was_on:pod('stop',oid)
        time.sleep(3)
        if mode!='restore':
            layers=choose(mode,memory())
        pod('rename',oid,parked)
        if mode=='restore':
            cid=previous['Id']
            pod('rename',cid,LLM)
        else:
            cid=create(mode,layers,device,token)
            verify_gold(get(cid),mode)
        pod('start',cid)
        ready(cid)
        for service in services:
            if not running(service):
                started.append(service['Id'])
                pod('start',service['Id'])
        warmup()
        if mode!='restore':
            check(memory()>=PROFILES[mode][2],'Warmup missed reserve')
    except BaseException:
        ignore_interrupts()
        print('Restoring previous inference state.',file=sys.stderr)
        active=get(LLM)
        if active and active['Id']!=oid:
            aid=active['Id']
            if previous and aid==previous['Id']:
                if running(active):pod('stop',aid)
                pod('rename',aid,BACKUP)
            else:
                check(active['Config']['Labels'].get(TX)==token,'Unexpected replacement')
                pod('rm','-f',aid)
        if not get(LLM):pod('rename',oid,LLM)
        if was_on:
            if not running(get(oid)):pod('start',oid)
            ready(oid)
        for sid in reversed(started):
            if running(get(sid)):pod('stop',sid)
        raise
    print('Ready',profile(get(LLM)),flush=True)
    if managed:
        check(get(oid)['Id']==oid and not running(get(oid)),'Check parked profile')
        pod('rm',oid)

def summary(key,rows):
    med=statistics.median
    prose,lua=[[x for r in rows for x in r[0][j]] for j in (0,1)]
    inv=[x for r in rows for x in r[4]]
    hits=sum(x[3] for x in inv)
    pre,gen=[med(x[j] for x in inv) for j in (1,2)]
    score=(med(lua)*gen)**0.5 if hits==len(inv) else 0
    print(f'CPU {key[0]} draft {key[1]} {key[2]} | prose {med(prose):.2f} | Lua {med(lua):.2f} peak {max(lua):.2f} | prefill {pre:.2f} long decode {gen:.2f} | hits {hits}/{len(inv)} | MTP {sum(r[2] for r in rows)/sum(r[3] for r in rows):.1%} | sampled used {max(r[1] for r in rows):.2f} GiB | score {score:.2f}',flush=True)
    return score


require=check
def peerbench(d):
    check(running(d) and profile(d)=='peer','Select peer before benchmarking')
    layers=verify_gold(d,'peer')
    cid=d['Id']
    ready(cid)
    print('Live Peer Assist, 32K F16/F16, draft 3, CPU layers',layers,flush=True)
    files=[f for f in Path('/sys/class/drm').glob('card*/device/mem_info_vram_total') if 19<int(f.read_text())/2**30<21]
    check(len(files)==1,'Expected one RX 7900 XT')
    total=int(files[0].read_text())/2**30
    def guard():
        used=int(files[0].with_name('mem_info_vram_used').read_text())/2**30
        check(total-used>=3,'Peer reserve below 3 GiB. Benchmark stopped, server unchanged.')
        return used
    reps,depth=3,3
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
    print(f'Before benchmark: {peak:.2f} GiB VRAM used',flush=True)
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

    check(summary((layers,3,'f16'),[(samples,peak,accepted,drafts,long,hashes)])>0,'Retrieval failure')
    print('Peer benchmark complete. No container changes.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=[*PROFILES,'status','probe','restore','stop','bench-peer'],nargs='?',default='status')
    mode=p.parse_args().mode
    check(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Run rootless without sudo')
    with (ROOT/'modes.lock').open('a') as lock,(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a') as dyno:
        for f in (lock,dyno):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='probe':
            print('Gold II',probe())
            return
        old=get(LLM)
        check(old,'Missing millet4-llama. Inspect podman ps -a for parked containers')
        current=profile(old)
        if mode=='status':
            print('Selected',current,old['State']['Status'])
            if current in PROFILES: print('CPU expert layers',verify_gold(old,current))
            memory()
        elif mode=='bench-peer':peerbench(old)
        elif mode=='stop':
            if running(old):pod('stop',old['Id'])
        else:switch(mode,old)

if __name__=='__main__':
    def interrupt(*_):raise KeyboardInterrupt
    for sig in (signal.SIGHUP,signal.SIGTERM):signal.signal(sig,interrupt)
    try:main()
    except (OSError,RuntimeError,sp.SubprocessError,KeyboardInterrupt,ValueError,KeyError,IndexError) as exc:
        sys.exit(str(exc) or 'Interrupted')
