#!/usr/bin/env python3
"""Switch Millet inference profiles on the existing rootless Kinoite installation.
Finish active requests first. Use this script to recheck headroom on each start.
VRAM targets are launch checks, not limits on future GPU allocations.
"""
import argparse, fcntl, json, os, re, signal, subprocess as sp, sys, time, uuid
from pathlib import Path

ROOT = Path.home()/'.local/share/millet-q4'
MODELS = ROOT/'models'
LLM, APP, DB = 'millet4-llama', 'millet4-odysseus', 'millet4-chroma'
NET = 'millet4-private'
BACKUP = LLM+'-original-vulkan'
TAG, STACK = 'local.millet.stack', 'millet-q4-v1'
MODE = 'local.millet.profile'
OWNER = 'local.millet.modes'
IMAGE = '332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a'
MODEL = 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
# Preferred CPU expert layer count, KV type, minimum free GiB after warmup.
PROFILES = {'code': (26,'f16',5.0), 'peer': (21,'f16',3.0), 'lights': (16,'q8_0',1.5)}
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

def profile(d):
    labels = d['Config']['Labels']
    cmd = d['Config'].get('Cmd') or []
    if labels.get(OWNER)=='v1' and labels.get(MODE) in PROFILES and d['Image'].removeprefix('sha256:')==IMAGE:
        return labels[MODE]
    check('--device' in cmd and cmd[cmd.index('--device')+1].lower().startswith('vulkan')
          and '-ngl' in cmd and cmd[cmd.index('-ngl')+1]=='12','Unrecognized inference container')
    return 'vulkan'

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
    base,kv,reserve = PROFILES[mode]
    # Approximate model cost from same-machine 16-layer measurements.
    for layers in range(base,base+3):
        cost = (16.48 if kv=='q8_0' else 16.84) - (layers-16)*0.45
        if free-cost >= reserve+0.10:
            print(f'{mode} | {layers} CPU expert layers | {kv} | estimated {free-cost:.2f} GiB left')
            return layers
    raise RuntimeError('Too little VRAM for this profile. Close GPU apps or select a lighter mode.')

def probe():
    for i,size in enumerate((23664328800,11520258240),1):
        path = MODELS/MODEL.replace('00001-',f'{i:05d}-')
        check(path.is_file() and path.stat().st_size==size,'Missing or incomplete '+str(path))
    print('ROCm containers use label=disable. Models read-only, no published inference port.',flush=True)
    result = sp.run(['podman','run','--rm','--network=none',*GPU,IMAGE,'--list-devices'],
                    text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=60)
    hits = re.findall(r'^\s*(ROCm\d+):[^\n]*\b7900\s*XT\b',result.stdout,re.M|re.I)
    check(result.returncode==0 and len(hits)==1,'ROCm probe failed. '+result.stdout[-1000:])
    return hits[0]

def create(mode,layers,device,token):
    kv = PROFILES[mode][1]
    cmd = ['-m','/models/'+MODEL,'--alias','Millet','--host','0.0.0.0','--port','8080',
           '--device',device,'-ngl','all','--n-cpu-moe',str(layers),'--threads','6',
           '--fit','off','-c','32768','-np','1','--load-mode','mmap','--lazy-mode','on',
           '-ot','per_layer_token_embd=CPU','--jinja','--flash-attn','on',
           '--cache-type-k',kv,'--cache-type-v',kv,'--spec-type','draft-mtp','--spec-draft-n-max','3']
    return pod('create','--name',LLM,'--network',NET,'--network-alias',LLM,
               '--label',TAG+'='+STACK,'--label',OWNER+'=v1','--label',MODE+'='+mode,
               '--label','local.millet.transaction='+token,*GPU,'-v',str(MODELS)+':/models:ro',IMAGE,*cmd)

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

def switch(mode,old):
    previous = profile(old)
    original = get(BACKUP)
    if previous!='vulkan':
        check(original and profile(original)=='vulkan' and not running(original),'Missing or active Vulkan backup')
    else:
        check(original is None,'Vulkan backup name already taken')
    services = [get(DB),get(APP)]
    check(all(services),'Expected an existing Odysseus and Chroma installation.')
    device = probe() if mode!='vulkan' else None
    token = uuid.uuid4().hex
    parked = BACKUP if previous=='vulkan' else LLM+'-prev-'+token
    started = []
    was_on = running(old)
    oid = old['Id']
    try:
        if was_on:
            print('Stopping current inference. Active requests will end.',flush=True)
            pod('stop',oid)
        time.sleep(2)
        if mode!='vulkan':
            layers = choose(mode,memory())
        if mode==previous=='vulkan':
            cid = oid
        else:
            pod('rename',oid,parked)
            if mode=='vulkan':
                cid = original['Id']
                pod('rename',cid,LLM)
            else:
                cid = create(mode,layers,device,token)
        pod('start',cid)
        ready(cid)
        for svc in services:
            if not running(svc):
                started.append(svc['Id'])
                pod('start',svc['Id'])
        warmup()
        free = memory()
        if mode!='vulkan':
            check(free>=PROFILES[mode][2],'Post-warmup reserve missed')
    except BaseException:
        print('Switch failed. Restoring previous state.',file=sys.stderr)
        for svc in reversed(started):
            if running(get(svc)):
                pod('stop',svc)
        active = get(LLM)
        if active and active['Id']!=oid:
            aid = active['Id']
            sp.run(['podman','logs','--tail','12',aid])
            if original and aid==original['Id']:
                if running(active):
                    pod('stop',aid)
                pod('rename',aid,BACKUP)
            else:
                check(active['Config']['Labels'].get('local.millet.transaction')==token,'Unexpected replacement')
                pod('rm','-f',aid)
        if get(LLM) is None:
            pod('rename',oid,LLM)
        if was_on:
            if not running(get(oid)):
                pod('start',oid)
            ready(oid)
        elif running(get(oid)):
            pod('stop',oid)
        raise
    print('Ready:',mode,'at http://127.0.0.1:17011',flush=True)
    if previous!='vulkan':
        # Only retire an owned, stopped profile after the replacement passed its checks.
        pod('rm',oid)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=[*PROFILES,'status','stop','vulkan'])
    mode=parser.parse_args().mode
    check(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Run rootless without sudo')
    with (ROOT/'modes.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=get(LLM)
        check(old,'Missing millet4-llama. Check podman ps -a for parked containers.')
        current=profile(old)
        if mode=='status':
            cmd=old['Config']['Cmd']
            print('Selected:',current,old['State']['Status'])
            for flag in ('--n-cpu-moe','-c','--threads','--cache-type-k','--spec-draft-n-max'):
                if flag in cmd:
                    print(flag,cmd[cmd.index(flag)+1])
            memory()
        elif mode=='stop':
            if running(old):
                pod('stop',old['Id'])
            print('Inference stopped. Odysseus and Chroma unchanged.')
        else:
            switch(mode,old)

if __name__=='__main__':
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    try:
        main()
    except (OSError,RuntimeError,sp.SubprocessError,KeyboardInterrupt) as exc:
        sys.exit(str(exc) or 'Interrupted')
