#!/usr/bin/env python3
"""Chimera desktop-only experiment. Python 3.12+, rootless local Podman, Git.
check (default): local preflight. verify: fetch + verify both trees only.
build: compile two isolated images. bench: temporarily pause Millet for ABBA.
No desktop changes, host installs, model downloads or permanent server swaps.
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
            return rate,t.get('draft_n'),t.get('draft_n_accepted')
        prompts=['Explain how Lua tables and functions work in 200 words. Include examples.','Write only Lua code for a ring buffer module including push, pop, peek, capacity checks and a comprehensive test suite.']
        peak=guard()
        print(f'After load: {peak:.2f} GiB VRAM used',flush=True)
        run('Count upward from one to a hundred, one number per line.',24)
        samples=[[],[]]
        drafts=accepted=0
        for i in range(reps):
            for j in ([0,1] if i%2==0 else [1,0]):
                peak=max(peak,guard())
                rate,n,a=run(prompts[j],160)
                peak=max(peak,guard())
                if n is not None and a is not None:
                    drafts+=n
                    accepted+=a
                samples[j].append(rate)
                print(f'  {["Explanation","Lua"][j]} {i+1}: {rate:.2f} t/s',flush=True)
        if depth:
            if drafts:print(f'Draft acceptance: {accepted}/{drafts} ({accepted/drafts:.1%})')
            else:print('No draft counts reported. Check server output before attributing a gain to MTP.')
        return samples, peak, accepted, drafts
    finally:
        try:
            out=sp.run(['podman','logs','--tail','600',cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=10)
            lines=[l for l in out.stdout.splitlines() if re.search(r'expert.cache|moe.cache|buffer size|free memory|out of memory|mem_info|error:|fallback',l,re.I)]
            for l in lines[-25:]:print('  server:',l[:260],flush=True)
        except (OSError,sp.SubprocessError) as exc:print('Diagnostic log unavailable',exc)
        finally:pod('rm','-f',cid)
BASE='8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b'
REV='4c391996c9b2b7ba72b5c6298fa4fdbb50932e5b'
PATCH='1dea0f1b977f0a952c567b688126002de7258da2c3c8af0a6cdd80d1ce0daf5d'
TREES={'native':'746e9b3cf33c7fad20f3edc973d054c0e70f936f','boost':'11718c9d8415fb70fe3b5f7be407e942ecc3f523'}
STOCK='332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a'
MODEL='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
MODELS=Path.home()/'.local/share/millet-q4/models'
GPU=['--network=none','--pull=never','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups','--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']
def tag(name):return 'localhost/millet-lab:r527-gfx1100-'+name
recipe=r"""FROM docker.io/rocm/dev-ubuntu-24.04:10.2.0-full AS deps
ENV LD_LIBRARY_PATH=/opt/rocm/lib
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential cmake git libssl-dev curl libgomp1 && rm -rf /var/lib/apt/lists/*
FROM deps AS build
WORKDIR /src
COPY . .
ARG JOBS
RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S . -B build \
 -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
 -DGGML_NATIVE=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_RPC=OFF \
 -DGGML_HIP_RCCL=OFF -DCMAKE_HIP_FLAGS="-mcmodel=large -ftls-model=initial-exec" \
 -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q8_0-f16;bf16-bf16" \
 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
 -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_COMMIT=8e821c729 \
 && cmake --build build --target llama-server --parallel "$JOBS" \
 && test -f build/bin/libggml-hip.so
FROM deps
WORKDIR /app
COPY --from=build /src/build/bin/ /app/
ENV LD_LIBRARY_PATH=/app:/opt/rocm/lib
ENTRYPOINT ["/app/llama-server"]
"""
def fetch(url,path):
    print('Fetching',url,flush=True)
    with urllib.request.urlopen(url,timeout=180) as r, path.open('wb') as f:shutil.copyfileobj(r,f)
def sources(root,build,jobs):
    archive=root/'base.tgz'
    patch=root/'boost.patch'
    fetch('https://codeload.github.com/ggml-org/llama.cpp/tar.gz/'+BASE,archive)
    fetch('https://raw.githubusercontent.com/stew675/llama-cpp-rdna-boosts/'+REV+'/rdna-boosts-all.patch',patch)
    require(hashlib.sha256(patch.read_bytes()).hexdigest()==PATCH,'RDNA patch checksum mismatch')
    with tarfile.open(archive) as f:f.extractall(root,filter='data')
    src=next(root.glob('llama.cpp-*'))
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull)
    def git(*args):
        return sp.check_output(['git',*args],cwd=src,env=env,text=True).strip()
    git('init','-q','--object-format=sha1')
    git('add','-f','.')
    for name,tree in TREES.items():
        if name=='boost':git('apply','--index',str(patch))
        require(git('write-tree')==tree,'Unexpected '+name+' tree')
        print('Verified',name,tree,flush=True)
        if name=='native' and build:
            shutil.copytree(src,root/name,ignore=shutil.ignore_patterns('.git'),symlinks=True)
    if not build:return
    shutil.rmtree(src/'.git')
    src.rename(root/'boost')
    for name,tree in TREES.items():
        path=root/name
        (path/'Containerfile').write_text(recipe)
        args=['podman','build','--layers','--pull=missing','--build-arg','JOBS='+str(jobs),
              '--label','local.millet.tree='+tree,'-f',str(path/'Containerfile'),'-t',tag(name),str(path)]
        print('Building',tag(name),flush=True)
        sp.run(['nice','-n','10',*args],check=True)
        print('Built',tag(name),flush=True)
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
def bench(names):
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
    candidates={name:probe(name) for name in names}
    ready(orig)
    results={k:[] for k in names}
    print('Pausing Millet only. Recovery if interrupted: podman start millet4-llama',flush=True)
    try:
        pod('stop',orig)
        for name in names+names[::-1]:
            time.sleep(3)
            used,total=vram()[card]
            require(total-used>=17.5,'Insufficient desktop headroom. Leave other apps open and try later.')
            image,dev=candidates[name]
            cmd=['-m','/models/'+MODEL,'--alias','Millet','--host','127.0.0.1','--port','8080','--device',dev,
                 '-ngl','all','--threads','6','--fit','off','-c','32768','-np','1','--load-mode','mmap',
                 '--lazy-mode','on','-ot','per_layer_token_embd=CPU','--jinja','--flash-attn','on',
                 '--cache-type-k','f16','--cache-type-v','f16']
            print('Measuring',name,flush=True)
            flags=GPU.copy()
            if name=='boost':
                flags+=['--env','MOE_EXPERT_CACHE_MIB=0']
                print('Boost automatic expert cache explicitly OFF',flush=True)
            row=trial(cmd,flags,image,mount,card,21,3,3.0,3)
            require(row[3]>0,'Missing MTP counts')
            results[name].append(row)
    finally:
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        print('Restoring Millet',flush=True)
        if not inspect(orig)['State']['Running']:pod('start',orig)
        ready(orig)
        print('Original Millet healthy')
    for name,rows in results.items():
        rates=[statistics.median(x for r in rows for x in r[0][j]) for j in (0,1)]
        print(f'{name}: prose {rates[0]:.2f}, Lua {rates[1]:.2f} t/s, min sampled free {total-max(r[1] for r in rows):.2f} GiB')
        if name==names[0]:ref=rates
        else:print('Median change vs',names[0],*(f'{100*(a/b-1):+.2f}%' for a,b in zip(rates,ref)))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='check',choices=['check','verify','build','probe','bench','stock-bench'])
    p.add_argument('--jobs',type=int,choices=range(1,9),default=2)
    a=p.parse_args()
    require(hasattr(tarfile,'data_filter') and shutil.which('git'),'Need Python 3.12+ and git')
    if a.action=='verify':
        with tempfile.TemporaryDirectory() as root:sources(Path(root),False,a.jobs)
        return
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Use rootless Podman locally')
    graph=pod('info','--format','{{.Store.GraphRoot}}')
    print('Podman free GiB',round(shutil.disk_usage(graph).free/2**30,1),'temp free GiB',round(shutil.disk_usage(tempfile.gettempdir()).free/2**30,1),flush=True)
    if a.action=='check':
        vram()
        print('Server running:',inspect(old)['State']['Running'])
        return
    lock=(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.action=='build':
        with tempfile.TemporaryDirectory() as root:sources(Path(root),True,a.jobs)
        return
    print('GPU trials use label=disable and no network. Bench temporarily stops Millet.',flush=True)
    if a.action=='probe':
        for name in TREES:probe(name)
        return
    def stop(*_):raise SystemExit('Interrupted')
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    bench(['native','boost'] if a.action=='bench' else ['stock','native'])
if __name__=='__main__':
    try:main()
    except (OSError,sp.SubprocessError,ValueError,tarfile.TarError,StopIteration) as e:sys.exit('Stopped: '+str(e))
