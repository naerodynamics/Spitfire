#!/usr/bin/env python3
"""Chimera Zen 5 CPU lab. check/build/audit leave the running service alone.
quick: original vs GCC15 Zen 5. tune: GCC15 Zen 4 vs Zen 4 with Zen 5 tuning.
bench: all four, depth 3. plain: all four without MTP.
Trials stop and restore Millet, mount its models read-only and disable SELinux
label separation only on GPU containers. Build uses the Ubuntu toolchain test PPA.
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
MODEL='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
MODELS=Path.home()/'.local/share/millet-q4/models'
GPU=['--network=none','--pull=never','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups','--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']
BASE='8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b'
TREE='746e9b3cf33c7fad20f3edc973d054c0e70f936f'
PARENT='localhost/millet-lab:r527-gfx1100-native'
PID='7cb0f3dedac263c8d78474130c5924595c1a38fd0734c0faa1306e0c7d726fe4'
TAG='localhost/millet-lab:r527-zenlab-v1'
# Verified against the signed Ubuntu Toolchain test PPA Noble amd64 index.
# Signing fingerprint C8EC952E2A0E1FBDC5090F6A2C277A0A352154E5.
# Extracted in the throwaway compiler stage. Never install to host or final image.
PACKAGES=[
    ('pool/main/g/gcc-15/cpp-15-x86-64-linux-gnu_15.2.0-14ubuntu1~24~ppa1_amd64.deb', '4c62888e375bd78fa043684d604c773a16515b39355b7dc4b86fd96bc9005b67'),
    ('pool/main/g/gcc-15/g++-15-x86-64-linux-gnu_15.2.0-14ubuntu1~24~ppa1_amd64.deb', '9bcecd032ea69d2b6b0185320c792404aca3895ca95d980987a912e7c888bbcc'),
    ('pool/main/g/gcc-15/gcc-15-x86-64-linux-gnu_15.2.0-14ubuntu1~24~ppa1_amd64.deb', '9c000fefaee084a86c3b996de12b350922b8023884ddf9332101cf18f6f08b05'),
    ('pool/main/g/gcc-15/libgcc-15-dev_15.2.0-14ubuntu1~24~ppa1_amd64.deb', 'f46847965dd48c543cc81e3a2658d2322b14c79d7c2d3ac4c8d8d87c39f5be2d'),
    ('pool/main/g/gcc-16/libgcc-s1_16-20260315-1ubuntu1~24~ppa1_amd64.deb', 'c4ed89f1c027dd8049039e6af5fa9e29b3fd15a8da7ab61749fabf565973dcc7'),
    ('pool/main/g/gcc-16/libgomp1_16-20260315-1ubuntu1~24~ppa1_amd64.deb', '3be0540b1fc6e59857f80475b79d0b8eb3068ccfb254a33838eec0d59d57f789'),
    ('pool/main/g/gcc-15/libstdc++-15-dev_15.2.0-14ubuntu1~24~ppa1_amd64.deb', '8ccc2fb691735b2912a320b650eee663fbfb351600f1cb288a81ccede1e2aea2'),
    ('pool/main/g/gcc-16/libstdc++6_16-20260315-1ubuntu1~24~ppa1_amd64.deb', '17f9117ad94f189b08a39f775cd92476f76d52b954899455e2872747f1627841'),
]
TARGETS={'z4':('znver4','znver4'),'t5':('znver4','znver5'),'z5':('znver5','znver5')}
RECIPE=r"""FROM @parent AS compiler
USER root
COPY packages/ /tmp/packages/
RUN set -eu; . /etc/os-release; test "$VERSION_CODENAME" = noble; \
    mkdir -p /opt/tools; for f in /tmp/packages/*.deb; do dpkg-deb -x "$f" /opt/tools; done
ENV PATH=/opt/tools/usr/bin:$PATH
ENV LD_LIBRARY_PATH=/opt/tools/usr/lib/x86_64-linux-gnu:/app:/opt/rocm/lib
RUN set -eu; test "$(x86_64-linux-gnu-gcc-15 -dumpfullversion)" = 15.2.0; \
    x86_64-linux-gnu-gcc-15 --version; x86_64-linux-gnu-g++-15 --version; \
    mkdir -p /out/runtime; for f in libstdc++.so.6 libgcc_s.so.1 libgomp.so.1; do cp -L "/opt/tools/usr/lib/x86_64-linux-gnu/$f" /out/runtime/; done
COPY src/ /src/
WORKDIR /src
ARG JOBS
COPY compile.sh /compile.sh
RUN /bin/sh /compile.sh
FROM @parent
COPY --from=compiler /out/ /opt/zen/
LABEL local.millet.zen="v1" local.millet.parent="@pid"
"""
def compile_script():
    s='set -eu\n'
    for name,(arch,tune) in TARGETS.items():
        s+=f"""
echo 'Building {name}: -march={arch} -mtune={tune}'
cmake -S . -B /work/{name} -DCMAKE_C_COMPILER=x86_64-linux-gnu-gcc-15 -DCMAKE_CXX_COMPILER=x86_64-linux-gnu-g++-15 \
 -DZEN_ARCH={arch} -DZEN_TUNE={tune} -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
 -DGGML_HIP=OFF -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DBUILD_SHARED_LIBS=ON \
 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
 -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_COMMIT=8e821c729
flags=/work/{name}/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make
for lang in C CXX; do
  grep "^${{lang}}_FLAGS =" "$flags" | grep -F -- '-march={arch} -mtune={tune}' | grep -F -- '-fopenmp'
done
cmake --build /work/{name} --target ggml-cpu --parallel "$JOBS"
mkdir -p /out/{name}
cp -a /work/{name}/bin/libggml-cpu.so* /out/{name}/
cp "$flags" /out/{name}/
sha256sum /out/{name}/libggml-cpu.so
"""
    return s
def fetch(url,dst):
    with urllib.request.urlopen(url,timeout=180) as resp,dst.open('wb') as f:shutil.copyfileobj(resp,f)
def prepare(root):
    packages=root/'packages'
    packages.mkdir()
    for rel,digest in PACKAGES:
        dest=packages/Path(rel).name
        print('Verifying',dest.name,flush=True)
        fetch('https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu/'+rel,dest)
        require(hashlib.sha256(dest.read_bytes()).hexdigest()==digest,'Package checksum mismatch: '+dest.name)
    archive=root/'src.tgz'
    fetch('https://codeload.github.com/ggml-org/llama.cpp/tar.gz/'+BASE,archive)
    with tarfile.open(archive) as f:f.extractall(root,filter='data')
    archive.unlink()
    src=root/'src'
    (root/('llama.cpp-'+BASE)).rename(src)
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull)
    def git(*args):return sp.check_output(['git',*args],cwd=src,env=env,text=True).strip()
    git('init','-q','--object-format=sha1')
    git('add','-f','.')
    require(git('write-tree')==TREE,'Wrong source tree')
    shutil.rmtree(src/'.git')
    cm=src/'ggml/src/ggml-cpu/CMakeLists.txt'
    src_text=cm.read_text()
    marker='list(APPEND ARCH_FLAGS -march=native)'
    require(src_text.count(marker)==1,'Unexpected CPU flags')
    cm.write_text(src_text.replace(marker,'list(APPEND ARCH_FLAGS -march=${ZEN_ARCH} -mtune=${ZEN_TUNE})'))
    (root/'compile.sh').write_text(compile_script())
    (root/'Containerfile').write_text(RECIPE.replace('@parent',PARENT).replace('@pid',PID))
    print('Pinned source tree and compiler package hashes verified.',flush=True)
def identify(tag):
    info=json.loads(pod('image','inspect',tag))[0]
    image=info['Id'].removeprefix('sha256:')
    labels=info.get('Labels') or info['Config']['Labels']
    require(labels.get('local.millet.tree')==TREE,'Wrong llama.cpp revision')
    if tag==PARENT:require(image==PID,'Native image changed. Expected 7cb0f3dedac2.')
    else:require(labels.get('local.millet.zen')=='v1' and labels.get('local.millet.parent')==PID,'Wrong lab image')
    return image
extra_runtime=False
def envflags(name):
    search='/app' if name=='orig' else '/opt/zen/'+name
    dirs=[search]+(['/opt/zen/runtime'] if extra_runtime else [])+['/app','/opt/rocm/lib']
    return ['--env','LD_LIBRARY_PATH='+':'.join(dict.fromkeys(dirs))]
def local(image,cmd,flags=()):
    return pod('run','--rm','--pull=never','--network=none','--cap-drop=all','--security-opt=no-new-privileges',*flags,'--entrypoint','/bin/sh',image,'-ec',cmd)
def audit():
    ident=identify(TAG)
    expected=local(PID,'sha256sum /app/libggml-hip.so /app/llama-server /app/libggml-base.so /app/libggml-cpu.so')
    require(local(ident,'sha256sum /app/libggml-hip.so /app/llama-server /app/libggml-base.so /app/libggml-cpu.so')==expected,'Parent binaries differ')
    print('Unchanged binaries:',expected,flush=True)
    global extra_runtime
    for extra_runtime in (False,True):
        valid=True
        for name in ['orig',*TARGETS]:
            path='/app' if name=='orig' else '/opt/zen/'+name
            out=local(ident,'ldd -r /app/llama-server 2>&1 || true',envflags(name))
            if 'not found' in out or 'undefined symbol' in out:
                if extra_runtime:raise SystemExit(out)
                valid=False
                print('Bundled runtime needed, checking all four with the same libraries')
                break
            require('=> '+path+'/libggml-cpu.so' in out and '=> /app/libggml-hip.so' in out,out)
            print(name,*[l.strip() for l in out.splitlines() if 'libggml-cpu.so' in l],flush=True)
        if valid:break
    print('Shared runtime for all arms:', 'PPA runtime overlay' if extra_runtime else 'original image runtime')
    return ident
def probe(name):
    image=identify(TAG)
    p=sp.run(['podman','run','--rm',*GPU,*envflags(name),image,'--list-devices'],text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=90)
    hits=re.findall(r'^\s*(ROCm\d+):[^\n]*\b7900\s*XT\b',p.stdout,re.M|re.I)
    require(p.returncode==0 and len(hits)==1,p.stdout[-1500:])
    return image,hits[0]
def plan(names,depth):return [(n,21,depth,'f16',0) for n in names]
PLANS={'bench':plan(['orig','z4','t5','z5'],3),'plain':plan(['orig','z4','t5','z5'],0),
       'tune':plan(['z4','t5'],3),'quick':plan(['orig','z5'],3)}
def bench(test,checked):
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
    require({img for img,dev in candidates.values()}=={checked},'Lab image changed during probes')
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
            flags=GPU+envflags(name)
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
    pairs=[(0,3),(1,2),(2,3),(1,3),(0,1)] if len(names)==4 else [(0,1)]
    for i,j in pairs:
        a,b=names[i],names[j]
        print(a,'->',b)
        for k,work in enumerate(('prose','Lua')):
            same=values[a][1][k]==values[b][1][k] and len(values[a][1][k])==1
            print(f'  {work}: {100*(values[b][0][k]/values[a][0][k]-1):+.2f}% |',
                  'response hash and count match' if same else 'DIFFERENT OUTPUT OR LENGTH - interpret with caution')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='check',choices=['check','build','audit',*PLANS])
    p.add_argument('--jobs',default=4,type=int,choices=range(1,9))
    args=p.parse_args()
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Run with local rootless Podman')
    lock=(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identify(PARENT)
    require('9800X3D' in Path('/proc/cpuinfo').read_text(),'Expected Chimera 9800X3D')
    if args.action in ('check','build'):
        print(local(PID,"gcc --version | head -1; gcc -march=native -Q --help=target | grep -E 'march=|mtune=|mavx512vnni|mavxvnni '"))
        require(shutil.which('git') and hasattr(tarfile,'data_filter'),'Need git and Python with tar data filter')
        if args.action=='check':return
        with tempfile.TemporaryDirectory(prefix='zenlab-') as td:
            prepare(Path(td))
            sp.run(['nice','-n','10','podman','build','--pull=never','--network=none','--layers','--build-arg','JOBS='+str(args.jobs),'-t',TAG,'-f',td+'/Containerfile',td],check=True)
    checked=audit()
    if args.action not in PLANS:return
    print('GPU trials: network off, label=disable, 3 GiB sampled free floor. Do not switch profiles.',flush=True)
    def stop(*_):raise SystemExit('Interrupted')
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    bench(args.action,checked)
if __name__=='__main__':
    try:main()
    except (OSError,sp.SubprocessError,ValueError,tarfile.TarError,StopIteration) as e:sys.exit('Stopped: '+str(e))
