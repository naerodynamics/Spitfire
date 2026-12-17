"""Temporary ROCm probe. Disables SELinux labeling only on this isolated trial.
No network outside the container. Uses the previous ROCm image by ID.
Run without sudo. Avoid interrupting cleanup. Vulkan resumes on normal exit or test failure.
"""
import os, argparse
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
def bench(n):
    body=json.dumps(dict(model='Millet',temperature=0,seed=42,max_tokens=96,chat_template_kwargs={'enable_thinking':False},messages=[dict(role='user',content='Explain how Lua tables and functions work in 200 words. Include examples.')]))
    rates=[]
    for i in range(3):
        resp=json.loads(pod('exec',n,'curl','-fsS','--max-time','150','-H','Content-Type: application/json','-d',body,'http://localhost:8080/v1/chat/completions'))
        rate=resp.get('timings',{}).get('predicted_per_second')
        require(rate and rate>0,'No generation timing from llama.cpp.')
        print(f'Run {i+1}: {rate:.2f} tokens/s',flush=True)
        rates.append(rate)
    vram()
    return statistics.median(rates)
def main():
    d=inspect(old)
    c=d['Config']
    require(d['State']['Running'] and c['Labels'].get('local.millet.stack')=='millet-q4-v1','Expected running Millet.')
    cmd=list(c['Cmd'])
    require('-ngl' in cmd and cmd[cmd.index('-ngl')+1]=='12' and '--device' in cmd and cmd[cmd.index('--device')+1].lower().startswith('vulkan'),'Expected Vulkan with 12 layers.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-expert-layers', choices=['16','18','20'], default='18')
    parser.add_argument('--probe-only',action='store_true')
    args=parser.parse_args()
    layers=args.cpu_expert_layers
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Run as your normal rootless user.')
    image='332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a'
    pod('image','inspect',image)
    cmd[cmd.index('-ngl')+1]='all'
    cmd.extend(['--n-cpu-moe',layers])
    cmd[cmd.index('--host')+1]='127.0.0.1'
    mount=next(m for m in d['Mounts'] if m['Destination']=='/models')
    root=pathlib.Path.home()/'.local/share/millet-q4/models'
    require(not mount['RW'] and pathlib.Path(mount['Source']).resolve()==root.resolve(),'Unexpected models mount.')
    ready(old)
    print('Trial only: label=disable, no external network, read-only model files.',flush=True)
    cards=[k for k,(u,t) in vram().items() if 19<t<21 and t-u>=9]
    require(len(cards)==1,'Expected one 20 GiB GPU with at least 9 GiB free. Leaving Millet running.')
    common=['--pull=never','--network=none','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups','-e','GGML_CUDA_NO_PINNED=1']
    print('Using both DRM devices for enumeration. Only the RX 7900 XT will be selected.',flush=True)
    def probe(flags):
        result=sp.run(['podman','run','--rm',*flags,image,'--list-devices'],capture_output=True,text=True,timeout=60)
        out=result.stdout+'\n'+result.stderr
        print(out.strip(),flush=True)
        hits=re.findall(r'^\s*(ROCm\d+):[^\n]*\b7900\s*XT\b',out,re.M|re.I)
        return hits[0] if result.returncode==0 and len(hits)==1 else None
    opts=common+['--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']
    device=probe(opts)
    if not device:
        print('Checking device enumeration with default Podman confinement for comparison.',flush=True)
        probe(common)
        raise SystemExit('Trial could not select RX 7900 XT. Vulkan left running. Share both probe outputs.')
    print('Selected',device,flush=True)
    if args.probe_only:return
    cmd[cmd.index('--device')+1]=device
    cid=pod('create','--name',tmp,*opts,'-v',mount['Source']+':/models:ro',image,*cmd)
    require(re.fullmatch('[0-9a-f]{64}',cid),'Unexpected trial container ID.')
    try:
        print(f'Pausing Millet for ROCm trial: all GPU layers, CPU experts for first {layers}',flush=True)
        pod('stop',old)
        pod('start',cid)
        ready(cid)
        used,total=vram()[cards[0]]
        require(total-used>=2,'Under 2 GiB free after load. Skipping trial.')
        logs=sp.run(['podman','logs',cid],text=True,capture_output=True)
        for line in (logs.stdout+logs.stderr).splitlines():
            if re.search('offloaded|model buffer size',line,re.I):print(line)
        trial=bench(cid)
        print(f'ROCm, CPU experts on first {layers} layers: {trial:.2f} tokens/s (median)',flush=True)
    finally:
        try: pod('rm','-f',cid)
        finally:
            if not inspect(old)['State']['Running']:pod('start',old)
            ready(old)
            print('Original 12-layer Millet is ready again.')
if __name__=='__main__':main()
