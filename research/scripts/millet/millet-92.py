"""Test CPU threads and host buffers, MTP 3, 32K on ROCm. Disables SELinux labeling only on this isolated trial.
No network outside the container. Uses the previous ROCm image by ID.
Run without sudo. Avoid interrupting cleanup. Vulkan resumes on normal exit or test failure.
"""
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
    finally:pod('rm','-f',cid)
def main():
    d=inspect(old)
    c=d['Config']
    require(d['State']['Running'] and c['Labels'].get('local.millet.stack')=='millet-q4-v1','Expected running Millet.')
    cmd=list(c['Cmd'])
    require('-ngl' in cmd and cmd[cmd.index('-ngl')+1]=='12' and '--device' in cmd and cmd[cmd.index('--device')+1].lower().startswith('vulkan'),'Expected Vulkan with 12 layers.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe-only',action='store_true')
    parser.add_argument('--overdrive',action='store_true',help='16 CPU expert layers, 1 GiB checkpoint reserve instead of 17 and 1.5 GiB')
    parser.add_argument('--compare-image',help='Compare a trusted local ROCm server image by full sha256 ID to stock. No pulling.')
    parser.add_argument('--threads',type=int,choices=[4,6,8,12,16],help='Only for --compare-image')
    parser.add_argument('--default-host',action='store_true',help='Only for --compare-image')
    args=parser.parse_args()
    if not args.compare_image and (args.threads or args.default_host):parser.error('Select --compare-image to fix host/thread settings')
    if args.compare_image:require(re.fullmatch('[0-9a-f]{64}',args.compare_image),'Supply 64 lowercase hex characters for the image ID.')
    reserve=1.0 if args.overdrive else 1.5
    depth=3
    split=16 if args.overdrive else 17
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Run as your normal rootless user.')
    image='332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a'
    pod('image','inspect',image)
    cmd[cmd.index('-ngl')+1]='all'
    cmd[cmd.index('-c')+1]='32768'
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
    help_run=sp.run(['podman','run','--rm',*opts,image,'--help'],capture_output=True,text=True,timeout=60)
    require(help_run.returncode==0 and all(flag in help_run.stdout+help_run.stderr for flag in ('draft-mtp','--spec-draft-n-max','--n-cpu-moe')),'MTP flags missing from this build. Leaving Vulkan running.')
    require('--threads' in help_run.stdout+help_run.stderr and '--no-host' in cmd,'Unexpected baseline, no test run.')
    if args.compare_image:
        require(args.compare_image!=image,'Identical image IDs.')
        pod('image','inspect',args.compare_image)
    card=cards[0]
    def measure(profile,n):
        host,threads,build=profile
        print(f'\n{host} host buffers | threads={threads or "auto"} | {build}',flush=True)
        time.sleep(2)
        used,total=vram()[card]
        projected=(18.86 if split==16 else 18.39)+max(0,used-2.04)
        require(total-projected>=reserve,'Insufficient projected VRAM. Close GPU apps or use the default split.')
        flags=opts.copy()
        launch=cmd.copy()
        if host=='default':
            launch.remove('--no-host')
            k=flags.index('GGML_CUDA_NO_PINNED=1')
            del flags[k-1:k+1]
        if threads:launch+=['--threads',str(threads)]
        row=trial(launch,flags,image if build=='stock' else args.compare_image,mount,card,split,depth,reserve,n)
        require(row[3]>0,'No draft counts. Cannot verify MTP.')
        summarize(profile,[row])
        return row
    def summarize(profile,rows):
        p,l=[statistics.median(x for samples,*_ in rows for x in samples[j]) for j in range(2)]
        peak=max(r[1] for r in rows)
        rate=sum(r[2] for r in rows)/sum(r[3] for r in rows)
        print(f'{profile[0]:>10} {str(profile[1] or "auto"):>5} {profile[2]:>7} | prose {p:.2f} | Lua {l:.2f} | accepted {rate:.1%} | sampled {peak:.2f} GiB',flush=True)
        return p,l
    baseline=('diagnostic',0,'stock')
    scores={}
    confirmed={}
    try:
        print(f'Pausing Vulkan. Checkpoint reserve {reserve} GiB. Keep terminal open.',flush=True)
        pod('stop',old)
        if args.compare_image:
            baseline=('default' if args.default_host else 'diagnostic',args.threads or 0,'stock')
            best=baseline[:2]+('custom',)
        else:
            print('Screening. Three timed samples per workload per configuration.')
            for i,t in enumerate([0,8,4,12,6,16]):
                for host in (['diagnostic','default'] if i%2==0 else ['default','diagnostic']):
                    profile=(host,t,'stock')
                    try:scores[profile]=measure(profile,3)
                    except (SystemExit,sp.CalledProcessError,ValueError) as exc:
                        if profile==baseline or 'GiB' in str(exc) or sp.run(['podman','container','exists',tmp]).returncode!=1:raise
                        print('Profile unavailable:',exc,flush=True)
            print('Screening results, ranking challengers by Lua median:')
            for profile,row in scores.items():summarize(profile,[row])
            others=[p for p in scores if p!=baseline]
            require(others,'No challenger completed.')
            best=max(others,key=lambda p:statistics.median(scores[p][0][1]))
        print('Fresh confirmation runs A B B A',baseline,best,flush=True)
        for profile in [baseline,best,best,baseline]:
            confirmed.setdefault(profile,[]).append(measure(profile,5))
    finally:
        if not inspect(old)['State']['Running']:pod('start',old)
        ready(old)
        print('Original Vulkan Millet is ready again.')
    print(f'CONFIRMATION ONLY | 32K | MTP 3 | CPU experts {split} | medians in tokens/s')
    a,b=summarize(baseline,confirmed[baseline])
    x,y=summarize(best,confirmed[best])
    print(f'Challenger change: prose {100*(x/a-1):+.1f}% | Lua {100*(y/b-1):+.1f}%')
    print(f'Best confirmed Lua median {max(b,y):.2f} t/s. Target 92: {"met" if max(b,y)>=92 else "still open"}.')
if __name__=='__main__':
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    main()
