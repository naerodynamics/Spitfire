"""Compare CPU expert splits at MTP depth 3 at 32K on ROCm. Disables SELinux labeling only on this isolated trial.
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
def trial(cmd,opts,image,mount,card,layers,depth,reserve):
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
        for i in range(5):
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
            log=sp.run(['podman','logs','--tail','160',cid],capture_output=True,text=True)
            for line in [l for l in (log.stderr+log.stdout).splitlines() if re.search('mtp|draft accept|speculative',l,re.I)][-4:]:print(line[:220])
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
    args=parser.parse_args()
    reserve=1.0
    depth=3
    order=[17,16,16,17]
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
    scores={}
    try:
        print('Pausing Millet for temporary benchmark. Keep terminal open.',flush=True)
        pod('stop',old)
        card=cards[0]
        last_peak=None
        previous=None
        idle=None
        print(f'Checkpoint reserve: {reserve:.2f} GiB. Estimates do not guarantee fit.',flush=True)
        for split in order:
            time.sleep(2)
            used,total=vram()[card]
            if idle is None: idle=2.04
            predicted=max(18.39 if split==17 else 18.86,0 if previous is None else last_peak+(previous-split)*0.48)+max(0,used-idle)
            print(f'{split} CPU expert layers: estimated free {total-predicted:.2f} GiB')
            if total-predicted<reserve:
                print('Stopping before load: projected headroom below reserve.')
                break
            try:
                samples,last_peak,accepted,drafts=trial(cmd,opts,image,mount,card,split,depth,reserve)
                previous=split
                scores.setdefault(split,[]).append((samples,last_peak,accepted,drafts))
                idle=used
            except (SystemExit,sp.CalledProcessError,ValueError) as e:
                print(f'Stopping sweep: {e}',flush=True)
                break
    finally:
        if not inspect(old)['State']['Running']:pod('start',old)
        ready(old)
        print('Original Vulkan Millet is ready again.')
    print('32K | MTP depth 3 | median tokens/s')
    results={}
    print('Split  Passes   Prose     Lua   Draft accepted   Sampled GiB')
    for split,rows in sorted(scores.items()):
        a,b=[statistics.median(x for samples,*_ in rows for x in samples[j]) for j in range(2)]
        u=max(row[1] for row in rows)
        accepted=sum(row[2] for row in rows)
        drafts=sum(row[3] for row in rows)
        ratio=f'{accepted/drafts:.1%}' if drafts else 'unverified'
        results[split]=(a,b,u)
        print(f'{split:>5} {len(rows):>7} {a:>7.2f} {b:>7.2f} {ratio:>16} {u:>13.2f}')
    if sum(map(len,scores.values()))!=len(order):print('Incomplete sweep. Compare only completed passes.')
    elif all(row[3]>0 for rows in scores.values() for row in rows):
        _,base,_=results[17]
        prose,lua,used=results[16]
        print("\nTAKARA'S FEED  /  @Nezo  /  local draft, nothing sent")
        print(f"Commander, we moved one layer’s experts onto the GPU. Millet went from {base:.2f} to {lua:.2f} tokens/s writing Lua.")
        print(f"VRAM: {used:.2f} of {total:.2f} GiB at the highest sample.")
        print("Tessa asked me to leave room for the desktop. I left it a little over a gigabyte." if 1 < total-used < 1.3 else "Tessa is measuring the remaining space with a ruler.")
        print("Please classify this as a successful coffee break." if lua>base else "We have successfully established why we stopped at 17.")
if __name__=='__main__':main()
