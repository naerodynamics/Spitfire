"""Adaptive F16 and Q8 expert placement sweep from 16 down to 12 CPU expert layers with six threads, default host buffers, MTP 3 and 32K. Disables SELinux labeling only on this isolated trial.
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
        logs=sp.run(['podman','logs',cid],capture_output=True,text=True)
        evidence=list(dict.fromkeys(line for line in (logs.stdout+'\n'+logs.stderr).splitlines()
            if re.search(r'flash[_ ]att|KV buffer|K \(|V \(|KV cache size|n_ctx_per_seq|fallback|not supported',line,re.I)))
        print('Runtime evidence (check for overrides and separate draft context):')
        print('\n'.join(evidence[:30]) or 'No runtime confirmation. Treat flags as requested only.')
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
            if limit==192:
                reply=r['choices'][0]['message'].get('content') or ''
                return (t.get('prompt_n',0),t.get('prompt_per_second',0),rate,reply.strip().startswith('EMBER-7319'))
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
        long=[]
        for k in range(3):
            lines=[f'Bin {i:04d} holds {i*37%1000:03d} spare parts.' for i in range(384)]
            lines[189]='Bin 0189 holds the authorization code EMBER-7319.'
            prompt=f'Workshop inventory revision {k}.\n'+'\n'.join(lines)+'\nWhat is the code in bin 0189? Start with just the exact code on its own line. Then explain inventory management in 300 words.'
            peak=max(peak,guard())
            result=run(prompt,192)
            peak=max(peak,guard())
            long.append(result)
            print('  Inventory: %d prompt tokens, %.2f prompt t/s, %.2f generation t/s, code match %s'%result,flush=True)
        final=sp.run(['podman','logs',cid],capture_output=True,text=True,timeout=15)
        require(final.returncode==0,'Unable to verify server logs.')
        warnings=[line for line in (final.stdout+'\n'+final.stderr).splitlines()
                  if re.search('no FlashAttention vector kernel|converting K and V',line,re.I)]
        print('Vector conversion warning:',warnings or 'none logged',flush=True)
        return samples, peak, accepted, drafts, long
    finally:pod('rm','-f',cid)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe-only',action='store_true')
    args=parser.parse_args()
    reserve=1.0
    d=inspect(old)
    c=d['Config']
    require(d['State']['Running'] and c['Labels'].get('local.millet.stack')=='millet-q4-v1','Expected running Millet.')
    cmd=list(c['Cmd'])
    require('-ngl' in cmd and cmd[cmd.index('-ngl')+1]=='12' and '--device' in cmd and cmd[cmd.index('--device')+1].lower().startswith('vulkan'),'Expected Vulkan with 12 layers.')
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
    common=['--pull=never','--network=none','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups']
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
    cmd[cmd.index('--device')+1]=device
    help_run=sp.run(['podman','run','--rm',*opts,image,'--help'],capture_output=True,text=True,timeout=60)
    needed=('draft-mtp','--spec-draft-n-max','--n-cpu-moe','--threads','--verbosity','--flash-attn','--cache-type-k','--cache-type-v','q8_0')
    missing=[x for x in needed if x not in help_run.stdout+help_run.stderr]
    require(help_run.returncode==0 and not missing,'Check image flags. Missing '+str(missing))
    require('--no-host' in cmd and not set(cmd).intersection(('-fa','--flash-attn','-ctk','-ctv','--cache-type-k','--cache-type-v','--threads','-t')),'Unexpected baseline, no test run.')
    cmd.remove('--no-host')
    cmd+=['--threads','6','--verbosity','4']
    if args.probe_only:return
    card=cards[0]
    profiles=[(split,key) for split in range(16,11,-1) for key in ('f16','q8_0')]
    costs={}
    blocked=set()
    passed=[]
    rows=[]
    try:
        print(f'Pausing Vulkan. Checkpoint reserve {reserve} GiB. Keep terminal open.',flush=True)
        pod('stop',old)
        for i in range(2*len(profiles)):
            if i>=len(profiles) and i-len(profiles)>=len(passed): break
            split,key=profiles[i] if i<len(profiles) else passed[-1-(i-len(profiles))]
            if i<len(profiles) and key in blocked: continue
            name=f'{split} CPU / {key}'
            print('Requested',name,flush=True)
            time.sleep(2)
            used,total=vram()[card]
            cost=16.84 if key=='f16' else 16.48
            cost+=0.51*(16-split)
            if (split+1,key) in costs:
                cost=max(cost,costs[split+1,key]+0.55)
            cost=max(cost,costs.get((split,key),0))
            projected=used+cost
            print(f'Projected {projected:.2f} GiB before safety margin.')
            if total-projected<reserve+0.10:
                print(f'Skipping {name} to preserve VRAM reserve.')
                blocked.add(key)
                continue
            launch=cmd+['--flash-attn','on','--cache-type-k',key,'--cache-type-v',key]
            try:
                row=trial(launch,opts,image,mount,card,split,3,reserve,3)
                require(row[3]>0,'No draft counts. Cannot verify MTP.')
                costs[split,key]=max(costs.get((split,key),0),row[1]-used)
                if i<len(profiles): passed.append((split,key))
                rows.append((name,row))
            except (SystemExit,sp.CalledProcessError,ValueError) as exc:
                if split==16 or 'GiB' in str(exc) or sp.run(['podman','container','exists',tmp]).returncode!=1:raise
                blocked.add(key)
                print('Skipped',name,exc,flush=True)
    finally:
        if not inspect(old)['State']['Running']:pod('start',old)
        ready(old)
        print('Original Vulkan Millet is ready again.')
        print('CPU split/cache | Prose | Lua median | Lua max | Prefill | Long gen | Hit | MTP | GiB sampled')
        for name in dict(rows):
            group=[r for label,r in rows if label==name]
            p,l=[[x for r in group for x in r[0][j]] for j in (0,1)]
            long=[x for r in group for x in r[4]]
            pre,gen=[statistics.median(r[j] for r in long) for j in (1,2)]
            hits=sum(r[3] for r in long)
            acceptance=sum(r[2] for r in group)/sum(r[3] for r in group)
            peak=max(r[1] for r in group)
            print(f'{name:15} | {statistics.median(p):5.2f} | {statistics.median(l):10.2f} | {max(l):7.2f} | {pre:7.2f} | {gen:8.2f} | {hits}/{len(long)} | {acceptance:.1%} | {peak:.2f}')
            print(f'  {len(group)}/2 passes, {len(l)} Lua samples. Rates in tokens/s.')
        print('Checkpoint measurements only. A code match is only a smoke test.')
if __name__=='__main__':
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    main()
