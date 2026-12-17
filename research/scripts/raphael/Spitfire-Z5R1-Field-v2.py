#!/usr/bin/env python3
"""Millet Z / Raphael field meter. Run on Chimera as the rootless Podman user.
probe is read-only to services. gold and raphael temporarily switch the shared
inference service. End with Ctrl+C or use recover after a hard interruption.
Keep other Millet clients idle. The meter sees all shared chat traffic."""
import argparse,fcntl,hashlib,http.client,json,os,queue,re,signal,stat,statistics,subprocess as sp,sys,threading,time,uuid
from pathlib import Path
ROOT=Path.home()/'.local/share/millet-q4'
STATE=ROOT/'raphael-field-state.json'
OLD='millet4-llama'
BRIDGE='millet4-vscode'
NET='millet4-private'
TAG='local.millet.raphael.field'
GOLD='c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606'
Z5='ee8cc28e1756adcca75e99ad64067b549e1bc649366c9f5b668b7dd3aaa3ac04'
MODEL='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
GPU=['--pull=never','--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups','--security-opt=label=disable','--security-opt=no-new-privileges','--cap-drop=all']
SIGNALS=(signal.SIGINT,signal.SIGTERM,signal.SIGHUP)
METER=r'''
import http.client as http, json, time, math, itertools, threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

counter=itertools.count(1)
lock=threading.Lock()
def number(v):
    return v if type(v) in (int,float) and 0<=v<1e12 and math.isfinite(v) else None

class Meter:
    def __init__(self,req):
        self.start=time.monotonic()
        self.row=dict(seq=next(counter),stream=req.get('stream') is True,
            messages=len(req.get('messages') or []), tools=len(req.get('tools') or []),
            cache_request=req.get('cache_prompt') if type(req.get('cache_prompt')) is bool else None,
            text_ms=None,tool_ms=None,first_ms=None,status=0,complete=False,parse_error=False)
        self.buf=b''
    def elapsed(self):return round(1000*(time.monotonic()-self.start),2)
    def event(self,raw):
        if raw==b'[DONE]':
            self.row['complete']=True
            return
        try:
            data=json.loads(raw)
            for choice in data.get('choices',[]):
                d=choice.get('delta') or choice.get('message') or {}
                for k,flag in [('text_ms',bool((d.get('content') or '').strip())),('tool_ms',bool(d.get('tool_calls') or d.get('function_call')))]:
                    if flag and self.row[k] is None:
                        self.row[k]=self.elapsed()
                        if self.row['first_ms'] is None:self.row['first_ms']=self.row[k]
            t=data.get('timings') or {}
            for k in ('cache_n','prompt_n','prompt_ms','prompt_per_second','predicted_n','predicted_per_second','draft_n','draft_n_accepted'):
                n=number(t.get(k))
                if n is not None:self.row[k]=n
            usage=data.get('usage') or {}
            for k in ('prompt_tokens','completion_tokens'):
                if number(usage.get(k)) is not None:self.row[k]=usage[k]
            if not self.row['stream'] and data.get('choices'):self.row['complete']=True
        except Exception:self.row['parse_error']=True
    def feed(self,b,end=False):
        if self.row['parse_error']:return
        self.buf+=b
        if len(self.buf)>4*1024*1024:
            self.buf=b''
            self.row['parse_error']=True
            return
        if not self.row['stream']:
            if end:self.event(self.buf)
            return
        lines=self.buf.split(b'\n')
        self.buf=lines.pop()
        if end and self.buf:lines.append(self.buf)
        for l in lines:
            if l.startswith(b'data:'):self.event(l[5:].strip())
    def finish(self):
        self.row['done_ms']=self.elapsed()
        with lock:print('FIELD '+json.dumps(self.row,allow_nan=False),flush=True)

class Relay(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        if self.path not in ('/v1/models','/health'):return self.send_error(404)
        self.forward(None,None)
    def do_POST(self):
        if self.path!='/v1/chat/completions':return self.send_error(404)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if self.headers.get('Transfer-Encoding') or not 0<n<=12*1024*1024:return self.send_error(413)
            self.connection.settimeout(360)
            body=self.rfile.read(n)
            if len(body)!=n:raise ValueError
            m=Meter(json.loads(body))
        except Exception:return self.send_error(400)
        self.forward(body,m)
    def forward(self,body,m):
        c=http.HTTPConnection('127.0.0.1',8081,timeout=360)
        sent=False
        try:
            c.request(self.command,self.path,body,{'Content-Type':'application/json'})
            r=c.getresponse()
            if m:m.row['status']=r.status
            self.send_response(r.status)
            self.send_header('Content-Type',r.getheader('Content-Type','application/json'))
            self.send_header('Connection','close')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            sent=True
            while True:
                b=r.read1(65536)
                if not b:break
                if m and r.status==200:m.feed(b)
                self.wfile.write(b)
                self.wfile.flush()
            if m and r.status==200:m.feed(b'',True)
        except Exception:
            if m:m.row['complete']=False
            if not sent:self.send_error(502)
        finally:
            c.close()
            if m:m.finish()
class Server(ThreadingHTTPServer):
    def handle_error(self,*a):pass
if __name__=='__main__':
    Server(('0.0.0.0',8080),Relay).serve_forever()
'''

def check(cond,msg):
    if not cond:raise RuntimeError(msg)
def pod(*args,timeout=75):
    p=sp.run(['podman',*args],capture_output=True,text=True,timeout=timeout)
    if p.returncode:
        # Never print command arguments, model output or raw inspect data.
        raise RuntimeError('Podman '+args[0]+' failed (exit '+str(p.returncode)+')')
    return p.stdout.strip()
def get(name):
    code=sp.run(['podman','container','exists',name],capture_output=True,timeout=15).returncode
    if code==1:return None
    check(code==0,'Cannot check Podman state')
    return json.loads(pod('container','inspect',name))[0]
def live(d):return bool(d and d['State']['Running'])
def label(d,k):return (d['Config'].get('Labels') or {}).get(k)
RESERVE_GIB=2.5
def launch_floor(mode):
    return round(RESERVE_GIB+(15.73 if mode=='raphael' else 15.10),2)
def free(card):
    return (int((card/'mem_info_vram_total').read_text())-int((card/'mem_info_vram_used').read_text()))/2**30
def wait_engine(cid,port,card=None):
    for _ in range(150):
        if card:check(free(card)>=RESERVE_GIB,f'Below {RESERVE_GIB} GiB reserve during startup')
        check(live(get(cid)),'Engine exited during startup')
        if sp.run(['podman','exec',cid,'curl','-fsS','--max-time','2',f'http://127.0.0.1:{port}/health'],capture_output=True,timeout=10).returncode==0:return
        time.sleep(1)
    raise RuntimeError('Engine readiness timeout')
def bridge_request(prompt=False):
    key=ROOT/'vscode.key'
    st=key.lstat()
    check(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and not st.st_mode&0o077,'Unexpected bridge key permissions')
    auth=key.read_text().strip()
    check(re.fullmatch('[A-Za-z0-9_-]{48}',auth),'Unexpected bridge key format')
    c=http.client.HTTPConnection('127.0.0.1',17012,timeout=90 if prompt else 5)
    try:
        body=json.dumps(dict(model='Millet',messages=[dict(role='user',content='Reply only OK')],stream=True,max_tokens=8,temperature=0,cache_prompt=False)) if prompt else None
        c.request('POST' if prompt else 'GET','/v1/chat/completions' if prompt else '/v1/models',body,
                  {'Authorization':'Bearer '+auth,'Content-Type':'application/json'})
        res=c.getresponse()
        data=res.read()
        return res.status==200 and (b'[DONE]' in data if prompt else b'Millet' in data)
    finally:c.close()
def bridge_ready():
    for _ in range(20):
        try:
            if bridge_request():return
        except (OSError,http.client.HTTPException):pass
        time.sleep(1)
    raise RuntimeError('Existing VS Code bridge did not reach Millet on port 17012')
def preflight(mode):
    d=get(OLD); b=get(BRIDGE)
    check(live(d) and d['Image'].removeprefix('sha256:')==GOLD and label(d,'local.millet.stack')=='millet-q4-v1' and label(d,'local.millet.modes')=='gold2' and label(d,'local.millet.profile')=='peer','Start Gold II Peer first')
    check(not d['HostConfig'].get('AutoRemove') and NET in d['NetworkSettings']['Networks'],'Unexpected Peer container configuration')
    check(b and label(b,'local.millet.vscode')=='v1' and not b['HostConfig'].get('AutoRemove'),'Existing millet4-vscode v1 bridge required')
    binds=(b['HostConfig'].get('PortBindings') or {}).get('17012/tcp') or []
    check(len(binds)==1 and binds[0].get('HostIp')=='127.0.0.1' and str(binds[0].get('HostPort'))=='17012','Expected loopback bridge port 17012')
    check(any(m['Destination']=='/run/millet.key' and not m['RW'] and Path(m['Source'])==ROOT/'vscode.key' for m in b['Mounts']),'Unexpected bridge key mount')
    check(any(m['Destination']=='/models' and not m['RW'] and Path(m['Source']).resolve()==(ROOT/'models').resolve() for m in d['Mounts']),'Unexpected model mount')
    cmd=d['Config']['Cmd']
    def value(k):return cmd[cmd.index(k)+1]
    check(value('-m')=='/models/'+MODEL and value('--port')=='8080' and value('-c')=='32768' and value('--alias')=='Millet' and value('--spec-type')=='draft-mtp','Unexpected Gold command')
    check(17<=int(value('--n-cpu-moe'))<=24,'Unexpected Peer layer count')
    for i,n in enumerate((23664328800,11520258240),1):
        check((ROOT/'models'/MODEL.replace('00001-',f'{i:05d}-')).stat().st_size==n,'Model size mismatch')
    cards=[p.parent for p in Path('/sys/class/drm').glob('card*/device/mem_info_vram_total') if 19<int(p.read_text())/2**30<21]
    check(len(cards)==1,'Expected one 20 GiB card')
    wait_engine(d['Id'],8080)
    if live(b):bridge_ready()
    check(pod('run','--rm','--network=none','--pull=never','--read-only','--cap-drop=all','--entrypoint','python',b['Image'],'-I','-B','-c','import http.server;print(123)')=='123','Python relay preflight failed')
    if mode!='gold':
        dev=sp.run(['podman','run','--rm','--network=none',*GPU,Z5,'--list-devices'],capture_output=True,text=True,timeout=90)
        check(dev.returncode==0 and re.search(r'ROCm0:[^\n]*7900\s*XT',dev.stdout+dev.stderr,re.I) and value('--device')=='ROCm0','Z5 device probe failed. Expected RX 7900 XT on ROCm0')
    print('Trial reserve GiB',RESERVE_GIB)
    print('Peer healthy | CPU expert layers',value('--n-cpu-moe'),'| free GiB',round(free(cards[0]),3),'| bridge', 'running' if live(b) else 'stopped')
    return d,b,cards[0]
def restore(s):
    tok=s['token']
    check(re.fullmatch('[a-f0-9]{16}',tok) and all(re.fullmatch('[a-f0-9]{64}',s[k]) for k in ('peer','bridge')),'Invalid recovery journal')
    orig=get(s['peer']); b=get(s['bridge'])
    check(orig and orig['Image'].removeprefix('sha256:')==GOLD and label(orig,'local.millet.profile')=='peer' and orig['Name'].strip('/') in (OLD,OLD+'-saved-'+tok),'Original Peer identity mismatch')
    check(b and label(b,'local.millet.vscode')=='v1' and b['Name'].strip('/')==BRIDGE,'Bridge identity mismatch')
    for name in ('raphael-meter-'+tok,OLD):
        d=get(name)
        if not d or d['Id']==s['peer']:continue
        check(label(d,TAG)==tok,'Refusing to touch an unrelated container')
        pod('rm','-f',d['Id'])
    if orig['Name'].strip('/')!=OLD:pod('rename',s['peer'],OLD)
    if not live(get(s['peer'])):pod('start',s['peer'])
    if not s['was_on'] and live(b):pod('stop',s['bridge'])
    wait_engine(s['peer'],8080)
    if s['was_on']:
        if not live(get(s['bridge'])):pod('start',s['bridge'])
        bridge_ready()
    STATE.unlink()
    print('Original Peer healthy. Bridge state restored.',flush=True)
def launch(s,d,b,card,mode):
    tok=s['token']
    pod('stop',d['Id'])
    time.sleep(3)
    check(free(card)>=launch_floor(mode),f'Need {launch_floor(mode):.2f} GiB idle free for this trial')
    pod('rename',d['Id'],OLD+'-saved-'+tok)
    cmd=list(d['Config']['Cmd'])
    def replace(key,v):cmd[cmd.index(key)+1]=v
    replace('--host','127.0.0.1');replace('--port','8081')
    env=['GGML_MOE_HOST_OFFLOAD=0','GGML_SCHED_PIPELINE=0']
    if mode=='raphael':
        cmd=['-m','/models/'+MODEL,'--alias','Millet','--host','127.0.0.1','--port','8081','--device','ROCm0','-ngl','all',
            '--threads','6','--fit','off','-c','32768','-np','1','--load-mode','mmap','--lazy-mode','on',
            '-ot','per_layer_token_embd=CPU','--jinja','--flash-attn','on','--threads-batch','6','--batch-size','1536',
            '--ubatch-size','1536','--cache-type-k','f16','--cache-type-v','f16','--checkpoint-min-step','8192',
            '--n-cpu-moe','19','--spec-type','draft-mtp-adaptive','--spec-draft-n-max','3','--spec-draft-n-min-adaptive','1','--spec-draft-n-start','3']
        env+=['MTP_DRAFT_N_UBATCH=512']
    flags=[v for e in env for v in ('--env',e)]
    image=Z5 if mode=='raphael' else GOLD
    cid=pod('create','--name',OLD,'--network',NET,'--network-alias',OLD,'--label',TAG+'='+tok,
        '--log-driver=none',*GPU,*flags,'-v',str(ROOT/'models')+':/models:ro',image,*cmd)
    check(re.fullmatch('[0-9a-f]{64}',cid),'Unexpected engine ID')
    spec=get(cid)
    check(spec['Config']['Cmd']==cmd and spec['Image'].removeprefix('sha256:')==image and all(e in spec['Config']['Env'] for e in env),'Unexpected engine configuration')
    pod('start',cid)
    wait_engine(cid,8081,card)
    mid=pod('run','-d','--name','raphael-meter-'+tok,'--label',TAG+'='+tok,'--pull=never',
        '--network','container:'+cid,'--read-only','--image-volume=ignore','--cap-drop=all',
        '--security-opt=no-new-privileges','--log-driver=k8s-file','--entrypoint','python',b['Image'],'-I','-B','-u','-c',METER)
    check(re.fullmatch('[0-9a-f]{64}',mid),'Unexpected meter ID')
    if not s['was_on']:pod('start',b['Id'])
    bridge_ready()
    check(free(card)>=RESERVE_GIB,'Warmup blocked by low VRAM')
    check(bridge_request(True),'Bridge streaming check failed')
    return mid
def ratio(a,b):
    return round(100*a/b,2) if a is not None and b else None
def show(row,mode,low,free_now):
    out={'mode':mode,'sampled_low_gib':round(low,3),'free_gib':round(free_now,3)}
    for k in ('seq','messages','tools','text_ms','tool_ms','first_ms','status','done_ms','cache_n','prompt_n','prompt_per_second','predicted_n','predicted_per_second','draft_n','draft_n_accepted','completion_tokens','prompt_tokens'):
        v=row.get(k)
        if type(v) in (int,float) and 0<=v<1e12:out[k]=round(v,3)
    for k in ('complete','parse_error','cache_request','stream'):
        out[k]=row.get(k) if type(row.get(k)) is bool else None
    a,b=out.get('cache_n'),out.get('prompt_n')
    if None not in (a,b):
        out['input_n']=a+b
        out['reuse_pct']=ratio(a,a+b)
    out['mtp_pct']=ratio(out.get('draft_n_accepted'),out.get('draft_n'))
    return out
def summary(rows):
    data=[x for x in rows if x.get('status')==200 and x.get('complete') and not x.get('parse_error')]
    print('Complete requests',len(data),'of',len(rows),'excluding warmup')
    for name in ('first_ms','text_ms','tool_ms','done_ms','reuse_pct','prompt_per_second','predicted_per_second','mtp_pct'):
        values=[r[name] for r in data if r.get(name) is not None]
        if values:print(name,'median',round(statistics.median(values),2),'n',len(values))
def monitor(mid,card,mode,minutes,output):
    rows=[];low=free(card);q=queue.Queue()
    proc=sp.Popen(['podman','logs','-f',mid],stdout=sp.PIPE,stderr=sp.DEVNULL,text=True,start_new_session=True)
    def read():
        for line in proc.stdout:
            if line.startswith('FIELD '):q.put(line[6:])
        q.put(None)
    threading.Thread(target=read,daemon=True).start()
    start=time.monotonic(); announced=False
    try:
        while time.monotonic()-start<minutes*60:
            avail=free(card);low=min(low,avail)
            check(avail>=RESERVE_GIB,f'Below {RESERVE_GIB} GiB reserve. Ending trial.')
            try:raw=q.get(timeout=0.15)
            except queue.Empty:
                check(announced or time.monotonic()-start<15,'No telemetry from bridge check')
                continue
            check(raw is not None,'Meter disconnected')
            row=show(json.loads(raw),mode,low,avail)
            if not announced:
                check(row.get('status')==200 and row['complete'] and row['stream'] and not row['parse_error'] and row.get('predicted_n') and row.get('cache_n') is not None and row.get('prompt_n') is not None,'Warmup missing server timings or SSE completion')
                announced=True
                print('READY',mode,'| New VS Code chat with Millet Scout on port 17012 | Ctrl+C when idle to restore',flush=True)
                continue
            row['elapsed_s']=round(time.monotonic()-start,3)
            output.write(json.dumps(row)+'\n');output.flush()
            rows.append(row)
            def val(k):return row[k] if row.get(k) is not None else '-'
            print(f"#{val('seq')} input {val('input_n')} | reuse {val('reuse_pct')}% | first {val('first_ms')} ms | prefill {val('prompt_per_second')} | decode {val('predicted_per_second')} t/s | MTP {val('mtp_pct')}% | free {val('free_gib')} GiB | HTTP {val('status')} done {val('complete')}",flush=True)
    finally:
        proc.terminate()
        try:proc.wait(timeout=3)
        except sp.TimeoutExpired:proc.kill();proc.wait()
        summary(rows)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('probe','gold','raphael','recover'),default='probe',nargs='?')
    ap.add_argument('--minutes',type=int,default=30)
    a=ap.parse_args()
    check(1<=a.minutes<=180,'Choose 1-180 minutes')
    check(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Use rootless Podman')
    with (ROOT/'modes.lock').open('a') as ml,(Path(os.environ.get('XDG_RUNTIME_DIR',str(Path.home())))/'millet-rdna.lock').open('a') as dl:
        for f in (ml,dl):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.mode=='recover':
            if not STATE.exists():print('No pending field recovery.');return
            for sig in SIGNALS:signal.signal(sig,signal.SIG_IGN)
            restore(json.loads(STATE.read_text()))
            return
        check(not STATE.exists(),'Existing recovery journal. Run recover first.')
        d,b,card=preflight(a.mode)
        if a.mode=='probe':print('Probe passed. No services changed.');return
        tok=uuid.uuid4().hex[:16]
        s=dict(token=tok,peer=d['Id'],bridge=b['Id'],was_on=live(b))
        os.umask(0o077)
        path=Path.cwd()/('raphael-field-'+a.mode+'-'+tok+'.jsonl')
        with path.open('x') as out:
            print('Local metrics only:',path,flush=True)
            print('Shared inference trial. No changes to VS Code. Run recover after a hard interruption.',flush=True)
            def stop(*_):raise KeyboardInterrupt
            for sig in SIGNALS:signal.signal(sig,stop)
            pending=STATE.with_suffix('.'+tok)
            with pending.open('x') as f:
                json.dump(s,f);f.flush();os.fsync(f.fileno())
            pending.replace(STATE)
            try:
                mid=launch(s,d,b,card,a.mode)
                monitor(mid,card,a.mode,a.minutes,out)
            finally:
                for sig in SIGNALS:signal.signal(sig,signal.SIG_IGN)
                print('Restoring Peer...',flush=True)
                restore(s)
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('Trial stopped.')
    except BlockingIOError:sys.exit('Another Millet benchmark or switch holds the lock.')
    except Exception as exc:
        msg=str(exc) if type(exc)==RuntimeError else type(exc).__name__
        sys.exit('Stopped. '+msg+(' | Run recover before changing modes.' if STATE.exists() else ''))
