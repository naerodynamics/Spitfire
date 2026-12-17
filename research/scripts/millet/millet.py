"""Millet on Kinoite. Run python3 millet.py --help. No sudo or pip required."""
import argparse, hashlib, os, re, shutil, socket, subprocess, sys, time
from pathlib import Path
ROOT=Path.home()/'.local/share/millet-q4'
MODELS=ROOT/'models'
NET='millet4-private'
APP='millet4-odysseus'
LLM='millet4-llama'
DB='millet4-chroma'
TAG='local.millet.stack'
ID='millet-q4-v1'
UI='http://127.0.0.1:17011'
API='http://millet4-llama:8080/v1'
IMAGES={LLM:'ghcr.io/ggml-org/llama.cpp:server-rocm',
        APP:'ghcr.io/odysseus-dev/odysseus:latest',
        DB:'docker.io/chromadb/chroma:1.5.9@sha256:1e0b73a187a28757c572acba508c46f48c9e8b0acaf5c20e6d95cdedce1acdf6'}
URL='https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/'
PARTS=[('Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',23664328800,'d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433'),
       ('Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',11520258240,'419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4')]
GPU=['--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups']
def require(test,msg):
    if not test: raise SystemExit(msg)
def pod(*args, capture=False):
    p=subprocess.run(['podman',*args],check=True,text=True,stdout=subprocess.PIPE if capture else None)
    return p.stdout.strip() if capture else None
def exists(kind,name):
    p=subprocess.run(['podman',kind,'exists',name])
    require(p.returncode in (0,1),'Podman lookup failed')
    return p.returncode==0
def ours(name):
    if not exists('container',name):return False
    value=pod('inspect','--format','{{index .Config.Labels "'+TAG+'"}}',name,capture=True)
    require(value==ID,'Unrelated container detected: '+name)
    return True
def running(name):
    return pod('inspect','--format','{{.State.Running}}',name,capture=True)=='true'
def check():
    require(shutil.which('curl'),'curl is required')
    require(pod('info','--format','{{.Host.OCIRuntime.Name}}',capture=True)=='crun','Use crun for rootless keep-groups.')
    require(os.access('/dev/kfd',os.R_OK|os.W_OK) and any(os.access(p,os.R_OK|os.W_OK) for p in Path('/dev/dri').glob('renderD*')),'Check /dev/kfd and renderD* access on the host.')
    for n in (APP,DB,LLM):ours(n)
    if not exists('container',APP):
        for vol in ['millet4-app-data','millet4-app-logs','millet4-local']:
            require(not exists('volume',vol) or (ROOT/'owned').exists(),'Existing volume: '+vol)
    if not exists('container',DB):
        require(not exists('volume','millet4-chroma-data') or (ROOT/'owned').exists(),'Existing Chroma volume')
    if not exists('container',APP):
        with socket.socket() as s:s.bind(('127.0.0.1',17011))
    MODELS.mkdir(parents=True,exist_ok=True)
    remaining=sum(size-min(size,max([p.stat().st_size for p in (MODELS/name,MODELS/(name+'.part')) if p.exists()]or[0])) for name,size,_ in PARTS)
    free=shutil.disk_usage(ROOT).free
    print('Model storage:',ROOT, 'free %.1f GB, remaining download %.1f GB'%(free/1e9,remaining/1e9))
    require(free>remaining+3*10**9,'Not enough space for model and working margin.')
    pod('ps','--format','table {{.Names}}\t{{.Status}}')
    print('Also allow space for Podman images. Stop other GPU inference before starting Millet.')
def fetch(name,size,digest):
    path=MODELS/name
    part=MODELS/(name+'.part')
    src=path if path.exists() else part
    if src==part and (not part.exists() or part.stat().st_size<size):
        subprocess.run(['curl','-fL','--proto','=https','--retry','4','-C','-','-o',str(part),URL+name],check=True)
    print('Checking SHA-256:',name,flush=True)
    h=hashlib.sha256()
    with src.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):h.update(block)
    require(src.stat().st_size==size and h.hexdigest()==digest,'Bad model file. Move aside and retry: '+str(src))
    if src==part:part.rename(path)
def launch(name,*args,command=()):
    if ours(name):
        if not running(name):pod('start',name)
    else:
        pod('run','-d','--name',name,'--network',NET,'--label',TAG+'='+ID,*args,IMAGES[name],*command)
def wait_for(name,command):
    for _ in range(180):
        if not running(name):break
        if subprocess.run(['podman','exec',name,*command],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:return
        time.sleep(3)
    raise SystemExit('Service not ready. Inspect locally with podman logs --tail 60 '+name)
def start():
    check()
    for name,image in IMAGES.items():
        if not ours(name) and not (ROOT/(name+'.image')).exists():
            pod('pull',image)
            (ROOT/(name+'.image')).write_text(pod('image','inspect','--format','{{.Id}}',image,capture=True))
        if not ours(name):IMAGES[name]=(ROOT/(name+'.image')).read_text().strip()
    if not ours(LLM):
        devices=subprocess.run(["podman","run","--rm",*GPU,IMAGES[LLM],"--list-devices"],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True).stdout
        print(devices)
        require(re.search('7900|gfx1100',devices,re.I),'7900 XT not detected. Check ROCm, groups and SELinux before downloading.')
        helptext=pod('run','--rm',*GPU,IMAGES[LLM],'--help',capture=True)
        require(all(f in helptext for f in ['--load-mode','--lazy-mode','--fit-target']),'This llama.cpp build lacks required flags.')
        for part in PARTS:fetch(*part)
    if not exists('network',NET):pod('network','create',NET)
    elif not (ROOT/'network-ok').exists():raise SystemExit('Network name already in use.')
    (ROOT/'network-ok').touch()
    launch(LLM,*GPU,'-v',str(MODELS)+':/models:ro,Z',command=[
      '-m','/models/'+PARTS[0][0],'--alias','Millet','--host','0.0.0.0','--port','8080',
      '-c','32768','-np','1','--fit','on','--fit-target','3072','--load-mode','mmap',
      '--lazy-mode','on','-ot','per_layer_token_embd=CPU','--jinja'])
    wait_for(LLM,['curl','-fsS','http://localhost:8080/health'])
    (ROOT/'owned').touch()
    launch(DB,'-v','millet4-chroma-data:/data','-e','ANONYMIZED_TELEMETRY=FALSE')
    launch(APP,'-p','127.0.0.1:17011:7000','-v','millet4-app-data:/app/data','-v','millet4-app-logs:/app/logs',
      '-v','millet4-local:/app/.local','-e','AUTH_ENABLED=true','-e','LOCALHOST_BYPASS=false',
      '-e','ALLOWED_ORIGINS='+UI+',http://localhost:17011','-e','CHROMADB_HOST='+DB,'-e','LLM_HOST='+LLM,
      '-e','RESEARCH_LLM_ENDPOINT='+API+'/chat/completions')
    print('Open',UI,'after startup. Register the local admin account. In model endpoints select OpenAI-compatible, base URL',API,'model Millet. No cloud key.')
    wait_for(APP,['python','-c','import socket; socket.create_connection(("127.0.0.1",7000),2).close()'])
    test()
def test():
    pod('exec',APP,'python','-c','''import json,urllib.request as u
url="http://millet4-llama:8080/v1"
print("Models:",[m["id"] for m in json.load(u.urlopen(url+"/models",timeout=10))["data"]])
body={"model":"Millet","messages":[{"role":"user","content":"In one sentence explain what Lua's or operator returns."}],"max_tokens":100,"chat_template_kwargs":{"enable_thinking":False}}
r=json.load(u.urlopen(u.Request(url+"/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=120))
print(r["choices"][0]["message"]["content"])
print("Generation tokens/s:",r.get("timings",{}).get("predicted_per_second","see llama logs"))''')
    print('Verify actual GPU layer placement with python3 millet.py status')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','start','status','test','stop'])
    action=parser.parse_args().action
    require(os.getuid()!=0 and shutil.which('podman'),'Run on the host as your normal Podman user.')
    if action=='check':check()
    elif action=='start':start()
    elif action=='test':
        require(ours(APP) and ours(LLM),'Start Millet first.')
        test()
    elif action=='stop':
        for name in [APP,DB,LLM]:
            if ours(name) and running(name):pod('stop',name)
    else:
        for name in (APP,DB,LLM):
            if ours(name):print(name,'running' if running(name) else 'stopped')
        if ours(LLM):
            p=subprocess.run(['podman','logs',LLM],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in [l for l in p.stdout.splitlines() if re.search('offload|ROCm|gfx1100|tokens per second|7900|n_ctx |model buffer',l,re.I)][-20:]:print(line)
if __name__=='__main__':
    os.umask(0o077)
    try:main()
    except (OSError,subprocess.CalledProcessError) as e:sys.exit(str(e))
