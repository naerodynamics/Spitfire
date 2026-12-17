"""Retry only the stopped Millet inference service. No host settings changed."""
import argparse, os, re, shutil, subprocess, time
from pathlib import Path
name='millet4-llama'
network='millet4-private'
label='local.millet.stack=millet-q4-v1'
models=Path.home()/'.local/share/millet-q4/models'
first='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
def pod(*args):
    return subprocess.run(['podman',*args],text=True,stdout=subprocess.PIPE,check=True).stdout.strip()
def state():
    return pod('container','inspect','--format','{{.State.Status}} exit={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}}',name)
def require(ok,msg):
    if not ok: raise SystemExit(msg)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vulkan',action='store_true',help='Use the official Vulkan image instead of ROCm')
    opt=parser.parse_args()
    require(os.getuid()!=0 and shutil.which('podman'),'Run as the same rootless Podman user.')
    info=pod('container','inspect','--format','{{index .Config.Labels "local.millet.stack"}} {{.Image}} {{.Id}}',name).split()
    require(len(info)==3 and info[0]=='millet-q4-v1','Unexpected container. No action taken.')
    _,image,cid=info
    old=state()
    print('Previous:',old,'Kernel:',os.uname().release,flush=True)
    require(old.split()[0] in ('exited','stopped'),'Only a stopped Millet container can be retried.')
    pod('network','inspect',network)
    for i,size in enumerate([23664328800,11520258240],1):
        f=models/first.replace('00001-',f'{i:05d}-')
        require(f.is_file() and f.stat().st_size==size,'Missing or incomplete: '+str(f))
    args=['--device=/dev/dri','--group-add=keep-groups']
    if opt.vulkan:
        image='ghcr.io/ggml-org/llama.cpp:server-vulkan'
        pod('pull',image)
    else:
        args+=['--device=/dev/kfd','-e','GGML_CUDA_NO_PINNED=1']
    probe=subprocess.run(['podman','run','--rm',*args,image,'--list-devices'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(probe.stdout,flush=True)
    hits=re.findall(r'^\s*(\w+\d+):[^\n]*(?:7900\s*XT|gfx1100)',probe.stdout,re.M|re.I)
    require(probe.returncode==0 and hits,'No usable 7900 XT found. Original container preserved.')
    backup=name+'-saved-'+str(time.time_ns())
    pod('rename',cid,backup)
    print('Preserved as',backup,flush=True)
    try:
        pod('run','-d','--name',name,'--network',network,'--label',label,*args,
            '-v',str(models)+':/models:ro,Z',image,'-m','/models/'+first,'--alias','Millet',
            '--host','0.0.0.0','--port','8080','--device',hits[0],'-ngl','12',
            '--fit','off','-c','8192','-np','1','--load-mode','mmap','--lazy-mode','on',
            '-ot','per_layer_token_embd=CPU','--no-host','--jinja')
    except subprocess.CalledProcessError:
        if subprocess.run(['podman','container','exists',name]).returncode==1:
            pod('rename',backup,name)
        raise
    print('Waiting for model load...',flush=True)
    for _ in range(180):
        if not state().startswith('running '):break
        p=subprocess.run(['podman','exec',name,'curl','-fsS','--max-time','3','http://localhost:8080/health'],capture_output=True)
        if p.returncode==0:
            print('Model ready. From the original launcher folder run: python3 millet.py start')
            return
        time.sleep(2)
    print(state(),flush=True)
    subprocess.run(['podman','logs','--tail','35',name])
    raise SystemExit('Model not ready. Check the output above.')
if __name__=='__main__':
    try:main()
    except (OSError,subprocess.CalledProcessError) as exc:raise SystemExit(str(exc))
