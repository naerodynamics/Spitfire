#!/usr/bin/env python3
"""Rootless ROCm build experiment for Chimera. No model mounts or server swaps."""
import argparse, json, os, re, shutil, subprocess, sys, tarfile, tempfile, urllib.request
from pathlib import Path

STOCK = '332c187175bec8ad7b37c11757161db94e5c5f884b5d1bfd29fd3ac6a8e1e04a'
def require(test, message):
    if not test:
        raise ValueError(message)

def pod(*args):
    return subprocess.check_output(['podman', *args], text=True).strip()

def probe(image, gpu=False):
    devices = ['--device=/dev/kfd','--device=/dev/dri','--group-add=keep-groups',
               '--security-opt=label=disable'] if gpu else []
    p = subprocess.run(['podman','run','--rm','--network=none','--pull=never',
                        '--cap-drop=all','--security-opt=no-new-privileges',*devices,
                        image, '--list-devices' if gpu else '--version'],
                       timeout=90, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout.strip(),flush=True)
    require(p.returncode == 0, 'Image probe failed')
    if gpu:
        require(re.search(r'ROCm\d+:.*7900\s*XT\b',p.stdout,re.I),'7900 XT not detected')
    return p.stdout

def revision(labels, version):
    label = labels.get('org.opencontainers.image.revision','') or ''
    match = re.search(r'(?im)^\s*version:\s*\S+\s+\(([a-f0-9]{7,40})\)',version)
    hashes = [s.lower() for s in (label, match[1] if match else '') if re.fullmatch('[a-fA-F0-9]{7,40}',s)]
    require(hashes,'No usable stock revision. Keep stock and inspect the version output.')
    sha = max(hashes,key=len)
    require(all(sha.startswith(h) for h in hashes),'Conflicting stock revisions')
    return sha

def recipe(docker, ggml, hip, jobs, mixed):
    cpu = '-DGGML_CPU_ALL_VARIANTS=ON'
    require(docker.count(cpu)==1 and 'ARG ROCM_DOCKER_ARCH=' in docker and
            '-DAMDGPU_TARGETS="$ROCM_DOCKER_ARCH"' in docker and 'AS server' in docker,
            'Unrecognized upstream ROCm recipe. Review before building.')
    flags = '-DGGML_CPU_ALL_VARIANTS=OFF -DGGML_NATIVE=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100'
    if mixed:
        m = re.search(r'set\s*\(GGML_CUDA_FA_QUANTS\s+"([a-z0-9_;-]+)"',ggml)
        require(m and 'ggml_cuda_fattn_instances' in hip,'Mixed KV support unconfirmed for this revision')
        pairs = m[1].split(';')
        require('q8_0-f16' not in pairs and 'all' not in pairs,'Mixed pair already requested upstream')
        flags += ' "-DGGML_CUDA_FA_QUANTS=' + ';'.join(pairs+['q8_0-f16']) + '"'
    docker, count = re.subn(r'-j\s*\$\(nproc\)',f'-j{jobs}',docker.replace(cpu,flags))
    require(count>0,'Could not limit build concurrency')
    print('Compiler options',flags,flush=True)
    return docker

def main():
    ap=argparse.ArgumentParser(description=__doc__+' Default is a local stock version check only.')
    ap.add_argument('--build', action='store_true',help='Download matching upstream sources and build a separate server image')
    ap.add_argument('--mixed',action='store_true',help='Also compile Q8_0 K / F16 V')
    ap.add_argument('--jobs',type=int,choices=range(1,17),default=4)
    ap.add_argument('--gpu-check',action='store_true',help='List devices with SELinux label separation disabled for this probe only')
    a=ap.parse_args()
    if a.mixed and not a.build: ap.error('--mixed requires --build')
    require(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Use rootless Podman as your normal user')
    info=json.loads(pod('image','inspect',STOCK))[0]
    labels=info.get('Labels') or info.get('Config',{}).get('Labels') or {}
    sha=revision(labels,probe(STOCK))
    print('Stock llama.cpp revision',sha)
    graph=Path(pod('info','--format','{{.Store.GraphRoot}}'))
    print('Podman storage free %.1f GiB' % (shutil.disk_usage(graph).free/2**30),flush=True)
    if not a.build:
        if a.gpu_check: probe(STOCK,True)
        return
    if len(sha)<40:
        req=urllib.request.Request('https://api.github.com/repos/ggml-org/llama.cpp/commits/'+sha,
                                   headers={'User-Agent':'millet-native'})
        with urllib.request.urlopen(req,timeout=45) as response:
            full=json.load(response)['sha']
        require(re.fullmatch('[0-9a-f]{40}',full) and full.startswith(sha),'Revision mismatch')
        sha=full
    tag='localhost/millet-native:'+sha[:12]+'-gfx1100'+('-mixed' if a.mixed else '')
    with tempfile.TemporaryDirectory(prefix='millet-') as tmp:
        root=Path(tmp)
        print('Fetching llama.cpp',sha,flush=True)
        with urllib.request.urlopen('https://codeload.github.com/ggml-org/llama.cpp/tar.gz/'+sha,timeout=120) as r, (root/'src.tgz').open('wb') as f:
            shutil.copyfileobj(r,f)
        with tarfile.open(root/'src.tgz') as archive:
            archive.extractall(root,filter='data')
        src=root/('llama.cpp-'+sha)
        docker=src/'.devops/rocm.Dockerfile'
        docker.write_text(recipe(docker.read_text(),(src/'ggml/CMakeLists.txt').read_text(),
                                 (src/'ggml/src/ggml-hip/CMakeLists.txt').read_text(),a.jobs,a.mixed))
        subprocess.run(['podman','build','--target','server','--build-arg','ROCM_DOCKER_ARCH=gfx1100',
                        '--build-arg','APP_REVISION='+sha,'-t',tag,'-f',str(docker),str(src)],check=True)
    image=pod('image','inspect','--format','{{.Id}}',tag).removeprefix('sha256:')
    print('Candidate',tag,'\nImage ID',image,flush=True)
    probe(image)
    if a.gpu_check: probe(image,True)
    print('Stock service untouched. Inference and performance still need benchmarking.')

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,subprocess.SubprocessError,tarfile.TarError,KeyError) as err:
        sys.exit('Stopped: '+str(err))
