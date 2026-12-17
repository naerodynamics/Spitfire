#!/usr/bin/env python3
"""Spitfire Z5. Build a separate CPU-specialized Gold II image."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import zipfile

PACKAGE = Path(__file__).absolute().parent
TAG = 'localhost/millet-lab:spitfire-z5'
REV = '6790357d4f99d81e3ead72b4e7f64e33467d6066'
BUILD = '6790357d4-zr527-mtp1'
TREE = '5c8c25fb0805619d8c973df11d21956c2f15c2f6'
RESULT = '7ffc75689bc6019cf02b90bdccf29bd6e205f2cb'
BOOST = '4c391996c9b2b7ba72b5c6298fa4fdbb50932e5b'
PATCH = 'millet-z-b13235.patch'
SOURCE = 'upstream/llama.cpp-b13235.tar.gz'
import urllib.request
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
GOLD='c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606'
BASES={'localhost/millet-lab:b13235-gfx1100-z-r527-mtp1':GOLD}
HASHES={'LICENSE': '9597e4bbf002acd7ce9fb062751b558b3972b26da260c45ab7e006d8cf1946f6', 'NOTICE': '03ef14e76585d55403b0dd9cb00ebc6da2f0aff9e9b1a769fdaaffffdeaabb85', 'PORT.md': 'a6aa96b74f20a2c34ec3ef020e99093e9b90449edf0edec1d2baabbf5d161faa', 'VALIDATION.md': 'e195afccccffb2f671f1805e3803dd0d186899583ab8a0968bfa64e4290d0615', 'checks/compare.cpp': '5f2f269834552325083acf20942ccecd95e6e59e34638d51bcf305de9aa4b257', 'checks/compare.py': '618b22245518d76a8ea1539bd5ea6b461eecbaa5b199d607fb87a68284f15bc5', 'checks/cpu-comparison.json': '57d1dac4efd9d50929339447a1dcc4ada071bab7ed36cce3c7911f4f7e637f75', 'checks/ctest.txt': 'da1133acd18e307ba9bf3d0c949385cd5fb080341ac3dbd19921ab5f45161056', 'checks/make-mtp.py': 'bd557228a094637a9862f8c6d10b50afff7428e5082de626d9bd1480a0af3956', 'checks/ple-comparison.json': 'a79e0a2b107df7ce979218c806198f1c549f21bae6a7df666b5b1eb1cdc6e722', 'checks/ple-variants.py': '98d699049f879720b1b6af565b754beac9d7371be1cab59811744448cf976aed', 'checks/test-mtp.py': 'effcb8fbf63dd67e2995b57353c1cea6e94dc8f3d154b73f54e5f65f54a6887a', 'millet-z-b13235.patch': '9ad5311c7f1c983a8350a12a8a4326d76cebef21fa483171207e7183cef25669', 'third_party/radiance/LICENSE': 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30', 'third_party/radiance/NOTICE': '82e8e5907427dca0cad3384974d2832967e6294d8ca045153f7873c56bc8b7bd', 'upstream/LICENSE': '94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d', 'upstream/llama.cpp-b13235.tar.gz': 'abe99fabb11491384c1e35de5eb2de2506137ec53f48c3a6f345d8f214bc1a84', 'upstream/r527-release.json': 'fd068a31cf153e3d177a46f82ffab3a02aa6c7cc5dbcf054e22ae6eb643dd1e2', 'compile.sh': '1d3f5d20e428c4d05e41af24ceb174356d2960c0539804cbc677042fa772ca90', 'NAMEPLATE.txt': '769401951ac392b8b5b3d1a46bea1fb49d736d040d84d9d459de5ef64b1566af', 'README.md': 'a2aaa56258b21657655cbbf38e7373d7e9b432d220361922989a6d97979a8100', 'Containerfile': '388b69fab49e779a4b36fc10002ee103d9d57760baa812ba57a80f25ce9763ca', 'z5bench.py': 'b1079361e0ee759409d5a73f731cf8f305174938f4d9ef3b616e11648339b779'}
NOTICES = ['LICENSE', 'NOTICE', 'upstream/LICENSE', 'third_party/radiance/LICENSE',
           'third_party/radiance/NOTICE', 'PORT.md', 'VALIDATION.md']
LABELS = {'local.naero.engine':'Spitfire Z5','local.naero.assistant':'Millet Z','local.naero.model':'Qwen4-35B-A3B','local.naero.cpu':'gcc15.2-znver5','local.naero.compile':HASHES['compile.sh'],
    'org.opencontainers.image.revision': REV, 'local.millet.tree': RESULT,
    'local.millet.base-tree': TREE, 'local.millet.boost-commit': BOOST,
    'local.millet.patch-sha256': HASHES[PATCH],
    'local.millet.recipe-sha256': HASHES['Containerfile'],
}
RUN = ['run', '--rm', '--network=none', '--pull=never', '--cap-drop=all',
       '--security-opt=no-new-privileges']


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def member(name):
    if PACKAGE.is_dir():
        data = (PACKAGE / name).read_bytes()
    else:
        with zipfile.ZipFile(PACKAGE) as archive:
            data = archive.read(name)
    if name in HASHES:
        check(hashlib.sha256(data).hexdigest() == HASHES[name],
              'Checksum mismatch in ' + name)
    return data


def stage(root, reverse=False):
    """Make a private, verified build context. Never touch the caller's Git index."""
    check(hasattr(tarfile, 'data_filter'), 'Use Python 3.12+ or a Python with tarfile data_filter.')
    context = root / 'context'
    context.mkdir()
    recipe = member('Containerfile')
    diff = root / PATCH
    diff.write_bytes(member(PATCH))
    with tarfile.open(fileobj=io.BytesIO(member(SOURCE)), mode='r:gz') as tar:
        tar.extractall(root, filter='data')
    src = root / ('llama.cpp-' + REV)
    check(src.is_dir() and not (src / '.git').exists(), 'Unexpected source archive.')
    env = {k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT='0')

    def git(*args):
        return sp.check_output(['git', '-c', 'core.autocrlf=false', '-c', 'core.filemode=true',
                                *args], cwd=src, env=env, text=True).strip()

    git('init', '-q', '--object-format=sha1', '--template=')
    git('add', '-f', '--', '.')
    check(git('write-tree') == TREE, 'The pristine b13235 tree changed.')
    print('b13235 verified', TREE, flush=True)
    git('apply', '--index', '--check', '--whitespace=error', str(diff))
    git('apply', '--index', '--whitespace=error', str(diff))
    check(git('write-tree') == RESULT, 'Patched Git tree mismatch.')
    git('diff-files', '--quiet')
    git('apply', '--reverse', '--check', '--index', str(diff))
    print('r527 MTP1 tree verified', RESULT, flush=True)
    cm=src/'ggml/src/ggml-cpu/CMakeLists.txt'
    marker='list(APPEND ARCH_FLAGS -march=native)'
    original=cm.read_text()
    check(original.count(marker)==1, 'Unexpected CPU configuration')
    for filename in HASHES:
        if filename not in (SOURCE,PATCH):member(filename)
    if reverse:
        git('apply', '--reverse', '--index', '--whitespace=nowarn', str(diff))
        check(git('write-tree') == TREE, 'Reverse application changed the original tree.')
        git('diff-files', '--quiet')
        print('Reverse verified', TREE, flush=True)
        return
    cm.write_text(original.replace(marker,'list(APPEND ARCH_FLAGS -march=znver5 -mtune=znver5)'))
    for k in ['compile.sh','NAMEPLATE.txt']:
        (context/k).write_bytes(member(k))
    shutil.rmtree(src / '.git')
    src.rename(context / 'src')
    (context / 'Containerfile').write_bytes(recipe)
    for name in NOTICES:
        out = context / 'notices' / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(member(name))
    return context


def pod(*args, timeout=90):
    return sp.check_output(['podman', *args], text=True, timeout=timeout).strip()


def present(name):
    rc = sp.run(['podman', 'image', 'exists', name], timeout=60).returncode
    check(rc in (0, 1), 'Unable to query the local Podman image store.')
    return rc == 0


def info(name):
    data = json.loads(pod('image', 'inspect', name))[0]
    ident = data['Id'].removeprefix('sha256:')
    check(re.fullmatch('[0-9a-f]{64}', ident), 'Invalid Podman image ID.')
    return ident, data.get('Labels') or (data.get('Config') or {}).get('Labels') or {}


def base_image():
    check(present(GOLD) and info(GOLD)[0]==GOLD, 'Pinned local Gold II image missing: '+GOLD)
    name=next(iter(BASES))
    return name if present(name) and info(name)[0]==GOLD else GOLD

def audit(ident):
    def shell(im, command):
        return capture(*RUN,'--entrypoint','/bin/sh',im,'-ec',command)
    same='sha256sum /millet-z/llama-server /millet-z/libggml-base.so /millet-z/libggml-hip.so'
    check(shell(GOLD,same)==shell(ident,same),'GPU, base or server changed')
    links=shell(ident,'ldd -r /millet-z/llama-server')
    check('=> /opt/spitfire-z5/libggml-cpu.so' in links and 'not found' not in links and 'undefined symbol' not in links,'Backend loader check failed')
    check(shell(ident,'cat /opt/spitfire-z5/NAMEPLATE.txt').strip()==member('NAMEPLATE.txt').decode().strip(),'Label mismatch')
    print('Gold II server, base and HIP hashes matched. Loaded Z5 CPU backend.',flush=True)

def packages(ctx):
    pkg=ctx/'packages'
    pkg.mkdir()
    for rel,digest in PACKAGES:
        dest=pkg/Path(rel).name
        print('Checking',dest.name,flush=True)
        url='https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu/'+rel
        with urllib.request.urlopen(url,timeout=180) as resp,dest.open('wb') as stream:
            shutil.copyfileobj(resp,stream)
        check(hashlib.sha256(dest.read_bytes()).hexdigest()==digest,'Compiler checksum mismatch: '+dest.name)

def validated(name):
    ident, labels = info(name)
    check(all(labels.get(k) == v for k, v in LABELS.items()),
          'The image has different build labels. Leaving it untouched.')
    check(labels.get('local.millet.toolchain') in BASES.values(), 'Unexpected toolchain image.')
    audit(ident)
    version = capture(*RUN, ident, '--version')
    check(BUILD in version, 'Unexpected llama-server version.\n' + version[-800:])
    help_text = capture(*RUN, ident, '--help')
    for option in ['--spec-draft-n-max', 'draft-mtp', '--n-cpu-moe', '--load-mode', '--lazy-mode',
                   '--cache-type-k', '--cache-type-v', '--flash-attn']:
        check(option in help_text, 'Missing server option ' + option)
    print('Inherited server version (CPU plugin built separately)',version[-500:],flush=True)
    return ident


def capture(*args):
    proc = sp.run(['podman', *args], stdout=sp.PIPE, stderr=sp.STDOUT, text=True,
                  errors='replace', timeout=120)
    check(proc.returncode == 0, 'Image check failed.\n' + proc.stdout[-1800:])
    return proc.stdout


def build(root, jobs):
    if present(TAG):
        print('Checking existing Z image', flush=True)
        print('Verified', TAG, validated(TAG))
        return
    base = base_image()
    ctx = stage(root)
    packages(ctx)
    outfile = root / 'image-id'
    labels = {**LABELS, 'local.millet.toolchain': GOLD}
    cmd = ['podman', 'build', '--pull=never', '--network=none', '--layers',
           '--iidfile', str(outfile), '--build-arg', 'BASE_IMAGE=' + base,
           '--build-arg', 'JOBS=' + str(jobs)]
    for key,value in labels.items():
        cmd.extend(['--label', key + '=' + value])
    cmd.extend(['-f', str(ctx / 'Containerfile'), str(ctx)])
    print('Compiling GCC 15.2 Zen 5 CPU backend with', jobs, 'jobs', flush=True)
    sp.run(cmd, check=True)
    ident = outfile.read_text().strip().removeprefix('sha256:')
    check(re.fullmatch('[0-9a-f]{64}', ident), 'Missing Podman build ID.')
    check(info(base)[0] == GOLD, 'Toolchain tag changed during build.')
    check(validated(ident) == ident, 'Image identity changed during verification.')
    check(not present(TAG), 'A Z tag appeared during the build. Leaving it alone.')
    pod('tag', ident, TAG)
    check(info(TAG)[0] == ident, 'Tag verification failed.')
    print('Built', TAG, ident, flush=True)
    print('No service or model was started.')


def vulkan():
    """Inspect the original local Vulkan configuration without starting that container."""
    name='millet4-llama-original-vulkan'
    result=sp.run(['podman','container','exists',name],timeout=30)
    check(result.returncode in (0,1),'Could not inspect container store')
    if result.returncode:
        print('Original Vulkan container not present. Local Vulkan image candidates:')
        for line in pod('images','--format','{{.ID}} {{.Repository}}:{{.Tag}}').splitlines():
            if 'vulkan' in line.lower(): print(line)
        return
    data=json.loads(pod('container','inspect',name))[0]
    argv=data['Config'].get('Cmd') or []
    print('Original Vulkan container running:',data['State']['Running'])
    for k in ['--device','-ngl','--n-gpu-layers','--n-cpu-moe','--threads','-c','--ctx-size','--spec-type','--spec-draft-n-max','--cache-type-k','--cache-type-v','--flash-attn']:
        if k in argv[:-1]:print(k,argv[argv.index(k)+1])
    ident,labels=info(data['Image'].removeprefix('sha256:'))
    print('Vulkan image:',ident,'revision:',labels.get('org.opencontainers.image.revision','unknown'))
    print('Using temporary containers with no model, mount, or network.')
    flags=[*RUN,'--device=/dev/dri','--group-add=keep-groups','--security-opt=label=disable',ident]
    print(capture(*flags,'--version')[-500:])
    devices=capture(*flags,'--list-devices')
    print(devices[-1000:])
    helptext=capture(*flags,'--help')
    for k in ('--n-cpu-moe','--spec-draft-n-max','draft-mtp','--lazy-mode','--load-mode','--flash-attn','--cache-type-k','--cache-type-v'):
        print(k,'advertised' if k in helptext else 'missing')
    check(re.search(r'^\s*Vulkan\d+:.*\b7900\s*XT\b',devices,re.I|re.M),'7900 XT not confirmed on Vulkan.')
    print('Device enumeration only. No throughput or MTP support inferred.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest='action')
    action.add_parser('verify', help='check sources, patch, result and reversal without Podman')
    exp = action.add_parser('export', help='export verified src/ and notices/ into a new directory')
    exp.add_argument('destination', type=Path)
    b = action.add_parser('build', help='build only the separate Z image')
    b.add_argument('--jobs', type=int, default=4, choices=range(1, 9))
    action.add_parser('probe', help='list GPU devices in the Z image without loading a model')
    action.add_parser('vulkan', help='probe original Vulkan image without stopping Millet')
    action.add_parser('label', help='print the nameplate only')
    action.add_parser('smoke', help='pause Gold II Peer for a short Z5 test')
    action.add_parser('bench', help='pause Gold II Peer for a 19-layer ABBA comparison')
    args = parser.parse_args()
    print(member('NAMEPLATE.txt').decode(),flush=True)
    if args.action=='label':return
    if args.action=='vulkan':
        check(os.geteuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}').lower()=='true','Use rootless Podman')
        vulkan()
        return
    if args.action in ('build','probe','smoke','bench'):
        check(os.geteuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}').lower()=='true','Run as your normal user with rootless Podman.')
        check('9800X3D' in Path('/proc/cpuinfo').read_text(),'This package targets the Ryzen 7 9800X3D on Chimera.')
        base_image()
    if args.action in ('smoke','bench'):
        ident=validated(TAG)
        member('z5bench.py')
        import z5bench
        z5bench.IMAGES['z5']=ident
        z5bench.main([args.action])
        return
    if args.action == 'probe':
        ident = validated(TAG)
        devices = capture(*RUN, '--device=/dev/kfd', '--device=/dev/dri',
                          '--group-add=keep-groups', '--security-opt=label=disable',
                          ident, '--list-devices')
        print(devices)
        check(re.search(r'^\s*ROCm\d+:.*\b7900\s*XT\b', devices, re.I | re.M),
              'RX 7900 XT was not reported as a ROCm device.')
        return
    with tempfile.TemporaryDirectory(prefix='millet-z-') as tmp:
        root = Path(tmp).resolve()
        if args.action == 'build':
            build(root, args.jobs)
        elif args.action == 'export':
            dest = args.destination.expanduser().absolute()
            check(not os.path.lexists(dest), 'Export destination already exists.')
            shutil.copytree(stage(root), dest, symlinks=True)
            print('Exported', dest)
        else:
            stage(root, reverse=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, sp.SubprocessError, tarfile.TarError, zipfile.BadZipFile,
            KeyError, ValueError) as exc:
        sys.exit('Spitfire Z5 stopped. ' + str(exc))
