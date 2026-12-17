#!/usr/bin/env python3
"""Millet Z. Offline source verification, export and isolated rootless Podman build."""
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
TAG = 'localhost/millet-lab:b13235-gfx1100-z-r527-mtp1'
REV = '6790357d4f99d81e3ead72b4e7f64e33467d6066'
BUILD = '6790357d4-zr527-mtp1'
TREE = '5c8c25fb0805619d8c973df11d21956c2f15c2f6'
RESULT = '7ffc75689bc6019cf02b90bdccf29bd6e205f2cb'
BOOST = '4c391996c9b2b7ba72b5c6298fa4fdbb50932e5b'
PATCH = 'millet-z-b13235.patch'
SOURCE = 'upstream/llama.cpp-b13235.tar.gz'
HASHES = {
    'millet_z_dyno.py': '621e43b6acfb7df9bee36d2adeded32a057300c8ac1cbb3ff4e84db8903e97c0',
    PATCH: '9ad5311c7f1c983a8350a12a8a4326d76cebef21fa483171207e7183cef25669',
    SOURCE: 'abe99fabb11491384c1e35de5eb2de2506137ec53f48c3a6f345d8f214bc1a84',
    'Containerfile': '9bb6c7e6b68ca5d937a7d4c8dddeb76fe7a1e53d23d9c7353bb64b94bffd8a9a',
}
# Exact local images already used by the r527 and matched b13235 builds.
BASES = {
    'localhost/millet-lab:r527-gfx1100-native':
        '7cb0f3dedac263c8d78474130c5924595c1a38fd0734c0faa1306e0c7d726fe4',
    'localhost/millet-lab:b13235-gfx1100-native':
        'a99c122a196b2d3766f85335119de39dee6a9ad0b9f8c39fc198d14f06b73037',
}
NOTICES = ['LICENSE', 'NOTICE', 'upstream/LICENSE', 'third_party/radiance/LICENSE',
           'third_party/radiance/NOTICE', 'PORT.md', 'VALIDATION.md']
LABELS = {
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
    print('Millet Z verified', RESULT, flush=True)
    if reverse:
        git('apply', '--reverse', '--index', '--whitespace=nowarn', str(diff))
        check(git('write-tree') == TREE, 'Reverse application changed the original tree.')
        git('diff-files', '--quiet')
        print('Reverse verified', TREE, flush=True)
        return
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
    for tag, expected in BASES.items():
        if present(tag) and info(tag)[0] == expected:
            print('Local ROCm toolchain', tag, flush=True)
            return tag
    raise RuntimeError('Neither pinned native image was found. The source and patch remain available via export.')


def validated(name):
    ident, labels = info(name)
    check(all(labels.get(k) == v for k, v in LABELS.items()),
          'The image has different build labels. Leaving it untouched.')
    check(labels.get('local.millet.toolchain') in BASES.values(), 'Unexpected toolchain image.')
    version = capture(*RUN, ident, '--version')
    check(BUILD in version, 'Unexpected llama-server version.\n' + version[-800:])
    help_text = capture(*RUN, ident, '--help')
    for option in ['--spec-draft-n-max', 'draft-mtp', '--n-cpu-moe', '--load-mode', '--lazy-mode',
                   '--cache-type-k', '--cache-type-v', '--flash-attn']:
        check(option in help_text, 'Missing server option ' + option)
    print(version[-500:], flush=True)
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
    outfile = root / 'image-id'
    labels = {**LABELS, 'local.millet.toolchain': BASES[base]}
    cmd = ['podman', 'build', '--pull=never', '--network=none', '--layers',
           '--iidfile', str(outfile), '--build-arg', 'BASE_IMAGE=' + base,
           '--build-arg', 'JOBS=' + str(jobs)]
    for key,value in labels.items():
        cmd.extend(['--label', key + '=' + value])
    cmd.extend(['-f', str(ctx / 'Containerfile'), str(ctx)])
    print('Compiling gfx1100 with', jobs, 'jobs', flush=True)
    sp.run(cmd, check=True)
    ident = outfile.read_text().strip().removeprefix('sha256:')
    check(re.fullmatch('[0-9a-f]{64}', ident), 'Missing Podman build ID.')
    check(info(base)[0] == BASES[base], 'Toolchain tag changed during build.')
    check(validated(ident) == ident, 'Image identity changed during verification.')
    check(not present(TAG), 'A Z tag appeared during the build. Leaving it alone.')
    pod('tag', ident, TAG)
    check(info(TAG)[0] == ident, 'Tag verification failed.')
    print('Built', TAG, ident, flush=True)
    print('No service or model was started.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest='action')
    action.add_parser('verify', help='check sources, patch, result and reversal without Podman')
    exp = action.add_parser('export', help='export verified src/ and notices/ into a new directory')
    exp.add_argument('destination', type=Path)
    b = action.add_parser('build', help='build only the separate Z image')
    b.add_argument('--jobs', type=int, default=4, choices=range(1, 9))
    action.add_parser('probe', help='list GPU devices in the Z image without loading a model')
    action.add_parser('smoke', help='temporarily stop Millet and test Z MTP1 with 16 CPU expert layers')
    action.add_parser('lights-off', help='temporarily stop Millet for native/Z/Z/native with 12 CPU expert layers')
    args = parser.parse_args()
    if args.action in ('smoke', 'lights-off'):
        member('millet_z_dyno.py')
        import millet_z_dyno
        check(millet_z_dyno.tag('Z') == TAG, 'Incorrect benchmark tag')
        millet_z_dyno.main([args.action])
        return
    if args.action in ('build', 'probe'):
        check(os.geteuid() != 0, 'Run as your normal user for rootless Podman.')
        check(pod('info', '--format', '{{.Host.Security.Rootless}}').lower() == 'true',
              'This build uses rootless Podman.')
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
        sys.exit('Millet Z stopped. ' + str(exc))
