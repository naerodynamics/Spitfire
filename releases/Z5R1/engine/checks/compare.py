"""Compare two existing CPU builds with tiny deterministic models in a private scratch directory."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MODELS = ['qwen4exp-moe', 'qwen35moe-moe', 'llama-dense', 'llama-moe', 'inkling2-moe']
VARIANTS = ['absent', 'unit', 'negative', 'zero']
READERS = [
    {'LLAMA_PLE_DIRECT': '0'},
    {'LLAMA_LAZY_BUF_MB': '1'},
    {'LLAMA_QSA_PLE_HOSTGATHER': '0'},
    {'CHECK_MMAP_LAZY': '1'},
]


def ensure(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def compare(name, fixture, stock, port):
    a, b = array.array('f', stock), array.array('f', port)
    for x in [a, b]:
        ensure(len(x) == 96*128 and all(map(math.isfinite, x)) and any(x), name + ' invalid logits')

    def top(x, i):
        return max(range(128), key=lambda k: x[i*128+k])

    return {
        'synthetic_gguf_sha256': hashlib.sha256(fixture.read_bytes()).hexdigest(),
        'rows': 96, 'vocabulary': 128,
        'max_abs_difference': max(abs(x-y) for x,y in zip(a,b)),
        'normalized_squared_error': sum((x-y)**2 for x,y in zip(a,b)) / sum(x*x for x in a),
        'top1_matches': sum(top(a,i) == top(b,i) for i in range(96)),
        'stock_cpu_sha256': hashlib.sha256(stock).hexdigest(),
        'ported_cpu_sha256': hashlib.sha256(port).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ['stock_src', 'stock_build', 'port_src', 'port_build']:
        p.add_argument(k, type=lambda path: Path(path).resolve())
    p.add_argument('--variants', action='store_true', help='also check alternative PLE scales with gguf-py')
    args = p.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               LLAMA_HOST_EXPERTS_FROM_END='0', MOE_EXPERT_CACHE_MIB_TOTAL='0')
    for key in {k for r in READERS for k in r}:
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix='millet-cpu-') as tmp:
        root = Path(tmp)
        small = root / 'small'
        small.mkdir()

        def run(*cmd, overrides=None):
            result = subprocess.run(cmd, cwd=root, env={**env, **(overrides or {})},
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(result.stdout[-3500:].decode(errors='replace'))

        run(args.port_build/'bin/test-llama-archs', '-a', '^(qwen35moe|qwen4exp|inkling2|llama)$',
            '-s', '42', '-o', 'small/')
        if args.variants:
            run(sys.executable, HERE/'ple-variants.py', overrides={'PYTHONPATH': str(args.port_src/'gguf-py')})
        for label, src, build in [('stock', args.stock_src, args.stock_build),
                                  ('port', args.port_src, args.port_build)]:
            run('c++', '-std=c++17', '-O1', '-I'+str(src/'include'), '-I'+str(src/'ggml/include'),
                HERE/'compare.cpp', '-L'+str(build/'bin'), '-Wl,-rpath,'+str(build/'bin'),
                '-lllama', '-lggml', '-lggml-base', '-o', root/label)
        reports = {}
        for name in MODELS + (VARIANTS if args.variants else []):
            data = small/(name+'.gguf')
            run(root/'stock', data, 'stock.bin')
            run(root/'port', data, 'port.bin')
            port_bytes = (root/'port.bin').read_bytes()
            if name == 'qwen4exp-moe' or name in VARIANTS:
                for switch in READERS:
                    run(root/'port', data, 'other.bin', overrides=switch)
                    ensure(port_bytes == (root/'other.bin').read_bytes(),
                           f'{name} disagreed with {switch}')
            reports[name] = compare(name, data, (root/'stock.bin').read_bytes(), port_bytes)
        print(json.dumps(reports, indent=2))
        ensure(all(r['top1_matches'] == 96 and r['normalized_squared_error'] < 1e-8
                   for r in reports.values()), 'Numerical comparison failed.')


if __name__ == '__main__':
    main()
