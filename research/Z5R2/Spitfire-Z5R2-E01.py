#!/usr/bin/env python3
"""Spitfire Z5R2 E01 | Target and draft microbatch study on Z5R1.
probe checks the idle Raphael Master Peer without stopping it.
smoke compares 1536/512 and 1536/256 once at 19 CPU expert layers.
peer and lights run a four-cell matrix plus repeat control at 19 and 12 layers.
Use lights only with the desktop logged out. Stop client activity before testing.
Trials pause inference and restore the original Peer. Use recover after hard interruption.
VRAM sampling cannot prevent all OOMs. Reports are private JSONL in the launch directory.
"""
import math
import threading

SWITCH = "GGML_MOE_HOST_OFFLOAD=0"
import hashlib, fcntl, sys
from pathlib import Path
import os, argparse, signal
import json, pathlib, re, subprocess as sp, time, uuid, statistics

old = "millet4-llama"
tmp = "millet-bench-" + uuid.uuid4().hex[:10]


def pod(*args, timeout=180):
    p = sp.run(["podman", *args], capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        # Never print command arguments, model output or raw inspect data.
        raise RuntimeError(
            "Podman " + args[0] + " failed (exit " + str(p.returncode) + ")"
        )
    return p.stdout.strip()


def require(ok, msg):
    if not ok:
        raise SystemExit(msg)


def inspect(name):
    return json.loads(pod("container", "inspect", name))[0]


def vram():
    result = {}
    for f in pathlib.Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
        used = int(f.read_text()) / 2**30
        total = int(f.with_name("mem_info_vram_total").read_text()) / 2**30
        result[f.parts[-3]] = (used, total)
        print(f"{f.parts[-3]}: {used:.2f} / {total:.2f} GiB", flush=True)
    return result


def ready(n):
    for _ in range(120):
        if not inspect(n)["State"]["Running"]:
            break
        if (
            sp.run(
                [
                    "podman",
                    "exec",
                    n,
                    "curl",
                    "-fsS",
                    "--max-time",
                    "3",
                    "http://localhost:8080/health",
                ],
                capture_output=True,
            ).returncode
            == 0
        ):
            return
        time.sleep(2)
    print("Readiness failed", n)
    raise SystemExit("Could not confirm readiness: " + n)


def verify_batches(log, target, draft):
    def values(field):
        return re.findall(r"llama_context:\s+"+field+r"\s*=\s*(\d+)",log)
    require(values('n_batch')[:2]==['1536']*2 and
            values('n_ubatch')[:2]==[str(target),str(draft)],
            "Target/draft batch mismatch or missing startup logs")
    caches=[line for line in log.splitlines() if 'llama_kv_cache:' in line and 'cells,' in line]
    require(len(caches)>=2 and all('32768 cells' in x and 'K (f16)' in x and 'V (f16)' in x for x in caches),
            "Could not verify 32K F16/F16 cache allocation")
    buffers=re.findall(r"ROCm0 compute buffer size\s*=\s*([\d.]+) MiB",log)
    print("Verified 32K F16/F16 and microbatches",target,draft,"GPU buffers MiB",buffers[:2],flush=True)
    return list(map(float,buffers[:2]))

def trial(cmd, opts, image, mount, card, layers, depth, reserve, reps, target, draft):
    flags = ["--n-cpu-moe", str(layers)]
    flags += [
        "--spec-type",
        "draft-mtp-adaptive" if depth == "adaptive" else "draft-mtp",
        "--spec-draft-n-max",
        "3",
    ]
    if depth == "adaptive":
        flags += ["--spec-draft-n-min-adaptive", "1", "--spec-draft-n-start", "3"]
    opts += ["--label", LABEL + "=" + tmp]
    print(f'\n32K | CPU experts {layers} | draft {depth or "off"}', flush=True)
    expected = [SWITCH, "GGML_SCHED_PIPELINE=0"]
    if image == Z5:
        expected.append(f"MTP_DRAFT_N_UBATCH={draft}")
    for setting in expected:
        opts.extend(["--env", setting])
    cid = pod(
        "create",
        "--name",
        tmp,
        *opts,
        "-v",
        mount["Source"] + ":/models:ro",
        image,
        *cmd,
        *flags,
    )
    require(re.fullmatch("[0-9a-f]{64}", cid), "Unexpected trial container ID.")
    stop_watch = threading.Event()
    watcher = None
    faults = []
    readings = [0.0]
    root = pathlib.Path("/sys/class/drm", card, "device")

    def watch():
        try:
            total = int((root / "mem_info_vram_total").read_text()) / 2**30
            while not stop_watch.is_set():
                used = int((root / "mem_info_vram_used").read_text()) / 2**30
                readings[0] = max(readings[0], used)
                if total - used < reserve:
                    faults.append(f"Only {total-used:.3f} GiB free")
                    break
                stop_watch.wait(0.02)
        except Exception as exc:
            faults.append(f"VRAM read failed: {exc}")
        if faults:
            print(faults[0], "Stopping temporary trial.", flush=True)
            try:
                sp.run(["podman", "kill", cid], timeout=10, check=True)
            except (OSError, sp.SubprocessError) as exc:
                print("Trial stop error:", exc, flush=True)

    try:
        keys = {
            "MTP_DRAFT_N_UBATCH",
            "GGML_MOE_HOST_OFFLOAD",
            "GGML_SCHED_PIPELINE",
            "LLAMA_QSA_DENSE_PREFILL_UNTIL",
        }
        actual = [
            x for x in inspect(cid)["Config"]["Env"] if x.split("=", 1)[0] in keys
        ]
        require(
            sorted(actual) == sorted(expected),
            "Unexpected prefill settings. Cancelling trial.",
        )
        print("Verified runtime", *expected, flush=True)
        pod("start", cid)
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        ready(cid)
        startup=sp.run(["podman","logs",cid],stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors="replace",timeout=15)
        require(startup.returncode==0,"Cannot inspect microbatch sizes")
        buffers=verify_batches(startup.stdout,target,draft)

        def guard():
            if faults:
                raise SystemExit(faults[0])
            root = pathlib.Path("/sys/class/drm", card, "device")
            used = int((root / "mem_info_vram_used").read_text()) / 2**30
            total = int((root / "mem_info_vram_total").read_text()) / 2**30
            require(
                total - used >= reserve,
                f"Only {total-used:.2f} GiB free at checkpoint. Stopping benchmark.",
            )
            return used

        def run(prompt, limit):
            body = json.dumps(
                dict(
                    model="Millet",
                    temperature=0,
                    seed=42,
                    max_tokens=limit,
                    cache_prompt=False,
                    chat_template_kwargs={"enable_thinking": False},
                    messages=[dict(role="user", content=prompt)],
                )
            )
            r = json.loads(
                pod(
                    "exec",
                    cid,
                    "curl",
                    "-fsS",
                    "--max-time",
                    "150",
                    "-H",
                    "Content-Type: application/json",
                    "-d",
                    body,
                    "http://127.0.0.1:8080/v1/chat/completions",
                )
            )
            t = r.get("timings", {})
            rate = t.get("predicted_per_second")
            count = t.get("predicted_n", r.get("usage", {}).get("completion_tokens", 0))
            require(
                rate and math.isfinite(rate) and rate > 0 and (count >= 18 if limit == 24 else count == limit),
                "Short response or missing llama.cpp timing data.",
            )
            if limit == 192:
                require(
                    t.get("prompt_n", 0) == 5829 and math.isfinite(t.get("prompt_per_second", 0)) and t.get("prompt_per_second", 0) > 0,
                    "Incomplete inventory prompt timing",
                )
                reply = r["choices"][0]["message"].get("content") or ""
                return (
                    t.get("prompt_n", 0),
                    t.get("prompt_per_second", 0),
                    rate,
                    reply.strip().splitlines()[:1] == ["EMBER-7319"],
                    count,
                    hashlib.sha256(reply.encode()).hexdigest()[:16],
                )
            msg = r["choices"][0]["message"]
            payload = [
                msg.get(k) or ""
                for k in ("content", "reasoning_content", "reasoning", "tool_calls")
            ]
            require(any(payload), "Missing generated output")
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest()[:16]
            return (
                rate,
                t.get("draft_n", 0) or 0,
                t.get("draft_n_accepted", 0) or 0,
                digest,
                count,
            )

        prompts = [
            "Explain how Lua tables and functions work in 200 words. Include examples.",
            "Write only Lua code for a ring buffer module including push, pop, peek, capacity checks and a comprehensive test suite.",
        ]
        peak = guard()
        print(f"After load: {peak:.2f} GiB VRAM used", flush=True)
        run("Count upward from one to a hundred, one number per line.", 24)
        samples = [[], []]
        hashes = [[], []]
        drafts = accepted = 0
        for i in range(reps):
            for j in ([0, 1] if i % 2 == 0 else [1, 0]):
                peak = max(peak, guard())
                rate, n, a, digest, count = run(prompts[j], 160)
                require(
                    (n > 0) == bool(depth),
                    "Draft activity inconsistent with requested MTP mode",
                )
                hashes[j].append((digest, count))
                peak = max(peak, guard())
                if n is not None and a is not None:
                    drafts += n
                    accepted += a
                samples[j].append(rate)
                print(
                    f'  {["Explanation","Lua"][j]} {i+1}: {rate:.2f} t/s | {count} tokens | response {digest}',
                    flush=True,
                )
        if depth:
            if drafts:
                print(f"Draft acceptance: {accepted}/{drafts} ({accepted/drafts:.1%})")
            else:
                print(
                    "No draft counts reported. Check server output before attributing a gain to MTP."
                )
        long = []
        for k in range(reps):
            lines = [
                f"Bin {i:04d} holds {i*37%1000:03d} spare parts." for i in range(384)
            ]
            lines[189] = "Bin 0189 holds the authorization code EMBER-7319."
            prompt = (
                f"Workshop inventory revision {k}.\n"
                + "\n".join(lines)
                + "\nWhat is the code in bin 0189? Start with just the exact code on its own line. Then explain inventory management in 300 words."
            )
            peak = max(peak, guard())
            result = run(prompt, 192)
            peak = max(peak, guard())
            long.append(result)
            print(
                "  Inventory: %d prompt tokens, %.2f prompt t/s, %.2f generation t/s, code match %s | output %d tokens hash %s"
                % result,
                flush=True,
            )
        stop_watch.set()
        watcher.join()
        guard()
        return samples, max(peak, readings[0]), accepted, drafts, long, hashes, buffers
    finally:
        for sig in SIGS:
            signal.signal(sig, signal.SIG_IGN)
        stop_watch.set()
        if watcher and watcher.ident is not None:
            watcher.join()
        print(
            f"CPU {layers} | sampled peak including startup {readings[0]:.3f} GiB",
            flush=True,
        )
        try:
            out = sp.run(
                ["podman", "logs", cid],
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
                errors="replace",
                timeout=10,
            )
            require(out.returncode==0 and out.stdout.strip(),"Server diagnostics missing")
            require(not re.search(r"no FlashAttention vector kernel compiled|converting K and V to f16|\bnan\b|non[- ]finite|out of memory",out.stdout,re.I),
                    "Server reported a numerical, memory or kernel warning. Trial invalid.")
        except (OSError, sp.SubprocessError) as exc:
            raise RuntimeError("Cannot confirm trial diagnostics") from exc
        finally:
            pod("rm", "-f", cid)
            arm_signals()


GOLD = "c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606"
Z5 = "ee8cc28e1756adcca75e99ad64067b549e1bc649366c9f5b668b7dd3aaa3ac04"
MODEL = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODELS = Path.home() / ".local/share/millet-q4/models"
GPU = [
    "--network=none",
    "--pull=never",
    "--device=/dev/kfd",
    "--device=/dev/dri",
    "--group-add=keep-groups",
    "--security-opt=label=disable",
    "--security-opt=no-new-privileges",
    "--cap-drop=all",
]


ROOT = MODELS.parent
JOURNAL = ROOT / "spitfire-z5r2-e01.json"
LABEL = "local.millet.z5r2.e01"
SIGS = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)


def interrupt(*_):
    raise KeyboardInterrupt


def arm_signals():
    for sig in SIGS:
        signal.signal(sig, interrupt)


def identity():
    d = inspect(old)
    labels = d["Config"]["Labels"]
    j = json.loads((ROOT / "raphael-master-v1.json").read_text())
    require(
        j.get("phase") == "ready"
        and j.get("mode") == "peer"
        and j.get("token")
        and labels.get("local.millet.raphael.master") == j["token"]
        and labels.get("local.millet.raphael.master.mode") == "peer",
        "Expected Raphael Master peer. Run raphael status first.",
    )
    require(
        d["Image"].removeprefix("sha256:") == Z5
        and not d["HostConfig"].get("AutoRemove"),
        "Unexpected engine or auto-remove",
    )
    require(not (ROOT / "raphael-field-state.json").exists(), "Finish Field first.")
    return d


def preflight():
    d = identity()
    require(d["State"]["Running"], "Start raphael peer first")
    mount = next(m for m in d["Mounts"] if m["Destination"] == "/models")
    require(
        not mount["RW"] and Path(mount["Source"]).resolve() == MODELS.resolve(),
        "Unexpected mount",
    )
    for i, size in enumerate((23664328800, 11520258240), 1):
        require(
            (MODELS / MODEL.replace("00001-", f"{i:05d}-")).stat().st_size == size,
            "Verify model files",
        )
    cards = [k for k, (_, t) in vram().items() if 19 < t < 21]
    require(len(cards) == 1, "Expected one 20 GiB card")
    for im in [Z5]:
        out = sp.run(
            ["podman", "run", "--rm", *GPU, im, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=90,
        )
        require(
            out.returncode == 0
            and re.search(r"ROCm0:[^\n]*7900\s*XT\b", out.stdout + out.stderr, re.I),
            "7900 XT probe failed on " + im[:12],
        )
    ready(d["Id"])
    print("Probe passed. Z5 present. Master Peer healthy.", flush=True)
    return d["Id"], mount, cards[0]


def restore():
    for sig in SIGS:
        signal.signal(sig, signal.SIG_IGN)
    s = json.loads(JOURNAL.read_text())
    name = s["trial"]
    require(re.fullmatch("millet-bench-[a-f0-9]{10}", name), "Bad journal")
    d = identity()
    require(d["Id"] == s["peer"], "Peer identity changed. Inspect manually.")
    code = sp.run(["podman", "container", "exists", name], timeout=15).returncode
    require(code in (0, 1), "Unable to inspect trial")
    if code == 0:
        t = inspect(name)
        require(
            t["Config"]["Labels"].get(LABEL) == name
            and t["Image"].removeprefix("sha256:") == Z5,
            "Unexpected container. Inspect manually.",
        )
        pod("rm", "-f", t["Id"])
    if not d["State"]["Running"]:
        pod("start", d["Id"])
    ready(d["Id"])
    JOURNAL.unlink()
    print("Original Raphael Peer healthy.", flush=True)


CONTROL=(1536,512)
HYBRID=(1536,256)
CELLS=[CONTROL,HYBRID,(768,256),(768,512),CONTROL]

def metrics(row):
    samples,peak,a,n,inv,h,buffers=row
    med=statistics.median
    require(n>0 and 0<=a<=n,"Invalid draft statistics")
    return dict(peak_used=peak,mtp=a/n,prose=med(samples[0]),lua=med(samples[1]),
                prefill=med(x[1] for x in inv),decode=med(x[2] for x in inv),
                hits=sum(x[3] for x in inv),lua_hashes=sorted(set(x[0] for x in h[1])),
                samples=samples,inventory=inv,buffers_mib=buffers,short_hashes=h)

def compare(x,b):
    return {k:100*(x[k]/b[k]-1) for k in ('lua','prefill','decode')} | {
        'saved_mib':1024*(b['footprint']-x['footprint']),
        'lua_match':x['lua_hashes']==b['lua_hashes'],
        'inventory_matches':sum(i[5]==j[5] for i,j in zip(x['inventory'],b['inventory']))}

def measure(mount,card,mode):
    layers,floor=(12,1.0) if mode=='lights' else (19,2.5)
    reps=1 if mode=='smoke' else 3
    path=Path.cwd()/f"Z5R2-E01-{mode}-{tmp[-10:]}.jsonl"
    print("Report:",path,flush=True)
    results=[]
    base=None
    with path.open('x') as f:
        def save(obj):
            print(json.dumps(obj,allow_nan=False),file=f,flush=True)
            os.fsync(f.fileno())
        save(dict(mode=mode,image=Z5,model=MODEL,cpu_layers=layers,reps=reps,reserve=floor))
        for index,(target,draft) in enumerate(CELLS[:2] if reps==1 else CELLS):
            img=Z5
            time.sleep(3)
            used,total=vram()[card]
            estimate=max(18.7-0.44*(layers-12),base['footprint'] if base else 0)
            left=total-used-estimate
            print(f"Trial {index+1} target {target} draft {draft} | projected free {left:.3f} GiB | floor {floor:.2f}",flush=True)
            require(left>=floor+0.10,"Insufficient projected VRAM. No retry.")
            cmd = [
                "-m",
                "/models/" + MODEL,
                "--alias",
                "Millet",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "--device",
                "ROCm0",
                "-ngl",
                "all",
                "--threads",
                "6",
                "--fit",
                "off",
                "-c",
                "32768",
                "-np",
                "1",
                "--load-mode",
                "mmap",
                "--lazy-mode",
                "on",
                "-ot",
                "per_layer_token_embd=CPU",
                "--verbosity",
                "4",
                "--jinja",
                "--flash-attn",
                "on",
                "--cache-type-k",
                "f16",
                "--cache-type-v",
                "f16",
            ]
            if img == Z5:
                cmd += [
                    "--threads-batch",
                    "6",
                    "--batch-size",
                    "1536",
                    "--ubatch-size",
                    str(target),
                    "--checkpoint-min-step",
                    "8192",
                ]
            row=trial(cmd,GPU.copy(),img,mount,card,layers,"adaptive",floor,reps,target,draft)
            x=metrics(row)
            x.update(index=index,target=target,draft=draft,idle=used,footprint=x['peak_used']-used)
            if base is None:
                base=x
            results.append(x)
            delta=compare(x,base)
            save(dict(**x,delta_vs_first=delta))
            print(f"Lua {x['lua']:.2f} | prefill {x['prefill']:.2f} | inventory decode {x['decode']:.2f} | hits {x['hits']}/{reps} | peak used {x['peak_used']:.3f} GiB")
            print("vs first control",json.dumps(delta),flush=True)
            require(total-x['peak_used']>=floor,"VRAM floor crossed")
            require(x['hits']==reps,"Exact retrieval failed")
            require(len(x['lua_hashes'])==1,"Lua output varied within trial")
            if not delta['lua_match'] or delta['inventory_matches']!=reps:
                print("Output changed vs control. Review required before adoption.")
        if reps>1:
            a,h,b,c,end=results
            contrasts={
                "draft_512_to_256_at_1536":compare(h,a),
                "draft_512_to_256_at_768":compare(b,c),
                "target_1536_to_768_at_512":compare(c,a),
                "target_1536_to_768_at_256":compare(b,h),
                "control_drift":compare(end,a),
            }
            save(dict(contrasts=contrasts))
            for name,d in contrasts.items():
                print(f"{name} | prefill {d['prefill']:+.2f}% | Lua {d['lua']:+.2f}% | long {d['decode']:+.2f}% | saved {d['saved_mib']:+.1f} MiB")
        save(dict(matrix_complete=True))
    print("Smoke only, no ranking." if reps==1 else "Last row repeats the control to expose drift. No profiles changed.")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", nargs="?", default="probe", choices=["probe","smoke","peer","lights","recover"]
    )
    action = ap.parse_args().action
    require(
        os.getuid() != 0
        and pod("info", "--format", "{{.Host.Security.Rootless}}") == "true",
        "Use rootless Podman",
    )
    os.umask(0o077)
    with (ROOT / "modes.lock").open("a") as ml, (
        Path(os.environ.get("XDG_RUNTIME_DIR", str(Path.home()))) / "millet-rdna.lock"
    ).open("a") as dl:
        for lock in [ml, dl]:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "recover":
            if JOURNAL.exists():
                restore()
            else:
                print("No pending dyno recovery.")
            return
        require(not JOURNAL.exists(), "Run recover first.")
        require(not (ROOT/"spitfire-120.json").exists(),"Recover Operation 120 first.")
        oid, mount, card = preflight()
        if action == "probe":
            return
        arm_signals()
        print(
            "Spitfire Z5R2 E01 · 32K F16 · no network · sampling can miss spikes · use recover after hard interruption",
            flush=True,
        )
        pending = JOURNAL.with_suffix("." + tmp)
        with pending.open("x") as f:
            json.dump(dict(peer=oid, trial=tmp), f)
            f.flush()
            os.fsync(f.fileno())
        pending.replace(JOURNAL)
        try:
            pod("stop", oid)
            measure(mount, card, action)
        finally:
            restore()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted")
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        StopIteration,
        sp.SubprocessError,
    ) as e:
        sys.exit("Stopped: " + str(e))
