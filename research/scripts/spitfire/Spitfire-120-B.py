#!/usr/bin/env python3
"""Spitfire Z5R1 | 120 · Candidate B · Lights Off. Default probe leaves services running.
Run lights from an idle text console with active Raphael Master Peer. No other clients.
Pauses inference only. Restores the same container. Sampling cannot prevent all OOMs.
Use recover after hard interruption. No display, persistent profile or clock changes."""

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


def verify_batches(log):
    batches=re.findall(r"llama_context:\s+n_batch\s*=\s*(\d+)",log)
    sizes=re.findall(r"llama_context:\s+n_ubatch\s*=\s*(\d+)",log)
    require(batches[:2]==["1536","1536"] and sizes[:2]==["768","256"],
        f"Unexpected runtime sizes or missing startup logs. Batch {batches[:2]}, microbatch {sizes[:2]}.")
    print("Verified from startup log · batch 1536 · target 768 · draft 256",flush=True)

def trial(cmd, opts, image, mount, card, layers, depth, reserve, reps):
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
        expected.append("MTP_DRAFT_N_UBATCH=256")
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
        verify_batches(startup.stdout)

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
                rate and rate > 0 and (count >= 18 if limit == 24 else count == limit),
                "Short response or missing llama.cpp timing data.",
            )
            if limit == 192:
                require(
                    t.get("prompt_n", 0) == 5829 and t.get("prompt_per_second", 0) > 0,
                    "Incomplete inventory prompt timing",
                )
                reply = r["choices"][0]["message"].get("content") or ""
                return (
                    t.get("prompt_n", 0),
                    t.get("prompt_per_second", 0),
                    rate,
                    reply.strip().startswith("EMBER-7319"),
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
        return samples, max(peak, readings[0]), accepted, drafts, long, hashes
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
            fallback = re.search(
                "no FlashAttention vector kernel compiled|converting K and V to f16",
                out.stdout,
                re.I,
            )
            if fallback:
                print(
                    "WARNING: FlashAttention fallback detected:",
                    fallback.group(),
                    flush=True,
                )
            elif out.returncode or not out.stdout.strip():
                print("Server logs unavailable. Kernel dispatch unknown.")
            else:
                print(
                    "No recognized conversion warning in sampled logs. Dispatch unverified."
                )
            lines = [
                l
                for l in out.stdout.splitlines()
                if re.search(
                    r"K \(|V \(|arena|residency|expert.cache|moe.cache|type_k|type_v|flash.attn|converting K|buffer size|free memory|out of memory|mem_info|error:|fallback",
                    l,
                    re.I,
                )
            ]
            extra = [
                l
                for l in out.stdout.splitlines()
                if re.search(
                    r"pipeline staging|staging calibration|n_ubatch|n_batch |qsa|prompt eval time",
                    l,
                    re.I,
                )
            ]
            for l in list(dict.fromkeys(extra))[:30]:
                print("  trace:", l[:280], flush=True)
            for l in list(dict.fromkeys(lines))[:60]:
                print("  server:", l[:260], flush=True)
        except (OSError, sp.SubprocessError) as exc:
            print("Diagnostic log unavailable", exc)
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


def summary(key, rows):
    med = statistics.median
    prose, lua = [[x for r in rows for x in r[0][j]] for j in (0, 1)]
    inv = [x for r in rows for x in r[4]]
    hits = sum(x[3] for x in inv)
    pre, gen = [med(x[j] for x in inv) for j in (1, 2)]
    score = (med(lua) * gen) ** 0.5 if hits == len(inv) else 0
    print(
        f"CPU {key[0]} draft {key[1]} {key[2]} | prose {med(prose):.2f} | Lua {med(lua):.2f} peak {max(lua):.2f} | prefill {pre:.2f} long decode {gen:.2f} | hits {hits}/{len(inv)} | MTP {sum(r[2] for r in rows)/sum(r[3] for r in rows):.1%} | sampled used {max(r[1] for r in rows):.2f} GiB | score {score:.2f}",
        flush=True,
    )
    print(
        f"Lua target 120 | peak gap {120-max(lua):+.2f} | median gap {120-med(lua):+.2f} | stable Lua hashes {len(set(x for r in rows for x in r[5][1]))==1}",
        flush=True,
    )
    return score


ROOT = MODELS.parent
JOURNAL = ROOT / "spitfire-120.json"
LABEL = "local.millet.dyno120"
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
            and t["Image"].removeprefix("sha256:") in (Z5, GOLD),
            "Unexpected container. Inspect manually.",
        )
        pod("rm", "-f", t["Id"])
    if not d["State"]["Running"]:
        pod("start", d["Id"])
    ready(d["Id"])
    JOURNAL.unlink()
    print("Original Raphael Peer healthy.", flush=True)


def measure(mount, card):
    costs = {}
    rows = {}
    for layers in [12, 11]:
        for name in ["B-adaptive"]:
            img = Z5
            depth = "adaptive"
            time.sleep(3)
            used, total = vram()[card]
            minimum, floor = (1.10, 1.0) if layers == 12 else (0.80, 0.75)
            estimate = (
                max(18.40, costs.get(name, 0))
                + (12 - layers) * 464 / 1024
            )
            left = total - used - estimate
            if layers==11:
                # Do not credit a lower idle reading between the two loads.
                left=min(left,total-rows[12,name][1]-464/1024)

            print(
                f"{name} CPU {layers} · projection {left:.3f} GiB · minimum {minimum:.2f} · live floor {floor:.2f}",
                flush=True,
            )
            if left < minimum:
                print(f"Skipped for VRAM. Short by {(minimum-left)*1024:.1f} MiB. No retries.")
                if layers == 12:
                    return
                continue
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
                    "768",
                    "--checkpoint-min-step",
                    "8192",
                ]
            row = trial(cmd, GPU.copy(), img, mount, card, layers, depth, floor, 3)
            require(total - row[1] >= floor, "Sampled reserve breached.")
            costs[name] = row[1] - used
            require(
                summary((layers, name, "F16"), [row]) > 0, "Retrieval failed. No score."
            )
            rows[layers, name] = row
            if layers==12:
                print(f"Sampled difference vs previous 18.858 GiB Adaptive peak: {(18.858-row[1])*1024:+.1f} MiB saved. Idle memory may differ.")
            else:
                print(f"Lua peak vs personal record: {max(row[0][1])-116.57:+.2f} tok/s")
    if rows:
        print(
            "Best Lua median",
            max((round(statistics.median(r[0][1]), 2), k) for k, r in rows.items()),
        )
        print(
            "Best Lua peak", max((round(max(r[0][1]), 2), k) for k, r in rows.items())
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", nargs="?", default="probe", choices=["probe", "lights", "recover"]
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
        oid, mount, card = preflight()
        if action == "probe":
            return
        arm_signals()
        print(
            "Spitfire 120 · Candidate B · 32K F16 · no network · sampling can miss spikes · use recover after hard interruption",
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
            measure(mount, card)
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
