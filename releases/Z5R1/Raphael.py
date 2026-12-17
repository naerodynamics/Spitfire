#!/usr/bin/env python3
"""Raphael | Spitfire Z5R1 · Chimera, rootless Podman. Finish inference before switching.
peer starts daily Z5R1 and both editor bridges. code and lights use Gold II.
restore returns to the original snapshot. stop leaves the original engine and both bridges off.
Use restore before other launchers. VRAM reserves are startup checks only."""

import argparse, fcntl, http.client, json, os, re, signal, stat, subprocess as sp, sys, time, uuid
from pathlib import Path

ROOT = Path.home() / ".local/share/millet-q4"
STATE = ROOT / "raphael-field-state.json"
OLD = "millet4-llama"
BRIDGE = "millet4-vscode"
NET = "millet4-private"
TAG = "local.millet.raphael.field"
GOLD = "c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606"
Z5 = "ee8cc28e1756adcca75e99ad64067b549e1bc649366c9f5b668b7dd3aaa3ac04"
MODEL = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
GPU = [
    "--pull=never",
    "--device=/dev/kfd",
    "--device=/dev/dri",
    "--group-add=keep-groups",
    "--security-opt=label=disable",
    "--security-opt=no-new-privileges",
    "--cap-drop=all",
]
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def pod(*args, timeout=75):
    p = sp.run(["podman", *args], capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        # Never print command arguments, model output or raw inspect data.
        raise RuntimeError(
            "Podman " + args[0] + " failed (exit " + str(p.returncode) + ")"
        )
    return p.stdout.strip()


def get(name):
    code = sp.run(
        ["podman", "container", "exists", name], capture_output=True, timeout=15
    ).returncode
    if code == 1:
        return None
    check(code == 0, "Cannot check Podman state")
    return json.loads(pod("container", "inspect", name))[0]


def live(d):
    return bool(d and d["State"]["Running"])


def label(d, k):
    return (d["Config"].get("Labels") or {}).get(k)


RESERVE_GIB = 2.5


def launch_floor(mode):
    return round(RESERVE_GIB + (15.73 if mode == "raphael" else 15.10), 2)


def free(card):
    return (
        int((card / "mem_info_vram_total").read_text())
        - int((card / "mem_info_vram_used").read_text())
    ) / 2**30


def wait_engine(cid, port, card=None, reserve=2.5):
    for _ in range(150):
        if card:
            check(free(card) >= reserve, f"Below {reserve} GiB reserve during startup")
        check(live(get(cid)), "Engine exited during startup")
        if (
            sp.run(
                [
                    "podman",
                    "exec",
                    cid,
                    "curl",
                    "-fsS",
                    "--max-time",
                    "2",
                    f"http://127.0.0.1:{port}/health",
                ],
                capture_output=True,
                timeout=10,
            ).returncode
            == 0
        ):
            return
        time.sleep(1)
    raise RuntimeError("Engine readiness timeout")


def bridge_request(prompt=False, port=17012):
    key = ROOT / "vscode.key"
    st = key.lstat()
    check(
        stat.S_ISREG(st.st_mode)
        and st.st_uid == os.getuid()
        and not st.st_mode & 0o077,
        "Unexpected bridge key permissions",
    )
    auth = key.read_text().strip()
    check(re.fullmatch("[A-Za-z0-9_-]{48}", auth), "Unexpected bridge key format")
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=90 if prompt else 5)
    try:
        body = (
            json.dumps(
                dict(
                    model="Millet",
                    messages=[dict(role="user", content="Reply only OK")],
                    stream=True,
                    max_tokens=8,
                    temperature=0,
                    cache_prompt=False,
                )
            )
            if prompt
            else None
        )
        c.request(
            "POST" if prompt else "GET",
            "/v1/chat/completions" if prompt else "/v1/models",
            body,
            {"Authorization": "Bearer " + auth, "Content-Type": "application/json"},
        )
        res = c.getresponse()
        data = res.read()
        return res.status == 200 and (
            b"[DONE]" in data if prompt else b"Millet" in data
        )
    finally:
        c.close()


def bridge_ready(port=17012):
    for _ in range(20):
        try:
            if bridge_request(port=port):
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1)
    raise RuntimeError(f"Existing VS Code bridge did not reach Millet on port {port}")


def field_recover(s):
    tok = s["token"]
    check(
        re.fullmatch("[a-f0-9]{16}", tok)
        and all(re.fullmatch("[a-f0-9]{64}", s[k]) for k in ("peer", "bridge")),
        "Invalid recovery journal",
    )
    orig = get(s["peer"])
    b = get(s["bridge"])
    check(
        orig
        and orig["Image"].removeprefix("sha256:") == GOLD
        and label(orig, "local.millet.profile") == "peer"
        and orig["Name"].strip("/") in (OLD, OLD + "-saved-" + tok),
        "Original Peer identity mismatch",
    )
    check(
        b
        and label(b, "local.millet.vscode") == "v1"
        and b["Name"].strip("/") == BRIDGE,
        "Bridge identity mismatch",
    )
    for name in ("raphael-meter-" + tok, OLD):
        d = get(name)
        if not d or d["Id"] == s["peer"]:
            continue
        check(label(d, TAG) == tok, "Refusing to touch an unrelated container")
        pod("rm", "-f", d["Id"])
    if orig["Name"].strip("/") != OLD:
        pod("rename", s["peer"], OLD)
    if not live(get(s["peer"])):
        pod("start", s["peer"])
    if not s["was_on"] and live(b):
        pod("stop", s["bridge"])
    wait_engine(s["peer"], 8080)
    if s["was_on"]:
        if not live(get(s["bridge"])):
            pod("start", s["bridge"])
        bridge_ready()
    if "thinking" in s:
        th = get(s["thinking"])
        check(
            th
            and th["Name"].strip("/") == "millet4-thinking"
            and label(th, "local.millet.thinking") == "v1",
            "Thinking bridge identity mismatch",
        )
        if not s["thinking_on"] and live(th):
            pod("stop", s["thinking"])
    STATE.unlink()
    print("Original Peer healthy. Bridge state restored.", flush=True)


def command(layers, device):
    kv = "f16"
    return [
        "-m",
        "/models/" + MODEL,
        "--alias",
        "Millet",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--device",
        device,
        "-ngl",
        "all",
        "--n-cpu-moe",
        str(layers),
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
        "--jinja",
        "--flash-attn",
        "on",
        "--cache-type-k",
        kv,
        "--cache-type-v",
        kv,
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
    ]


def daily():
    cmd = [
        "-m",
        "/models/" + MODEL,
        "--alias",
        "Millet",
        "--host",
        "0.0.0.0",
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
        "--jinja",
        "--flash-attn",
        "on",
        "--threads-batch",
        "6",
        "--batch-size",
        "1536",
        "--ubatch-size",
        "1536",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--checkpoint-min-step",
        "8192",
        "--n-cpu-moe",
        "19",
        "--spec-type",
        "draft-mtp-adaptive",
        "--spec-draft-n-max",
        "3",
        "--spec-draft-n-min-adaptive",
        "1",
        "--spec-draft-n-start",
        "3",
    ]
    return cmd + ["--reasoning-budget", "2048"]


JOURNAL = ROOT / "raphael-master-v1.json"
OWNER = "local.millet.raphael.master"
PROFILE = OWNER + ".mode"
TH = "millet4-thinking"
DB = "millet4-chroma"
APP = "millet4-odysseus"
PORTS = {BRIDGE: 17012, TH: 17013}
SERVICES = [DB, APP, BRIDGE, TH]
MODES = {"peer": (19, 2.5), "code": (26, 5.0), "lights": (12, 1.0)}


def card_path():
    cards = [
        p.parent
        for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")
        if 19 < int(p.read_text()) / 2**30 < 21
    ]
    check(len(cards) == 1, "Expected one 20 GiB RX 7900 XT")
    return cards[0]


def image(d):
    return d["Image"].removeprefix("sha256:")


def valid(d, name):
    check(
        d and d["Name"].strip("/") == name and not d["HostConfig"].get("AutoRemove"),
        f"Missing or unexpected container {name}",
    )
    check(NET in d["NetworkSettings"]["Networks"], name + " missing " + NET)
    if name in PORTS:
        port = str(PORTS[name])
        check(
            label(d, "local." + name.replace("millet4-", "millet.")) == "v1",
            "Unexpected bridge label on " + name,
        )
        binds = d["HostConfig"].get("PortBindings") or {}
        slots = binds.get(port + "/tcp") or []
        check(
            len(binds) == len(slots) == 1
            and slots[0].get("HostIp") == "127.0.0.1"
            and str(slots[0].get("HostPort")) == port,
            "Unexpected published ports on " + name,
        )
        key = ROOT / ("thinking.key" if name == TH else "vscode.key")
        check(
            any(
                m["Destination"] == "/run/millet.key"
                and not m["RW"]
                and Path(m["Source"]) == key
                for m in d["Mounts"]
            ),
            "Unexpected key mount on " + name,
        )
    else:
        check(
            label(d, "local.millet.stack") == "millet-q4-v1",
            "Unexpected ownership on " + name,
        )
    if name not in SERVICES:
        check(
            not d["HostConfig"].get("PortBindings")
            and any(
                m["Destination"] == "/models"
                and not m["RW"]
                and Path(m["Source"]).resolve() == (ROOT / "models").resolve()
                for m in d["Mounts"]
            ),
            "Expected isolated inference with read-only models",
        )


def original(d, name):
    valid(d, name)
    check(
        image(d) == GOLD
        and label(d, "local.millet.modes") == "gold2"
        and label(d, "local.millet.profile") in MODES
        and not label(d, OWNER),
        "Expected original Gold II engine. Check status and previous launchers.",
    )


def own(d, s):
    valid(d, OLD)
    m = label(d, PROFILE)
    check(
        label(d, OWNER) == s["token"]
        and m in MODES
        and image(d) == (Z5 if m == "peer" else GOLD),
        "Unrecognized engine. Leaving it alone.",
    )


def keys():
    for k in ["vscode.key", "thinking.key"]:
        p = ROOT / k
        st = p.lstat()
        check(
            stat.S_ISREG(st.st_mode)
            and st.st_uid == os.getuid()
            and not st.st_mode & 0o077,
            "Unsafe " + k + " permissions",
        )
        check(re.fullmatch("[A-Za-z0-9_-]{48}", p.read_text().strip()), "Invalid " + k)
    check(
        (ROOT / "vscode.key").read_text().strip()
        == (ROOT / "thinking.key").read_text().strip(),
        "Bridge keys differ. Check the original thinking launcher.",
    )


def check_files(mode):
    for i, n in enumerate((23664328800, 11520258240), 1):
        p = ROOT / "models" / MODEL.replace("00001-", f"{i:05d}-")
        check(p.stat().st_size == n, "Model size mismatch")
    keys()
    im = Z5 if mode == "peer" else GOLD
    check(
        json.loads(pod("image", "inspect", im))[0]["Id"].removeprefix("sha256:") == im,
        "Missing local image",
    )
    r = sp.run(
        ["podman", "run", "--rm", "--network=none", *GPU, im, "--list-devices"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    check(
        r.returncode == 0
        and re.search(r"ROCm0:[^\n]*7900\s*XT\b", r.stdout + r.stderr, re.I),
        "Expected ROCm0 RX 7900 XT",
    )


def park(s):
    return OLD + "-pre-raphael-" + s["token"]


def snapshot():
    if JOURNAL.exists():
        s = json.loads(JOURNAL.read_text())
        check(
            re.fullmatch("[a-f0-9]{16}", s["token"])
            and set(s["items"]) == set([OLD, *SERVICES]),
            "Invalid controller journal",
        )
        for name, (cid, on) in s["items"].items():
            check(
                re.fullmatch("[a-f0-9]{64}", cid) and isinstance(on, bool),
                "Invalid saved identity",
            )
            d = get(cid)
            if name == OLD:
                check(
                    d and d["Name"].strip("/") in [OLD, park(s)],
                    "Original Gold II engine moved",
                )
                original(d, d["Name"].strip("/"))
            else:
                valid(d, name)
        return s
    s = dict(token=uuid.uuid4().hex[:16], items={})
    for name in [OLD, *SERVICES]:
        d = get(name)
        if name == OLD:
            original(d, OLD)
        else:
            valid(d, name)
        s["items"][name] = [d["Id"], live(d)]
    check(not get(park(s)), "Backup name conflict")
    return s


def save(s):
    tmp = JOURNAL.with_suffix("." + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(s, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(JOURNAL)
    fd = os.open(ROOT, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def set_live(cid, on):
    d = get(cid)
    check(d and d["Id"] == cid, "Container disappeared")
    if live(d) != on:
        print("Starting" if on else "Stopping", d["Name"].strip("/"), flush=True)
        pod("start" if on else "stop", cid, timeout=150)
        check(live(get(cid)) == on, "State change failed")


def bridges(s, wanted):
    for name in PORTS:
        if name not in wanted:
            set_live(s["items"][name][0], False)
    for name, port in PORTS.items():
        if name in wanted:
            set_live(s["items"][name][0], True)
            bridge_ready(port)
            print(name, "ready on", port)


def restore(s, off=False):
    for sig in SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    oid, on = s["items"][OLD]
    d = get(OLD)
    if d and d["Id"] != oid:
        own(d, s)
    for name in reversed(SERVICES):
        cid, was = s["items"][name]
        if not was or off and (name in PORTS or s.get("full")):
            set_live(cid, False)
    if d and d["Id"] != oid:
        pod("rm", "-f", d["Id"])
    if not get(OLD):
        pod("rename", oid, OLD)
    set_live(oid, on and not off)
    if on and not off:
        wait_engine(oid, 8080)
    for name in SERVICES:
        cid, was = s["items"][name]
        if was and not (off and (name in PORTS or s.get("full"))):
            set_live(cid, True)
    JOURNAL.unlink(missing_ok=True)
    print(
        "Engine and editor bridges stopped."
        if off
        else "Original container names and running states restored."
    )


def launch(s, mode, card):
    d = get(OLD)
    check(d, "Missing active engine. Run recover.")
    if d["Id"] != s["items"][OLD][0]:
        own(d, s)
        if label(d, PROFILE) == mode and live(d):
            wait_engine(d["Id"], 8080)
            return
        pod("rm", "-f", d["Id"])
    else:
        set_live(d["Id"], False)
        pod("rename", d["Id"], park(s))
    time.sleep(3)
    n, reserve = MODES[mode]
    available = free(card)
    if mode == "peer":
        check(
            available >= launch_floor("raphael"), "Need 18.23 GiB free before Peer load"
        )
    else:
        while (
            mode == "code"
            and n < 28
            and available < 18.7 - 0.44 * (n - 12) + reserve + 0.1
        ):
            n += 1
        check(
            available >= 18.7 - 0.44 * (n - 12) + reserve + 0.1,
            "Insufficient projected VRAM for " + mode,
        )
    print(
        f"{mode} · {n} CPU expert layers · {available:.2f} GiB idle · {reserve:.1f} GiB reserve",
        flush=True,
    )
    cmd = daily() if mode == "peer" else command(n, "ROCm0")
    env = ["GGML_MOE_HOST_OFFLOAD=0", "GGML_SCHED_PIPELINE=0"]
    if mode == "peer":
        env.append("MTP_DRAFT_N_UBATCH=512")
    flags = [x for e in env for x in ("--env", e)]
    cid = pod(
        "create",
        "--name",
        OLD,
        "--network",
        NET,
        "--network-alias",
        OLD,
        "--label",
        OWNER + "=" + s["token"],
        "--label",
        PROFILE + "=" + mode,
        "--label",
        "local.millet.stack=millet-q4-v1",
        "--log-driver=none",
        *GPU,
        *flags,
        "-v",
        str(ROOT / "models") + ":/models:ro",
        Z5 if mode == "peer" else GOLD,
        *cmd,
    )
    check(re.fullmatch("[a-f0-9]{64}", cid), "Unexpected new engine ID")
    new = get(cid)
    own(new, s)
    check(
        new["Config"]["Cmd"] == cmd and all(x in new["Config"]["Env"] for x in env),
        "Unexpected server flags",
    )
    set_live(cid, True)
    wait_engine(cid, 8080, card, reserve)


def status():
    print("Millet Z   /   Spitfire Z5R1   /   Raphael")
    if STATE.exists():
        print(
            "Field journal detected. End the trial or run field-recover after a crash."
        )
    if JOURNAL.exists():
        s = json.loads(JOURNAL.read_text())
        print("Controller snapshot ·", s.get("phase", "unknown"), "·", park(s))
    for name in [OLD, *SERVICES]:
        d = get(name)
        if not d:
            print(name, "missing")
            continue
        detail = ""
        if name == OLD:
            detail = (
                ("Master " + str(label(d, PROFILE)))
                if label(d, OWNER)
                else "Existing " + str(label(d, "local.millet.profile"))
            )
            cmd = d["Config"].get("Cmd") or []
            if "--n-cpu-moe" in cmd:
                detail += " · CPU experts " + cmd[cmd.index("--n-cpu-moe") + 1]
        if name in PORTS:
            detail = str(PORTS[name])
            if "naero-lab" not in d["NetworkSettings"]["Networks"]:
                detail += " · no naero-lab link"
        print(f"{name:20} {d['State']['Status']:10} {detail}")
    print(f"VRAM free {free(card_path()):.2f} GiB")


def run(a):
    m = a.action
    if m == "field-recover":
        check(
            not JOURNAL.exists(), "Controller snapshot present. Inspect status first."
        )
        if not STATE.exists():
            print("No Field journal.")
            return
        for sig in SIGNALS:
            signal.signal(sig, signal.SIG_IGN)
        field_recover(json.loads(STATE.read_text()))
        return
    check(
        not STATE.exists(),
        "Field journal present. End the trial or run field-recover after a crash.",
    )
    if m in ("restore", "recover") and not JOURNAL.exists():
        print("No controller snapshot.")
        return
    s = snapshot()
    if m in ("restore", "recover", "stop"):
        if a.full:
            s["full"] = True
        restore(s, m == "stop")
        return
    check(s.get("phase", "ready") == "ready", "Interrupted switch. Run recover.")
    d = get(OLD)
    check(d, "Missing engine. Run recover.")
    if JOURNAL.exists():
        own(d, s)
        check(not live(get(s["items"][OLD][0])), "Original engine unexpectedly running")
    card = card_path()
    check_files("peer" if m == "doctor" else m)
    if m == "doctor":
        status()
        for name, p in PORTS.items():
            if live(get(name)) and live(d):
                bridge_ready(p)
                print(name, "model discovery OK")
        print("Launch prerequisites passed. No service changes.")
        return
    wanted = {"both": list(PORTS), "standard": [BRIDGE], "thinking": [TH]}[a.bridge]
    if (
        JOURNAL.exists()
        and label(d, PROFILE) == m
        and live(d)
        and all(live(get(n)) == (n in wanted) for n in PORTS)
        and (not a.full or (s.get("full") and all(live(get(n)) for n in [DB, APP])))
    ):
        wait_engine(d["Id"], 8080)
        for n in wanted:
            bridge_ready(PORTS[n])
        left = free(card)
        print(f"Already running · {m} · {left:.2f} GiB free")
        if left < MODES[m][1]:
            print("Below startup reserve. Existing session left running.")
        return
    s.update(phase="switching", full=bool(a.full or s.get("full")))
    save(s)
    try:
        launch(s, m, card)
        bridges(s, wanted)
        if a.full:
            for n in [DB, APP]:
                set_live(s["items"][n][0], True)
        check(bridge_request(True, PORTS[wanted[0]]), "Warmup stream incomplete")
        left = free(card)
        check(left >= MODES[m][1], f"Warmup left {left:.2f} GiB, below reserve")
        s.update(phase="ready", mode=m)
        save(s)
        print(f"READY · {m} · {left:.2f} GiB free · safe to close terminal")
    except BaseException:
        print("Switch failed. Restoring original stack.", file=sys.stderr)
        restore(snapshot())
        raise


def install():
    import tempfile

    # A standalone copy. No edits to shell configuration.
    dest = Path.home() / ".local/bin/raphael"
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = Path(__file__).read_bytes()
    if dest.is_symlink():
        raise RuntimeError("Existing symlink at " + str(dest))
    if dest.exists():
        check(
            dest.is_file() and dest.read_bytes() == data,
            "Existing command differs. Left untouched at " + str(dest),
        )
        dest.chmod(0o700)
    else:
        with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(), 0o700)
            os.link(f.name, dest)
    print("Installed", dest)
    if str(dest.parent) not in os.get_exec_path():
        print("In fish run  fish_add_path ~/.local/bin")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=[
            "install",
            "status",
            "doctor",
            "peer",
            "code",
            "lights",
            "stop",
            "restore",
            "recover",
            "field-recover",
        ],
    )
    ap.add_argument(
        "--bridge",
        choices=["both", "standard", "thinking"],
        default="both",
        help="Which editor bridges to run. Others are stopped.",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="Also start Odysseus and Chroma, or include them in stop.",
    )
    a = ap.parse_args()
    os.umask(0o077)
    if a.action == "install":
        check(os.getuid() != 0, "Install as your regular user")
        return install()
    check(
        os.getuid() != 0
        and pod("info", "--format", "{{.Host.Security.Rootless}}") == "true",
        "Run on Chimera with rootless Podman, without sudo.",
    )
    if a.action == "status":
        return status()

    def interrupt(*_):
        raise KeyboardInterrupt

    for sig in SIGNALS:
        signal.signal(sig, interrupt)
    with (ROOT / "modes.lock").open("a") as ml, (
        Path(os.environ.get("XDG_RUNTIME_DIR", str(Path.home()))) / "millet-rdna.lock"
    ).open("a") as dl:
        for lock in (ml, dl):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Another Millet session holds the lock. Finish it first."
                )
        run(a)


if __name__ == "__main__":
    try:
        main()
    except sp.SubprocessError:
        sys.exit("Podman timed out. Check status, then recover if required.")
    except (
        RuntimeError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        KeyboardInterrupt,
        http.client.HTTPException,
    ) as e:
        sys.exit(str(e) or "Interrupted. Check status.")
