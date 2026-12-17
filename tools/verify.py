"""Check frozen assets and recorded controller settings. --trees runs the original offline patch checks."""
import hashlib, json, runpy, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def check(ok, name):
    if not ok:
        raise SystemExit(f"Verification failed: {name}")
def verify_file(path):
    entries = path.read_text().splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        f = path.parent / name
        check(f.is_file() and hashlib.file_digest(f.open("rb"), "sha256").hexdigest() == expected, f)
    print(path.relative_to(root), len(entries), "verified", flush=True)
for directory in sorted((root / "releases").iterdir()):
    verify_file(directory / "manifest.sha256")
    verify_file(directory / "engine/SHA256SUMS")
    if "--trees" in sys.argv:
        subprocess.run([sys.executable, str(directory / "engine"), "verify"], check=True)
g = root / "releases/G2"
m = runpy.run_path(str(g / "millet-gold-modes-v2.py"))
p = json.loads((g / "profiles.json").read_text())
check(p["image"] == m["IMAGE"] and p["env"] == m["SETTINGS"], "G2 image/environment")
for name, (n, kv, reserve) in m["PROFILES"].items():
    check(p["profiles"][name] == dict(argv=m["command"](n, "ROCm0"),cpu_expert_layers=n,minimum_free_gib=reserve), name)
z = root / "releases/Z5R1"
if z.exists():
    d = json.loads((z / "Spitfire-Z5R1-Flags.json").read_text())
    c = runpy.run_path(str(z / "Raphael.py"))
    check(c["daily"]() == d["argv"] and d["image"] == c["Z5"] and d["gold_image"] == c["GOLD"] == m["IMAGE"], "Z5R1 Peer")
if (root / "research/manifest.sha256").exists():
    verify_file(root / "research/manifest.sha256")
print("Release checks passed. No GPU test performed.")
