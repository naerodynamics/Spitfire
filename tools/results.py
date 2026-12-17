"""Print matching run summaries in CSV form, preserving their file and line numbers."""
import csv, re, sys
from pathlib import Path
pattern = re.compile(r"^CPU (\d+) draft (\S+) (\S+) \| prose ([\d.]+) \| Lua ([\d.]+) peak ([\d.]+) \| prefill ([\d.]+) long decode ([\d.]+) \| hits (\d+/\d+) \| MTP ([\d.]+)% \| sampled used ([\d.]+) GiB \| score ([\d.]+)")
out = csv.writer(sys.stdout)
out.writerow("file line cpu_layers draft cache prose lua_median lua_peak prefill inventory_decode hits mtp_pct used_gib score".split())
for file in sorted((Path(__file__).resolve().parents[1]/'research/logs').glob('*.log')):
    for i, line in enumerate(file.read_text(errors='replace').splitlines(), 1):
        match = pattern.match(line)
        if match:
            out.writerow([file.name, i, *match.groups()])
