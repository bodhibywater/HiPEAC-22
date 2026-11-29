#!/usr/bin/env python3
"""Run the matched fixed-density single-layer recurrence study."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import time
from run_temporal_study import capture, require_run, logged, roi, config_info, sha, METRICS, stat_int

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--build-dir", type=Path, default=Path("build-riscv-m5"))
    p.add_argument("--gem5-root", type=Path, default=Path(os.environ.get("GEM5_ROOT", str(Path.home()/"gem5-sim"))))
    a = p.parse_args()
    repo = Path.cwd()
    out = a.out.expanduser().resolve()
    build = a.build_dir.resolve()
    gem5 = Path(os.environ.get("GEM5_BIN", str(a.gem5_root/"build/RISCV/gem5.opt"))).resolve()
    if capture(["git","diff","HEAD","--"], repo):
        raise RuntimeError("Refusing dirty tracked source")
    out.mkdir(parents=True)
    require_run(["cmake","--build",build,"--target","snn_recurrence","-j2"],out/"build.log",repo)
    binary = build/"snn_recurrence"
    runner = repo/"gem5/run_o3.py"
    (out/"manifest.json").write_text(json.dumps(dict(revision=capture(["git","rev-parse","HEAD"],repo), binary_sha256=sha(binary), gem5_sha256=sha(gem5),runner_sha256=sha(runner),samples=a.samples,vlen=256),indent=2)+"\n")
    rows=[]
    expected_model=None
    for pattern in ("disjoint","random","repeated"):
        anchor=None
        for mode in ("acc1","separate","shared"):
            dest=out/f"{pattern}_{mode}"
            dest.mkdir()
            cmd=[gem5,"--outdir="+str(dest),runner,"--binary",binary,"--vlen","256","--",pattern,mode,str(a.samples)]
            (dest/"command.json").write_text(json.dumps([str(x) for x in cmd],indent=2)+"\n")
            print(f"Running {pattern} {mode}",flush=True)
            start=time.monotonic()
            if logged(cmd,dest/"run.log",repo):
                raise RuntimeError(f"Simulation failed: {dest}")
            log=(dest/"run.log").read_text(errors="replace")
            match=re.search(r"^reference_check=PASS pattern=(\w+) mode=(\w+) samples=(\d+) events=(\d+) unique=(\d+) spike_checksum=(\d+)$",log,re.M)
            if not match or match.groups()[:3]!=(pattern,mode,str(a.samples)):
                raise RuntimeError(f"Missing matched reference PASS: {dest}")
            events,unique,checksum=map(int,match.groups()[3:])
            if events!=a.samples*16*98 or not 0<unique<=events:
                raise RuntimeError("Unexpected density or recurrence")
            if pattern=="disjoint" and unique!=events or pattern=="repeated" and unique*8!=events:
                raise RuntimeError("Unexpected controlled recurrence")
            sig=(events,unique,checksum)
            if anchor is None: anchor=sig
            elif anchor!=sig: raise RuntimeError("Pattern signature differs")
            cfg=config_info(dest/"config.ini",256)
            if expected_model is None: expected_model=cfg["model_sha256"]
            elif expected_model!=cfg["model_sha256"]: raise RuntimeError("Architecture differs")
            stats=roi(dest/"stats.txt")
            row=dict(pattern=pattern,mode=mode,status="PASS",samples=a.samples,events=events,unique=unique,ideal_reduction=1-unique/events,spike_checksum=checksum,model_sha256=expected_model,wall_seconds=round(time.monotonic()-start,3))
            row.update({k:stat_int(stats,v) for k,v in METRICS.items()})
            if not row["cycles"] or not row["instructions"]: raise RuntimeError("Invalid ROI")
            rows.append(row)
            with (out/"summary.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            print(f"  PASS: cycles={row['cycles']} ideal_reduction={row['ideal_reduction']:.4f}",flush=True)
    print("Completed 9/9 recurrence configurations",flush=True)

if __name__=="__main__":
    main()
