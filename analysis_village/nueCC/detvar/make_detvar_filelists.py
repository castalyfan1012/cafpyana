#!/usr/bin/env python3
"""
make_detvar_filelists.py — xrootd file lists of the SBND DetVar flat CAFs (detvar_samples.SAMPLES).

Run where /pnfs is mounted (an sbndgpvm); EAF cannot list /pnfs. The lists hold xrootd URLs, so
they work anywhere with a token (htgettoken -a htvaultprod.fnal.gov -i sbnd).
    python3 detvar/make_detvar_filelists.py [--out DIR] [--keys cv dent ...]
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detvar_samples as DS

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=f'{DS.PROD_DETVAR}/filelists')
ap.add_argument('--keys', nargs='*', default=list(DS.SAMPLES))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if not os.path.isdir(DS.PNFS):
    sys.exit(f'{DS.PNFS} not mounted here — run this on an sbndgpvm')
for k in a.keys:
    sub, mode, spine, desc = DS.SAMPLES[k]
    files = sorted(glob.glob(f'{DS.PNFS}/{sub}/**/*.root', recursive=True))
    out = f'{a.out}/detvar_{k}.txt'
    with open(out, 'w') as f:
        f.writelines(p.replace(DS.PNFS, DS.XROOTD) + '\n' for p in files)
    print(f'{k:<17s} {len(files):>5d} files  ({mode}, SPINE {spine})  -> {out}')
