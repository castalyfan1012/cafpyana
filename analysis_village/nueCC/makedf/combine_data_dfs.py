#!/usr/bin/env python3
"""
combine_data_dfs.py — merge several on-beam (or off-beam) data dfs into ONE df with the same keys,
so every loader (nue_helpers.load_onbeam_data / load_offbeam_data / livetime_scales) works unchanged.

Each input is one df made with makedf/nueCC_data.py (keys evt_0, flash_0, hdr_0, pot_0, hist*_0).
The '__ntuple' index level is offset per input so the rows of different samples never collide,
and two extra keys are written:
    sample_0   per (__ntuple, entry): sample name, run, subrun, evt  (for time-chunk / per-sample plots)
    samples_0  one row per input: name, path, POT (TOR860 sum), BNB gates, off-beam gates, run range
Events that appear in more than one input (same run, subrun, evt) are an error — e.g. the fixed dev
sample listed again inside a "remaining Run 1" chunk.

Usage:
    python combine_data_dfs.py OUT.df  name1=path1.df  name2=path2.df  [...]
    python combine_data_dfs.py --from-config onbeam|offbeam      # uses nue_config.DATA_USE
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

KEYS = ('evt_0', 'flash_0', 'hdr_0', 'pot_0', 'histgenevtdf_0', 'histpotdf_0')


def _shift(df, offset):
    if '__ntuple' not in (df.index.names or []):
        return df
    lv = df.index.names.index('__ntuple')
    idx = df.index.set_levels(df.index.levels[lv] + offset, level=lv) if isinstance(df.index, pd.MultiIndex) \
        else df.index + offset
    return df.set_axis(idx, axis=0)


def combine(out, inputs, verbose=True):
    """inputs: list of (name, path). Writes `out`; returns the samples table."""
    t0 = time.time()
    seen, rows, offset = None, [], 0
    tmp = out + '.tmp'
    if os.path.exists(tmp):
        os.remove(tmp)
    with pd.HDFStore(tmp, mode='w', complevel=5, complib='blosc') as dst:
        parts = {k: [] for k in KEYS + ('sample_0',)}
        for name, path in inputs:
            with pd.HDFStore(path, mode='r') as src:
                keys = [k.lstrip('/') for k in src.keys()]
                hdr = src['hdr_0']
                ids = hdr[['run', 'subrun', 'evt']].astype(np.int64)
                key = ids.run * 10**12 + ids.subrun * 10**6 + ids.evt
                if seen is not None:
                    dup = np.intersect1d(seen, key.to_numpy())
                    if dup.size:
                        raise RuntimeError(f'{name}: {dup.size} events already in an earlier input '
                                           f'(e.g. run {dup[0] // 10**12}) — inputs must be disjoint')
                    seen = np.concatenate([seen, key.to_numpy()])
                else:
                    seen = key.to_numpy()
                pot = src['pot_0']
                nt_max = int(hdr.index.get_level_values('__ntuple').max())
                for k in KEYS:
                    if k in keys:
                        parts[k].append(_shift(src[k], offset))
                s = ids.copy()
                s.insert(0, 'sample', name)
                parts['sample_0'].append(_shift(s, offset))
                rows.append(dict(sample=name, path=path, ntuple_offset=offset,
                                 pot=float(pot['TOR860'].sum()) if 'TOR860' in pot else 0.0,
                                 bnb_gates=int((pot['TOR860'] > 0).sum()) if 'TOR860' in pot else 0,
                                 offbeam_gates=float(hdr.loc[hdr.first_in_subrun == 1, 'noffbeambnb'].sum()),
                                 run_min=int(ids.run.min()), run_max=int(ids.run.max()), n_events=len(hdr)))
                if verbose:
                    r = rows[-1]
                    print(f'  {name:<16s} POT {r["pot"]:.3e}  gates on/off {r["bnb_gates"]:,}/{r["offbeam_gates"]:,.0f}  '
                          f'runs {r["run_min"]}–{r["run_max"]}  ({path})')
                offset += nt_max + 1
        for k, lst in parts.items():
            if lst:
                dst.put(k, pd.concat(lst), format='fixed')
        samples = pd.DataFrame(rows)
        dst.put('samples_0', samples, format='fixed')
    os.replace(tmp, out)
    if verbose:
        print(f'→ {out}: {len(inputs)} samples, POT {samples.pot.sum():.3e}  ({time.time() - t0:.0f} s)')
    return samples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', nargs='?')
    ap.add_argument('inputs', nargs='*', help='name=path.df')
    ap.add_argument('--from-config', choices=['onbeam', 'offbeam'])
    a = ap.parse_args()
    if a.from_config:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import nue_config as cfg
        reg = cfg.DATA_SAMPLES if a.from_config == 'onbeam' else cfg.OFFBEAM_SAMPLES
        out = cfg.DATA_FILE if a.from_config == 'onbeam' else cfg.OFFBEAM_FILE
        use = cfg.DATA_USE if a.from_config == 'onbeam' else cfg.OFFBEAM_USE
        inputs = [(n, reg[n]) for n in use]
    else:
        if not a.out or not a.inputs:
            ap.error('give OUT and name=path inputs, or --from-config')
        out, inputs = a.out, [tuple(s.split('=', 1)) for s in a.inputs]
    missing = [p for _, p in inputs if not os.path.exists(p)]
    if missing:
        sys.exit(f'missing input dfs (produce them with makedf/nueCC_data.py first): {missing}')
    if len(inputs) == 1:
        sys.exit(f'only one sample ({inputs[0][0]}): use its df directly, nothing to combine')
    combine(out, inputs)


if __name__ == '__main__':
    main()
