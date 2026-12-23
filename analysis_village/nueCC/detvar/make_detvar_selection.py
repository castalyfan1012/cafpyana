#!/usr/bin/env python3
"""
make_detvar_selection.py
------------------------
Run the nominal nueCC selection on one detector-variation df and save a SMALL per-interaction
table (a few MB) that build_detsys_covariances.py turns into shifts.

The selection is exactly the one of nue_selection.ipynb (same functions, same order):
  presel (in the df) -> FM / FV stages from truth_info -> nue_selection.shower_qual_cuts
  -> leading-electron reco KE / p / cos(theta) (nue_selection.leading_electron_*)
  -> truth category / true kinematics from truth_info.
Memory: the df is processed one sub-key (evt_k + truth_info_k + hdr_k) at a time, so the peak is
one sub-key (~1-2 GB), never the whole df.

Usage (from analysis_village/nueCC):
    python3 detvar/make_detvar_selection.py --key cv
    python3 detvar/make_detvar_selection.py --key dent --df /path/to/detvar_dent.df
    python3 detvar/make_detvar_selection.py --all            # every table whose df exists
    python3 detvar/make_detvar_selection.py --key cv_nofm    # no-FM table (df from nueCC_detvar_mc_nofm.py):
                                                             # nominal cuts, valid_flashmatch passes all
    python3 detvar/make_detvar_selection.py --key test --df <nominal mc df> --max-subkeys 1
"""
import argparse, gc, json, os, sys, time, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
NUECC = os.path.dirname(HERE)
for p in (NUECC, os.path.dirname(os.path.dirname(NUECC)), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('NUECC_FM', '1')          # OmniFold / analysis nominal: flash match applied

import numpy as np
import pandas as pd

import nue_selection as ns
import nue_helpers as nh
from mem_optimizer import load_evtdf_slim, _discover_subkeys
import detvar_samples as DS

TRUTH_COLS = ['truth_cat', 'is_true_signal', 'passed_fm', 'passed_fv_reco', 'passed_presel',
              'true_leading_e_ke', 'true_leading_e_costheta', 'true_leading_e_p',
              'mct_index', 'is_truth_only']


def _pot(path):
    """Total POT: histpotdf_* (MC, as nue_selection) or pot_* (TOR860 / first numeric column)."""
    for prefix in ('histpotdf', 'pot'):
        keys = _discover_subkeys(path, prefix)
        if keys:
            with pd.HDFStore(path, mode='r') as st:
                tot = 0.0
                for k in keys:
                    d = st[k]
                    col = ('pot' if 'pot' in d.columns else 'TOR860' if 'TOR860' in d.columns
                           else d.select_dtypes('number').columns[0])
                    tot += float(d[col].sum())
            return tot, prefix
    raise KeyError(f'{path}: no histpotdf_* or pot_* keys — cannot normalise')


def _subkey_table(path, k, mode):
    """Selection table of sub-key k: one row per preselected reco interaction."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        evtdf = load_evtdf_slim(path, key=f'evt_{k}',
                                mode='reco_min_true' if mode == 'mc' else 'reco_only', verbose=False)
        if mode == 'data':
            evtdf, _ = nh.patch_vertex_cols(evtdf)          # as load_onbeam_data
        il = nh.inter_levels(evtdf)
        presel = evtdf.groupby(level=il).size().index
        cut_flow = ns.shower_qual_cuts(evtdf)
        reco = {'reco_ke': ns.leading_electron_ke(evtdf), 'reco_p': ns.leading_electron_p(evtdf),
                'reco_costheta': ns.leading_electron_costheta(evtdf)}
    tab = pd.DataFrame(index=presel)
    for c, s in reco.items():
        tab[c] = s.reindex(presel).astype('float32')
    for name in ns.CUT_NAMES_MORE:
        if name in cut_flow:
            tab[f'sel_{name}'] = presel.isin(cut_flow[name]['inter_index'])
    del evtdf, cut_flow, reco
    gc.collect()

    true_sig = None
    if mode == 'mc':
        with pd.HDFStore(path, mode='r') as st:
            ti = st[f'/truth_info_{k}'][TRUTH_COLS]
        missing = presel.difference(ti.index)
        if len(missing):
            raise RuntimeError(f'evt_{k}: {len(missing)} interactions not in truth_info_{k} — '
                               'the df sub-keys are not paired; remake the df with nueCC_detvar_mc.py')
        tab['truth_cat'] = ti['truth_cat'].reindex(presel).astype('int8')
        for src, dst in [('true_leading_e_ke', 'true_ke'), ('true_leading_e_p', 'true_p'),
                         ('true_leading_e_costheta', 'true_costheta')]:
            tab[dst] = ti[src].reindex(presel).astype('float32')
        tab['nu_id'] = ti['mct_index'].reindex(presel)
        # neutrino-level selection flags of every true signal nu (efficiency / response)
        stage_idx = {'fiducial': ti.index[ns.fv_stage_mask(ti)]}
        for name in ns.CUT_NAMES_MORE:
            if name in cut_flow_names(tab):
                stage_idx[name] = tab.index[tab[f'sel_{name}']]
        true_sig = ns.true_signal_table(ti, stage_idx)
        del ti
    else:
        tab['truth_cat'] = np.int8(-1)                       # no truth in data-mode processing

    # run / subrun / event: event matching between a variation and its CV (common bootstrap)
    with pd.HDFStore(path, mode='r') as st:
        hk = f'/hdr_{k}'
        if hk in st.keys():
            h = st[hk]
            ev = 'evt' if 'evt' in h.columns else 'event'
            rse = h[['run', 'subrun', ev]].groupby(level=[0, 1]).first()
            key = pd.MultiIndex.from_arrays([tab.index.get_level_values(0),
                                             tab.index.get_level_values(1)])
            r = rse.reindex(key).to_numpy()
            for i, c in enumerate(('run', 'subrun', 'evt')):
                tab[c] = np.nan_to_num(r[:, i].astype(float), nan=-1).astype(np.int64)
    return tab, true_sig


def cut_flow_names(tab):
    return [c[4:] for c in tab.columns if c.startswith('sel_')]


def make_selection(key, path, out_dir, max_subkeys=None, mode=None):
    sample, fm = DS.split_table(key)
    mode = mode or DS.SAMPLES.get(sample, (None, 'mc'))[1]
    ns.APPLY_FLASH_MATCH = fm            # no-FM table: same cuts, valid_flashmatch passes everything
    try:
        return _make_selection(key, path, out_dir, max_subkeys, mode, fm)
    finally:
        ns.APPLY_FLASH_MATCH = True


def _make_selection(key, path, out_dir, max_subkeys, mode, fm):
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found — make it with run_df_maker.py (see detvar/README.md)')
    keys = _discover_subkeys(path, 'evt')
    if max_subkeys:
        keys = keys[:max_subkeys]
    t0 = time.time()
    print(f'[{key}] {path}  ({len(keys)} evt sub-keys, {mode} mode, flash match {"applied" if fm else "NOT applied"})')
    tabs, sigs = [], []
    for i, kk in enumerate(keys):
        k = int(kk.rsplit('_', 1)[-1])
        tab, ts = _subkey_table(path, k, mode)
        tabs.append(tab)
        if ts is not None:
            sigs.append(ts)
        final = f'sel_{ns.CUT_NAMES_MORE[-1]}'
        print(f'   evt_{k:<3d} {len(tab):>8,} presel inter, {int(tab[final].sum()):>6,} selected'
              f'   ({time.time() - t0:.0f} s)', flush=True)
        gc.collect()
    tab = pd.concat(tabs); del tabs
    true_sig = pd.concat(sigs) if sigs else None
    pot, pot_key = _pot(path)
    if max_subkeys:                                          # test runs: POT of the files read
        n_all = len(_discover_subkeys(path, 'evt'))
        pot *= len(keys) / n_all
    os.makedirs(out_dir, exist_ok=True)
    tab.to_pickle(f'{out_dir}/{key}_sel.pkl')
    if true_sig is not None:
        true_sig.to_pickle(f'{out_dir}/{key}_true_sig.pkl')
    final = f'sel_{ns.CUT_NAMES_MORE[-1]}'
    meta = dict(key=key, df=path, mode=mode, flash_match=fm, pot=pot, pot_key=pot_key, n_subkeys=len(keys),
                partial=bool(max_subkeys), final_stage=final, cut_signature=ns.cut_signature(),
                n_presel=int(len(tab)), n_selected=int(tab[final].sum()),
                n_selected_signal=int((tab[final] & (tab['truth_cat'] == 0)).sum()) if mode == 'mc' else None,
                n_true_signal=int(len(true_sig)) if true_sig is not None else None,
                presel_eff=float(true_sig['sel_precut'].mean()) if true_sig is not None and len(true_sig) else None,
                made=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(meta, open(f'{out_dir}/{key}_meta.json', 'w'), indent=1)
    print(f'[{key}] POT {pot:.3e}   selected {meta["n_selected"]:,}'
          + (f' (signal {meta["n_selected_signal"]:,} of {meta["n_true_signal"]:,} true)' if mode == 'mc' else '')
          + f'   -> {out_dir}/{key}_sel.pkl ({os.path.getsize(f"{out_dir}/{key}_sel.pkl") / 1e6:.1f} MB)')
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', help="table: sample key (detvar_samples.SAMPLES), + '_nofm' for the no-FM df")
    ap.add_argument('--df', default=None, help='df path (default detvar_samples.df_path(key))')
    ap.add_argument('--all', action='store_true', help='every sample of the catalog whose df exists')
    ap.add_argument('--out', default=DS.SEL_DIR)
    ap.add_argument('--max-subkeys', type=int, default=None, help='test: only the first N sub-keys')
    ap.add_argument('--mode', choices=['mc', 'data'], default=None)
    ap.add_argument('--redo', action='store_true', help='remake tables that already exist')
    a = ap.parse_args()
    todo = ([(t, DS.df_path(t)) for k in DS.SAMPLES for t in (k, k + DS.NOFM)] if a.all
            else [(a.key, a.df or DS.df_path(a.key))])
    if not a.all and not a.key:
        ap.error('give --key or --all')
    for k, p in todo:
        if a.all and not os.path.exists(p):
            continue
        if not a.redo and os.path.exists(f'{a.out}/{k}_meta.json'):
            m = json.load(open(f'{a.out}/{k}_meta.json'))
            if m.get('cut_signature') == ns.cut_signature() and m.get('df') == p and not m.get('partial'):
                print(f'[{k}] up to date (--redo to remake)'); continue
        make_selection(k, p, a.out, a.max_subkeys, a.mode)
