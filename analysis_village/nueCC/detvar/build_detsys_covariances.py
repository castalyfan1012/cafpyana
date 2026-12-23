#!/usr/bin/env python3
"""
build_detsys_covariances.py
---------------------------
Detector-variation shifts for the nueCC systematics budget (nue_syst.ipynb section 2.10).

Input : the small selection tables of make_detvar_selection.py (one per DetVar sample).
Output: saved_syst/detsys_shifts.npz + detsys_shifts.json, and plots in plots_syst/detsys/.

Method (unisim, as in the L. Tung nueCC technote, section 3.4 / Eq. 8):
  * each sample is selected with the nominal selection; rates are per POT of that sample;
  * signal (truth_cat 0) and background (truth_cat 1-7, incl. CORSIKA cosmics) separately, in the
    analysis bins (reco_ke, reco_costheta and the 2D reco_pc2d), same overflow as the nominal;
  * 'single' variation : f = rate(var) / rate(cv) - 1
    'pair'  variation  : f = (rate(+) - rate(-)) / (rate(+) + rate(-))   (half the +-1 sigma swing)
  * nue_syst.ipynb applies f to ITS central value: d_sig = f_sig * sig_cv, d_bkg = f_bkg * bkg_cv,
    covariance = outer(d, d) per variation (1 universe), summed into the 'detsys' family.
    Detector effects change the response, so the signal enters as an event-rate change (no
    xsec-mode correction; the true distribution is the same in every DetVar sample).
  * Flash match: samples reconstructed with the broken flash-match configuration are compared with
    the no-FM selection (tables '<key>_nofm', see detvar_samples.py); a table whose true-signal
    preselection efficiency is below detvar_samples.PRESEL_EFF_MIN is refused, and so is every
    variation that uses it. No-FM tables: background = neutrino backgrounds only (truth_cat 1-6).
  * MC statistics of the comparison: 200 bootstrap replicas with Poisson(1) weights that are a
    deterministic function of (run, subrun, event) — the same event gets the same weight in a
    variation and in its CV, so the shared statistics cancel and only the real change remains.
    The bootstrap error of every shift is saved and reported (shift / error = significance).

Usage (from analysis_village/nueCC):
    python3 detvar/build_detsys_covariances.py
    python3 detvar/build_detsys_covariances.py --allow-partial      # test tables (--max-subkeys)
"""
import argparse, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
NUECC = os.path.dirname(HERE)
for p in (NUECC, os.path.dirname(os.path.dirname(NUECC)), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('NUECC_FM', '1')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import nue_selection as nsel
import nue_samples as nsam
import nue_xsec_helpers as xh
from nue_config import COV_VAR_CFGS, KE_MAX, PC2D, SYST_DIR, PLOT_DIRS
import detvar_samples as DS

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--sel-dir', default=DS.SEL_DIR)
ap.add_argument('--out', default=os.path.join(NUECC, SYST_DIR.lstrip('./')))
ap.add_argument('--plot-dir', default=os.path.join(NUECC, PLOT_DIRS['detsys'].lstrip('./')))
ap.add_argument('--n-boot', type=int, default=200)
ap.add_argument('--allow-partial', action='store_true', help='accept test tables (--max-subkeys)')
ap.add_argument('--samples', nargs='*', default=None,
                help='override: map sample keys to other tables, e.g. cv=nomtest (tests)')
args = ap.parse_args()

FINAL = f'sel_{nsel.CUT_NAMES_MORE[-1]}'
EPS = 1e-8
ALIAS = dict(s.split('=') for s in (args.samples or []))


# ── samples ──────────────────────────────────────────────────────────────────────────────────────
def load_sample(key):
    name = ALIAS.get(key, key)
    mf, tf = f'{args.sel_dir}/{name}_meta.json', f'{args.sel_dir}/{name}_sel.pkl'
    if not os.path.exists(mf):
        return None
    meta = json.load(open(mf))
    problems = []
    if meta.get('cut_signature') != nsel.cut_signature():
        problems.append('made with other cuts (cut signature differs)')
    if meta.get('partial') and not args.allow_partial:
        problems.append('partial test table (--max-subkeys)')
    if meta.get('final_stage') != FINAL:
        problems.append(f"final stage {meta.get('final_stage')} != {FINAL}")
    if problems:
        raise RuntimeError(f'{tf}: ' + '; '.join(problems) +
                           f'\n  -> python3 detvar/make_detvar_selection.py --key {name} --redo')
    t = pd.read_pickle(tf)
    t = t[t[FINAL]].copy()                                   # only the selected interactions
    nsam.clip_overflow_frame(t, KE_MAX)
    xh.add_serial_columns(t, PC2D)
    if {'run', 'subrun', 'evt'} <= set(t.columns) and (t['run'] >= 0).all():
        ek = (t['run'].to_numpy(np.uint64) * np.uint64(10**12) + t['subrun'].to_numpy(np.uint64) * np.uint64(10**6)
              + t['evt'].to_numpy(np.uint64))
    else:                                                    # no header: independent per sample
        ek = np.uint64(hash(name) % 2**31) * np.uint64(2**32) + np.arange(len(t), dtype=np.uint64)
    fm = bool(meta.get('flash_match', DS.split_table(name)[1]))
    eff = meta.get('presel_eff')
    if eff is None and os.path.exists(f'{args.sel_dir}/{name}_true_sig.pkl'):   # tables made before 2026-12-23
        ts = pd.read_pickle(f'{args.sel_dir}/{name}_true_sig.pkl')
        eff = float(ts['sel_precut'].mean()) if 'sel_precut' in ts and len(ts) else None
    bad = (eff is not None and eff < DS.PRESEL_EFF_MIN)
    return dict(key=key, table=name, meta=meta, df=t, ek=ek, pot=float(meta['pot']),
                mc=meta.get('mode') == 'mc', fm=fm, presel_eff=eff, bad=bad)


def splitmix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = x
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


_POIS_CDF = np.cumsum([np.exp(-1.0) / math.factorial(k) for k in range(12)])


def boot_weights(ek, n_boot):
    """(n_boot, n_events) Poisson(1) weights, a fixed function of the event key."""
    out = np.empty((n_boot, len(ek)), dtype=np.float32)
    with np.errstate(over='ignore'):
        for b in range(n_boot):
            u = (splitmix(ek ^ splitmix(np.uint64(b + 1))) >> np.uint64(11)).astype(np.float64) / 2.0**53
            out[b] = np.searchsorted(_POIS_CDF, u)
    return out


def rates(s, vcfg, W):
    """Per-POT histograms (nominal + bootstrap) of signal, background and total."""
    d, bins = s['df'], vcfg.bins
    x = d[vcfg.name].clip(bins[0], bins[-1] - EPS).to_numpy(float)
    ok = np.isfinite(x)
    cat = d['truth_cat'].to_numpy()
    masks = {'tot': ok}
    if s['mc']:
        masks['sig'] = ok & (cat == 0)
        masks['bkg'] = ok & (cat >= 1) & (cat <= (7 if s['fm'] else 6))   # no-FM: neutrino bkg only
    out = {}
    for c, m in masks.items():
        h0 = np.histogram(x[m], bins=bins)[0] / s['pot']
        hb = np.stack([np.histogram(x[m], bins=bins, weights=W[b, m])[0] for b in range(len(W))]) / s['pot']
        out[c] = (h0, hb)
    return out


def main():
    t0 = time.time()
    keys = set(DS.needed_samples(only_enabled=False))
    S = {k: load_sample(k) for k in sorted(keys)}
    have = {k for k, v in S.items() if v is not None}
    print(f'DetVar selection tables in {args.sel_dir}:   (presel eff = true signal passing the preselection;'
          f' < {DS.PRESEL_EFF_MIN} = flash match broken -> refused)')
    for k in sorted(keys):
        s = S[k]
        print(f'  {k:<19s} ' + ('missing' if s is None else
              f"POT {s['pot']:.3e}  selected {len(s['df']):>7,}"
              + (f"  signal {int((s['df']['truth_cat'] == 0).sum()):>6,}" if s['mc'] else '  (data mode, no truth)')
              + (f"  presel eff {s['presel_eff']:.2f}" if s['presel_eff'] is not None else '')
              + ('  << REFUSED (flash match broken)' if s['bad'] else '')
              + (f"  [as table '{s['table']}']" if s['table'] != k else '')))
    W = {k: boot_weights(S[k]['ek'], args.n_boot) for k in have}

    shifts, info = {}, {}
    for vcfg in COV_VAR_CFGS:
        R = {k: rates(S[k], vcfg, W[k]) for k in have}
        for pcv, (a, b) in DS.PSEUDO_CV.items():              # v0.17.1 pseudo-CVs (gain midpoint)
            if a in R and b in R:
                R[pcv] = {c: (0.5 * (R[a][c][0] + R[b][c][0]), 0.5 * (R[a][c][1] + R[b][c][1]))
                          for c in R[a] if c in R[b]}
        for name, v in DS.VARIATIONS.items():
            need = [v['plus'], v['minus']] if v['kind'] == 'pair' else [v['var'], v['cv']]
            if any(n is None or n not in R for n in need):
                miss = [n for n in need if n is None or n not in R]
                info.setdefault(name, dict(v, status=f'missing {miss}'))
                continue
            tabs = [t for n in need for t in DS.PSEUDO_CV.get(n, (n,))]
            refused = [t for t in tabs if S[t]['bad']]
            if refused:
                effs = ', '.join('%.2f' % S[t]['presel_eff'] for t in refused)
                info[name] = dict(v, status=f'refused: flash match broken in {refused} (presel eff {effs})')
                continue
            if len({S[t]['fm'] for t in tabs}) > 1:
                raise RuntimeError(f'{name}: mixes FM and no-FM tables {tabs}')
            A, B = R[need[0]], R[need[1]]
            st = dict(v, status='ok', samples=need)
            for c in ('sig', 'bkg', 'tot'):
                if c not in A or c not in B:
                    continue
                (a0, ab), (b0, bb) = A[c], B[c]
                with np.errstate(divide='ignore', invalid='ignore'):
                    if v['kind'] == 'pair':
                        f0, fb = (a0 - b0) / (a0 + b0), (ab - bb) / (ab + bb)
                    else:
                        f0, fb = a0 / b0 - 1, ab / bb - 1
                f0 = np.where(np.isfinite(f0), f0, 0.0)              # empty CV bin -> no shift
                fb = np.where(np.isfinite(fb), fb, np.nan)
                shifts[f'{name}__{vcfg.name}__{c}'] = f0
                with np.errstate(invalid='ignore'):
                    shifts[f'{name}__{vcfg.name}__{c}_err'] = np.nan_to_num(np.nanstd(fb, axis=0))
                if c != 'tot':                               # norm. shift of the total rate
                    with np.errstate(divide='ignore', invalid='ignore'):
                        if v['kind'] == 'pair':
                            n0 = (a0.sum() - b0.sum()) / (a0.sum() + b0.sum())
                        else:
                            n0 = a0.sum() / b0.sum() - 1
                    st.setdefault('norm', {})[f'{vcfg.name}_{c}'] = float(n0)
            info[name] = st
        # diagnostic: SPINE v0.17.1 (gain midpoint) vs v0.10.9 DetVar CV
        for pcv, cvk in (('gain_mid_nofm', 'cv_nofm'), ('gain_mid', 'cv')):
            if pcv in R and cvk in R and 'sig' in R[cvk] and not S[cvk]['bad']:
                for c in ('sig', 'bkg'):
                    with np.errstate(divide='ignore', invalid='ignore'):
                        shifts[f'spine_version__{vcfg.name}__{c}'] = np.nan_to_num(R[pcv][c][0] / R[cvk][c][0] - 1)
                break

    os.makedirs(args.out, exist_ok=True)
    np.savez(f'{args.out}/detsys_shifts.npz', **shifts,
             **{f'bins__{v.name}': np.asarray(v.bins, float) for v in COV_VAR_CFGS})
    meta = dict(variations=info, samples={k: (S[k]['meta'] if S[k] else None) for k in sorted(keys)},
                aliases=ALIAS, n_boot=args.n_boot, final_stage=FINAL, cut_signature=nsel.cut_signature(),
                made=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(meta, open(f'{args.out}/detsys_shifts.json', 'w'), indent=1, default=str)
    report(shifts, info)
    plot(shifts, info)
    print(f'\nSaved {args.out}/detsys_shifts.npz (+ .json)   [{time.time() - t0:.0f} s]')


def report(shifts, info):
    print('\nDetector-variation shifts [%]  (shift / bootstrap error in brackets; |ratio| < 2 = not significant)')
    for vn in ('reco_ke', 'reco_costheta'):
        print(f'\n  {vn}')
        for name, st in info.items():
            if st['status'] != 'ok':
                print(f"    {name:<14s} {'(enabled)' if st['enabled'] else '(report only)':<14s} {st['status']}")
                continue
            for c in ('sig', 'bkg'):
                k = f'{name}__{vn}__{c}'
                if k not in shifts:
                    continue
                f, e = shifts[k], shifts[k + '_err']
                txt = ' '.join(f'{100 * x:+5.1f}({x / max(y, 1e-12):+4.1f})' for x, y in zip(f, e))
                tag = 'enabled' if st['enabled'] else 'report'
                print(f'    {name:<14s} {c:<3s} [{tag:<7s}] {txt}')
    for vn in ('reco_ke', 'reco_costheta'):
        k = f'spine_version__{vn}__sig'
        if k in shifts:
            print(f"\n  diagnostic, SPINE v0.17.1 (gain midpoint) vs v0.10.9 CV, signal, {vn}: "
                  + ' '.join(f'{100 * x:+.1f}' for x in shifts[k])
                  + '  (NOT an uncertainty: why one-sided modifier samples use the gain midpoint)')


def plot(shifts, info):
    os.makedirs(args.plot_dir, exist_ok=True)
    for vcfg in [v for v in COV_VAR_CFGS if v.name != 'reco_pc2d']:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        b = vcfg.bins; cen = 0.5 * (b[:-1] + b[1:]); w = np.diff(b)
        names = [n for n, s in info.items() if s['status'] == 'ok']
        for ax, c, ttl in ((axes[0], 'sig', 'Signal'), (axes[1], 'bkg', 'Background')):
            for i, n in enumerate(names):
                k = f'{n}__{vcfg.name}__{c}'
                if k not in shifts:
                    continue
                off = (i - (len(names) - 1) / 2) * 0.8 * w / max(len(names), 1)
                ax.errorbar(cen + off, 100 * shifts[k], yerr=100 * shifts[k + '_err'], fmt='o' if info[n]['enabled'] else 'x',
                            ms=4, capsize=2, label=info[n]['label'] + ('' if info[n]['enabled'] else ' [not in total]'))
            ax.axhline(0, color='k', lw=0.8)
            ax.set_title(f'{ttl}: detector-variation shift', fontsize=12)
            ax.set_xlabel(vcfg.var_plot_name); ax.set_xticks(b)
        axes[0].set_ylabel('Shift relative to CV [%]'); axes[1].legend(fontsize=8, ncol=1)
        plt.tight_layout()
        out = f'{args.plot_dir}/detsys_shifts_{vcfg.name}.png'
        plt.savefig(out, dpi=130); plt.close()
        print(f'  plot: {out}')


if __name__ == '__main__':
    main()
