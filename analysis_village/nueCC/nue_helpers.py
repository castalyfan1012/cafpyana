"""
nue_helpers.py
--------------
Core utilities for the nueCC inclusive SPINE analysis.
Plotting functions have been moved to nue_plotter.py.
"""

import numpy as np
import pandas as pd

import os, gc, warnings
from collections import defaultdict

from tqdm.auto import tqdm


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Generic HDF helpers
# ══════════════════════════════════════════════════════════════════════════════

# def load_hdf_key(hdf_file, key_prefix):
#     """Load a (possibly split) HDF key, concatenating sub-keys."""
#     with pd.HDFStore(hdf_file, mode="r") as store:
#         keys = store.keys()
#         if '/split' in keys:
#             try:
#                 split_df = store['split']
#                 n = int(split_df['n_split'].iloc[0])
#                 return pd.concat([store[f'{key_prefix}_{k}'] for k in range(n)])
#             except (AttributeError, KeyError, TypeError):
#                 pass
#         matching = sorted(
#             k for k in keys
#             if k.lstrip('/').startswith(key_prefix.lstrip('/'))
#         )
#         if not matching:
#             raise KeyError(f"No keys matching {key_prefix!r} in {hdf_file}")
#         return pd.concat([store[k] for k in matching])
        
def load_hdf_key(hdf_file, key_prefix):
    """Load a (possibly split) HDF key, concatenating sub-keys."""
    with pd.HDFStore(hdf_file, mode="r") as store:
        keys = store.keys()
        if '/split' in keys:
            try:
                split_df = store['split']
                n = int(split_df['n_split'].iloc[0])
                return pd.concat([store[f'{key_prefix}_{k}'] for k in range(n)])
            except (AttributeError, KeyError, TypeError):
                pass
        # Match e.g. /mcnu_0 but NOT /mcnu_full_0
        # Key must be /<prefix>_<digits> exactly
        import re
        pattern = re.compile(
            r'^/?' + re.escape(key_prefix.lstrip('/')) + r'_\d+$'
        )
        matching = sorted(k for k in keys if pattern.match(k.lstrip('/')))
        if not matching:
            raise KeyError(f"No keys matching {key_prefix!r} in {hdf_file}")
        return pd.concat([store[k] for k in matching])

# ══════════════════════════════════════════════════════════════════════════════
# 2.  sel_topo loader
# ══════════════════════════════════════════════════════════════════════════════

def load_sel_topo(sel_file, df_file=None, verbose=True):
    """
    Load the selection DataFrame and derived quantities.

    Returns
    -------
    sel_topo : pd.DataFrame
    pot_scale : float
    n_true_signal : int
    histpotdf : pd.DataFrame  (only if df_file given)
    statsdf   : pd.DataFrame  (only if df_file given)
    """
    sel_topo = pd.read_hdf(sel_file)
    check_cut_signature(sel_file, verbose=verbose)
    if sel_topo.index.duplicated().any():
        n_dup = sel_topo.index.duplicated().sum()
        if verbose:
            print(f'WARNING: {n_dup} duplicate rows — deduplicating')
        sel_topo = sel_topo[~sel_topo.index.duplicated(keep='first')]

    pot_scale = float(sel_topo['pot_scale'].iloc[0])
    # efficiency denominator: one row per true signal ν (incl. ν lost before
    # preselection) from the table nue_selection.ipynb writes next to sel_file;
    # sel_topo itself only holds preselected interactions.
    true_sig = load_true_signal(true_signal_path(sel_file), verbose=verbose)
    n_true_signal = (len(true_sig) if true_sig is not None
                     else int(sel_topo['is_sig'].sum()))

    if verbose:
        print(f'sel_topo shape : {sel_topo.shape}')
        print(f'pot_scale      : {pot_scale:.4f}')
        print(f'n_true_signal  : {n_true_signal:,}'
              + ('' if true_sig is not None else '  (preselected signal only)'))
        for col in [c for c in sel_topo.columns if c.startswith('sel_')]:
            n_sig = int((sel_topo[col] & sel_topo['is_sig']).sum())
            n_tot = int(sel_topo[col].sum())
            print(f'  {col:<35} sig={n_sig:>6,}  total={n_tot:>9,}')

    out = dict(sel_topo=sel_topo, pot_scale=pot_scale,
               n_true_signal=n_true_signal, true_sig=true_sig)

    if df_file is not None:
        out['histpotdf'] = load_hdf_key(df_file, 'histpotdf')
        out['statsdf'] = load_hdf_key(df_file, 'truth_info')

    return out


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Weight classification
# ══════════════════════════════════════════════════════════════════════════════

_FLUX_KWS = ['flux', 'expskin', 'horncurrent', 'kplus', 'kminus', 'kzero',
             'piplus', 'piminus', 'nucleon', 'pion', 'hadronic']
_GENIE_KWS = ['genie', 'reweight_sbn', 'zexp', 'rpa', 'coulomb', 'mec',
              'ncel', 'ccres', 'ncres', 'nonres', 'rdecbr', 'theta_delta',
              'normc', 'mfp', 'frabs', 'frcel', 'frinel', 'frpiprod',
              'ahtby', 'bhtby', 'cv1u', 'cv2u', 'qe', 'dis', 'fsi',
              'coh', 'nccoh', 'cccoh', 'intf', 'valenciaweight',
              'martini', 'sf_q', 'hf_q', 'crpa', 'edepfsi', 'zexpa']
_EXTRA_KWS = ['extra_xsec', 'minervae2p2h', 'minerva', 'miscinteraction',
              'novastylenon', 'novastyle', 'spplowq2', 'c12toar40',
              'nuenuebar', 'nuenumu']
_G4_KWS = ['reinteraction', 'geant4', 'g4', 'g4reweight']


def _is_univ(c):
    return isinstance(c, tuple) and any('univ' in str(p).lower() for p in c)


def classify_weight_cols(all_cols, verbose=True):
    """Classify universe-weight columns into flux / genie / extra_xsec / g4."""
    univ_cols = [c for c in all_cols if _is_univ(c)]
    groups = defaultdict(list)
    for c in univ_cols:
        groups[c[0]].append(c)

    if verbose:
        print(f"  Systematic groups ({len(groups)} total):")
        for name, cols in sorted(groups.items()):
            print(f"    {name:<60s}: {len(cols)} universes")

    flux_cols, genie_cols, extra_cols, g4_cols = [], [], [], []
    for group_name, cols in groups.items():
        name_lower = str(group_name).lower()
        if any(kw in name_lower for kw in _G4_KWS):
            g4_cols.extend(cols)
        elif any(kw in name_lower for kw in _EXTRA_KWS):
            extra_cols.extend(cols)
        elif any(kw in name_lower for kw in _GENIE_KWS):
            genie_cols.extend(cols)
        elif any(kw in name_lower for kw in _FLUX_KWS):
            flux_cols.extend(cols)
        else:
            warnings.warn(f"Unknown group '{group_name}' ({len(cols)} cols) "
                          f"— assigning to 'extra_xsec'")
            extra_cols.extend(cols)

    result = {'flux': flux_cols, 'genie': genie_cols,
              'extra_xsec': extra_cols, 'g4': g4_cols}
    if verbose:
        print(f"  Classification:")
        for src, cols in result.items():
            print(f"    {src:<12}: {len(cols)} cols")
    return result


def load_and_classify_weights(weights_file, label='MC', verbose=True):
    """Load mcnu weights file and classify columns.

    Returns (mcnu_df, src_cols_dict).
    """
    if verbose:
        print(f'Loading {label} weights ...')
    mcnu_df = load_hdf_key(weights_file, 'mcnu')
    src_cols = classify_weight_cols(list(mcnu_df.columns), verbose=verbose)
    if verbose:
        print(f'{label} weights: {mcnu_df.shape}  index={mcnu_df.index.names}')
    return mcnu_df, src_cols


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Weight alignment
# ══════════════════════════════════════════════════════════════════════════════

def _flat(cols):
    return ['|'.join(str(p) for p in c).strip('|') if isinstance(c, tuple)
            else str(c) for c in cols]


def align_weights(evtdf_file, mcnu_df_in, src_cols_dict, verbose=True):
    """Memory-efficient weight alignment via integer row mapping.

    Returns (wgt_aligned DataFrame, aligned_src_cols dict).
    """
    # Step 1: read mct_index from evtdf
    with pd.HDFStore(evtdf_file, mode='r') as store:
        keys = store.keys()
        if '/split' in keys:
            n = int(store['split']['n_split'].iloc[0])
            evt_keys = [f'/evt_{k}' for k in range(n)]
        else:
            evt_keys = sorted(k for k in keys
                              if k.lstrip('/').startswith('evt'))

    with pd.HDFStore(evtdf_file, mode='r') as store:
        sample_cols = store[evt_keys[0]].columns.tolist()

    mct_col = next((c for c in sample_cols
                    if 'mct_index' in str(c) and 'dlp_true' in str(c)), None)
    if mct_col is None:
        mct_col = next((c for c in sample_cols if 'mct_index' in str(c)), None)
    if verbose:
        print(f'  mct_index column: {mct_col}')

    mct_frames = []
    for ek in tqdm(evt_keys, desc='  reading mct_index', leave=False):
        with pd.HDFStore(evtdf_file, mode='r') as store:
            chunk = store[ek][[mct_col]]
        il = chunk.index.names[:-1] if chunk.index.nlevels > 1 else chunk.index.names
        mct_frames.append(chunk.groupby(level=il).first())
        del chunk
    mct_inter = pd.concat(mct_frames)
    del mct_frames; gc.collect()

    inter_idx = list(mct_inter.index.names)
    full_idx = mct_inter.index.copy()

    # Step 2: integer row mapping
    mcnu_idx = list(mcnu_df_in.index.names)
    mct_r = mct_inter.reset_index()
    mct_r.columns = _flat(mct_r.columns)
    inter_idx_flat = _flat(inter_idx)
    mcnu_idx_flat = _flat(mcnu_idx)
    mct_col_flat = _flat([mct_col])[0]

    mcnu_key = mcnu_df_in.index.to_frame(index=False)
    mcnu_key.columns = mcnu_idx_flat
    mcnu_key['_iloc'] = np.arange(len(mcnu_key), dtype=np.int32)

    merged_map = mct_r.merge(
        mcnu_key,
        left_on=[inter_idx_flat[0], inter_idx_flat[1], mct_col_flat],
        right_on=[mcnu_idx_flat[0], mcnu_idx_flat[1], mcnu_idx_flat[2]],
        how='left')
    row_idx = merged_map['_iloc'].values.astype(np.float64)
    has_match = ~np.isnan(row_idx)
    row_idx_safe = np.where(has_match, row_idx, 0).astype(np.int32)

    del mcnu_key, merged_map, mct_r, mct_inter; gc.collect()
    if verbose:
        print(f'  Row mapping: {has_match.sum()}/{len(has_match)} matched '
              f'({100 * has_match.mean():.1f}%)')

    # Step 3: reindex each source
    aligned_frames = []
    aligned_src_cols = {}
    for src, cols in src_cols_dict.items():
        if not cols:
            aligned_src_cols[src] = []
            continue
        if verbose:
            print(f'  Aligning {src} ({len(cols)} cols) ...', end=' ', flush=True)
        arr = mcnu_df_in[cols].values[row_idx_safe]
        arr[~has_match] = np.nan
        df_part = pd.DataFrame(arr, columns=cols, index=full_idx)
        aligned_frames.append(df_part)
        aligned_src_cols[src] = cols
        if verbose:
            print(f'NaN {np.isnan(arr).mean():.1%}')
        del arr; gc.collect()

    wgt_aligned = pd.concat(aligned_frames, axis=1)
    wgt_aligned.index.names = inter_idx
    del aligned_frames; gc.collect()

    nan_frac = wgt_aligned.isna().mean().mean()
    if verbose:
        print(f'  wgt_aligned: {wgt_aligned.shape}  NaN frac: {nan_frac:.1%}')
    if nan_frac > 0.5:
        warnings.warn('More than 50% NaN — check evtdf_file matches WEIGHTS_FILE')

    return wgt_aligned, aligned_src_cols


# ══════════════════════════════════════════════════════════════════════════════
# 5.  On-beam data loader
# ══════════════════════════════════════════════════════════════════════════════

_m_e = 0.511  # MeV/c²


def patch_vertex_cols(evtdf):
    """Rename vertex I0/I1/I2 → x/y/z for data files."""
    rename_map = {}
    for c in evtdf.columns:
        if isinstance(c, tuple) and 'vertex' in c:
            for old, new in [('I0', 'x'), ('I1', 'y'), ('I2', 'z')]:
                if old in c:
                    parts = list(c)
                    parts[parts.index(old)] = new
                    rename_map[c] = tuple(parts)
    if rename_map:
        evtdf.columns = pd.MultiIndex.from_tuples(
            [rename_map.get(c, c) for c in evtdf.columns])
    return evtdf, len(rename_map)


def extract_reco(evtdf, stage_idx, il):
    """Extract reco KE, costheta, p for leading electron at a given stage."""
    import nue_helpers as nh
    rp = evtdf["rec"]["dlp"]["particles"]
    ke_c = ('ke', '') if ('ke', '') in rp.columns else 'ke'
    pid_c = ('pid', '') if ('pid', '') in rp.columns else 'pid'

    ele = rp[rp.index.droplevel(-1).isin(stage_idx) & (rp[pid_c] == 1)]
    if ele.empty:
        return {'reco_ke': np.array([]), 'reco_costheta': np.array([]),
                'reco_p': np.array([])}

    # `ke` (for SPINE showers ke == calo_ke)
    lead_idx = ele[ke_c].groupby(level=il).idxmax().dropna()
    if lead_idx.empty:
        return {'reco_ke': np.array([]), 'reco_costheta': np.array([]),
                'reco_p': np.array([])}

    lmi = pd.MultiIndex.from_tuples(lead_idx.values, names=ele.index.names)
    ld = ele.loc[lmi]
    ld.index = lead_idx.index
    reco_ke = ld[ke_c].dropna()
    reco_p = np.sqrt(((reco_ke + _m_e) ** 2 - _m_e ** 2).clip(0))

    try:
        dx = [c for c in rp.columns if 'start_dir' in str(c) and 'I0' in str(c)][0]
        dy = [c for c in rp.columns if 'start_dir' in str(c) and 'I1' in str(c)][0]
        dz = [c for c in rp.columns if 'start_dir' in str(c) and 'I2' in str(c)][0]
        dd = ele.loc[lmi, [dx, dy, dz]]
        dd.index = lead_idx.index
        pm = np.sqrt(dd[dx] ** 2 + dd[dy] ** 2 + dd[dz] ** 2).replace(0, np.nan)
        reco_cos = (dd[dz] / pm).dropna()
    except Exception:
        reco_cos = pd.Series(np.nan, index=reco_ke.index)

    return {
        'reco_ke': reco_ke.values,
        'reco_costheta': reco_cos.dropna().values,
        'reco_p': reco_p.values,
    }


def _final_stage(final_stage=None):
    """Last cut of the selection (nue_selection.CUT_NAMES_MORE[-1], i.e. 'start_dedx')
    unless a stage name is given explicitly. Accepts 'sel_start_dedx' or 'start_dedx'."""
    if final_stage is None:
        import nue_selection as _ns
        final_stage = list(_ns.CUT_NAMES_MORE)[-1]
    return final_stage[4:] if final_stage.startswith('sel_') else final_stage


def load_onbeam_data(data_file, target_pot, pot_scale, final_stage=None, verbose=True):
    """Load on-beam data, patch vertex cols, run selection, extract reco.

    Returns dict with keys:
        evtdf, total_pot, pot_scale_to_data, cut_flow,
        reco_final, reco_topo, il
    """
    import nue_selection as ns

    evtdf = pd.read_hdf(data_file, key="evt_0")
    with pd.HDFStore(data_file, mode="r") as store:
        potdf = store["pot_0"]
    total_pot = (float(potdf["TOR860"].sum()) if "TOR860" in potdf.columns
                 else float(potdf.select_dtypes("number").iloc[:, 0].sum()))
    mc_sample_pot = target_pot / pot_scale
    pot_scale_to_data = total_pot / mc_sample_pot

    evtdf, n_renamed = patch_vertex_cols(evtdf)
    if verbose:
        print(f'Data: {evtdf.shape}  POT={total_pot:.3e}  '
              f'pot_scale_to_data={pot_scale_to_data:.4f}  '
              f'renamed {n_renamed} vertex cols')

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cut_flow = ns.shower_qual_cuts(evtdf)

    il = list(range(evtdf.index.nlevels - 1))

    if verbose:
        print('Data cut flow:')
        for stage, d in cut_flow.items():
            print(f'  {stage:<30s}: {len(d["inter_index"]):>8,}')

    final_stage = _final_stage(final_stage)
    reco_final = extract_reco(evtdf, cut_flow[final_stage]['inter_index'], il)
    reco_topo = extract_reco(evtdf, cut_flow['single_electron']['inter_index'], il)

    return dict(evtdf=evtdf, total_pot=total_pot,
                pot_scale_to_data=pot_scale_to_data,
                cut_flow=cut_flow, reco_final=reco_final,
                reco_topo=reco_topo, il=il)


# ══════════════════════════════════════════════════════════════════════════════
# 6.  Off-beam loader
# ══════════════════════════════════════════════════════════════════════════════

BEAM_DUTY_FRACTION = 0.0725


def _count_gates(hdf_file):
    with pd.HDFStore(hdf_file, "r") as store:
        for key in store.keys():
            if "pot" in key.lower():
                df = store[key]
                for col in ["nspills", "n_spills", "NSpills", "Nspills"]:
                    if col in df.columns:
                        return int(df[col].sum())
        return store["hdr_0"][["run", "subrun"]].drop_duplicates().shape[0]


def _count_offbeam_parts(evtdf, idx, il, ptype):
    import nue_helpers as nh
    rp = nh.reco_particles(evtdf)._df
    pid_col = ('pid', '') if ('pid', '') in rp.columns else 'pid'
    parts = rp[rp.index.droplevel(-1).isin(idx)]
    mask = parts[pid_col].isin([0, 1] if ptype == 'shower' else [2, 3, 4])
    return mask.groupby(level=il).sum().reindex(idx, fill_value=0).values


def load_offbeam_data(offbeam_file, data_file, final_stage=None, verbose=True):
    """Load off-beam data, run selection, extract reco at all stages.

    Returns dict with keys:
        scale, cut_flow, reco_final, reco_topo, reco_fv,
        vertex, flash_pe / flash_ratio (total/hypo PE) {stage: values}, mult, shower_vars, sb_idx, sb_reco, sb_frame
        (photon sideband, see build_sideband_idx_and_reco)
    """
    import nue_selection as nue_sel
    import nue_helpers as nh

    evtdf, _ = patch_vertex_cols(pd.read_hdf(offbeam_file, key="evt_0"))
    n_gates_on = _count_gates(data_file)
    n_gates_off = _count_gates(offbeam_file)
    scale = (1 - BEAM_DUTY_FRACTION) * n_gates_on / n_gates_off

    if verbose:
        print(f'Offbeam: {evtdf.shape}  (provisional scale {scale:.6f} from file-level gate counts; '
              'replaced by livetime_scales below)')

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cut_flow = nue_sel.shower_qual_cuts(evtdf)

    il = list(range(evtdf.index.nlevels - 1))

    if verbose:
        for stage, d in cut_flow.items():
            n = len(d['inter_index'])
            print(f'  {stage:<30s}: {n:>8,}  →  {n * scale:>7.1f}')

    reco_final = extract_reco(evtdf, cut_flow[_final_stage(final_stage)]['inter_index'], il)
    reco_topo = extract_reco(evtdf, cut_flow['single_electron']['inter_index'], il)
    reco_fv = extract_reco(evtdf, cut_flow['fiducial']['inter_index'], il)

    # Vertex coords at FV stage
    fv_idx = cut_flow['fiducial']['inter_index']
    ri = evtdf["rec"]["dlp"]
    vertex = {}
    for coord, cands in [('x', [('vertex', 'x', ''), ('vertex', 'x')]),
                         ('y', [('vertex', 'y', ''), ('vertex', 'y')]),
                         ('z', [('vertex', 'z', ''), ('vertex', 'z')])]:
        for cc in cands:
            if cc in ri.columns:
                vals = ri[cc].groupby(level=il).first().reindex(fv_idx).dropna()
                vertex[coord] = vals.values
                break

    # Flash total PE and observed / hypothesis PE at FV and topology (evtdf is freed below)
    flash_pe, flash_ratio = {}, {}
    for st in ('fiducial', 'single_electron'):
        idx = cut_flow[st]['inter_index']
        pe = interaction_var(evtdf, 'flash_total_pe', idx, il)
        flash_pe[st] = pe.values
        flash_ratio[st] = (pe / interaction_var(evtdf, 'flash_hypo_pe', idx, il)).dropna().values

    # Multiplicity at FV
    mult = {
        'shower': _count_offbeam_parts(evtdf, fv_idx, il, 'shower'),
        'track': _count_offbeam_parts(evtdf, fv_idx, il, 'track'),
    }

    # Shower vars at topology
    topo_idx = cut_flow['single_electron']['inter_index']
    shower_vars = {}
    for col_key in [('primary_scores', 'I1'), ('pid_scores', 'I1'),
                    ('vertex_distance', ''), ('start_dedx', '')]:
        vals = nh._get_leading_electron_var(evtdf, col_key, topo_idx, il)
        shower_vars[col_key[0]] = vals.dropna().values if not vals.empty else np.array([])

    # Photon sideband (before the topology cut)
    sb_idx, sb_reco, sb_frame = build_sideband_idx_and_reco(
        evtdf, cut_flow[nue_sel.SIDEBAND_STAGE]['inter_index'],
        cut_flow[_final_stage(final_stage)]['inter_index'])

    del evtdf; gc.collect()

    return dict(scale=scale, cut_flow=cut_flow,
                reco_final=reco_final, reco_topo=reco_topo,
                reco_fv=reco_fv, vertex=vertex, flash_pe=flash_pe,
                flash_ratio=flash_ratio, mult=mult,
                shower_vars=shower_vars,
                sb_idx=sb_idx, sb_reco=sb_reco, sb_frame=sb_frame)


# ══════════════════════════════════════════════════════════════════════════════
# 7.  lowE dirt loader
# ══════════════════════════════════════════════════════════════════════════════

def load_lowE_sample(lowe_file, target_pot, data_total_pot, final_stage=None, verbose=True):
    """Load lowE dirt sample, run selection, extract reco.

    Returns dict with keys:
        evtdf, sel, pot_scale, pot_scale_to_data, cut_flow,
        reco_final, reco_topo, vertex, il, reco_ke, reco_cos, reco_p
    """
    import nue_selection as nue_sel
    from mem_optimizer import load_evtdf_slim

    evtdf = load_evtdf_slim(lowe_file, key=None, mode="reco_min_true")
    truth_info = load_hdf_key(lowe_file, 'truth_info')
    histpotdf = load_hdf_key(lowe_file, 'histpotdf')

    _col = ("pot" if "pot" in histpotdf.columns
            else histpotdf.select_dtypes("number").columns[0])
    total_pot = float(histpotdf[_col].sum())
    pot_scale = target_pot / total_pot
    pot_scale_to_data = data_total_pot / total_pot

    if verbose:
        print(f'LowE: {evtdf.shape}  POT={total_pot:.3e}  '
              f'scale={pot_scale:.4f}  scale_to_data={pot_scale_to_data:.6f}')

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cut_flow = nue_sel.shower_qual_cuts(evtdf)

    il = list(range(evtdf.index.nlevels - 1))

    # Keep the cosmics overlaid on the dirt events (truth_cat 7). Each sample covers its own gates:
    # off-beam data = the (1 − f) gates with no ν trigger; main MC = gates triggered by a ν in the
    # detector (its cosmics kept); dirt MC = gates triggered by a dirt ν, whose overlaid cosmics no other
    # sample predicts. Dropping them (as before Dec 2026) under-predicted the preselection by ~11%.
    if verbose:
        _tc = truth_info['truth_cat'].reindex(evtdf.groupby(level=il).size().index)
        print(f'LowE: {int((_tc.fillna(TRUTH_CAT_COSMIC) == TRUTH_CAT_COSMIC).sum()):,} cosmic interactions '
              f'in dirt events kept (part of the dirt prediction)')

    if verbose:
        for stage, d in cut_flow.items():
            print(f'  {stage:<30s}: {len(d["inter_index"]):>8,}')

    reco_ke = nue_sel.leading_electron_ke(evtdf)
    reco_cos = nue_sel.leading_electron_costheta(evtdf)
    reco_p = nue_sel.leading_electron_p(evtdf)

    # Build mini sel DataFrame
    presel_inter = evtdf.groupby(level=il).size().index
    truth_cat = truth_info['truth_cat'].reindex(presel_inter)

    sel = pd.DataFrame(index=presel_inter)
    sel['truth_cat'] = truth_cat.fillna(TRUTH_CAT_COSMIC).astype('int8')
    sel['is_sig'] = (sel['truth_cat'] == 0)
    sel['reco_ke'] = reco_ke.reindex(presel_inter).astype('float32')
    sel['reco_costheta'] = reco_cos.reindex(presel_inter).astype('float32')
    sel['reco_p'] = reco_p.reindex(presel_inter).astype('float32')
    for stage_name in cut_flow:
        sel[f'sel_{stage_name}'] = presel_inter.isin(
            cut_flow[stage_name]['inter_index'])
    sel['pot_scale'] = np.float32(pot_scale)

    def _reco_dict(idx):
        return {
            'reco_ke': reco_ke.reindex(idx).dropna().values,
            'reco_costheta': reco_cos.reindex(idx).dropna().values,
            'reco_p': reco_p.reindex(idx).dropna().values,
        }

    final_idx = cut_flow[_final_stage(final_stage)]['inter_index']
    topo_idx = cut_flow['single_electron']['inter_index']

    # Vertex at FV
    import nue_helpers as nh
    ri = nh.reco_interactions(evtdf)._df
    vertex = {}
    for coord, cands in [('x', [('vertex', 'x', ''), ('vertex', 'x')]),
                         ('y', [('vertex', 'y', ''), ('vertex', 'y')]),
                         ('z', [('vertex', 'z', ''), ('vertex', 'z')])]:
        for cc in cands:
            if cc in ri.columns:
                vals = (ri[cc].groupby(level=il).first()
                        .reindex(cut_flow['fiducial']['inter_index']).dropna())
                vertex[coord] = vals.values
                break

    return dict(evtdf=evtdf, sel=sel, pot_scale=pot_scale,
                pot_scale_to_data=pot_scale_to_data,
                cut_flow=cut_flow, il=il,
                reco_final=_reco_dict(final_idx),
                reco_topo=_reco_dict(topo_idx),
                vertex=vertex,
                reco_ke=reco_ke, reco_cos=reco_cos, reco_p=reco_p)


# ══════════════════════════════════════════════════════════════════════════════
# 8.  Sideband builder
# ══════════════════════════════════════════════════════════════════════════════

def build_sideband_idx_and_reco(evtdf, stage_idx, final_idx):
    """
    Photon sideband (definition: nue_selection.photon_sideband_mask, before the topology cut).

    stage_idx : interactions at nue_selection.SIDEBAND_STAGE ('fiducial')
    final_idx : interactions passing the final selection (removed → sideband ⟂ signal region)

    Returns
    -------
    sb_idx  : interaction index of the sideband
    sb_reco : {'reco_ke', 'reco_costheta', 'reco_p'} of the LEADING e/γ SHOWER of the sideband events
    sb_frame: leading-shower table (nue_selection.leading_em_shower) of every stage_idx interaction with
              a shower ≥ ELECTRON_THRESHOLD_MEV, final selection removed, + bool column 'in_sb'.
              N-1 plots: sb_frame[photon_sideband_mask(sb_frame, skip=('dedx',))] etc.
    """
    import nue_selection as _ns

    lead = _ns.leading_em_shower(evtdf, stage_idx)
    lead = lead[(lead['ke'] >= _ns.ELECTRON_THRESHOLD_MEV) & ~lead.index.isin(final_idx)].copy()
    lead['in_sb'] = _ns.photon_sideband_mask(lead)
    sb = lead[lead['in_sb']]
    reco = {'reco_ke': sb['ke'].dropna().values,
            'reco_costheta': sb['costheta'].dropna().values,
            'reco_p': sb['p'].dropna().values}
    return sb.index, reco, lead


# ══════════════════════════════════════════════════════════════════════════════
# 9.  lowE auxiliary extractors (mult, shower vars, sideband)
# ══════════════════════════════════════════════════════════════════════════════

def extract_lowE_extras(lowE_data, extract_reco_fn=None, final_stage=None):
    """Extract multiplicity, shower vars, and sideband from lowE sample.

    Parameters
    ----------
    lowE_data   : dict returned by load_lowE_sample
    final_stage : last selection stage (default nue_selection.CUT_NAMES_MORE[-1]); its events are
                  removed from the sideband

    Returns updated lowE_data dict with added keys:
        mult, shower_vars, sb_idx, sb_reco (leading-shower kinematics), sb_frame (see
        build_sideband_idx_and_reco)
    """
    import nue_helpers as nh

    evtdf = lowE_data['evtdf']
    cut_flow = lowE_data['cut_flow']
    il = lowE_data['il']
    fv_idx = cut_flow['fiducial']['inter_index']
    topo_idx = cut_flow['single_electron']['inter_index']

    if extract_reco_fn is None:
        extract_reco_fn = extract_reco

    # Multiplicity
    mult = {}
    for pt in ['shower', 'track']:
        rp = nh.reco_particles(evtdf)._df
        pid_col = ('pid', '') if ('pid', '') in rp.columns else 'pid'
        parts = rp[rp.index.droplevel(-1).isin(fv_idx)]
        mask = parts[pid_col].isin([0, 1] if pt == 'shower' else [2, 3, 4])
        mult[pt] = mask.groupby(level=il).sum().reindex(fv_idx, fill_value=0).values

    # Shower vars at topology
    shower_vars = {}
    for col_key in [('primary_scores', 'I1'), ('pid_scores', 'I1'),
                    ('vertex_distance', ''), ('start_dedx', '')]:
        vals = nh._get_leading_electron_var(evtdf, col_key, topo_idx, il)
        shower_vars[col_key[0]] = vals.dropna().values if not vals.empty else np.array([])

    # Photon sideband (before the topology cut); kinematics = leading e/γ shower
    import nue_selection as _ns
    sb_idx, sb_reco, sb_frame = build_sideband_idx_and_reco(
        evtdf, cut_flow[_ns.SIDEBAND_STAGE]['inter_index'],
        cut_flow[_final_stage(final_stage)]['inter_index'])

    lowE_data['mult'] = mult
    lowE_data['shower_vars'] = shower_vars
    lowE_data['sb_idx'] = sb_idx
    lowE_data['sb_reco'] = sb_reco
    lowE_data['sb_frame'] = sb_frame
    return lowE_data


# ══════════════════════════════════════════════════════════════════════════════
# Per-dial breakdown: loading & alignment
# ══════════════════════════════════════════════════════════════════════════════

def load_mcnu_full_selected(weights_file, df_file, sel_topo, final_stage,
                            verbose=True):
    """
    Load mcnu_full per-dial weights for final-selection events only.
 
    Events are matched on (index level 0, index level 1, mct_index), the same
    keys align_weights() uses, so each selected event gets exactly one row.
 
    Returns
    -------
    wgt_full_sel : DataFrame (sel_topo-indexed, per-dial columns)
    """
    import re
 
    sel_final_idx = sel_topo.index[sel_topo[final_stage]]
    if verbose:
        print(f"Final-selection events: {len(sel_final_idx)}")
 
    # Step 1: read mct_index from evtdf
    with pd.HDFStore(df_file, mode='r') as store:
        evt_keys = sorted(k for k in store.keys()
                          if re.match(r'^/?evt_\d+$', k.lstrip('/')))
 
    sample_cols = pd.read_hdf(df_file, key=evt_keys[0], start=0, stop=0).columns.tolist()
    mct_col = next(c for c in sample_cols
                   if 'mct_index' in str(c) and 'dlp_true' in str(c))
 
    mct_frames = []
    for ek in tqdm(evt_keys, desc='reading mct_index', leave=False):
        with pd.HDFStore(df_file, mode='r') as store:
            chunk = store[ek]
        chunk = chunk[[mct_col]]
        il = chunk.index.names[:-1]
        mct_frames.append(chunk.groupby(level=il).first())
        del chunk; gc.collect()
    mct_inter = pd.concat(mct_frames)
    del mct_frames; gc.collect()
 
    mct_sel = mct_inter.reindex(sel_final_idx)[mct_col].dropna().astype(np.int64)
    if verbose:
        print(f"Selected events with valid mct_index: {len(mct_sel)}")
 
    # Key = (level 0, level 1, mct) — same as align_weights()
    lookup = pd.DataFrame({
        'k0':  mct_sel.index.get_level_values(0).astype(np.int64),
        'k1':  mct_sel.index.get_level_values(1).astype(np.int64),
        'mct': mct_sel.values,
        '_sel_pos': np.arange(len(mct_sel), dtype=np.int32),
    })
    sel_index = mct_sel.index
    if lookup.duplicated(['k0', 'k1', 'mct']).any():
        raise ValueError("Selected events are not unique on (level0, level1, mct_index)")
    del mct_inter, mct_sel; gc.collect()
 
    # Step 2: find mcnu_full sub-keys
    with pd.HDFStore(weights_file, mode='r') as store:
        full_keys = sorted(k for k in store.keys()
                           if re.match(r'^/?mcnu_full_\d+$', k.lstrip('/')))
    if verbose:
        print(f"mcnu_full sub-keys: {len(full_keys)}")
 
    with pd.HDFStore(weights_file, mode='r') as store:
        _sample = store[full_keys[0]].head(1)
        full_cols = _sample.columns.tolist()
        if _sample.index.nlevels < 3:
            raise ValueError(f"mcnu_full index has {_sample.index.nlevels} levels; "
                             "expected (level0, level1, ..., mct_index)")
        del _sample
 
    # Step 3: one sub-key at a time
    n_sel = len(lookup)
    result_arr = np.full((n_sel, len(full_cols)), np.nan, dtype=np.float32)
    filled = np.zeros(n_sel, dtype=bool)
 
    for fk in tqdm(full_keys, desc='loading mcnu_full', leave=False):
        with pd.HDFStore(weights_file, mode='r') as store:
            chunk = store[fk]
 
        chunk_df = pd.DataFrame({
            'k0':  chunk.index.get_level_values(0).astype(np.int64).values,
            'k1':  chunk.index.get_level_values(1).astype(np.int64).values,
            'mct': chunk.index.get_level_values(-1).astype(np.int64).values,
            '_chunk_pos': np.arange(len(chunk), dtype=np.int32),
        })
        merged = lookup.merge(chunk_df, on=['k0', 'k1', 'mct'], how='inner')
 
        if len(merged) > 0:
            pos = merged['_sel_pos'].values
            if merged['_sel_pos'].duplicated().any() or filled[pos].any():
                raise ValueError(f"{fk}: a selected event matched more than one "
                                 "mcnu_full row — check the index levels")
            result_arr[pos] = chunk.values[merged['_chunk_pos'].values].astype(np.float32)
            filled[pos] = True
 
        del chunk, chunk_df, merged; gc.collect()
 
    if verbose:
        print(f"Total matched: {filled.sum()} / {n_sel}")
    if filled.sum() < n_sel:
        warnings.warn(f"{n_sel - filled.sum()} selected events have no mcnu_full row "
                      "(weights left NaN → treated as 1 downstream)")
 
    wgt_full_sel = pd.DataFrame(
        result_arr, index=sel_index,
        columns=pd.MultiIndex.from_tuples(full_cols))
    del result_arr, lookup; gc.collect()
 
    if verbose:
        print(f"wgt_full_sel shape: {wgt_full_sel.shape}  "
              f"memory: {wgt_full_sel.memory_usage(deep=True).sum()/1e6:.1f} MB  "
              f"NaN: {wgt_full_sel.isna().mean().mean():.1%}")
    return wgt_full_sel




def classify_dials(wgt_full_sel):
    """
    Classify per-dial columns into type (multisim/sigma/morph) and family
    (genie/flux/other_xsec/g4).

    Returns dict: dial_name → {cols, seconds, type, family}
    """
    dial_info = {}
    for c in wgt_full_sel.columns:
        name, second = c[0], c[1]
        if name not in dial_info:
            dial_info[name] = {'cols': [], 'seconds': []}
        dial_info[name]['cols'].append(c)
        dial_info[name]['seconds'].append(second)

    for name, info in dial_info.items():
        seconds = info['seconds']
        n = len(seconds)
        if n >= 100 and all('univ_' in str(s) for s in seconds):
            info['type'] = 'multisim'
        elif n == 1 and seconds[0] == 'morph':
            info['type'] = 'morph'
        elif any('ps' in str(s) for s in seconds):
            info['type'] = 'sigma'
        else:
            info['type'] = 'other'

    for name, info in dial_info.items():
        ns = str(name)
        if 'GENIEReWeight' in ns:
            info['family'] = 'genie'
        elif any(k in ns for k in ['MINERvA','MiscInteraction','NOvAStyle']):
            info['family'] = 'other_xsec'
        elif 'reinteractions' in ns:
            info['family'] = 'g4'
        else:
            info['family'] = 'flux'

    return dial_info


def build_dial_univs(dial_name, info, sel_df, stage_col, wgt_sel,
                     var_col, bins, ps, n_univ=100):
    """Build universe histograms for one dial (multisim/sigma/morph)."""
    _eps = 1e-8
    sel = sel_df[sel_df[stage_col]]
    smk = (sel['truth_cat'] == 0).values
    reco = sel[var_col].clip(bins[0], bins[-1] - _eps).values
    nb = len(bins) - 1
    cols = info['cols']
    wmat = wgt_sel.reindex(sel.index)[cols].values.astype(np.float32)

    if info['type'] == 'multisim':
        su = np.zeros((min(n_univ, wmat.shape[1]), nb))
        for u in range(su.shape[0]):
            w = np.where(np.isfinite(wmat[:, u]), wmat[:, u], 1.0)
            w = np.clip(w, 0.0, 10.0) * ps
            su[u], _ = np.histogram(reco[smk], bins=bins, weights=w[smk])
        return su
    elif info['type'] == 'sigma':
        ps1_idx = info['seconds'].index('ps1')
        ps1_w = np.where(np.isfinite(wmat[:, ps1_idx]), wmat[:, ps1_idx], 1.0)
        su = np.zeros((n_univ, nb))
        for u in range(n_univ):
            z = np.random.normal(0, 1)
            w = np.clip(1.0 + (ps1_w - 1.0) * z, 0.0, 10.0) * ps
            su[u], _ = np.histogram(reco[smk], bins=bins, weights=w[smk])
        return su
    elif info['type'] == 'morph':
        mw = np.where(np.isfinite(wmat[:, 0]), wmat[:, 0], 1.0)
        su = np.zeros((n_univ, nb))
        for u in range(n_univ):
            z = np.abs(np.random.normal(0, 1))
            w = np.clip(1.0 + (mw - 1.0) * 2 * z, 0.0, 10.0) * ps
            su[u], _ = np.histogram(reco[smk], bins=bins, weights=w[smk])
        return su
    return np.zeros((n_univ, nb))


def short_dial_name(full_name):
    """Strip GENIE/Flux prefixes for cleaner legend labels."""
    for prefix in ['GENIEReWeight_SBN_v1_multisim_',
                    'GENIEReWeight_SBN_v1_multisigma_']:
        if full_name.startswith(prefix):
            return full_name[len(prefix):]
    if full_name.endswith('_Flux'):
        return full_name[:-5]
    return full_name


def compute_dial_rankings(var_cfgs, cv_results, dial_info, sel_topo,
                          final_stage, wgt_full_sel, pot_scale,
                          families=None, n_univ=100):
    """
    Compute per-dial fractional uncertainty rankings for each variable and family.

    Returns dict: vcfg.name → family → [(short_name, total_frac, frac_per_bin, diag)]
    """
    from analysis_village.unfolding.covariance import get_covariance_matrix_self

    if families is None:
        families = ['genie', 'flux', 'other_xsec', 'g4']

    np.random.seed(42)
    breakdown_results = {}

    for vcfg in var_cfgs:
        sig_cv = cv_results[vcfg.name]['sig_cv']
        breakdown_results[vcfg.name] = {}

        for family in families:
            family_dials = {n: v for n, v in dial_info.items()
                           if v['family'] == family}
            if not family_dials:
                continue

            rankings = []
            for dial_name, info in tqdm(family_dials.items(),
                                         desc=f'{vcfg.name}/{family}', leave=False):
                su = build_dial_univs(
                    dial_name, info, sel_topo, final_stage,
                    wgt_full_sel, vcfg.name, vcfg.bins, pot_scale, n_univ)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    cov = get_covariance_matrix_self(su, sig_cv)
                    if isinstance(cov, dict):
                        cov = cov.get('cov', np.zeros_like(np.outer(sig_cv, sig_cv)))
                diag = np.diag(cov).clip(0)
                frac = np.where(sig_cv > 0, np.sqrt(diag) / sig_cv, 0.0)
                total = (np.sqrt(diag.sum()) / sig_cv.sum()
                         if sig_cv.sum() > 0 else 0.0)
                rankings.append((short_dial_name(dial_name), total, frac, diag))

            rankings.sort(key=lambda x: x[1], reverse=True)
            breakdown_results[vcfg.name][family] = rankings

            print(f"\n{vcfg.name} / {family} — top 5:")
            for i, (name, tot, _, _) in enumerate(rankings[:5]):
                print(f"  {i+1}. {name:<40s} {tot*100:.2f}%")

    return breakdown_results
    
# ============================================================
# chi2 / p-value utilities
# ============================================================

def chi2_pvalue(observed, expected, cov_matrix=None, stat_errors=None):
    from scipy.stats import chi2 as chi2_dist
    obs  = np.asarray(observed, dtype=float)
    exp  = np.asarray(expected, dtype=float)
    diff = obs - exp
    n    = len(diff)
    if cov_matrix is not None:
        cov = np.asarray(cov_matrix, dtype=float)
        reg = np.eye(n) * max(1e-10, 1e-6 * np.abs(np.diag(cov)).max())
        try:
            cov_inv = np.linalg.inv(cov + reg)
        except np.linalg.LinAlgError:
            cov_inv = np.linalg.pinv(cov + reg)
        chi2_val = float(diff @ cov_inv @ diff)
    else:
        if stat_errors is not None:
            sigma2 = np.asarray(stat_errors, dtype=float) ** 2
        else:
            sigma2 = np.where(exp > 0, exp, 1.0)
        chi2_val = float(np.sum(diff**2 / np.where(sigma2 > 0, sigma2, 1.0)))
    ndof = n
    pval = float(1.0 - chi2_dist.cdf(chi2_val, ndof))
    return chi2_val, ndof, pval


# ══════════════════════════════════════════════════════════════════════════════
# "SBND Internal" label — switched on/off (and its text set) in the first cell of every notebook:
#     SHOW_INTERNAL_LABEL = True;  INTERNAL_LABEL_TEXT = 'SBND Internal'
#     nh.set_internal_label(SHOW_INTERNAL_LABEL, INTERNAL_LABEL_TEXT)
# The data/MC plotting functions place it right under their info / χ² text (add_internal_label);
# every other saved figure gets it in the top-right corner of the canvas (stamp_internal_label,
# called by the save functions), so no plot is saved without it while the switch is on.
# ══════════════════════════════════════════════════════════════════════════════
INTERNAL_LABEL = {'show': True, 'text': 'SBND Internal', 'color': 'gray'}


def set_internal_label(show=True, text='SBND Internal', color='gray'):
    INTERNAL_LABEL.update(show=bool(show), text=str(text), color=color)
    return dict(INTERNAL_LABEL)


def add_internal_label(ax, below=None, x=0.98, y=0.98, ha=None, fontsize=None, pad=3):
    """Bold gray label inside `ax`, same font size as the axes title.
    below : a Text / Legend artist → placed just under it, aligned like it (e.g. under the χ²/p text);
            None → at axes fraction (x, y), top-aligned."""
    if not INTERNAL_LABEL['show'] or ax is None:
        return None
    fs = fontsize or ax.title.get_fontsize()
    kw = dict(fontsize=fs, fontweight='bold', color=INTERNAL_LABEL['color'], zorder=20, va='top')
    if below is not None:
        ha = ha or (below.get_ha() if hasattr(below, 'get_ha') else 'left')
        t = ax.annotate(INTERNAL_LABEL['text'], xy=({'left': 0, 'center': 0.5, 'right': 1}[ha], 0),
                        xycoords=below, xytext=(0, -pad), textcoords='offset points', ha=ha, **kw)
    else:
        t = ax.text(x, y, INTERNAL_LABEL['text'], transform=ax.transAxes, ha=ha or 'right', **kw)
    ax.figure._sbnd_internal = True
    return t


def stamp_internal_label(fig, fontsize=12):
    """Fallback for figures whose plotting code did not place the label: top-right of the canvas."""
    if not INTERNAL_LABEL['show'] or fig is None or getattr(fig, '_sbnd_internal', False):
        return None
    fig._sbnd_internal = True
    return fig.text(0.995, 0.995, INTERNAL_LABEL['text'], ha='right', va='top', fontsize=fontsize,
                    fontweight='bold', color=INTERNAL_LABEL['color'], zorder=20)


def chi2_text(observed, expected, cov_matrix=None, stat_errors=None, label=""):
    chi2_val, ndof, pval = chi2_pvalue(observed, expected,
                                        cov_matrix=cov_matrix,
                                        stat_errors=stat_errors)
    prefix = f"{label}" if label else ""
    return f"{prefix}$\\chi^2$/ndof = {chi2_val:.1f}/{ndof} (p = {pval:.2f})"


def annotate_chi2(ax, observed, expected, cov_matrix=None, stat_errors=None,
                  label="", loc="upper right", fontsize=10):
    chi2_val, ndof, pval = chi2_pvalue(observed, expected,
                                        cov_matrix=cov_matrix,
                                        stat_errors=stat_errors)
    text = chi2_text(observed, expected, cov_matrix=cov_matrix,
                     stat_errors=stat_errors, label=label)
    ha_map = {"upper right": ("right", 0.97), "upper left": ("left", 0.03),
              "lower right": ("right", 0.97), "lower left": ("left", 0.03)}
    va_map = {"upper right": ("top", 0.88),   "upper left": ("top", 0.88),
              "lower right": ("bottom", 0.05), "lower left": ("bottom", 0.05)}
    ha, x = ha_map.get(loc, ("right", 0.97))
    va, y = va_map.get(loc, ("top", 0.88))
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fontsize,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="gray", alpha=0.3))
    return chi2_val, ndof, pval


# ============================================================
# Colour / style palette
# ============================================================

CAT_COLORS = {
    0:  "#56B4E9",   1:  "#0072B2",   2:  "green",     3:  "#009E73",
    4:  "#E69F00",   5:  "#CC79A7",   6:  "#D55E00",   7:  "#F0E442",
    8:  "#BDBDBD",   9:  "#BFB89A",  -1:  "#7F7F7F",
}
CAT_LABELS = {
    0:  r"$\nu_e$ CC (FV)",          1:  r"$\nu_e$ CC (out FV)",
    2:  r"$\nu_\mu$ CC $\pi^0$",     3:  r"$\nu$ NC $\pi^0$",
    4:  r"Other $\nu_\mu$ CC",       5:  r"Other $\nu$ NC",
    6:  r"Other $\nu$",              7:  r"Cosmic",
    8:  r"Offbeam",                  9:  r"Dirt $\nu$",
   -1:  r"Unknown",
}
# truth_cat 0-7 come from make_nueCC_df.py; 8 / 9 are the off-beam / dirt samples
TRUTH_CAT_COSMIC = 7

PID_PHOTON   = 0
PID_ELECTRON = 1
PID_MUON     = 2
PID_PION     = 3
PID_PROTON   = 4

PID_NAMES  = {0:"Photon",   1:"Electron", 2:"Muon",    3:"Pion",    4:"Proton"}
PID_COLORS = {0:"#CC79A7",  1:"#9B8EC4",  2:"#56C8C8", 3:"#88CCAA", 4:"#AADDAA"}


# ============================================================
# ParticleView / InteractionView wrappers
# ============================================================

class ParticleView:
    def __init__(self, df: pd.DataFrame):
        self._df = df
    def __getattr__(self, name: str):
        try:    return self._df[name]
        except KeyError: raise AttributeError(f"No column '{name}' in ParticleView") from None
    def __getitem__(self, key):
        if isinstance(self._df.index, pd.MultiIndex):
            try:    return self._df.xs(key, level=0)
            except KeyError: return self._df.loc[key]
        return self._df.loc[key]
    def __len__(self):           return len(self._df)
    def __repr__(self):          return f"ParticleView({len(self._df):,} rows)"
    @property
    def df(self):                return self._df
    @property
    def index(self):             return self._df.index
    @property
    def columns(self):           return self._df.columns
    def groupby(self, *a, **kw): return self._df.groupby(*a, **kw)


class InteractionView:
    def __init__(self, df: pd.DataFrame):
        self._df = df
    def __getattr__(self, name: str):
        try:    return self._df[name]
        except KeyError: raise AttributeError(f"No column '{name}' in InteractionView") from None
    def __getitem__(self, key):  return self._df[key]
    def __len__(self):           return len(self._df)
    def __repr__(self):          return f"InteractionView({len(self._df):,} rows)"
    @property
    def df(self):                return self._df
    @property
    def index(self):             return self._df.index
    def groupby(self, *a, **kw): return self._df.groupby(*a, **kw)


def reco_particles(evtdf)    -> ParticleView:    return ParticleView(evtdf["rec"]["dlp"]["particles"])
def true_particles(evtdf)    -> ParticleView:    return ParticleView(evtdf["rec"]["dlp_true"]["particles"])
def reco_interactions(evtdf) -> InteractionView: return InteractionView(evtdf["rec"]["dlp"])
def true_interactions(evtdf) -> InteractionView: return InteractionView(evtdf["rec"]["dlp_true"])


def interaction_var(evtdf, field, idx, il):
    """Reco-interaction field (e.g. 'flash_total_pe') per interaction in idx (first row of each
    interaction; NaN dropped). Empty Series if the field is not in evtdf."""
    ri = evtdf["rec"]["dlp"]
    col = next((c for c in ri.columns if (c[0] if isinstance(c, tuple) else c) == field), None)
    if col is None:
        return pd.Series(dtype=float)
    return ri[col].groupby(level=il).first().reindex(idx).dropna()


# ============================================================
# POT / index utilities
# ============================================================

def compute_pot_scale(histpotdf, target_pot: float = 6.6e20):
    total_pot = histpotdf["TotalPOT"].sum()
    return total_pot, target_pot / total_pot

def inter_levels(evtdf) -> list:
    return list(range(evtdf.index.nlevels - 1))

def collapse_to_interactions(evtdf):
    return evtdf.groupby(level=inter_levels(evtdf)).first()


# ============================================================
# Selection DataFrame I/O
# ============================================================

_SEL_HDF_KEY = "sel_0"

def build_and_save_selection(path, presel_inter, truth_cat_presel,
                              reco_ke, reco_cos, true_ke, true_cos,
                              stage_idx_dict, cut_names, pot_scale,
                              reco_p=None, true_p=None, extra_cols=None):
    import os, warnings
    sel = pd.DataFrame(index=presel_inter)
    sel["truth_cat"]    = truth_cat_presel.reindex(presel_inter).astype("int8")
    sel["is_sig"]       = (sel["truth_cat"] == 0)
    sel["reco_ke"]      = reco_ke.reindex(presel_inter).astype("float32")
    sel["reco_costheta"]= reco_cos.reindex(presel_inter).astype("float32")
    if reco_p is not None:
        sel["reco_p"]   = reco_p.reindex(presel_inter).astype("float32")
    if true_ke is not None:
        sel["true_ke"]  = true_ke.reindex(presel_inter).astype("float32")
    if true_cos is not None:
        sel["true_costheta"] = true_cos.reindex(presel_inter).astype("float32")
    if true_p is not None:
        sel["true_p"]   = true_p.reindex(presel_inter).astype("float32")
    for name in cut_names:
        if name in stage_idx_dict:
            sel[f"sel_{name}"] = presel_inter.isin(stage_idx_dict[name])
        else:
            warnings.warn(f"build_and_save_selection: stage {name!r} missing")
    for name, ser in (extra_cols or {}).items():
        sel[name] = ser.reindex(presel_inter)
    sel["pot_scale"] = np.float32(pot_scale)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sel.to_hdf(path, key=_SEL_HDF_KEY, mode="w", complevel=1, complib="blosc")
    write_cut_signature(path)
    size_mb = os.path.getsize(path) / 1024**2
    print(f"Saved selection df → {path}  shape={sel.shape}  size={size_mb:.1f} MB")
    return sel

def cut_signature_path(sel_file):
    return os.path.splitext(os.path.abspath(sel_file))[0] + "_cuts.json"


def write_cut_signature(sel_file):
    """Record the cuts (nue_selection.cut_signature) the selection file was made with."""
    import json
    import nue_selection as _ns
    with open(cut_signature_path(sel_file), "w") as fh:
        json.dump(_ns.cut_signature(), fh, indent=1)


def check_cut_signature(sel_file, verbose=True):
    """The MC selection is read from sel_file but data / off-beam / dirt are selected live with the
    current nue_selection.py: both must use the same cuts. Raises if they differ."""
    import json
    import nue_selection as _ns
    p = cut_signature_path(sel_file)
    if not os.path.exists(p):
        if verbose:
            print(f"WARNING: {p} not found: cannot check that {os.path.basename(sel_file)} was made with "
                  f"the current cuts / thresholds (re-run nue_selection.ipynb to write it)")
        return None
    saved, now = json.load(open(p)), _ns.cut_signature()
    diff = [f"{k}: file {saved.get(k)} ≠ now {now[k]}" for k in ("FM", "cuts", "sideband_stage")
            if saved.get(k) != now[k]]
    st, nt = saved.get("thresholds", {}), now["thresholds"]
    diff += [f"{k}: file {st.get(k)} ≠ now {nt.get(k)}" for k in sorted(set(st) | set(nt))
             if st.get(k) != nt.get(k)]
    if diff:
        raise ValueError(f"{sel_file} was made with other cuts than nue_selection.py now applies "
                         f"to data:\n  " + "\n  ".join(diff)
                         + "\nRe-run nue_selection.ipynb (same FM), or restore those thresholds.")
    return True


def load_selection(path):
    return pd.read_hdf(path, key=_SEL_HDF_KEY)


_TRUE_SIG_HDF_KEY = "true_signal"

def true_signal_path(sel_file):
    """True-signal table written next to a selection file
    (nuecc_dfs/selected_nuecc_qual.df → nuecc_dfs/true_signal_nuecc.df)."""
    import os
    return os.path.join(os.path.dirname(os.path.abspath(sel_file)), "true_signal_nuecc.df")

def save_true_signal(path, table, pot_scale):
    """Save nue_selection.true_signal_table (one row per true signal ν: the
    efficiency / response denominator, incl. ν lost before preselection)."""
    import os
    t = table.copy()
    t["pot_scale"] = np.float32(pot_scale)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    t.to_hdf(path, key=_TRUE_SIG_HDF_KEY, mode="w", complevel=1, complib="blosc")
    print(f"Saved true-signal table → {path}  shape={t.shape}")
    return t

def load_true_signal(path, verbose=True):
    """Load the true-signal table; None (with a warning) if it does not exist."""
    import os
    if not os.path.exists(path):
        if verbose:
            print(f"WARNING: {path} not found — efficiency falls back to preselected "
                  "signal only (re-run nue_selection.ipynb)")
        return None
    return pd.read_hdf(path, key=_TRUE_SIG_HDF_KEY)


# ============================================================
# Purity / efficiency
# ============================================================

def calc_pur_eff(sel_mask, sig_mask, weights=None):
    sel_mask = np.asarray(sel_mask, dtype=bool)
    sig_mask = np.asarray(sig_mask, dtype=bool)
    w = np.ones(len(sel_mask)) if weights is None else np.asarray(weights)
    n_sel      = w[sel_mask].sum()
    n_true_pos = w[sel_mask & sig_mask].sum()
    n_sig      = w[sig_mask].sum()
    pur = float(n_true_pos / n_sel) if n_sel > 0 else np.nan
    eff = float(n_true_pos / n_sig) if n_sig > 0 else np.nan
    return pur, eff

def pur_eff_cut_flow(cut_flow_masks, sig_mask, weights=None):
    return zip(*[calc_pur_eff(m, sig_mask, weights) for m in cut_flow_masks])

def pur_eff_binned(values, bins, sel_mask, sig_mask, weights=None):
    values   = np.asarray(values, dtype=float)
    sel_mask = np.asarray(sel_mask, dtype=bool)
    sig_mask = np.asarray(sig_mask, dtype=bool)
    w        = np.ones(len(values)) if weights is None else np.asarray(weights)
    bins     = np.asarray(bins)
    centers  = 0.5 * (bins[:-1] + bins[1:])
    purs = np.full(len(centers), np.nan)
    effs = np.full(len(centers), np.nan)
    counts = np.zeros(len(centers))
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        in_bin     = (values >= lo) & (values < hi)
        counts[i]  = w[in_bin & sig_mask].sum()
        purs[i], effs[i] = calc_pur_eff(sel_mask & in_bin, sig_mask & in_bin, w)
    return centers, purs, effs, counts


# ============================================================
# Internal helpers used by nue_plotter (kept here for compat)
# ============================================================

def _get_interaction_var(evtdf, col_key, stage_idx, il):
    ri_df = reco_interactions(evtdf)._df
    if col_key not in ri_df.columns:
        for c in ri_df.columns:
            if isinstance(c, tuple) and all(k in c for k in col_key if k):
                col_key = c; break
    return ri_df[col_key].groupby(level=il).first().reindex(stage_idx).dropna()


def _get_leading_electron_var(evtdf, col_key, stage_idx, il):
    rp_df   = reco_particles(evtdf)._df
    ke_col  = ('ke','')  if ('ke','')  in rp_df.columns else 'ke'
    pid_col = ('pid','') if ('pid','') in rp_df.columns else 'pid'
    ele = rp_df[rp_df.index.droplevel(-1).isin(stage_idx) & (rp_df[pid_col] == PID_ELECTRON)]
    if ele.empty or col_key not in ele.columns:
        return pd.Series(dtype=float)
    lead_idx = ele[ke_col].groupby(level=il).idxmax().dropna()
    if lead_idx.empty: return pd.Series(dtype=float)
    lead_mi = pd.MultiIndex.from_tuples(lead_idx.values, names=ele.index.names)
    vals = ele.loc[lead_mi, col_key]; vals.index = lead_idx.index
    return vals


def _by_cat_generic(var_series, truth_cat_series, cat):
    mask   = (truth_cat_series == cat)
    common = var_series.index.intersection(mask.index)
    return var_series.loc[common][mask.loc[common]].dropna().values


# ============================================================
# Backward-compatible re-exports from nue_plotter
# ============================================================
# So existing code doing `from nue_helpers import plot_stacked_hist` still works.

try:
    from nue_plotter import (
        plot_stacked_hist,
        plot_unblinding_var,
        plot_differential_slices,
        plot_extra_selection_vars,
        plot_fracunc,
        plot_heatmap_custom,
        format_heatmap_value,
        plot_hist2d_frac_err,
        plot_leading_e_resolution,
        threshold_plots,
        threshold_plots_cumulative,
        plot_eff_pur_vs_bin,
        create_purity_efficiency_table,
        plot_matrix_binned,
        plot_pid_fraction_vs_ke,
        save_plot,
        LYNN_KE_BINS_GEV,
        LYNN_KE_BINS_MEV,
        LYNN_COS_BINS,
        SRC_LABEL,
        COLORS,
        _mat,
    )
except ImportError as _e:
    import warnings as _w
    _w.warn(
        f"nue_helpers: could not import from nue_plotter — "
        f"plotting functions will be unavailable. Error: {_e}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 10.  Systematic sources, per-knob universes, covariances
# ══════════════════════════════════════════════════════════════════════════════
import re as _re
import zlib as _zlib
from tqdm import tqdm as _tqdm_txt          # plain-text bars (no Jupyter widget errors)
 
FAM_MAP = {'flux': 'flux', 'genie': 'genie', 'other_xsec': 'extra_xsec', 'g4': 'g4'}
N_UNIV_SIGMA = 100          # universes generated for every ±1σ / morph knob
COV_BLOCKS = ['cov_ms_ms', 'cov_bs_bs', 'cov_ms_bs', 'cov_bs_ms']
 
 
def _src_entry(family, group, cols, label, dial_type='multisim'):
    return dict(family=family, group=group, cols=list(cols), kind='multisim',
                dial_type=dial_type, label=label)
 
 
def split_sources(aligned_src_cols, tag=''):
    """family → cols (from align_weights)  ⟶  {key: source} — one source per weight group."""
    out = {}
    for fam, cols in aligned_src_cols.items():
        for c in cols:
            g = c[0] if isinstance(c, tuple) else str(c)
            key = f"{fam}__{tag}{_re.sub(r'[^A-Za-z0-9]+', '_', str(g)).strip('_')}"
            label = f"{tag.rstrip('_')}: {g}" if tag else str(g)
            out.setdefault(key, _src_entry(fam, g, [], label))['cols'].append(c)
    return out
 
 
def knob_sources(wgt_full, tag='', skip_families=('g4',)):
    """One source per knob in a mcnu_full weight table (see classify_dials)."""
    out = {}
    for name, info in classify_dials(wgt_full).items():
        fam = FAM_MAP.get(info['family'], info['family'])
        if fam in skip_families:
            continue
        if info['type'] == 'multisim':
            cols = info['cols']
        elif info['type'] == 'sigma':
            cols = [c for c, s in zip(info['cols'], info['seconds']) if s == 'ps1']
        elif info['type'] == 'morph':
            cols = info['cols']
        else:
            print(f'  ⚠️ skipping {name}: dial type {info["type"]}')
            continue
        short = short_dial_name(name)
        out[f'{fam}__{tag}{short}'] = _src_entry(
            fam, name, cols, (f"{tag.rstrip('_')}: " if tag else '') + short, info['type'])
    return out
 
 
def knob_weights(wgt_full, src, n_univ=N_UNIV_SIGMA):
    """(N_events, n_univ) universe weights for one source.
    multisim     → the stored universes
    ±1σ / morph  → universe u: w_u = 1 + (w − 1)·z_u with z_u = ±1, exactly half of each sign
                   (random order, seeded by the knob name, so main MC, dirt and every variable get
                   identical throws). The histograms are linear in z, so the covariance about the
                   CV, (1/N) Σ_u (h_u − h_CV)(h_u − h_CV)ᵀ, is exactly Δ·Δᵀ with Δ = h(+1σ) − h_CV —
                   no throw noise (N(0,1) throws gave σ ± ~7 % per knob with 100 universes).
                   Morph knobs are treated as a symmetric ±1σ shift."""
    if src['dial_type'] == 'multisim':
        return wgt_full[src['cols']]
    w1 = wgt_full[src['cols'][0]].to_numpy(dtype=np.float32)
    if n_univ % 2:
        raise ValueError(f'knob_weights: n_univ must be even for balanced ±1σ throws, got {n_univ}')
    z = np.random.default_rng(_zlib.crc32(str(src['group']).encode())).permutation(
        np.repeat([1.0, -1.0], n_univ // 2))
    cols = pd.MultiIndex.from_tuples([(src['group'], f'univ_{u}') for u in range(n_univ)])
    return pd.DataFrame(1.0 + (w1[:, None] - 1.0) * z[None, :].astype(np.float32),
                        index=wgt_full.index, columns=cols)
 
 
def _fill_missing_weights(w, reco, bins, cls_masks):
    """Unmatched events (NaN weight) get the mean weight of matched events of the same
    class in the same bin (i.e. the same relative variation); 1 if the bin has none."""
    miss = ~np.isfinite(w)
    if not miss.any():
        return w
    out = w.copy()
    b = np.clip(np.digitize(reco, bins) - 1, 0, len(bins) - 2)
    nb = len(bins) - 1
    for m in cls_masks:
        ok = m & ~miss
        s = np.bincount(b[ok], weights=w[ok], minlength=nb)
        n = np.bincount(b[ok], minlength=nb)
        mean = np.where(n > 0, s / np.maximum(n, 1), 1.0)
        fill = m & miss
        out[fill] = mean[b[fill]]
    out[~np.isfinite(out)] = 1.0          # everything else (cosmics, no true ν) → weight 1
    return out
 
 
def build_univ_hists(sel_df, stage_col, wgt_aligned, univ_cols,
                     var_col, bins, ps, clip=10.0, fill_missing=True, xsec=None):
    """Signal / background universe histograms (n_univ, n_bins) at one selection stage.
    fill_missing=True: neutrino events without a weight row (weight file built from a
    different file list) take the bin-average variation of matched events of the same
    class (signal / ν background); cosmics (truth_cat 7) keep weight 1.
    xsec: (true_col, true_bins, ratio) from xsec_signal_ratio → also return the signal in
    'xsec' mode: each selected signal event is further multiplied by ratio[u, true bin] =
    φ_CV/φ_u, so that universe is R_u·φ_CV (only efficiency / migration vary; the signal
    cross section itself, i.e. what is measured, is not an uncertainty).
    Returns (sig, bkg), or (sig, bkg, sig_xsec) when xsec is given."""
    sel = sel_df[sel_df[stage_col]]
    nb, nu = len(bins) - 1, len(univ_cols)
    if sel.empty:
        return (np.zeros((nu, nb)),) * (2 if xsec is None else 3)
    tc   = sel['truth_cat'].values
    smk  = tc == 0
    bmk  = (tc >= 1) & (tc <= 7)          # every non-signal MC event (cosmics: weight 1)
    nubk = (tc >= 1) & (tc <= 6)          # neutrino backgrounds
    reco = sel[var_col].clip(bins[0], bins[-1] - 1e-8).values
 
    nwl = wgt_aligned.index.nlevels
    if sel.index.nlevels > nwl:
        sidx = sel.index.droplevel(list(range(nwl, sel.index.nlevels)))
    elif sel.index.nlevels == nwl:
        sidx = sel.index
    else:
        warnings.warn(f"build_univ_hists: sel has {sel.index.nlevels} index levels, "
                      f"weights have {nwl}")
        return (np.zeros((nu, nb)),) * (2 if xsec is None else 3)
 
    wgt_sub = wgt_aligned[univ_cols]
    if wgt_sub.index.duplicated().any():
        wgt_sub = wgt_sub[~wgt_sub.index.duplicated(keep='first')]
    wmat = wgt_sub.reindex(sidx).values.astype(np.float64)
    wmat = np.where(np.isfinite(wmat), np.clip(wmat, 0.0, clip), np.nan)
 
    tb = None
    if xsec is not None:
        true_col, true_bins, ratio = xsec
        assert ratio.shape[0] == nu, f'xsec ratio has {ratio.shape[0]} universes, weights {nu}'
        tv = sel[true_col].to_numpy(float)
        tb = np.clip(np.digitize(np.nan_to_num(tv, nan=true_bins[0]), true_bins) - 1, 0, len(true_bins) - 2)
        tok = np.isfinite(tv)
    su, bu, sx = np.zeros((nu, nb)), np.zeros((nu, nb)), np.zeros((nu, nb))
    for u in range(nu):
        w = wmat[:, u]
        w = _fill_missing_weights(w, reco, bins, [smk, nubk]) if fill_missing \
            else np.where(np.isfinite(w), w, 1.0)
        w = w * ps
        su[u], _ = np.histogram(reco[smk], bins=bins, weights=w[smk])
        bu[u], _ = np.histogram(reco[bmk], bins=bins, weights=w[bmk])
        if tb is not None:
            wx = w.copy()
            m = smk & tok
            wx[m] = wx[m] * ratio[u, tb[m]]
            sx[u], _ = np.histogram(reco[smk], bins=bins, weights=wx[smk])
    return (su, bu) if tb is None else (su, bu, sx)
 
 
def fill_univ_results(sources, wgt, sel_df, stage_col, var_cfgs, ps, target, desc='',
                      xsec_mode=None):
    """target[var][key] = {'sig','bkg'} universe histograms for every source.
    xsec_mode: dict(families, true_sig, true_wgt, true_var, true_bins) → sources whose
    family is in `families` also get 'sig_xsec', the signal in 'xsec' mode (see
    build_univ_hists). 'sig' stays the event-rate signal (data/MC plots); xsec_source_covs
    swaps in 'sig_xsec' for the cross-section covariances."""
    for vcfg in var_cfgs:
        target.setdefault(vcfg.name, {})
        for key, s in _tqdm_txt(sources.items(), desc=f'{desc}{vcfg.name}', leave=False):
            W = knob_weights(wgt, s)
            xs = None
            if xsec_mode is not None and s['family'] in xsec_mode['families']:
                tcol, tbins = xsec_mode['true_var'][vcfg.name], xsec_mode['true_bins'][vcfg.name]
                Wt = knob_weights(xsec_mode['true_wgt'], s)
                xs = (tcol, tbins, xsec_signal_ratio(xsec_mode['true_sig'], Wt, tcol, tbins))
            target[vcfg.name][key] = dict(zip(
                ('sig', 'bkg', 'sig_xsec'),
                build_univ_hists(sel_df, stage_col, W, list(W.columns),
                                 vcfg.name, vcfg.bins, ps, xsec=xs)))
    return target


def xsec_source_covs(cov_results, univ_results, cv_results):
    """Copy of cov_results (from build_source_covs) where every source with an 'xsec'-mode
    signal ('sig_xsec', see fill_univ_results) has its covariance recomputed with it.
    Background blocks are unchanged (rate mode). Used for the NPZ read by nue_xsec.ipynb."""
    out = {}
    for vn, by_src in cov_results.items():
        out[vn] = dict(by_src)
        cv = cv_results[vn]
        for src, ud in univ_results.get(vn, {}).items():
            if 'sig_xsec' in ud and src in by_src:
                out[vn][src] = compute_covs(ud['sig_xsec'], ud['bkg'], cv['sig_cv'], cv['bkg_cv'])
    return out


def xsec_signal_ratio(true_sig, true_wgt, true_col, true_bins, clip=10.0):
    """φ_CV / φ_u per universe and true bin, (n_univ, n_true_bins).
    φ = all true signal ν (efficiency denominator, incl. ν lost before preselection) in
    true_col bins, with weight 1 (CV) or the universe weight. Only ν that have a weight row
    enter both φ_CV and φ_u, so the ratio is the relative variation of the matched sample."""
    tv = true_sig[true_col].to_numpy(float)
    w = true_wgt.to_numpy(dtype=np.float64)
    ok = np.isfinite(tv) & np.isfinite(w).all(axis=1)
    if not ok.any():
        warnings.warn('xsec_signal_ratio: no true signal ν with weights → ratio = 1 (rate mode)')
        return np.ones((w.shape[1], len(true_bins) - 1))
    x = np.clip(tv[ok], true_bins[0], true_bins[-1] - 1e-8)
    cv, _ = np.histogram(x, bins=true_bins)
    out = np.ones((w.shape[1], len(true_bins) - 1))
    for u in range(w.shape[1]):
        h, _ = np.histogram(x, bins=true_bins, weights=np.clip(w[ok, u], 0.0, clip))
        out[u] = np.where(h > 0, cv / np.where(h > 0, h, 1.0), 1.0)
    return out
 
 
def has_mcnu_full(weights_file):
    with pd.HDFStore(weights_file, mode='r') as st:
        return any(_re.match(r'^/mcnu_full_\d+$', k) for k in st.keys())
 
 
def source_registry(*source_dicts):
    """→ (family, kind, label) dicts for every source, plus the flat sources."""
    fam, kind, label = {}, {}, {}
    for d in source_dicts:
        for k, v in d.items():
            fam[k] = v['family']
            kind[k] = v.get('kind', 'multisim')
            label[k] = v.get('label', str(v.get('group', k)))
    for k in ['mcstat', 'pot', 'ntargets', 'detsys']:
        fam[k], kind[k] = k, 'flat'
    fam['mcstat__dirt'], kind['mcstat__dirt'], label['mcstat__dirt'] = 'mcstat', 'multisim', 'dirt: MCstat'
    return fam, kind, label
 
 
def compute_covs(su, bu, s_cv, b_cv):
    from analysis_village.unfolding.covariance import (
        get_covariance_matrix_self, get_covariance_matrix)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return {
            'cov_ms_ms': get_covariance_matrix_self(su, s_cv),
            'cov_bs_bs': get_covariance_matrix_self(bu, b_cv),
            'cov_ms_bs': get_covariance_matrix(su, s_cv, bu, b_cv),
            'cov_bs_ms': get_covariance_matrix(bu, b_cv, su, s_cv),
        }
 
 
def build_source_covs(univ_results, lowE_univ_results, cv_results, lowE_cv,
                      combined_check=()):
    """One covariance per source. Dirt is background-only (signal blocks zero).
    Sources in combined_check go to a separate dict (cross-check, not in the total)."""
    cov, check = {}, {}
    for vn, cv in cv_results.items():
        cov[vn], check[vn] = {}, {}
        for src, ud in univ_results.get(vn, {}).items():
            c = compute_covs(ud['sig'], ud['bkg'], cv['sig_cv'], cv['bkg_cv'])
            (check if src in combined_check else cov)[vn][src] = c
        dirt_cv = lowE_cv[vn]
        for src, ud in lowE_univ_results.get(vn, {}).items():
            c = compute_covs(np.zeros_like(ud['bkg']), ud['bkg'],
                             np.zeros_like(dirt_cv), dirt_cv)
            key = src if src not in cov[vn] else f'{src}__dirt'   # e.g. 'mcstat' → 'mcstat__dirt'
            (check if src in combined_check else cov)[vn][key] = c
    return cov, check
 
 
def print_knob_crosscheck(cov_results, cov_check, cv_results, lowE_cv, src_family,
                          knob_main, knob_dirt):
    """Σ per-knob covariance vs the combined universe set of the same family."""
    _m = lambda b: b.get('cov', b) if isinstance(b, dict) else b
    print(f"{'var':<14s} {'combined set':<22s} {'Σ knobs':>9s} {'combined':>9s} {'ratio':>6s}")
    for vn, checks in cov_check.items():
        for ck, covs in checks.items():
            dirt = '__dirt_' in ck
            knobs = knob_dirt if dirt else knob_main
            bk, ref = ('cov_bs_bs', lowE_cv[vn]) if dirt else ('cov_ms_ms', cv_results[vn]['sig_cv'])
            fam = src_family[ck]
            ks = [k for k in knobs if knobs[k]['family'] == fam]
            if not ks:
                continue
            ksum = sum(_m(cov_results[vn][k][bk]) for k in ks)
            fk = np.sqrt(np.diag(ksum).clip(0).sum()) / ref.sum()
            fc = np.sqrt(np.diag(_m(covs[bk])).clip(0).sum()) / ref.sum()
            print(f"{vn:<14s} {ck:<22s} {fk*100:>8.2f}% {fc*100:>8.2f}% {fk/fc:>6.2f}")
 
 
def cosmic_covs(offbeam_reco, var_cfgs, n_ob_final, n_it_final,
                offbeam_scale, intime_scale, offbeam_scale_6e20, verbose=True):
    """Cosmic (off-beam) background covariance, background block only.
    cosmic__stat : Poisson statistics of the off-beam sample (diagonal)
    cosmic__norm : |OB − in-time MC| at the final selection (stat. fluctuation subtracted in
                   quadrature) as a fully correlated normalization of the off-beam prediction.
    Returns ({var: {'cosmic__stat': covs, 'cosmic__norm': covs}}, norm_frac)."""
    OB, IT = n_ob_final * offbeam_scale, n_it_final * intime_scale
    var_stat = n_ob_final * offbeam_scale**2 + n_it_final * intime_scale**2
    frac = np.sqrt(max((OB - IT)**2 - var_stat, 0.0)) / OB if OB > 0 else 0.0
    if verbose:
        print(f"Final selection (data POT): off-beam {OB:.2f} ({n_ob_final} raw)  "
              f"in-time MC {IT:.2f} ({n_it_final} raw)  OB/IT = {OB/IT if IT else np.nan:.2f}")
        print(f"cosmic normalization uncertainty = {frac*100:.1f}% of the off-beam prediction")
    out = {}
    for vcfg in var_cfgs:
        bins = vcfg.bins
        v = np.asarray(offbeam_reco.get(vcfg.name, []), dtype=float)
        v = v[~np.isnan(v)]
        raw, _ = np.histogram(v.clip(bins[0], bins[-1] - 1e-8), bins=bins)
        h = raw * offbeam_scale_6e20
        z = np.zeros((len(h), len(h)))
        out[vcfg.name] = {
            'cosmic__stat': {'cov_ms_ms': z, 'cov_bs_bs': np.diag(raw * offbeam_scale_6e20**2),
                             'cov_ms_bs': z, 'cov_bs_ms': z},
            'cosmic__norm': {'cov_ms_ms': z, 'cov_bs_bs': frac**2 * np.outer(h, h),
                             'cov_ms_bs': z, 'cov_bs_ms': z},
        }
    return out, frac
 
 
 
# ── Matching by run / subrun / event (the __ntuple numbering differs between files) ──
_RSE_CACHE = {}
 
def hdr_rse(path):
    """(__ntuple, entry) → run, subrun, evt from all hdr_* keys (cached per file)."""
    if path in _RSE_CACHE:
        return _RSE_CACHE[path]
    with pd.HDFStore(path, mode='r') as st:
        keys = sorted(k for k in st.keys() if _re.match(r'^/hdr_\d+$', k))
        if not keys:
            raise KeyError(f"{path} has no hdr_* keys — cannot match by run/subrun/event")
        h = pd.concat([st[k] for k in keys])
    ev = next(c for c in ['evt', 'event'] if c in h.columns)
    r = (h[['run', 'subrun', ev]].rename(columns={ev: 'evt'})
         .groupby(level=[0, 1]).first().astype(np.int64))
    _RSE_CACHE[path] = r
    return r
 
 
def _rse_keys(lvl0, lvl1, mct, rse):
    """DataFrame(run, subrun, evt, mct) for arrays of (level0, level1, mct); -1 where unknown."""
    r = rse.reindex(pd.MultiIndex.from_arrays([np.asarray(lvl0), np.asarray(lvl1)])).to_numpy()
    r = np.where(np.isnan(r.astype(float)), -1, r).astype(np.int64)
    return pd.DataFrame({'run': r[:, 0], 'subrun': r[:, 1], 'evt': r[:, 2],
                         'mct': np.asarray(mct, dtype=np.int64)})
 
 
def _evt_mct_inter(evtdf_file):
    """Per-interaction mct_index from all evt_* keys of an evtdf file.
    (Reads each key once; the mct_index column is found from the first key's columns —
    no start/stop reads, which break on fixed-format MultiIndex frames.)"""
    with pd.HDFStore(evtdf_file, mode='r') as store:
        keys = store.keys()
        if '/split' in keys:
            n = int(store['split']['n_split'].iloc[0])
            evt_keys = [f'/evt_{k}' for k in range(n)]
        else:
            evt_keys = sorted(k for k in keys if _re.match(r'^/evt_\d+$', k))
    mct_col, frames = None, []
    for ek in _tqdm_txt(evt_keys, desc='  reading mct_index', leave=False):
        with pd.HDFStore(evtdf_file, mode='r') as store:
            chunk = store[ek]
        if mct_col is None:
            cols = chunk.columns.tolist()
            mct_col = next((c for c in cols if 'mct_index' in str(c) and 'dlp_true' in str(c)),
                           next(c for c in cols if 'mct_index' in str(c)))
        chunk = chunk[[mct_col]]
        frames.append(chunk.groupby(level=chunk.index.names[:-1]).first())
        del chunk; gc.collect()
    out = pd.concat(frames)[mct_col]
    del frames; gc.collect()
    return out
 
 
def align_weights_rse(evtdf_file, weights_file, mcnu_df_in, src_cols_dict, verbose=True):
    """Like align_weights, but matches on (run, subrun, event, mct_index) via the hdr keys
    of both files, so it works when the two files were built from different file lists.
    Returns (wgt_aligned indexed like the evtdf interactions, aligned_src_cols)."""
    mct = _evt_mct_inter(evtdf_file)
    e_rse, w_rse = hdr_rse(evtdf_file), hdr_rse(weights_file)
    ek = _rse_keys(mct.index.get_level_values(0), mct.index.get_level_values(1),
                   mct.fillna(-1).values, e_rse)
    wi = mcnu_df_in.index
    wk = _rse_keys(wi.get_level_values(0), wi.get_level_values(1), wi.get_level_values(-1), w_rse)
    wk['_iloc'] = np.arange(len(wk), dtype=np.int64)
    wk = wk[wk['run'] >= 0]
    n_dup = wk.duplicated(['run', 'subrun', 'evt', 'mct']).sum()
    if n_dup:
        warnings.warn(f"align_weights_rse: {n_dup} duplicate (run,subrun,evt,mct) rows in weights — keeping first")
        wk = wk.drop_duplicates(['run', 'subrun', 'evt', 'mct'])
    m = ek.merge(wk, on=['run', 'subrun', 'evt', 'mct'], how='left')
    has = m['_iloc'].notna().values & (ek['mct'].values >= 0)
    row = np.where(has, m['_iloc'].fillna(0).values, 0).astype(np.int64)
    if verbose:
        print(f'  RSE matching: {has.sum():,}/{len(has):,} interactions matched '
              f'({has.mean():.1%}); with a true ν (mct≥0): '
              f'{has.sum():,}/{(ek["mct"].values >= 0).sum():,}')
    frames, aligned = [], {}
    for src, cols in src_cols_dict.items():
        aligned[src] = list(cols)
        if not cols:
            continue
        arr = mcnu_df_in[cols].values[row].astype(np.float32)
        arr[~has] = np.nan
        frames.append(pd.DataFrame(arr, columns=cols, index=mct.index))
        del arr; gc.collect()
    wgt = pd.concat(frames, axis=1)
    del frames; gc.collect()
    return wgt, aligned
 
 
def _true_sig_rse(df_file, true_sig):
    """(run, subrun, evt, mct) keys of the true-signal table (one row per signal ν)."""
    i = true_sig.index
    return _rse_keys(i.get_level_values(0), i.get_level_values(1),
                     true_sig['nu_id'].fillna(-1).to_numpy(), hdr_rse(df_file))


def align_true_signal_weights(df_file, weights_file, mcnu_df_in, src_cols_dict, true_sig, verbose=True):
    """Universe weights of the combined mcnu sets for every true signal ν (incl. ν lost
    before preselection), matched on (run, subrun, event, mct). NaN where unmatched.
    Needed for the 'xsec'-mode signal (efficiency denominator in each universe)."""
    tk = _true_sig_rse(df_file, true_sig)
    wi = mcnu_df_in.index
    wk = _rse_keys(wi.get_level_values(0), wi.get_level_values(1), wi.get_level_values(-1),
                   hdr_rse(weights_file))
    wk['_iloc'] = np.arange(len(wk), dtype=np.int64)
    wk = wk[wk['run'] >= 0].drop_duplicates(['run', 'subrun', 'evt', 'mct'])
    m = tk.merge(wk, on=['run', 'subrun', 'evt', 'mct'], how='left')
    has = m['_iloc'].notna().values & (tk['mct'].values >= 0)
    row = np.where(has, m['_iloc'].fillna(0).values, 0).astype(np.int64)
    if verbose:
        print(f'  true signal ν with weights: {has.sum():,}/{len(has):,} ({has.mean():.1%})')
    cols = [c for cc in src_cols_dict.values() for c in cc]
    arr = mcnu_df_in[cols].values[row].astype(np.float32)
    arr[~has] = np.nan
    return pd.DataFrame(arr, columns=cols, index=true_sig.index)


def load_mcnu_full_true_signal(weights_file, df_file, true_sig, verbose=True):
    """mcnu_full per-knob weights for every true signal ν (same matching as
    load_mcnu_full_selected). NaN where unmatched."""
    tk = _true_sig_rse(df_file, true_sig)
    tk['_pos'] = np.arange(len(tk), dtype=np.int64)
    look = tk[(tk['run'] >= 0) & (tk['mct'] >= 0)]
    with pd.HDFStore(weights_file, mode='r') as store:
        full_keys = sorted(k for k in store.keys() if _re.match(r'^/mcnu_full_\d+$', k))
        full_cols = store[full_keys[0]].head(1).columns.tolist()
    w_rse = hdr_rse(weights_file)
    result = np.full((len(tk), len(full_cols)), np.nan, dtype=np.float32)
    filled = np.zeros(len(tk), dtype=bool)
    for fk in _tqdm_txt(full_keys, desc='loading mcnu_full (true signal)', leave=False):
        with pd.HDFStore(weights_file, mode='r') as store:
            chunk = store[fk]
        ci = chunk.index
        ck = _rse_keys(ci.get_level_values(0), ci.get_level_values(1), ci.get_level_values(-1), w_rse)
        ck['_chunk_pos'] = np.arange(len(ck), dtype=np.int64)
        m = look.merge(ck[ck['run'] >= 0], on=['run', 'subrun', 'evt', 'mct'], how='inner')
        if len(m):
            m = m.drop_duplicates('_pos')
            m = m[~filled[m['_pos'].values]]
            result[m['_pos'].values] = chunk.values[m['_chunk_pos'].values].astype(np.float32)
            filled[m['_pos'].values] = True
        del chunk, ck, m; gc.collect()
    if verbose:
        print(f'  true signal ν with mcnu_full weights: {filled.sum():,}/{len(tk):,} ({filled.mean():.1%})')
    return pd.DataFrame(result, index=true_sig.index, columns=pd.MultiIndex.from_tuples(full_cols))


def load_mcnu_full_selected(weights_file, df_file, sel_topo, final_stage, verbose=True):
    """mcnu_full per-dial weights for final-selection events, matched on
    (run, subrun, event, mct_index). Unmatched rows are NaN (filled downstream)."""
    sel_idx = sel_topo.index[sel_topo[final_stage]]
    mct = _evt_mct_inter(df_file).reindex(sel_idx)
    e_rse, w_rse = hdr_rse(df_file), hdr_rse(weights_file)
    lk = _rse_keys(sel_idx.get_level_values(0), sel_idx.get_level_values(1),
                   mct.fillna(-1).values, e_rse)
    lk['_sel_pos'] = np.arange(len(lk), dtype=np.int64)
    look = lk[(lk['run'] >= 0) & (lk['mct'] >= 0)]
 
    with pd.HDFStore(weights_file, mode='r') as store:
        full_keys = sorted(k for k in store.keys() if _re.match(r'^/mcnu_full_\d+$', k))
        full_cols = store[full_keys[0]].head(1).columns.tolist()
 
    n_sel = len(sel_idx)
    result = np.full((n_sel, len(full_cols)), np.nan, dtype=np.float32)
    filled = np.zeros(n_sel, dtype=bool)
    n_dup = 0
    for fk in _tqdm_txt(full_keys, desc='loading mcnu_full', leave=False):
        with pd.HDFStore(weights_file, mode='r') as store:
            chunk = store[fk]
        ci = chunk.index
        ck = _rse_keys(ci.get_level_values(0), ci.get_level_values(1), ci.get_level_values(-1), w_rse)
        ck['_chunk_pos'] = np.arange(len(ck), dtype=np.int64)
        m = look.merge(ck[ck['run'] >= 0], on=['run', 'subrun', 'evt', 'mct'], how='inner')
        if len(m):
            m = m.drop_duplicates('_sel_pos')
            new = ~filled[m['_sel_pos'].values]
            n_dup += (~new).sum()
            m = m[new]
            result[m['_sel_pos'].values] = chunk.values[m['_chunk_pos'].values].astype(np.float32)
            filled[m['_sel_pos'].values] = True
        del chunk, ck, m; gc.collect()
 
    if verbose:
        tc = sel_topo.loc[sel_idx, 'truth_cat'].values
        nu = lk['mct'].values >= 0
        print(f"Final-selection events: {n_sel}   with a true ν (mct≥0): {nu.sum()}")
        print(f"Matched by run/subrun/event/mct: {filled.sum()} / {nu.sum()} ν events "
              f"({filled.sum()/max(nu.sum(),1):.1%})" + (f"   [{n_dup} duplicate matches ignored]" if n_dup else ''))
        um = nu & ~filled
        if um.any():
            vc = pd.Series(tc[um]).value_counts().sort_index()
            print("  unmatched ν events by truth_cat: " + ', '.join(f'{int(k)}:{v}' for k, v in vc.items())
                  + "  → truth_cat 0–6 get the bin-average variation of matched events, cosmics weight 1")
 
    wgt = pd.DataFrame(result, index=sel_idx, columns=pd.MultiIndex.from_tuples(full_cols))
    return wgt
 
 
# ══════════════════════════════════════════════════════════════════════════════
# 11.  Cosmic normalization (off-beam gates / in-time windows / on-beam spills)
#      and in-time CORSIKA sample loader
# ══════════════════════════════════════════════════════════════════════════════
def _all_hdr(path):
    with pd.HDFStore(path, mode='r') as st:
        keys = sorted(k for k in st.keys() if _re.match(r'^/hdr_\d+$', k))
        return pd.concat([st[k] for k in keys])
 
 
def nu_trigger_fraction(data_file, offbeam_file):
    """Fraction f of BNB gates whose trigger came from a neutrino, measured from the data set.
    A BNB gate triggers on a ν (prob. f) or, if not, on a cosmic at the off-beam rate R_off:
        R_on = f + (1 − f)·R_off   →   f = (R_on − R_off) / (1 − R_off)
    R_on  = triggered on-beam events / BNB gates (pot_0 rows with TOR860 > 0)
    R_off = triggered off-beam events / off-beam gates (Σ noffbeambnb, first_in_subrun rows)
    Binomial errors on both rates are propagated to f."""
    with pd.HDFStore(data_file, mode='r') as st:      # all pot_<k> splits (large samples have several)
        pot0 = pd.concat([st[k] for k in st.keys() if _re.match(r'^/pot_\d+$', k)])
    g_on = int((pot0['TOR860'] > 0).sum())
    on = _all_hdr(data_file)
    n_on = int(on[['run', 'subrun', 'evt']].drop_duplicates().shape[0])
    ob = _all_hdr(offbeam_file)
    g_off = int(ob.loc[ob['first_in_subrun'].astype(bool), 'noffbeambnb'].sum())
    n_off = int(ob[['run', 'subrun', 'evt']].drop_duplicates().shape[0])
    r_on, r_off = n_on / g_on, n_off / g_off
    e_on, e_off = np.sqrt(r_on * (1 - r_on) / g_on), np.sqrt(r_off * (1 - r_off) / g_off)
    f = (r_on - r_off) / (1 - r_off)
    df_don, df_doff = 1 / (1 - r_off), (r_on - 1) / (1 - r_off) ** 2
    return dict(f=f, f_err=float(np.hypot(df_don * e_on, df_doff * e_off)),
                r_on=r_on, r_off=r_off, n_trig_on=n_on, n_trig_off=n_off,
                gates_on=g_on, gates_off=g_off)


def livetime_scales(data_file, offbeam_file, intime_file,
                    duty_fraction='data', verbose=True):
    """Normalization of off-beam data and in-time MC to the on-beam (BNB+light) data:
        scale = (1 − f) × G_BNB / G_cosmic
    G_BNB    : BNB gates           = rows of pot_0 with TOR860 > 0
    G_cosmic : off-beam gates      = Σ noffbeambnb over first_in_subrun rows
               in-time MC windows  = Σ ngenevt over unique (run, subrun)
    f        : fraction of BNB gates whose trigger came from a neutrino. Data-driven
               (duty_fraction='data', default): a BNB gate triggers on a ν (prob. f) or, if not,
               on a cosmic with the off-beam trigger rate R_off, so R_on = f + (1 − f)·R_off →
                   f = (R_on − R_off) / (1 − R_off),
               R_on = triggered on-beam events / G_BNB, R_off = triggered off-beam events / G_off.
               A number fixes f instead (BEAM_DUTY_FRACTION = 0.0725 was the old fixed value).
    (in-time MC ↔ off-beam: intime_scale = offbeam_scale × gates / ngenevt)"""
    with pd.HDFStore(data_file, mode='r') as st:
        pot0 = pd.concat([st[k] for k in st.keys() if _re.match(r'^/pot_\d+$', k)])
    ft = nu_trigger_fraction(data_file, offbeam_file)
    n_spills, n_gates = ft['gates_on'], ft['gates_off']
    n_trig_on, n_trig_off = ft['n_trig_on'], ft['n_trig_off']
    r_on, r_off, f_data = ft['r_on'], ft['r_off'], ft['f']
    ob = _all_hdr(offbeam_file)
    it = _all_hdr(intime_file)
    n_gen = int(it.drop_duplicates(['run', 'subrun'])['ngenevt'].sum())
    f = f_data if duty_fraction == 'data' else float(duty_fraction)
    out = dict(onbeam_nspills=n_spills, offbeam_ngates=n_gates, intime_ngenevt=n_gen,
               onbeam_ntrig=n_trig_on, offbeam_ntrig=n_trig_off, trig_rate_on=r_on, trig_rate_off=r_off,
               f_data=f_data, f_fixed=BEAM_DUTY_FRACTION, f_used=f,
               offbeam_scale=(1 - f) * n_spills / n_gates,
               intime_scale=(1 - f) * n_spills / n_gen,
               n_offbeam_events=len(ob), n_intime_events=len(it))
    if verbose:
        print(f"On-beam BNB gates (pot_0, TOR860>0): {n_spills:,}  "
              f"({pot0['TOR860'].sum()/max(n_spills, 1):.2e} POT/spill)")
        print(f"Trigger rate per gate: on-beam {n_trig_on:,}/{n_spills:,} = {r_on:.4%}   "
              f"off-beam {n_trig_off:,}/{n_gates:,} = {r_off:.4%}")
        print(f"ν-triggered gate fraction f = (R_on − R_off)/(1 − R_off) = {f_data:.4f} (data)   "
              f"fixed value {BEAM_DUTY_FRACTION}   → using f = {f:.4f}")
        print(f"Off-beam gates (noffbeambnb):     {n_gates:,}  → offbeam_scale = {out['offbeam_scale']:.6f}"
              f"  ({(1 - f) / (1 - BEAM_DUTY_FRACTION):.4f} × the fixed-f value)")
        print(f"In-time generated (ngenevt):      {n_gen:,}  → intime_scale  = {out['intime_scale']:.6e}")
        print(f"Triggered fraction: off-beam {len(ob)/n_gates:.2%}   in-time {len(it)/n_gen:.2%}")
    return out
 
 
def load_intime_sample(intime_file, intime_scale, final_stage=None, verbose=True):
    """In-time CORSIKA MC: selection cut flow, reco at FV / topology / final, FV vertex."""
    import nue_selection as _nsel
    evtdf, _ = patch_vertex_cols(pd.read_hdf(intime_file, key='evt_0'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cf = _nsel.shower_qual_cuts(evtdf)
    il = list(range(evtdf.index.nlevels - 1))
    if verbose:
        print("In-time MC cut flow (data-scaled):")
        for stage, d in cf.items():
            n = len(d['inter_index'])
            print(f"  {stage:<25s}: {n:>8,}  →  {n * intime_scale:>8.2f}")
    fv_idx = cf['fiducial']['inter_index']
    ri = evtdf["rec"]["dlp"]
    vertex = {}
    for coord in ['x', 'y', 'z']:
        for cc in [('vertex', coord, ''), ('vertex', coord)]:
            if cc in ri.columns:
                vertex[coord] = ri[cc].groupby(level=il).first().reindex(fv_idx).dropna().values
                break
    out = dict(cut_flow=cf, il=il, vertex=vertex,
               reco_final=extract_reco(evtdf, cf[_final_stage(final_stage)]['inter_index'], il),
               reco_topo=extract_reco(evtdf, cf['single_electron']['inter_index'], il),
               reco_fv=extract_reco(evtdf, fv_idx, il))
    del evtdf; gc.collect()
    return out

# ══════════════════════════════════════════════════════════════════════════════
# OmniFold universe weights (nue_syst.ipynb §5.2 → Omnifold_SBND)
# ══════════════════════════════════════════════════════════════════════════════

# How each family's universes enter the OmniFold uncertainty (see Omnifold_SBND/README.md):
#   'sim'  : the universe reweights the SIMULATION, the nominal (pseudo-)data is unfolded with it
#            → response / efficiency uncertainty only (the measured cross section is not varied).
#            Same as the 'xsec' mode of the Wiener-SVD covariances for the cross-section model.
#   'data' : the universe reweights the (pseudo-)DATA, unfolded with the nominal simulation.
#            Used for the flux (σ = N / Φ_CV: a flux shift acts as an event-rate change, the
#            Wiener-SVD 'rate' convention) and for the data statistics.
OMNIFOLD_ROLE = {'genie': 'sim', 'extra_xsec': 'sim', 'g4': 'sim', 'mcstat': 'sim',
                 'flux': 'data', 'datastat': 'data'}


def export_omnifold_universe_weights(weights_file, df_file, true_sig, out_dir, n_poisson=100,
                                     seed=42, clip=10.0, verbose=True):
    """Per-event universe weights for every true signal ν (the OmniFold event list = the rows of
    true_sig, in order; selected or not), one .npy per source + universe_weights_manifest.json.

    multisim dials (flux knobs, G4)  → their stored universes
    ±1σ / morph dials (GENIE, extra) → 2 universes: w(+1σ) and the mirror 2 − w(+1σ)
                                       (the 100-universe ±1σ copies of nue_syst hold the same 2)
    mcstat   → Poisson(1) per event (simulation statistics, role 'sim')
    datastat → Poisson(1) per event (data statistics, role 'data')
    ν without a weight match (weight file made from another file list) get, per universe, the mean
    weight of the matched ν in the same true (cosθ, p) analysis bin (same relative variation, as
    _fill_missing_weights does for the selected events). Dials that do not change any signal ν
    (all weights 1, e.g. NC-only knobs) are not exported.
    Returns the manifest."""
    import json
    os.makedirs(out_dir, exist_ok=True)
    n = len(true_sig)
    # combined mcnu sets (G4 is only there) and the per-knob mcnu_full table
    mcnu_df, src_cols = load_and_classify_weights(weights_file, 'Main MC', verbose=False)
    main_w = align_true_signal_weights(df_file, weights_file, mcnu_df, src_cols, true_sig, verbose=verbose)
    del mcnu_df; gc.collect()
    full_w = load_mcnu_full_true_signal(weights_file, df_file, true_sig, verbose=verbose)
    knobs = knob_sources(full_w)
    main = split_sources(src_cols)
    # the combined Flux / GENIE (and extra-xsec, once per-knob dials exist) sets are cross-checks
    # in nue_syst; the per-knob dials replace them
    drop = {'flux', 'genie'} | ({'extra_xsec'} if any(v['family'] == 'extra_xsec' for v in knobs.values())
                                else set())
    sources = {**{k: (v, main_w) for k, v in main.items() if v['family'] not in drop},
               **{k: (v, full_w) for k, v in knobs.items()}}

    # true (cosθ, p) cell of every ν, for the unmatched-weight fill
    from nue_xsec_helpers import ANALYSIS_BINS as _AB
    _cb = np.clip(np.digitize(true_sig['true_costheta'].to_numpy(float), _AB['reco_costheta']) - 1,
                  0, len(_AB['reco_costheta']) - 2)
    _pb = np.clip(np.digitize(np.minimum(true_sig['true_p'].to_numpy(float), _AB['reco_ke'][-1] - 1e-6),
                              _AB['reco_ke']) - 1, 0, len(_AB['reco_ke']) - 2)
    cell = _cb * (len(_AB['reco_ke']) - 1) + _pb
    ncell = (len(_AB['reco_costheta']) - 1) * (len(_AB['reco_ke']) - 1)
    skipped = []

    def _fill(w):
        miss = ~np.isfinite(w).all(axis=1)
        if miss.any():
            ok = ~miss
            for u in range(w.shape[1]):
                sm = np.bincount(cell[ok], np.clip(w[ok, u], 0.0, clip), ncell)
                nn = np.bincount(cell[ok], minlength=ncell)
                w[miss, u] = np.where(nn > 0, sm / np.maximum(nn, 1), 1.0)[cell[miss]]
        return w, miss

    def _save(key, w, family, kind):
        w = np.array(w, dtype=np.float64)
        w, miss = _fill(w)
        w = np.clip(np.nan_to_num(w, nan=1.0), 0.0, clip).astype(np.float32)
        if kind != 'poisson' and np.allclose(w, 1.0, atol=1e-5):
            skipped.append(key)
            return
        fname = f'{key}_universe_weights.npy'
        np.save(os.path.join(out_dir, fname), w)
        fam = {'extra_xsec': 'genie'}.get(family, family)          # FAMILY_MERGE
        manifest[key] = dict(family=fam, kind=kind, role=OMNIFOLD_ROLE[family], n_univ=int(w.shape[1]),
                             file=fname, n_unmatched=int(miss.sum()))

    manifest = {}
    for key, (s, tab) in sources.items():
        if s['dial_type'] == 'multisim':
            _save(key, tab[s['cols']].to_numpy(dtype=np.float32), s['family'], 'multisim')
        else:                                        # ±1σ / morph: +1σ and its mirror
            w1 = tab[s['cols'][0]].to_numpy(dtype=np.float32)
            _save(key, np.stack([w1, 2.0 - w1], axis=1), s['family'], 'pm1sigma')
    from numpy.random import SeedSequence, Generator, PCG64
    for key, off in (('mcstat', 0), ('datastat', 1)):
        kids = SeedSequence([seed, off]).spawn(n_poisson)
        _save(key, np.stack([Generator(PCG64(k)).poisson(1.0, size=n) for k in kids], axis=1),
              key, 'poisson')
    # stale files of the old (selected-only, per-bin) export
    for f in os.listdir(out_dir):
        if f.endswith('_universe_weights.npy') and f[:-len('_universe_weights.npy')] not in manifest:
            os.remove(os.path.join(out_dir, f))
    with open(os.path.join(out_dir, 'universe_weights_manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=1)
    if verbose:
        from collections import Counter
        c = Counter((m['family'], m['kind'], m['role']) for m in manifest.values())
        print(f"Exported {len(manifest)} sources for {n:,} true signal ν → {out_dir}")
        for (fam, kind, role), k in sorted(c.items()):
            nu = sum(m['n_univ'] for m in manifest.values() if (m['family'], m['kind'], m['role']) == (fam, kind, role))
            print(f"  {fam:<9s} {kind:<9s} role={role:<5s} {k:3d} sources  {nu:5d} universes")
        um = max(m['n_unmatched'] for m in manifest.values())
        print(f"  ν without a weight match (bin-average weight): up to {um:,} ({um / n:.1%})")
        if skipped:
            print(f"  not exported, no effect on any signal ν: {', '.join(skipped)}")
    return manifest
