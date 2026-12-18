"""
Sample loading shared by nue_unblinding.ipynb and nue_syst.ipynb, and the cache between them.

    S = load_samples(pot_scale, sel_topo, ...)        # on-beam / off-beam / in-time / dirt (+ MC sideband)
    save_cache(S, SAMPLE_CACHE, meta)                  # nue_unblinding §1.4 (event frames are dropped)
    S = load_cache(SAMPLE_CACHE, meta)                 # nue_syst §1.2 — None if missing or stale

Every key of S is the notebook variable it is unpacked into (OFFBEAM_RECO, lowE_sel, ...).
The reco dicts in S already have the KE/p overflow applied (values above KE_MAX → last bin).
"""
import gc
import io
import os
import pickle
import time
import contextlib

import numpy as np
import pandas as pd

import nue_helpers as nh
import nue_selection as nue_sel

CACHE_VERSION = 2   # 2: dirt-event cosmics kept (nue_helpers.load_lowE_sample)
OVF_COLS = ('reco_ke', 'reco_p', 'true_ke', 'true_p')

# reco dicts {'reco_ke', 'reco_costheta', 'reco_p'} that get the overflow
RECO_DICT_KEYS = ('DATA_RECO', 'DATA_RECO_TOPO', 'DATA_SB_RECO',
                  'OFFBEAM_RECO', 'OFFBEAM_RECO_TOPO', 'OFFBEAM_RECO_FV', 'OFFBEAM_SB_RECO',
                  'INTIME_RECO_FINAL', 'INTIME_RECO_TOPO', 'INTIME_RECO_FV',
                  'LOWE_RECO_FINAL', 'LOWE_RECO_TOPO', 'LOWE_SB_RECO')
# large objects that are never cached (nue_syst does not need them)
EVENT_FRAME_KEYS = ('data_evtdf_patched', 'mc_evtdf_ub')


# ══════════════════════════════════════════════════════════════════════════════
# Overflow
# ══════════════════════════════════════════════════════════════════════════════
def apply_overflow(d, ke_max):
    """Clip KE/p entries of a reco dict in place (NaN untouched)."""
    if not isinstance(d, dict):
        return
    for c in OVF_COLS:
        if c in d and d[c] is not None:
            d[c] = np.minimum(np.asarray(d[c], dtype=float), ke_max - 1e-6)


def clip_overflow_frame(df, ke_max):
    """Same overflow on the KE/p columns of a selection frame (sel_topo, lowE_sel), in place."""
    for c in OVF_COLS:
        if c in df.columns:
            df[c] = df[c].clip(upper=ke_max - 1e-6)


def _slim_cut_flow(cf):
    """Keep only 'inter_index' per stage (particle_mask is a per-particle Series of the event frame)."""
    return {k: {'inter_index': v['inter_index']} for k, v in cf.items()}


# ══════════════════════════════════════════════════════════════════════════════
# Photon-sideband tables
# ══════════════════════════════════════════════════════════════════════════════
def sideband_table(frame, ke_max, truth_cat=None):
    """Leading-shower table of the photon sideband in the layout of a selection frame:
    columns reco_ke / reco_costheta / reco_p (leading e/γ shower, KE/p overflow → last bin), truth_cat and the
    stage column 'sel_sideband' (= in_sb). Every row of `frame` is kept (N-1 rows have
    sel_sideband False). truth_cat: Series indexed like the interactions (missing → 7 = cosmic)."""
    tc = frame['truth_cat'] if 'truth_cat' in frame else truth_cat.reindex(frame.index)
    extra = {'reco_p': frame['p'].clip(upper=ke_max - 1e-6)} if 'p' in frame else {}   # → 2D index
    return pd.DataFrame({'reco_ke': frame['ke'].clip(upper=ke_max - 1e-6),
                         'reco_costheta': frame['costheta'], **extra,
                         'truth_cat': tc.fillna(nh.TRUTH_CAT_COSMIC).astype(int),
                         'sel_sideband': frame['in_sb'].astype(bool)}, index=frame.index)


def mc_sideband_frame(mc_evtdf, sel_topo, final_stage):
    """(MC_SB_IDX, MC_SB_FRAME) of the main MC from its event frame; truth_cat from sel_topo."""
    fv_idx = sel_topo.index[sel_topo['sel_fiducial']]
    fin_idx = sel_topo.index[sel_topo[final_stage]]
    idx, _, frame = nh.build_sideband_idx_and_reco(mc_evtdf, fv_idx, fin_idx)
    frame['truth_cat'] = sel_topo['truth_cat'].reindex(frame.index).fillna(nh.TRUTH_CAT_COSMIC).astype(int)
    return idx, frame


# ══════════════════════════════════════════════════════════════════════════════
# Loader
# ══════════════════════════════════════════════════════════════════════════════
def load_samples(pot_scale, sel_topo, *, data_file, offbeam_file, intime_file, lowe_file, df_file,
                 target_pot, final_stage, ke_max,
                 show_sr_data=True, keep_event_frames=False, verbose=True):
    """On-beam data, off-beam data, in-time CORSIKA, lowE dirt and the photon-sideband tables.

    pot_scale         : main-MC scale to target_pot (load_sel_topo)
    sel_topo          : main-MC selection frame (truth_cat, sel_fiducial, final stage)
    show_sr_data      : False → the on-beam cut flow printout is suppressed (blind stages)
    keep_event_frames : True → also return the on-beam and main-MC event frames
                        (data_evtdf_patched, mc_evtdf_ub) for the per-particle plots
    The main-MC event frame is always read once to build MC_SB_FRAME; without keep_event_frames
    it is freed right after."""
    from mem_optimizer import load_evtdf_slim
    final_cut = final_stage.replace('sel_', '')
    S, t0 = {}, time.time()

    # ── On-beam data ─────────────────────────────────────────────────────────
    with (contextlib.nullcontext() if show_sr_data else contextlib.redirect_stdout(io.StringIO())):
        data = nh.load_onbeam_data(data_file, target_pot, pot_scale, final_stage=final_cut)
    S.update(data_total_pot=data['total_pot'], pot_scale_to_data=data['pot_scale_to_data'],
             data_cut_flow=_slim_cut_flow(data['cut_flow']),
             DATA_RECO=data['reco_final'], DATA_RECO_TOPO=data['reco_topo'])
    data_evtdf = data.pop('evtdf')
    del data

    # ── Off-beam data (scale replaced by livetime_scales below) ──────────────
    ob = nh.load_offbeam_data(offbeam_file, data_file, final_stage=final_cut, verbose=verbose)
    S.update(OFFBEAM_RECO=ob['reco_final'], OFFBEAM_RECO_TOPO=ob['reco_topo'], OFFBEAM_RECO_FV=ob['reco_fv'],
             OFFBEAM_VERTEX=ob['vertex'], OFFBEAM_FLASH_PE=ob['flash_pe'],
             OFFBEAM_FLASH_RATIO=ob.get('flash_ratio', {}), OFFBEAM_MULT=ob['mult'],
             OFFBEAM_SHOWER_VARS=ob['shower_vars'], OFFBEAM_SB_IDX=ob['sb_idx'],
             OFFBEAM_SB_RECO=ob['sb_reco'], OFFBEAM_SB_FRAME=ob['sb_frame'],
             OFFBEAM_CUT_FLOW=_slim_cut_flow(ob['cut_flow']))
    del ob

    # ── Livetime normalization + in-time CORSIKA MC ──────────────────────────
    lt = nh.livetime_scales(data_file, offbeam_file, intime_file, verbose=verbose)
    S.update(onbeam_nspills=lt['onbeam_nspills'], offbeam_ngates=lt['offbeam_ngates'],
             intime_ngenevt=lt['intime_ngenevt'], offbeam_scale=lt['offbeam_scale'],
             intime_scale=lt['intime_scale'], F_NU=lt['f_used'])
    if verbose:
        print(f"cosmic scales use f = {S['F_NU']:.4f}:  offbeam_scale = {S['offbeam_scale']:.6f}   "
              f"intime_scale = {S['intime_scale']:.6f}")
    it = nh.load_intime_sample(intime_file, S['intime_scale'], final_stage=final_cut, verbose=verbose)
    S.update(intime_cf=_slim_cut_flow(it['cut_flow']), INTIME_RECO_FINAL=it['reco_final'],
             INTIME_RECO_TOPO=it['reco_topo'], INTIME_RECO_FV=it['reco_fv'], INTIME_VERTEX=it['vertex'])
    del it

    # ── LowE dirt ────────────────────────────────────────────────────────────
    lowE = nh.load_lowE_sample(lowe_file, target_pot, S['data_total_pot'], final_stage=final_cut,
                               verbose=verbose)
    lowE = nh.extract_lowE_extras(lowE, extract_reco_fn=nh.extract_reco, final_stage=final_cut)
    S.update(lowE_sel=lowE['sel'], lowE_pot_scale=lowE['pot_scale'],
             lowE_pot_scale_to_data=lowE['pot_scale_to_data'],
             lowE_cut_flow=_slim_cut_flow(lowE['cut_flow']),
             LOWE_RECO_FINAL=lowE['reco_final'], LOWE_RECO_TOPO=lowE['reco_topo'],
             LOWE_VERTEX=lowE['vertex'], LOWE_MULT=lowE['mult'], LOWE_SHOWER_VARS=lowE['shower_vars'],
             LOWE_SB_IDX=lowE['sb_idx'], LOWE_SB_RECO=lowE['sb_reco'])
    lowE['sb_frame']['truth_cat'] = (lowE['sel']['truth_cat'].reindex(lowE['sb_frame'].index)
                                     .fillna(nh.TRUTH_CAT_COSMIC).astype(int))
    S['LOWE_SB_FRAME'] = lowE['sb_frame']
    del lowE; gc.collect()

    # ── Photon sideband of the main MC and of the on-beam data ───────────────
    mc_evtdf = load_evtdf_slim(df_file, key=None, mode='reco_min_true')
    S['MC_SB_IDX'], S['MC_SB_FRAME'] = mc_sideband_frame(mc_evtdf, sel_topo, final_stage)
    data_fv = S['data_cut_flow']['fiducial']['inter_index']
    data_fin = S['data_cut_flow'][final_cut]['inter_index']
    S['DATA_SB_IDX'], S['DATA_SB_RECO'], S['DATA_SB_FRAME'] = nh.build_sideband_idx_and_reco(
        data_evtdf, data_fv, data_fin)

    if keep_event_frames:
        S['data_evtdf_patched'], S['mc_evtdf_ub'] = data_evtdf, mc_evtdf
    else:
        del data_evtdf, mc_evtdf
    gc.collect()

    for k in RECO_DICT_KEYS:
        apply_overflow(S[k], ke_max)
    if verbose:
        print(f'Samples loaded in {time.time() - t0:.0f} s; overflow applied: KE/p > {ke_max:g} MeV → last bin')
    return S


# ══════════════════════════════════════════════════════════════════════════════
# Cache  (nue_unblinding → nue_syst)
# ══════════════════════════════════════════════════════════════════════════════
def cache_meta(input_files, **settings):
    """What the cached samples depend on: input files (path, size, mtime), the selection code and
    the settings that change the samples (final stage, KE_MAX, ...)."""
    files = {}
    for k, p in {**input_files, 'nue_selection.py': nue_sel.__file__}.items():
        st = os.stat(p)
        files[k] = (os.path.abspath(p), st.st_size, int(st.st_mtime))
    return dict(version=CACHE_VERSION, files=files, settings=settings)


def save_cache(S, path, meta):
    out = {k: v for k, v in S.items() if k not in EVENT_FRAME_KEYS}
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(dict(meta=meta, samples=out), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    print(f'Sample cache → {path}  ({os.path.getsize(path) / 1e6:.0f} MB, {len(out)} objects)')


def load_cache(path, meta):
    """Cached samples, or None (with the reason) when the file is missing or was built from other
    inputs / settings."""
    if not os.path.exists(path):
        print(f'No sample cache at {path}')
        return None
    with open(path, 'rb') as f:
        c = pickle.load(f)
    old = c.get('meta', {})
    diff = [k for k in ('version', 'settings') if old.get(k) != meta.get(k)]
    diff += [f for f in meta['files'] if old.get('files', {}).get(f) != meta['files'][f]]
    if diff:
        print(f'Sample cache {path} is stale (changed: {", ".join(diff)}) → rebuilding')
        return None
    age = (time.time() - os.path.getmtime(path)) / 3600
    print(f'Sample cache {path}: {len(c["samples"])} objects, written {age:.1f} h ago by nue_unblinding.ipynb')
    return c['samples']
