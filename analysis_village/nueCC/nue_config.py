"""
Shared configuration of nue_unblinding.ipynb and nue_syst.ipynb:
paths, plot routing, the analysis binning (single source of truth) and the data-access stage.

    from nue_config import *
    SHOW_SR_DATA = setup_data_stage('dev')      # registers the %%sr_data cell magic

Both notebooks must see the same binning: nue_syst.ipynb writes the covariances in these bins and
nue_unblinding.ipynb reads them back (bands, CCBC); nue_ccbc.load_joint checks the saved bins.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

import nue_selection as nue_sel
import nue_xsec_helpers as xh

# ══════════════════════════════════════════════════════════════════════════════
# Paths
# ══════════════════════════════════════════════════════════════════════════════
# No-FM test (nue_selection.FM = 0): inputs are read from PROD_NOFM, and every input df, output dir
# and plot dir below gets the suffix RUN_TAG = '_nofm', so the nominal results are never overwritten.
# nue_selection / nue_xsec / nue_analysis notebooks take their paths from here as well.
RUN_TAG = nue_sel.RUN_TAG
_FILES_ROOT = f'./files{RUN_TAG}'      # no-FM test: every output df / syst / cov / csv dir under ./files_nofm/
def _tag(path):
    """No-FM test: output dir './dir' → './files_nofm/dir'; file 'x/mc.df' → 'x/mc_nofm.df'.
    No change in the nominal run."""
    if not RUN_TAG or path is None:
        return path
    root, ext = os.path.splitext(path)
    if not ext:                                         # a directory
        return f'{_FILES_ROOT}/{os.path.basename(os.path.normpath(path))}'
    return f'{root}{RUN_TAG}{ext}'
if RUN_TAG:
    print(f"[nue_config] NO-FLASH-MATCH test: inputs/outputs use the '{RUN_TAG}' files and directories")

DF_OUT_DIR = _tag('./nuecc_dfs')
SYST_DIR   = _tag('./saved_syst')
TARGET_POT = 6.6e20
TITLE      = r'SBND $\nu_e$ CC Inclusive'
POT_LABEL  = r'$6.6\times10^{20}$ POT'
FINAL_STAGE = f"sel_{nue_sel.CUT_NAMES_MORE[-1]}"
FINAL_CUT   = FINAL_STAGE.replace('sel_', '')

PROD_NOM  = '/exp/sbnd/data/users/castalyf/nue_sel/production_files/gen1_v2611'
PROD_NOFM = '/exp/sbnd/data/users/castalyf/nue_sel/production_files/gen1_nofm'    # all *_nofm dfs (FM = 0)
PROD      = PROD_NOFM if RUN_TAG else PROD_NOM
PROD_SYST = '/exp/sbnd/data/users/castalyf/nue_sel/production_files/gen1_v2610'   # weights not reprocessed: matched to the MC by (run, subrun, evt)
SEL_FILE          = f'{DF_OUT_DIR}/selected_nuecc_qual.df'
DF_FILE           = _tag(f'{PROD}/mc1e20_nueCC.df')
LOWE_FILE         = _tag(f'{PROD}/mc1e20_lowE.df')
INTIME_FILE       = _tag(f'{PROD}/intime_cosmic.df')
# ── On-beam (BNB+light) and off-beam (light) data samples ────────────────────────────────────────
# Every sample is one df made with makedf/nueCC_data.py from Gen1 SPINE flat CAFs (same reco as the MC).
# DATA_USE picks the samples that enter the analysis: one sample → its df is read directly; several →
# makedf/combine_data_dfs.py merges them into ONE df (DATA_FILE) with the same keys plus a per-event
# 'sample' tag (sample_0) and a per-sample POT/gate table (samples_0), so nothing downstream changes.
# Run 1 ≈ 2.5e20 POT (M. Carrigan DAP; L. Tung DAP quotes 3e20).  None = df not produced yet.
DATA_SAMPLES = {
    'fixed_dev':   _tag(f'{PROD}/data_dev.df'),               # 4.48e18 POT — open fixed dev sample
    'rolling_dev': None,                                # ~1.4e18 POT (M. Carrigan DAP) — open rolling dev sample
    'sb_3e19':     None,                                # sideband stage request (3e19 POT, DAP stage 2)
    'run1_7p5e19': None,                                # partial signal-region request (7.5e19 POT, DAP)
    'run1_rest':   None,                                # remaining Run 1 (to ≈ 2.5e20 POT)
}
OFFBEAM_SAMPLES = {
    'fixed_dev':   _tag(f'{PROD}/data_offbeamlight.df'),      # off-beam light used with the fixed dev sample
    'rolling_dev': None,                                # rolling-dev off-beam light (same run period)
    'sb_3e19':     None,
    'run1_7p5e19': None,
    'run1_rest':   None,
}
# Candidate input lists for the rolling dev sample (cafpyana/data/sample_lists/sbnd/prod_2025B). Check that
# the files carry the SPINE (rec.dlp) branches of the Gen1 production before using them:
ROLLING_DEV_LISTS = {
    'onbeam':  'v10_10_03_02/data_MCP2025B_FullRun1_RollingDev_DNN_bnblight_v10_10_03_02_flatcaf_sbnd.txt',
    'offbeam': 'v10_10_03_02/data_MCP2025B_FullRun1_RollingDev_offbeamlight_v10_10_03_02_flatcaf_sbnd.txt',
}
DATA_USE    = ['fixed_dev']                          # e.g. ['fixed_dev', 'rolling_dev']
OFFBEAM_USE = ['fixed_dev']                          # off-beam samples matching the on-beam period


def _pick(reg, use, kind):
    miss = [n for n in use if not reg.get(n)]
    if miss:
        raise FileNotFoundError(f'{kind} sample(s) {miss} have no df yet: produce them with '
                                f'makedf/nueCC_data.py and set the path in nue_config.{kind}')
    if len(use) == 1:
        return reg[use[0]]
    return _tag(f"{PROD}/{'data' if kind == 'DATA_SAMPLES' else 'data_offbeamlight'}_combined_{'+'.join(use)}.df")


DATA_FILE    = _pick(DATA_SAMPLES, DATA_USE, 'DATA_SAMPLES')
OFFBEAM_FILE = _pick(OFFBEAM_SAMPLES, OFFBEAM_USE, 'OFFBEAM_SAMPLES')
for _f, _cmd in [(DATA_FILE, 'onbeam'), (OFFBEAM_FILE, 'offbeam')]:
    if '_combined_' in _f and not os.path.exists(_f):
        print(f'[nue_config] {_f} not built yet → python makedf/combine_data_dfs.py --from-config {_cmd}')
WEIGHTS_FILE      = f'{PROD_SYST}/mc1e20_nueCC_syst_2610.df'
WEIGHTS_FILE_lowE = f'{PROD_SYST}/mc1e20_lowE_syst_2610.df'
if RUN_TAG:     # weights exist only for preselected ν → the no-FM preselection needs its own files
    WEIGHTS_FILE      = f'{PROD}/mc1e20_nueCC{RUN_TAG}_syst.df'     # name written by makedf/merge_v2.py
    WEIGHTS_FILE_lowE = f'{PROD}/mc1e20_lowE{RUN_TAG}_syst.df'

# ── Input paths set in the notebook's first cell (PATHS dict → env NUECC_PATHS, set before this
#    import) take precedence over the defaults above. Keys: DF_FILE, LOWE_FILE, INTIME_FILE,
#    DATA_FILE, OFFBEAM_FILE, WEIGHTS_FILE, WEIGHTS_FILE_lowE (any subset).
INPUT_KEYS = ('DF_FILE', 'LOWE_FILE', 'INTIME_FILE', 'DATA_FILE', 'OFFBEAM_FILE',
              'WEIGHTS_FILE', 'WEIGHTS_FILE_lowE')
if os.environ.get('NUECC_PATHS'):
    import json as _json
    _over = _json.loads(os.environ['NUECC_PATHS'])
    _bad = set(_over) - set(INPUT_KEYS)
    if _bad:
        raise KeyError(f'[nue_config] unknown PATHS key(s) {sorted(_bad)}; allowed: {INPUT_KEYS}')
    globals().update({k: v for k, v in _over.items() if v})
_missing = [f for f in (DF_FILE, LOWE_FILE, INTIME_FILE, DATA_FILE, OFFBEAM_FILE,
                        WEIGHTS_FILE, WEIGHTS_FILE_lowE) if not os.path.exists(f)]
if _missing:
    print('[nue_config] input file(s) not found (cells reading them will fail):\n  '
          + '\n  '.join(_missing))

# Loaded samples (no event frames) written by nue_unblinding.ipynb §1.4, read by nue_syst.ipynb §1.2
SAMPLE_CACHE = f'{DF_OUT_DIR}/unblinding_samples.pkl'
INPUT_FILES = dict(SEL_FILE=SEL_FILE, DF_FILE=DF_FILE, LOWE_FILE=LOWE_FILE, INTIME_FILE=INTIME_FILE,
                   DATA_FILE=DATA_FILE, OFFBEAM_FILE=OFFBEAM_FILE)     # sample-cache key (no weights)
print(f"[nue_config] FM = {nue_sel.FM}: inputs\n"
      + '\n'.join(f'  {k:<18s}{v}' for k, v in {**INPUT_FILES, 'WEIGHTS_FILE': WEIGHTS_FILE,
                                                 'WEIGHTS_FILE_lowE': WEIGHTS_FILE_lowE}.items())
      + f"\n  outputs → {DF_OUT_DIR}, {SYST_DIR}, plots under {('./plots' + RUN_TAG) if RUN_TAG else '.'}/")
if RUN_TAG and os.path.isdir(f'./nuecc_dfs{RUN_TAG}'):
    print(f'[nue_config] old ./nuecc_dfs{RUN_TAG}/ still exists: outputs now go to {DF_OUT_DIR}/')

# ══════════════════════════════════════════════════════════════════════════════
# Plot output directories
# ══════════════════════════════════════════════════════════════════════════════
_PLOT_ROOT = '.' if not RUN_TAG else f'./plots{RUN_TAG}'     # no-FM test: all plots under ./plots_nofm/
PLOT_DIRS = {
    'unblinding': f'{_PLOT_ROOT}/plots_unblinding',   # KE / cosθ / p data-MC (topology, final, designed, 2D slices)
    'sideband':   f'{_PLOT_ROOT}/plots_sideband',     # everything in the photon-enriched sideband (incl. the CCBC)
    'var':        f'{_PLOT_ROOT}/plots_var',          # selection variables: vertex, multiplicity, shower quality
    'syst':       f'{_PLOT_ROOT}/plots_syst',         # all nue_syst.ipynb plots (frac. unc., dials, cosmic, response)
    'detsys':     f'{_PLOT_ROOT}/plots_syst/detsys',  # detector systematics (filled by detvar/build_detsys_covariances.py)
}
# nue_plotter functions pass their own subdir names → route them to the dirs above
PLOT_ROUTE = {**{k: k for k in PLOT_DIRS},
              '': 'unblinding', 'designed_binning': 'unblinding',
              'extra_selection_vars': 'var',
              'unc': 'syst', 'fracunc': 'syst', 'source_breakdown': 'syst', 'cosmic_check': 'syst'}
for _d in [SYST_DIR, DF_OUT_DIR, *PLOT_DIRS.values()]:
    os.makedirs(_d, exist_ok=True)


def savefig(fig, name, sub=''):
    """Save to the routed plot directory, show inline, close."""
    if sub not in PLOT_ROUTE:
        print(f'  [savefig] unknown subdir {sub!r} → plots_unblinding')
    d = PLOT_DIRS[PLOT_ROUTE.get(sub, 'unblinding')]
    from nue_helpers import stamp_internal_label
    stamp_internal_label(fig)      # no-op if the plot already placed it, or if the label is switched off
    fig.savefig(os.path.join(d, f'{name}.png'), dpi=150, bbox_inches='tight')
    try:
        from IPython.display import display
        display(fig)
    except ImportError:
        pass
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Data-access stage (Lynn's DAP)
#   'dev'      : open dev sample — every data/MC plot
#   'sideband' : photon-sideband unblinding — data only in the photon sideband BEFORE the topology cut
#                (nue_selection.photon_sideband_mask): N-1 plots, leading-shower KE / cosθ and the CCBC
#                constraint itself; every cell starting with %%sr_data (pre-selection, flash matching,
#                multiplicity, electron variables, signal region) is skipped
#   'signal'   : signal-region unblinding — everything
# ══════════════════════════════════════════════════════════════════════════════
DATA_STAGES = ('dev', 'sideband', 'signal')


def setup_data_stage(stage):
    """Register the %%sr_data cell magic for this stage; returns SHOW_SR_DATA."""
    if stage not in DATA_STAGES:
        raise ValueError(f'DATA_STAGE must be one of {DATA_STAGES}, got {stage!r}')
    show = stage in ('dev', 'signal')
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except ImportError:
        ip = None
    if ip is not None:
        def sr_data(line, cell):
            """Run the cell only when pre-selection / electron / signal-region data may be shown."""
            if show:
                ip.run_cell(cell)
            else:
                print(f'[DATA_STAGE={stage!r}] cell skipped: pre-selection / signal-region data stay blind')
        ip.register_magic_function(sr_data, magic_kind='cell', magic_name='sr_data')
    return show


# ══════════════════════════════════════════════════════════════════════════════
# Binning (single source of truth)
# ══════════════════════════════════════════════════════════════════════════════
KE_MIN, KE_MAX = 500.0, 3000.0     # [MeV]; everything above KE_MAX goes in the last bin

ANALYSIS_BINS = {
    'reco_ke':       np.array([500, 700, 950, 1250, 1600, 2250, 3000], dtype=float),  # test bins, by sensible shape
    'reco_costheta': np.array([-1.0, 0.5, 0.75, 0.85, 0.925, 1.0], dtype=float),
}
ANALYSIS_WIDTHS = {
    'reco_ke':       np.array([4, 5, 6, 7, 13, 15], dtype=float),
    'reco_costheta': np.array([6, 6, 4, 3, 2], dtype=float),
}

KE_BINS_TEST,   COS_BINS_TEST   = ANALYSIS_BINS['reco_ke'],   ANALYSIS_BINS['reco_costheta']
KE_WIDTHS_TEST, COS_WIDTHS_TEST = ANALYSIS_WIDTHS['reco_ke'], ANALYSIS_WIDTHS['reco_costheta']
assert len(KE_WIDTHS_TEST) == len(KE_BINS_TEST) - 1
assert len(COS_WIDTHS_TEST) == len(COS_BINS_TEST) - 1

# Display x-edges: cumulative widths (exactly what plot_handscan_binning draws)
DISP_EDGES = {v: np.concatenate([[0.0], np.cumsum(w)]) for v, w in ANALYSIS_WIDTHS.items()}


def edge_labels(var):
    return [f'{int(e)}' if e == int(e) else f'{e:.2f}' for e in ANALYSIS_BINS[var]]


def set_designed_xticks(ax, var):
    """Tick at every display edge, labelled with the real edge (handscan style)."""
    ax.set_xticks(DISP_EDGES[var])
    ax.set_xticklabels(edge_labels(var), fontsize=9)
    ax.set_xlim(DISP_EDGES[var][0], DISP_EDGES[var][-1])


# True-space binning for response / true signal CV — same as reco (square response).
TRUE_VAR      = {'reco_ke': 'true_ke', 'reco_costheta': 'true_costheta'}
TRUE_BINS_CFG = {k: v.copy() for k, v in ANALYSIS_BINS.items()}

# Equal 10-bin binning for non-designed plots (topology stage, reco_p)
EQUAL_BINS = {
    'reco_ke':       np.linspace(KE_MIN, KE_MAX, 11),
    'reco_costheta': np.linspace(-1, 1,   11),
    'reco_p':        np.linspace(KE_MIN, KE_MAX, 11),
}
VBINS = {'x': np.linspace(-200, 200, 21),
         'y': np.linspace(-200, 200, 21),
         'z': np.linspace(0, 500, 26)}
VLBL  = {'x': 'Reco vertex x [cm]', 'y': 'Reco vertex y [cm]', 'z': 'Reco vertex z [cm]'}
MULT_BINS = np.arange(-0.5, 10.5, 1)
# Selection variables (topology stage): 10 equal bins
SHOWER_VARS = [
    (('primary_scores', 'I1'), 'Leading electron primary score', np.linspace(0.9, 1, 11)),
    (('pid_scores', 'I1'),     'Leading electron PID score',     np.linspace(0.5, 1, 11)),
    (('vertex_distance', ''),  'Conversion gap [cm]',            np.linspace(0, 5, 11)),
    (('start_dedx', ''),       r'Start $dE/dx$ [MeV/cm]',       np.linspace(0, 8, 11)),
]
# Photon sideband (definition in nue_selection.photon_sideband_mask, BEFORE the topology cut).
# Sideband-variable plots of the leading e/γ shower: full photon sideband selection ('in_sb'), each drawn
# ONLY inside its sideband window (nothing from the signal-region side of any cut is shown).
#   (sideband-frame column, x label, bins spanning exactly the sideband window (overflow → last bin), plot kwargs)
SB_VARS = [
    ('start_dedx',      r'Leading shower start $dE/dx$ [MeV/cm]',
     np.linspace(nue_sel.THRESH_SB_DEDX_LO, nue_sel.THRESH_SB_DEDX_HI, 8), {}),
    ('vertex_distance', 'Leading shower conversion gap [cm]',          # long tail (up to ~400 cm): log x
     np.geomspace(nue_sel.THRESH_VERTEX_DIST, 300, 9), dict(logx=True)),
    ('pid_score',       'Leading shower electron PID score',          # most events near 0: log y
     np.array([0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, nue_sel.THRESH_PID_SCORE]), dict(logy=True)),
]
# Displayed x-range for the selection-variable plots (binning unchanged)
SHOWER_XRANGE = {
    'primary_scores':  (0.9, 1.0),
    'pid_scores':      (0.5, 1.0),
    'vertex_distance': (0.0, 5.0),
    'start_dedx':      (0.0, 8.0),
}


def savefig_xrange(vn):
    """savefig that first sets the x-range of every panel (if one is defined for vn)."""
    def _save(fig, name, sub=''):
        if vn in SHOWER_XRANGE:
            for ax in fig.axes:
                ax.set_xlim(*SHOWER_XRANGE[vn])
        savefig(fig, name, sub)
    return _save


class VarConfig:
    def __init__(self, name, bins, xlabel):
        self.name          = name
        self.bins          = bins
        self.bin_centers   = 0.5 * (bins[:-1] + bins[1:])
        self.var_plot_name = xlabel
        self.var_labels    = [xlabel, xlabel, xlabel.replace('Reco', 'True')]
        self.pot_label     = POT_LABEL


VAR_CFGS = [
    VarConfig('reco_ke',       ANALYSIS_BINS['reco_ke'],       r'Reco leading-$e^-$ KE [MeV]'),
    VarConfig('reco_costheta', ANALYSIS_BINS['reco_costheta'], r'Reco leading-$e^-$ $\cos\theta$'),
]
# Same configs in display coordinates — passed to the nue_plotter step plots
# (plot_fracunc / plot_dial_breakdown / plot_cosmic_breakdown draw from vcfg.bins)
VAR_CFGS_DISP = {v.name: VarConfig(v.name, DISP_EDGES[v.name], v.var_plot_name) for v in VAR_CFGS}

# 2D: p in cosθ slices with one serialized bin index per (slice, p) cell (frozen in
# nue_xsec_helpers.PC2D, derived in nue_xsec.ipynb §1.1). Used for the nue_syst §2 covariances only —
# nue_xsec.ipynb unfolds it as one vector so migration between slices is kept.
PC2D = xh.PC2D
VAR_CFGS_2D  = [VarConfig('reco_pc2d', PC2D.edges, r'Reco ($\cos\theta$, $p$) bin index')]
COV_VAR_CFGS = VAR_CFGS + VAR_CFGS_2D          # nue_syst §2.1–2.11b loop over these
TRUE_VAR['reco_pc2d']      = 'true_pc2d'
TRUE_BINS_CFG['reco_pc2d'] = PC2D.edges.copy()

# Designed binning for all KE / cosθ χ² (signal region + sideband): (var, label, bins, frac-unc proxy)
KINE_VARS = [
    ('reco_ke',       r'Reco leading-$e^-$ KE [MeV]',     ANALYSIS_BINS['reco_ke'],       'reco_ke'),
    ('reco_costheta', r'Reco leading-$e^-$ $\cos\theta$', ANALYSIS_BINS['reco_costheta'], 'reco_costheta'),
]


def print_binning():
    print('Analysis binning locked:')
    for v in VAR_CFGS:
        print(f'  {v.name}: {v.bins}  ({len(v.bins)-1} bins)  widths={ANALYSIS_WIDTHS[v.name]}')
    print(f'  reco_pc2d: {PC2D.n_bins} serialized bins = p bins per cosθ slice {list(PC2D.n_x)}')
