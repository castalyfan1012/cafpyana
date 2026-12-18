"""
detvar_samples.py
-----------------
SBND Gen1 detector-variation (DetVar) samples and how each variation is turned into a shift.

Source: medulla selection/toml/common/osc.toml (J. Mueller), the samples of the SBN 2027 nue
oscillation selection (sys_sbnd.toml / selection.toml). Paths are the /pnfs/ directories; the
xrootd lists are made by production_files/detvar/make_detvar_filelists.sh.

Two kinds of samples
  * "resim" samples (same SPINE as the CV, v0.10.9): the detector simulation itself changed
    (DENT field map). Compared with the DetVar CV of the same production.
  * "modifier" samples (SPINE v0.17.1 + an image modifier): the same simulated events, with the
    variation applied to the charge images before reconstruction (SCE, charge scale, gain, smearing,
    MattMod). Their CV must be reconstructed with the SAME SPINE version: the catalog has no v0.17.1
    CV, so
      - symmetric pairs (SCE 0x/2x, gain +-5%) use the half difference (no CV needed), and
      - one-sided modifier samples use the midpoint of the +-5% gain pair as their CV
        (= the unmodified v0.17.1 reconstruction to second order in the 5% gain change).
    Swap in a real v0.17.1 CV (CV17 below) as soon as one exists.
  * WireMod (x-thetaXW, YZ): processed in DATA mode (ismc = false, v10_06_00_1002) -> no truth, and
    no CV processed the same way -> cannot be used for a signal/background response yet (disabled).

The samples come from a track-based (numu) study: shower observables are calorimetric (electron
energy = charge), so charge scale / gain / recombination-like variations are expected to matter
more for nue than for range-based muon momentum, and SCE more for the shower direction.
"""

PNFS = '/pnfs/sbn/persistent/users/mueller/osc/sbnd/flatcaf'
XROOTD = 'root://fndcadoor.fnal.gov:1094/pnfs/fnal.gov/usr/sbn/persistent/users/mueller/osc/sbnd/flatcaf'

# key -> (pnfs sub-directory, processing mode, SPINE version, description)
SAMPLES = {
    'cv':               ('sbnd_run1_detvar_cv',               'mc',   'v0.10.9', 'DetVar central value'),
    'dent':             ('sbnd_run1_dent_variation',          'mc',   'v0.10.9', 'DENT: data-driven E-field / drift-velocity non-uniformity'),
    'newcv':            ('sbnd_newcv_lite',                   'mc',   'v0.10.9', 'CV of the DENT SystVar2 (lite) production'),
    'newdent':          ('sbnd_newdent_lite',                 'mc',   'v0.10.9', 'DENT SystVar2 (lite)'),
    'sce0x':            ('sbnd_run1_detvar_sce0x',            'mc',   'v0.17.1', 'space-charge effect off (0x)'),
    'sce2x':            ('sbnd_run1_detvar_sce2x',            'mc',   'v0.17.1', 'space-charge effect doubled (2x)'),
    'charge_scale':     ('sbnd_run1_detvar_charge_scale',     'mc',   'v0.17.1', 'charge-scale calibration shift'),
    'p5_gain':          ('sbnd_run1_detvar_p5gain',           'mc',   'v0.17.1', 'electronics gain +5%'),
    'm5_gain':          ('sbnd_run1_detvar_m5gain',           'mc',   'v0.17.1', 'electronics gain -5%'),
    'smear15':          ('sbnd_run1_detvar_smear15',          'mc',   'v0.17.1', '15% extra charge smearing'),
    'mattmod_yz':       ('sbnd_run1_detvar_mattmodyz',        'mc',   'v0.17.1', 'MattMod YZ (transparency modifier, y-z)'),
    'wiremod_xthetaxw': ('sbnd_run1_detvar_wiremod_xthetaxw', 'data', 'v0.17.1', 'WireMod in (x, thetaXW) [data-mode processing]'),
    'wiremod_yz':       ('sbnd_run1_detvar_wiremod_yz',       'data', 'v0.17.1', 'WireMod in (y, z) [data-mode processing]'),
}

# Pseudo-CV for the v0.17.1 modifier samples: midpoint of the +-5% gain pair
CV17 = ('gain_mid', ('p5_gain', 'm5_gain'))

# Variations that enter the covariance (unisims, Lynn Tung technote Eq. 8 convention):
#   kind 'single': shift = rate(var) / rate(cv) - 1                          (1 universe)
#   kind 'pair'  : shift = (rate(+) - rate(-)) / (rate(+) + rate(-))       (+-1 sigma pair)
# enabled = in the total; the others are only reported (cross-checks / not usable yet).
VARIATIONS = {
    'dent':         dict(kind='single', var='dent',         cv='cv',       enabled=True,
                         label='DENT (E-field / drift)'),
    'sce':          dict(kind='pair',   plus='sce2x',       minus='sce0x', enabled=True,
                         label='Space charge (0x / 2x)'),
    'gain':         dict(kind='pair',   plus='p5_gain',     minus='m5_gain', enabled=True,
                         label='Gain (+-5%)'),
    'charge_scale': dict(kind='single', var='charge_scale', cv='gain_mid', enabled=True,
                         label='Charge scale'),
    'smear15':      dict(kind='single', var='smear15',      cv='gain_mid', enabled=True,
                         label='Charge smearing (15%)'),
    'mattmod_yz':   dict(kind='single', var='mattmod_yz',   cv='gain_mid', enabled=True,
                         label='MattMod YZ'),
    # cross-check: second DENT production (lite) — NOT added on top of 'dent' (same physics)
    'newdent':      dict(kind='single', var='newdent',      cv='newcv',    enabled=False,
                         label='DENT SystVar2 (cross-check)'),
    # WireMod: data-mode processing (no truth, no matching CV) — needs an MC-mode reprocessing
    'wiremod_xthetaxw': dict(kind='single', var='wiremod_xthetaxw', cv=None, enabled=False,
                             label='WireMod x-thetaXW (not usable yet)'),
    'wiremod_yz':       dict(kind='single', var='wiremod_yz',       cv=None, enabled=False,
                             label='WireMod YZ (not usable yet)'),
}

# where make_detvar_selection.py writes / build_detsys_covariances.py reads
PROD_DETVAR = '/exp/sbnd/data/users/castalyf/nue_sel/production_files/detvar'
DF_DIR  = f'{PROD_DETVAR}/detvar_dfs'      # <DF_DIR>/<key>/detvar_<key>.df  (run_df_maker output)
SEL_DIR = f'{PROD_DETVAR}/detvar_sel'      # <SEL_DIR>/<key>_sel.pkl, <key>_meta.json (small)


def df_path(key):
    return f'{DF_DIR}/{key}/detvar_{key}.df'


def needed_samples(only_enabled=True):
    """Sample keys the enabled variations need (incl. the gain pair for the v0.17.1 pseudo-CV)."""
    keys = set()
    for v in VARIATIONS.values():
        if only_enabled and not v['enabled']:
            continue
        for k in (v.get('var'), v.get('plus'), v.get('minus'), v.get('cv')):
            if k == CV17[0]:
                keys.update(CV17[1])
            elif k:
                keys.add(k)
    return sorted(keys)
