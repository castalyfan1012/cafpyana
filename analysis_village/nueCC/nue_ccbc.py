"""
Conditional Covariance Background Constraint (CCBC) — L. Tung, SBND νe CC technote §4.2.

The background in the signal region B_S is conditioned on the photon-sideband measurement D_C
through the joint covariance of [φ_S, B_S, n_C] (signal and background in the signal region,
total prediction in the sideband; all from the SAME universes):

    Ṽ_CC          = V_CC + V_DC                                        (21)  V_DC: data stat. of the sideband
    B_S^constr    = B_S + V_BC Ṽ_CC⁻¹ (D_C − n_C)                     (22)
    V_BB^constr   = V_BB − V_BC Ṽ_CC⁻¹ V_BCᵀ                          (23)
    V_φB^constr   = V_φB − V_φC Ṽ_CC⁻¹ V_BCᵀ                          (24)
    m_S           = φ_S + B_S^constr                                   (25)
    V_mm          = V_φφ + V_φB^constr + (V_φB^constr)ᵀ + V_BB^constr  (28)

Producer : nue_syst.ipynb §2.12  → build_joint_covs / save_joint  → saved_syst/<var>/sideband_joint_cov.npz
Consumer : nue_unblinding.ipynb §2 (signal-region bands) and §5 (CCBC, Figs 26–32 of the technote)

The joint covariance is stored at TARGET_POT (6.6e20) as event-rate covariances, one 3n×3n matrix per
family, block order [φ_S (n), B_S (n), n_C (n)]. Scaling to another exposure P: CVs × r, every model
covariance × r² (r = P / TARGET_POT; MC-stat and off-beam-stat included — their relative size does not
depend on the exposure the prediction is scaled to); the sideband data statistics are added separately.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

JOINT_FILE = 'sideband_joint_cov.npz'           # event-rate signal (nue_unblinding bands / CCBC)
JOINT_FILE_XSEC = 'sideband_joint_cov_xsec.npz' # xsec-mode signal (GENIE / extra xsec: S_u = R_u·φ_CV) → nue_xsec
BLOCK_ORDER = ('sig_sr', 'bkg_sr', 'sideband')
FAMILY_LABEL = {'genie': 'GENIE', 'flux': 'Flux', 'g4': 'Geant4', 'detsys': 'DetVar',
                'mcstat': 'MC stat.', 'pot': 'POT', 'ntargets': r'$N_\mathrm{targets}$',
                'cosmic': 'Cosmic'}
CCBC_FAMILIES = ('genie', 'flux', 'g4', 'detsys')       # per-source panels (Figs 28 / 29), when present
C_CV, C_MCSTAT, C_PRE, C_POST = 'black', '#7F7F7F', '#F4A6A6', '#1F77B4'


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Joint covariance [φ_S, B_S, n_C]   (nue_syst.ipynb §2.12)
# ══════════════════════════════════════════════════════════════════════════════
def univ_cov(X, cv):
    """(n_univ, n) universes around the CV → covariance (same definition as
    unfolding.covariance.get_covariance_matrix: mean of (u − CV)(u − CV)ᵀ)."""
    d = np.asarray(X, float) - np.asarray(cv, float)[None, :]
    return d.T @ d / d.shape[0]


def hist_frame(frame, stage_col, var, bins, ps, cats=None):
    """CV histogram of a selection-like frame at one stage, clipped like build_univ_hists."""
    sel = frame[frame[stage_col]]
    if cats is not None:
        sel = sel[sel['truth_cat'].isin(list(cats))]
    v = sel[var].clip(bins[0], bins[-1] - 1e-8).to_numpy(float)
    v = v[np.isfinite(v)]
    return np.histogram(v, bins=bins)[0] * ps


def hist_reco(reco, var, bins, w):
    v = np.asarray(reco.get(var, []), dtype=float)
    v = v[np.isfinite(v)]
    return np.histogram(v.clip(bins[0], bins[-1] - 1e-8), bins=bins)[0] * w


def _assemble(sr, cc, sc=None, bc=None):
    """Joint 3n×3n from the signal-region blocks (dict cov_ms_ms / cov_bs_bs / cov_ms_bs) and the
    sideband blocks (cc: n_C×n_C, sc: φ_S×n_C, bc: B_S×n_C)."""
    from nue_plotter import _mat
    ss, bb, sb = (np.asarray(_mat(sr[k]), float) for k in ('cov_ms_ms', 'cov_bs_bs', 'cov_ms_bs'))
    n, m = ss.shape[0], cc.shape[0]
    sc = np.zeros((n, m)) if sc is None else sc
    bc = np.zeros((n, m)) if bc is None else bc
    return np.block([[ss, sb, sc], [sb.T, bb, bc], [sc.T, bc.T, cc]])


def build_joint_covs(vn, cov_src, cv, dirt_cv, sb_cv, univ, lowE_univ, sb_univ, lowE_sb_univ,
                     flat_frac, cosmic_norm_frac, sr_cosmic_mc, sb_cosmic_mc, sb_offbeam_raw,
                     offbeam_scale_6e20, sig_key='sig'):
    """Joint covariance [φ_S, B_S, n_C] for every source of cov_src (= cov_results[vn], the
    signal-region sources that enter the total; cross-check sets are not in it).

    cv            : cv_results[vn] (sig_cv, bkg_cv: MC truth_cat 0 / 1–7, final selection)
    dirt_cv       : lowE_cv[vn] (dirt in the signal region)
    sb_cv         : {'mc': main MC (all truth_cat), 'dirt': lowE} in the sideband, 6.6e20
    univ / lowE_univ / sb_univ / lowE_sb_univ : universe histograms of the signal region and of the
                    sideband (fill_univ_results, same sources and universes)
    flat_frac     : {'pot': 0.02, 'ntargets': 0.01} (normalization of all MC, fully correlated)
    cosmic_norm_frac, sr_cosmic_mc, sb_cosmic_mc : CORSIKA normalization on MC truth_cat 7
    sb_offbeam_raw: raw off-beam counts in the sideband (Poisson stat., uncorrelated with the SR)
    sig_key       : 'sig' (event rate) or 'sig_xsec' (cross-section mode: the signal universes of the
                    GENIE / extra-xsec sources are S_u = R_u·φ_CV; sources without it keep 'sig').
                    With 'sig_xsec' pass cov_src = COV_XSEC[vn] so the signal-region blocks agree.
    Returns ({src: 3n×3n}, notes)."""
    n = len(cv['sig_cv'])
    z = np.zeros(n)
    sr_tot = np.r_[cv['sig_cv'], cv['bkg_cv']]
    out, notes = {}, []
    for src, sr in cov_src.items():
        if src == 'mcstat':                                   # independent events → no SR–SB term
            ud = sb_univ[vn][src]
            out[src] = _assemble(sr, univ_cov(ud['sig'] + ud['bkg'], sb_cv['mc']))
        elif src == 'mcstat__dirt':
            ud = lowE_sb_univ[vn]['mcstat__dirt']
            out[src] = _assemble(sr, univ_cov(ud['sig'] + ud['bkg'], sb_cv['dirt']))
        elif src in flat_frac:
            v = np.r_[sr_tot, sb_cv['mc']]
            out[src] = flat_frac[src] ** 2 * np.outer(v, v)
        elif src == 'cosmic__norm':
            v = np.r_[z, sr_cosmic_mc, sb_cosmic_mc]
            out[src] = cosmic_norm_frac ** 2 * np.outer(v, v)
        elif src == 'cosmic__stat':
            out[src] = _assemble(sr, np.diag(sb_offbeam_raw * offbeam_scale_6e20 ** 2))
        elif src in univ.get(vn, {}):                        # main-MC universes
            u, s = univ[vn][src], sb_univ[vn][src]
            X = np.hstack([u.get(sig_key, u['sig']), u['bkg'], s['sig'] + s['bkg']])
            out[src] = univ_cov(X, np.r_[cv['sig_cv'], cv['bkg_cv'], sb_cv['mc']])
        elif src in lowE_univ.get(vn, {}):                   # dirt universes: background only
            u, s = lowE_univ[vn][src], lowE_sb_univ[vn][src]
            X = np.hstack([np.zeros_like(u['bkg']), u['bkg'], s['sig'] + s['bkg']])
            out[src] = univ_cov(X, np.r_[z, dirt_cv, sb_cv['dirt']])
        else:                                                 # e.g. detsys: no sideband information
            out[src] = _assemble(sr, np.zeros((n, n)))
            notes.append(src)
    return out, notes


def check_joint_sr(joint, cov_src, rtol=1e-6):
    """Max |difference| / max|V| of the signal-region blocks of the joint covariance vs cov_src."""
    from nue_plotter import _mat
    worst = 0.0
    for src, J in joint.items():
        n = J.shape[0] // 3
        ref = np.block([[_mat(cov_src[src]['cov_ms_ms']), _mat(cov_src[src]['cov_ms_bs'])],
                        [_mat(cov_src[src]['cov_bs_ms']), _mat(cov_src[src]['cov_bs_bs'])]])
        scale = max(np.abs(ref).max(), 1e-12)
        worst = max(worst, np.abs(J[:2 * n, :2 * n] - ref).max() / scale)
    return worst


def family_joint(joint, src_family):
    out = {}
    for src, J in joint.items():
        fam = src_family.get(src, src)
        out[fam] = out.get(fam, 0) + J
    return out


def save_joint(path, bins, target_pot, fam_cov, cvs):
    """cvs: cv_sig, cv_bkg_mc, cv_bkg_dirt, cv_bkg_offbeam, cv_sb_mc, cv_sb_dirt, cv_sb_offbeam (6.6e20)."""
    fams = sorted(fam_cov)
    np.savez(path, bins=np.asarray(bins, float), target_pot=target_pot, families=np.array(fams),
             block_order=np.array(BLOCK_ORDER), **{f'cov_{f}': fam_cov[f] for f in fams}, **cvs)
    print(f'  {path}  ({os.path.getsize(path) / 1024:.0f} KB)  families: {", ".join(fams)}')


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Reading it back   (nue_unblinding.ipynb)
# ══════════════════════════════════════════════════════════════════════════════
class Joint:
    """saved_syst/<var>/sideband_joint_cov.npz at TARGET_POT; .at(pot) rescales."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.path = path
        self.bins = d['bins']
        self.target_pot = float(d['target_pot'])
        self.families = [str(f) for f in d['families']]
        self.cov = {f: d[f'cov_{f}'] for f in self.families}
        self.cv = {k: d[k] for k in d.files if k.startswith('cv_')}
        self.n = len(self.bins) - 1
        self.mtime = os.path.getmtime(path)
        self.scale = 1.0

    def at(self, pot):
        """Copy scaled to `pot`: CVs × r, covariances × r²."""
        r = pot / self.target_pot
        j = object.__new__(Joint)
        j.__dict__.update(self.__dict__)
        j.cv = {k: v * r for k, v in self.cv.items()}
        j.cov = {f: v * r * r for f, v in self.cov.items()}
        j.scale = r
        return j

    # predictions
    @property
    def sig(self):
        return self.cv['cv_sig']

    @property
    def bkg(self):            # everything that is not signal in the signal region (MC + dirt + off-beam)
        return self.cv['cv_bkg_mc'] + self.cv['cv_bkg_dirt'] + self.cv['cv_bkg_offbeam']

    @property
    def sb(self):             # total sideband prediction
        return self.cv['cv_sb_mc'] + self.cv['cv_sb_dirt'] + self.cv['cv_sb_offbeam']

    def V(self, families=None):
        fams = self.families if families is None else [f for f in families if f in self.cov]
        return sum((self.cov[f] for f in fams), np.zeros((3 * self.n, 3 * self.n)))


def load_joint(syst_dir, var, bins=None, fname=JOINT_FILE):
    """Joint covariance of `var`, or None (with a message) when nue_syst.ipynb §2.12 has not run.
    bins: the binning in use; a file written with other bins raises.
    fname: JOINT_FILE (event rate) or JOINT_FILE_XSEC (xsec-mode signal, for the unfolding)."""
    path = os.path.join(syst_dir, var, fname)
    if not os.path.exists(path):
        print(f'[{var}] {path} missing — run nue_syst.ipynb (§2.12) once')
        return None
    J = Joint(path)
    if bins is not None and (len(bins) != len(J.bins) or not np.allclose(bins, J.bins)):
        raise ValueError(f'{path} has bins {J.bins}, the notebook uses {np.asarray(bins)} — re-run nue_syst.ipynb')
    return J


def sr_band(J):
    """Signal-region event-rate band: (sig_cv, bkg_cv(MC truth_cat 1–7), Σ_src diag V_φφ, Σ_src diag V_BB)
    — the quantities the old in-notebook bands used (cv_results / cov_results of nue_syst)."""
    n, V = J.n, J.V()
    return J.cv['cv_sig'], J.cv['cv_bkg_mc'], np.diag(V)[:n].clip(0), np.diag(V)[n:2 * n].clip(0)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  The constraint
# ══════════════════════════════════════════════════════════════════════════════
def data_stat(d, m, mode='cnp'):
    """Variance of the sideband data. 'cnp': combined Neyman–Pearson 3/(1/d + 2/m) (d = 0 → m/2),
    'pearson': m, 'neyman': d. Asimov data (d = m) give m in every mode."""
    d, m = np.asarray(d, float), np.asarray(m, float)
    if mode == 'pearson':
        return m.clip(0)
    if mode == 'neyman':
        return d.clip(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = np.where(d > 0, 3.0 / (1.0 / np.where(d > 0, d, 1) + 2.0 / np.where(m > 0, m, np.inf)), m / 2.0)
    return np.where((d > 0) & (m <= 0), d, v).clip(0)


def constrain(V, sig, bkg, sb_pred, sb_data, sb_stat):
    """Eqs. 21–28. V: joint 3n×3n model covariance (same exposure as the CVs).
    Returns dict with pre/post B_S, m_S, their covariances and the gain matrix."""
    n = len(sig)
    s, b, c = slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n)
    Vt = V[c, c] + np.diag(sb_stat)                                        # (21)
    Vt_inv = np.linalg.pinv(Vt, hermitian=True)
    K = V[b, c] @ Vt_inv
    bkg_post = bkg + K @ (np.asarray(sb_data, float) - sb_pred)           # (22)
    Vbb_post = V[b, b] - K @ V[b, c].T                                     # (23)
    Vsb_post = V[s, b] - V[s, c] @ Vt_inv @ V[b, c].T                      # (24)
    Vmm_pre = V[s, s] + V[s, b] + V[s, b].T + V[b, b]
    Vmm_post = V[s, s] + Vsb_post + Vsb_post.T + Vbb_post                  # (28)
    return dict(sig=sig, bkg_pre=bkg, bkg_post=bkg_post, m_pre=sig + bkg, m_post=sig + bkg_post,
                Vbb_pre=V[b, b], Vbb_post=Vbb_post, Vmm_pre=Vmm_pre, Vmm_post=Vmm_post,
                Vss=V[s, s], gain=K, sb_pred=sb_pred, sb_data=np.asarray(sb_data, float), sb_stat=sb_stat)


def norm_unc(V, cv):
    """Normalization uncertainty sqrt(Σ_ij V_ij) / Σ_i cv_i (as in the technote legends)."""
    t = np.sum(cv)
    return np.sqrt(max(np.sum(V), 0.0)) / t if t > 0 else np.nan


def unfolding_inputs(J, sb_data=None, stat_mode='cnp'):
    """CCBC for the unfolding (technote Eq. 58): d = D_S − B_S^constr.

    J       : Joint at the exposure of the measurement (J.at(pot)), xsec-mode file (JOINT_FILE_XSEC).
    sb_data : sideband data D_C at that exposure; None → Asimov (D_C = n_C, B_S^constr = B_S^CV).

    The measured d = D_S − B_S − K(D_C − n_C), K = V_BC Ṽ_CC⁻¹ (Ṽ_CC = V_CC + V_DC, all families), varies
    with the model as δd = δφ_S + δB_S − K δn_C ≡ A δx (A = [I, I, −K] on x = [φ_S, B_S, n_C]), so
        V_d = Σ_f A V_f Aᵀ + K V_DC Kᵀ  (+ diag D_S, the signal-region data statistics)
    which is exactly Eq. 28 (V_mm^constr) — split additively per family with the common gain K.
    K V_DC Kᵀ is the sideband data statistics carried into the signal region.

    Returns dict: bkg_pre, bkg_post, K, V_fam_post {f: n×n}, V_fam_pre {f: n×n} (A₀ = [I, I, 0]),
    V_sbstat (n×n), sb_pred, sb_data, sb_stat."""
    n = J.n
    sb = J.sb
    d_c = sb.copy() if sb_data is None else np.asarray(sb_data, float)
    st = data_stat(d_c, sb, stat_mode)
    V = J.V()
    s, b, c = slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n)
    Vt_inv = np.linalg.pinv(V[c, c] + np.diag(st), hermitian=True)
    K = V[b, c] @ Vt_inv
    A = np.hstack([np.eye(n), np.eye(n), -K])
    A0 = np.hstack([np.eye(n), np.eye(n), np.zeros((n, n))])
    post = {f: A @ M @ A.T for f, M in J.cov.items()}
    pre = {f: A0 @ M @ A0.T for f, M in J.cov.items()}
    return dict(bkg_pre=J.bkg, bkg_post=J.bkg + K @ (d_c - sb), K=K, V_fam_post=post, V_fam_pre=pre,
                V_sbstat=K @ np.diag(st) @ K.T, sb_pred=sb, sb_data=d_c, sb_stat=st)


def asimov(J, families, mcstat_family='mcstat', stat_mode='cnp'):
    """CCBC with Asimov sideband data (D_C = n_C): only the covariances change.
    families: model families entering V (MC statistics is always added: it is the floor)."""
    fams = list(dict.fromkeys(list(families) + [mcstat_family]))
    sb = J.sb
    return constrain(J.V(fams), J.sig, J.bkg, sb, sb, data_stat(sb, sb, stat_mode))


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Plots (technote Figs 26–32)
# ══════════════════════════════════════════════════════════════════════════════
def plot_bc_matrices(J, var_short, title=''):
    """Fig. 26 / 27: fractional covariance and correlation between B_S and n_C (all families).
    Drawn like the technote (ROOT TH2 convention): bin 0 at the bottom-left, so the diagonal runs
    bottom-left → top-right, and both axes read B_S bins then n_C bins."""
    n = J.n
    V = J.V()[n:, n:]
    cv = np.r_[J.bkg, J.sb]
    with np.errstate(divide='ignore', invalid='ignore'):
        F = V / np.outer(cv, cv)
        sd = np.sqrt(np.diag(V))
        R = V / np.outer(sd, sd)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    ticks = np.arange(2 * n)
    tl = [str(i) for i in range(n)] * 2
    for ax, M, cmap, lab, lim in [(axes[0], F, 'viridis', 'Fractional covariance', (np.nanmin(F), np.nanmax(F))),
                                  (axes[1], R, 'RdBu_r', 'Correlation', (-1, 1))]:
        im = ax.imshow(M, origin='lower', cmap=cmap, vmin=lim[0], vmax=lim[1])
        for i in range(2 * n):
            for k in range(2 * n):
                if np.isfinite(M[i, k]):
                    ax.text(k, i, f'{M[i, k]:.2f}', ha='center', va='center', fontsize=7,
                            color='white' if (cmap == 'viridis' and M[i, k] < np.nanmean(M)) or
                            (cmap != 'viridis' and abs(M[i, k]) > 0.6) else 'black')
        ax.axhline(n - 0.5, color='k', lw=1.5)
        ax.axvline(n - 0.5, color='k', lw=1.5)
        ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=8)
        ax.set_yticks(ticks); ax.set_yticklabels(tl, fontsize=8)
        ax.set_xlabel(f'$B_S$ {var_short} bins' + ' ' * 18 + f'$n_C$ {var_short} bins', fontsize=10)
        ax.set_ylabel(f'$B_S$ {var_short} bins' + ' ' * 12 + f'$n_C$ {var_short} bins', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label(lab)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def _step(ax, edges, y, **kw):
    return ax.stairs(y, edges, **kw)


def _band(ax, edges, cv, err, **kw):
    return ax.stairs(cv + err, edges, baseline=cv - err, fill=True, **kw)


def draw_band_panel(ax, axr, edges, cv, V_mc, V_pre, V_post, cv_label, ratio_lim=(0.5, 1.5), legend_fs=8):
    """CV, MC-stat-only, pre- and post-constraint bands (+ ratio panel = band / CV)."""
    e_mc, e_pre, e_post = (np.sqrt(np.diag(v).clip(0)) for v in (V_mc, V_pre, V_post))
    _band(ax, edges, cv, e_pre, color=C_PRE, alpha=0.6,
          label=f'Pre-constraint ({100 * norm_unc(V_pre, cv):.1f}%)')
    _band(ax, edges, cv, e_post, color=C_POST, alpha=0.45,
          label=f'Post-constraint ({100 * norm_unc(V_post, cv):.1f}%)')
    _band(ax, edges, cv, e_mc, facecolor='none', edgecolor=C_MCSTAT, hatch='////', lw=0,
          label='MC stat only')
    _step(ax, edges, cv, color=C_CV, lw=1.5, label=cv_label)
    ax.set_ylim(0, max(1e-9, (cv + e_pre).max()) * 1.6)
    one = np.ones_like(cv)
    with np.errstate(divide='ignore', invalid='ignore'):
        f = lambda e: np.where(cv > 0, e / cv, 0.0)
    _band(axr, edges, one, f(e_pre), color=C_PRE, alpha=0.6)
    _band(axr, edges, one, f(e_post), color=C_POST, alpha=0.45)
    _band(axr, edges, one, f(e_mc), facecolor='none', edgecolor=C_MCSTAT, hatch='////', lw=0)
    axr.axhline(1, color=C_CV, lw=1)
    axr.set_ylim(*ratio_lim)
    ax.legend(fontsize=legend_fs, frameon=False, loc='upper right')


def _xaxis(ax, edges, tick_labels, xlabel, tick_fs=8, label_fs=10):
    ax.set_xticks(edges)
    ax.set_xticklabels(tick_labels, fontsize=tick_fs)
    ax.set_xlim(edges[0], edges[-1])
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=label_fs)


def plot_family_impact(J, families, edges, tick_labels, xlabel, title='', stat_mode='cnp'):
    """Fig. 28 / 29: for each family alone (+ MC stat), the Asimov CCBC impact on B_S (top two
    rows) and on m_S = φ_S + B_S (bottom two rows)."""
    fams = [f for f in families if f in J.cov]
    mc = asimov(J, [], stat_mode=stat_mode)                          # MC stat only
    fig = plt.figure(figsize=(4.6 * len(fams), 9.5))
    gs = fig.add_gridspec(4, len(fams), height_ratios=[3, 1, 3, 1], hspace=0.08, wspace=0.22)
    res = {}
    for j, fam in enumerate(fams):
        r = asimov(J, [fam], stat_mode=stat_mode)
        res[fam] = r
        axb = fig.add_subplot(gs[0, j]); axbr = fig.add_subplot(gs[1, j], sharex=axb)
        axm = fig.add_subplot(gs[2, j]); axmr = fig.add_subplot(gs[3, j], sharex=axm)
        draw_band_panel(axb, axbr, edges, r['bkg_pre'], mc['Vbb_pre'], r['Vbb_pre'], r['Vbb_post'], r'$B_S^{CV}$')
        draw_band_panel(axm, axmr, edges, r['m_pre'], mc['Vmm_pre'], r['Vmm_pre'], r['Vmm_post'], r'$m_S^{CV}$',
                        ratio_lim=(0.75, 1.25))
        axb.set_title(FAMILY_LABEL.get(fam, fam), fontsize=11)
        for a in (axb, axbr, axm):
            plt.setp(a.get_xticklabels(), visible=False)
        _xaxis(axbr, edges, tick_labels, None)
        plt.setp(axbr.get_xticklabels(), visible=False)
        _xaxis(axmr, edges, tick_labels, xlabel)
        if j == 0:
            axb.set_ylabel(r'$B_S$ events'); axm.set_ylabel(r'$m_S$ events')
            axbr.set_ylabel('Ratio'); axmr.set_ylabel('Ratio')
    if title:
        fig.suptitle(title, fontsize=12, y=0.995)
    return fig, res


def plot_all_impact(J, families, edges, tick_labels, xlabel, title='', stat_mode='cnp'):
    """Fig. 30 / 31: all families together, B_S (left) and m_S (right)."""
    from nue_plotter import DATAMC_FIGSIZE, DATAMC_LEGEND_FS
    r = asimov(J, families, stat_mode=stat_mode)
    mc = asimov(J, [], stat_mode=stat_mode)
    fig = plt.figure(figsize=(2 * DATAMC_FIGSIZE[0], DATAMC_FIGSIZE[1]))   # each panel = one standard data/MC canvas
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1], hspace=0.05, wspace=0.2)
    for j, (cv, vmc, vpre, vpost, lab, rl) in enumerate([
            (r['bkg_pre'], mc['Vbb_pre'], r['Vbb_pre'], r['Vbb_post'], r'$B_S^{CV}$', (0.5, 1.5)),
            (r['m_pre'], mc['Vmm_pre'], r['Vmm_pre'], r['Vmm_post'], r'$m_S^{CV}$', (0.75, 1.25))]):
        ax = fig.add_subplot(gs[0, j]); axr = fig.add_subplot(gs[1, j], sharex=ax)
        draw_band_panel(ax, axr, edges, cv, vmc, vpre, vpost, lab, ratio_lim=rl, legend_fs=DATAMC_LEGEND_FS)
        plt.setp(ax.get_xticklabels(), visible=False)
        _xaxis(axr, edges, tick_labels, xlabel, tick_fs=10, label_fs=12)
        ax.set_ylabel('Events', fontsize=12); axr.set_ylabel('Ratio', fontsize=12)
        ax.set_title(['Background in the signal region $B_S$', 'Total in the signal region $m_S$'][j], fontsize=12)
    if title:
        fig.suptitle(title, fontsize=14)
    return fig, r


def _pval(chi2, ndf):
    try:
        from scipy.stats import chi2 as _c
        return float(_c.sf(chi2, ndf)) if ndf > 0 else np.nan
    except ImportError:
        return np.nan


def plot_constrained_datamc(r, data, edges, tick_labels, xlabel, data_pot, title='', stat_mode='cnp',
                            sig_label=r'Signal $\nu_e$ CC', show_pre=True):
    """Fig. 32: signal-region data vs the CCBC-constrained prediction (background constrained,
    signal unchanged). Band: sqrt(diag V_mm^constr). χ² uses V_mm^constr + data stat."""
    sig, bkg, m = r['sig'], r['bkg_post'], r['m_post']
    V = r['Vmm_post']
    d = np.asarray(data, float)
    Vtot = V + np.diag(data_stat(d, m, stat_mode))
    ok = m > 0
    Vi = np.linalg.pinv(Vtot[np.ix_(ok, ok)], hermitian=True)
    res = (d - m)[ok]
    chi2, ndf = float(res @ Vi @ res), int(ok.sum())
    pv = _pval(chi2, ndf)
    P, D = m.sum(), d.sum()
    e_st, e_sy = np.sqrt(D) / P, np.sqrt(max(V.sum(), 0)) / P

    from nue_helpers import CAT_COLORS
    from nue_plotter import DATAMC_FIGSIZE, DATAMC_LEGEND_FS, DATAMC_TEXT_FS
    fig, (ax, axr) = plt.subplots(2, 1, figsize=DATAMC_FIGSIZE, gridspec_kw={'height_ratios': [3.2, 1]}, sharex=True)
    plt.subplots_adjust(hspace=0.05)
    from nue_plotter import mc_legend_label, data_legend_label
    ax.stairs(bkg, edges, fill=True, color='#E69F00', label=mc_legend_label('Background (constrained)', bkg.sum(), P))
    ax.stairs(m, edges, baseline=bkg, fill=True, color=CAT_COLORS[0], label=mc_legend_label(sig_label, sig.sum(), P))
    err = np.sqrt(np.diag(V).clip(0))
    ax.stairs(m + err, edges, baseline=m - err, fill=True, facecolor='none', edgecolor='gray', hatch='///', lw=0,
              label='Total uncertainty (constrained)')
    if show_pre:
        ax.stairs(r['m_pre'], edges, color='k', ls='--', lw=1.2, label=f'Pre-constraint prediction [{r["m_pre"].sum():.1f}]')
    ctr = 0.5 * (edges[1:] + edges[:-1])
    ax.errorbar(ctr, d, yerr=np.sqrt(d), fmt='ko', ms=4, label=data_legend_label(D))
    ax.set_ylim(0, max(1.0, (m + err).max(), (d + np.sqrt(d)).max()) * 1.6)
    ax.set_ylabel('Events / bin', fontsize=12)
    ax.legend(fontsize=DATAMC_LEGEND_FS, frameon=False, loc='upper right')
    _info = ax.text(0.03, 0.97, f'SBND data: {data_pot:.2e} POT\nData/Pred = {D / P:.2f}\n± {e_st:.2f} (stat.) ± {e_sy:.2f} (syst.)\n'
                                rf'$\chi^2$/ndf = {chi2:.2f}/{ndf}, p = {pv:.3f}',
                    transform=ax.transAxes, va='top', fontsize=DATAMC_TEXT_FS, color='gray')
    if title:
        ax.set_title(title, fontsize=12)
    from nue_helpers import add_internal_label
    add_internal_label(ax, below=_info, fontsize=12)       # right under the χ²/p text
    with np.errstate(divide='ignore', invalid='ignore'):
        rr, re, fb = (np.where(ok, x / m, np.nan) for x in (d, np.sqrt(d), err))
    axr.stairs(1 + np.nan_to_num(fb), edges, baseline=1 - np.nan_to_num(fb), fill=True, color='lightgray')
    axr.errorbar(ctr, rr, yerr=re, fmt='ko', ms=4)
    axr.axhline(1, color='k', ls='--', lw=0.8)
    axr.set_ylim(0, 2)
    axr.set_ylabel('Data/Pred', fontsize=12)
    _xaxis(axr, edges, tick_labels, xlabel, tick_fs=10, label_fs=12)
    return fig, dict(chi2=chi2, ndf=ndf, p=pv, data=D, pred=P, ratio=D / P, stat=e_st, syst=e_sy)


def summary_table(r, label=''):
    """Pre → post totals and normalization uncertainties of B_S and m_S."""
    import pandas as pd
    rows = {
        'B_S total':        (r['bkg_pre'].sum(), r['bkg_post'].sum()),
        'B_S unc. [%]':     (100 * norm_unc(r['Vbb_pre'], r['bkg_pre']), 100 * norm_unc(r['Vbb_post'], r['bkg_post'])),
        'm_S total':        (r['m_pre'].sum(), r['m_post'].sum()),
        'm_S unc. [%]':     (100 * norm_unc(r['Vmm_pre'], r['m_pre']), 100 * norm_unc(r['Vmm_post'], r['m_post'])),
        'signal unc. [%]':  (100 * norm_unc(r['Vss'], r['sig']),) * 2,
    }
    t = pd.DataFrame(rows, index=['pre', 'post']).T
    t['post/pre'] = t['post'] / t['pre']
    if label:
        t.columns.name = label
    return t
