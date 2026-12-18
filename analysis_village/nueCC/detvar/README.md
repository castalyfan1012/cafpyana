# Detector systematics from the SBND DetVar samples

Samples: medulla `selection/toml/common/osc.toml` (J. Mueller, SBN 2027 oscillation selection), SBND Gen1,
production v10_06_00_09. The catalog and the variation pairing are in `detvar_samples.py`.
Method: unisim, as in the L. Tung nueCC technote (§3.4, Eq. 8).

| key | what it is | SPINE | used as |
|---|---|---|---|
| `cv` | DetVar central value | v0.10.9 | CV of `dent` |
| `dent` | data-driven E-field / drift non-uniformity map | v0.10.9 | **dent** = dent / cv − 1 |
| `newcv`, `newdent` | second DENT production ("SystVar2 lite") | v0.10.9 | cross-check only (same effect as `dent`, not added) |
| `sce0x`, `sce2x` | space charge off / doubled | v0.17.1 | **sce** = half the 2x − 0x difference |
| `p5_gain`, `m5_gain` | electronics gain ±5 % | v0.17.1 | **gain** = half the +5 − −5 difference |
| `charge_scale` | charge-scale calibration shift | v0.17.1 | **charge_scale** vs the v0.17.1 pseudo-CV |
| `smear15` | 15 % extra charge smearing | v0.17.1 | **smear15** vs the v0.17.1 pseudo-CV |
| `mattmod_yz` | MattMod transparency modifier (y–z) | v0.17.1 | **mattmod_yz** vs the v0.17.1 pseudo-CV |
| `wiremod_xthetaxw`, `wiremod_yz` | WireMod | v0.17.1, **data mode** | not usable yet (no truth, no matched CV) |

**Pseudo-CV.** The catalog has no CV reconstructed with SPINE v0.17.1. Comparing a v0.17.1 sample with the v0.10.9 CV
would count the software change as a detector effect. The script prints this difference as a diagnostic.
Instead, the one-sided v0.17.1 samples are compared with the mean of the ±5 % gain samples, which equals the unmodified
reconstruction to second order. Replace it with a real v0.17.1 CV when one exists (`CV17` in `detvar_samples.py`).

**Not covered, compared with the technote:**
- Recombination (alpha, beta90, R).
- The calorimetric energy correction (calo_Ecorr 3.8 %), which is Pandora-specific.
- PMT gain, noise and efficiency.
- WireMod.

## Run (from `~/cafpyana`)

```bash
# 0) token for xrootd (EAF / gpvm)
htgettoken -a htvaultprod.fnal.gov -i sbnd

# 1) file lists: on an sbndgpvm (/pnfs mounted)
python3 analysis_village/nueCC/detvar/make_detvar_filelists.py

# 2) dfs: one per sample (MC mode; ~1-3 GB each, deleted after step 3)
P=/exp/sbnd/data/users/castalyf/nue_sel/production_files/detvar
for k in cv dent sce0x sce2x p5_gain m5_gain charge_scale smear15 mattmod_yz newcv newdent; do
  mkdir -p $P/detvar_dfs/$k
  python3 run_df_maker.py -c analysis_village/nueCC/makedf/nueCC_detvar_mc.py \
      -l $P/filelists/detvar_$k.txt -o $P/detvar_dfs/$k/detvar_$k
done

# 3) selection tables (~20 MB each, one sub-key in memory at a time, peak ~8 GB)
cd analysis_village/nueCC
python3 detvar/make_detvar_selection.py --all
#    then the big dfs can go:  rm -r $P/detvar_dfs/<k>   (the tables keep everything needed)

# 4) shifts + plots → saved_syst/detsys_shifts.npz, plots_syst/detsys/
python3 detvar/build_detsys_covariances.py

# 5) notebooks: nue_syst (§2.10 picks the shifts up) → nue_xsec
```

Rerun steps 3–5 after any cut change. `make_detvar_selection.py` skips up-to-date tables, and
`build_detsys_covariances.py` / `nue_syst` refuse tables made with other cuts.
