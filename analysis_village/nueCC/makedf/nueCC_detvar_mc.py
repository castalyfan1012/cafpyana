# nueCC_detvar_mc.py — run_df_maker config for the MC-mode SBND DetVar samples (medulla osc.toml:
# cv, dent, newcv, newdent, sce0x/2x, charge_scale, p5/m5_gain, smear15, mattmod_yz).
#
# Same evt / truth_info as the nominal MC (nueCC_mc.py), so the selection, the truth categories and
# the signal/background split are identical; the flash-study table is dropped (not needed, ~30%
# of the df size). The WireMod samples were processed in data mode → use nueCC_detvar.py for them.
#
# Usage (from ~/cafpyana; see analysis_village/nueCC/detvar/README.md):
#   python3 run_df_maker.py -c analysis_village/nueCC/makedf/nueCC_detvar_mc.py \
#       -l <filelists>/detvar_<key>.txt -o <detvar_dfs>/<key>/detvar_<key>
import sys
sys.path.insert(0, "analysis_village/nueCC/makedf")

from make_nueCC_df import make_nuecc_evtdf, make_nuecc_truth_info_df
from makedf.makedf import make_hdrdf, make_potdf_bnb

DFS   = [make_nuecc_evtdf, make_nuecc_truth_info_df, make_hdrdf, make_potdf_bnb]
NAMES = ["evt",            "truth_info",             "hdr",      "pot"]

GRID_PARAMS = {"memory": "16GB", "cpu": 1, "disk": "30GB", "lifetime": "4h"}
