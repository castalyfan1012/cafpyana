# nueCC_detvar_mc_nofm.py — DetVar samples WITHOUT the flash-match preselection (as nueCC_mc_nofm.py),
# for the samples reconstructed with the broken flash-match configuration (cv, dent, sce0x, sce2x,
# charge_scale) and the gain pair that serves as their v0.17.1 pseudo-CV (see detvar/detvar_samples.py).
# Interactions: reco FV + >= 1 EM shower with KE >= threshold (NOFM_EM_PRESEL) -> ~2 GB per sample.
# Selected afterwards with the nominal cuts, valid_flashmatch passing all:
#   python3 detvar/make_detvar_selection.py --key <k>_nofm
import sys
sys.path.insert(0, "analysis_village/nueCC/makedf")

import make_nueCC_df
make_nueCC_df.REQUIRE_FLASH_MATCH = False
from make_nueCC_df import make_nuecc_evtdf, make_nuecc_truth_info_df
from makedf.makedf import make_hdrdf, make_potdf_bnb

DFS   = [make_nuecc_evtdf, make_nuecc_truth_info_df, make_hdrdf, make_potdf_bnb]
NAMES = ["evt",            "truth_info",             "hdr",      "pot"]

GRID_PARAMS = {"memory": "16GB", "cpu": 1, "disk": "30GB", "lifetime": "4h"}
