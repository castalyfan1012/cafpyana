# nueCC_weights_nofm.py — same as nueCC_weights.py for the no-FM preselection: weights are only
# computed for preselected neutrinos, and dropping FM adds neutrino interactions that the nominal
# weight file does not have (they would get bin-averaged fill-in weights).
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(args.config)))
import make_nueCC_df
make_nueCC_df.REQUIRE_FLASH_MATCH = False
from make_nueCC_df import make_nuecc_wgtdf, make_nuecc_wgtdf_full
from makedf.makedf import make_hdrdf, make_potdf_bnb

DFS   = [make_nuecc_wgtdf, make_nuecc_wgtdf_full, make_hdrdf, make_potdf_bnb]
NAMES = ["mcnu",            "mcnu_full",           "hdr",      "pot"]

GRID_PARAMS = {"memory": "29GB", "cpu": 1, "disk": "50GB", "lifetime": "6h"}
