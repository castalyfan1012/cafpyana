# nueCC_data_nofm.py — same as nueCC_data.py, WITHOUT the flash-match preselection
# (on-beam, off-beam and in-time cosmic samples for the no-FM test; see nueCC_mc_nofm.py).
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(args.config)))
import make_nueCC_df
make_nueCC_df.REQUIRE_FLASH_MATCH = False
from makedf.makedf import make_hdrdf, make_potdf_bnb
from make_nueCC_df import make_nuecc_evtdf_data, make_nuecc_flashdf_data

DFS   = [make_nuecc_evtdf_data, make_nuecc_flashdf_data, make_hdrdf, make_potdf_bnb]
NAMES = ["evt", "flash", "hdr", "pot"]
