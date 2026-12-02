# nueCC_mc_nofm.py — same as nueCC_mc.py, WITHOUT the flash-match preselection
# (opt0finder test). evt keeps reco-FV interactions with >= 1 reco e/γ of KE >= 500 MeV
# (make_nueCC_df.REQUIRE_FLASH_MATCH / NOFM_EM_PRESEL); truth_info and flash still cover ALL
# interactions and still store passed_fm. Write to a NEW output name, e.g.
#   python run_df_maker.py -c analysis_village/nueCC/makedf/nueCC_mc_nofm.py -l <list> -o mc1e20_nueCC_nofm
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(args.config)))
import make_nueCC_df
make_nueCC_df.REQUIRE_FLASH_MATCH = False
from makedf.makedf import make_hdrdf, make_potdf_bnb
from make_nueCC_df import make_nuecc_evtdf, make_nuecc_truth_info_df, make_nuecc_flashdf

DFS   = [make_nuecc_evtdf, make_nuecc_truth_info_df, make_nuecc_flashdf, make_hdrdf, make_potdf_bnb]
NAMES = ["evt", "truth_info", "flash", "hdr", "pot"]
