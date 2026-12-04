Group 2 prepare reruns (Dec 4):
- 4ms_400_long: the Dec 3 prepare pod hit the 6 h activeDeadline during COLMAP exhaustive matching (23/25 blocks done,
  exit 137 at 07:15 UTC). Rerun with reconstruct_pilot.py --resume: frames are re-decoded and checked byte-equal to
  those on disk, then COLMAP skips existing features/matches and finishes the last blocks + mapping.
- dim_8ms_1600: scale failed because withheld marker 3 could not be triangulated (its corners smear under motion blur;
  <4 views within 2 px). scale_reconstruction.py now fits on markers 0-2, reports the withheld check as unavailable and
  adds a leave-one-out check among 0-2.
