End-to-end COLMAP on the two bright references' original frames (group1 4ms_400_slow, group2 4ms_400_long), Dec 4.
Earlier attempts stopped on partial recon/original/e2e folders left by interrupted runs; those were moved to
recon/original/e2e.partial_1204. The task commands are unchanged (sfm_images.py, 4 COLMAP threads), but they run on
4-CPU pods like prepare instead of the 1-CPU recon pods (a 4-thread exhaustive match of 245-269 frames takes ~2.5-3 h
there versus ~10+ h on one CPU).
