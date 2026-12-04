December 3, 2026: Group 2 run (submitted from the "Group 1 first run" session at the user's request).
Scope mirrors Group 1: prepare all 6 passes; restorers + reconstructions on T04, T08, T30 only
(singles gopro/sidd/rltv/bm3d, plus T08 cascades sidd+rltv and rltv+sidd). T02, T16 and the reference
4ms_400_long are prepared (COLMAP, metric scale, decode) but not restored, as in Group 1.
Phases are submitted by drive_g2.sh (log: drive_g2.log), which watches output markers on the PVC:
  prepare-g2 (submitted by hand) -> A: restore1-gpu-g2(+-g), restore1-cpu-g2, recon-*-g2o
  -> B: restore2-gpu-g2c(+-g), recon-*-g2s, recon-*-g2c  -> C: merge1-g2, recon-*-g2b
"-g" jobs serve the same tasks from the generic GPU pool; recon GPU jobs exclude pre-Ampere cards.
Task files: /data/sharp_meshes/heldout_20261202/jobs/tasks_*-g2*.json (hashes match this folder).
