December 4, 2026: Group 2 repairs after the overnight run.
restore1-cpu-g2t30 (task/job in ../jobs_g2): T30 BM3D shards 2 and 21. Both the original attempt and the other session's
  g2bm retry died on ucm-fiona01.ucmerced.edu (pods went Unknown), so that node is excluded here.
submit_after_shards.sh: once both shards exist, submits merge1-g2t30 and recon-{gpu,gpu-g,cpu}-g2t30 (T30 bm3d recons).
recon-cpu-g2oe: T08 and T30 original e2e. Their earlier attempts died mid-COLMAP; the partial output was moved to
  group2/<pass>/recon/original/e2e.failed-podlost (kept, not deleted).
