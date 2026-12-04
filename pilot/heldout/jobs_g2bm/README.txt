Rerun of the 16 Group 2 BM3D shards (T08: 31 33 35 38; T30: 1 2 15 17 20 21 25 32 37 39 40 42) whose pods all stopped
at 08:31 UTC Dec 4 with stale locks (job sm-restore1-cpu-g2-12031715 then ended with 27 failed indexes). Same task
commands as jobs_g2/tasks_restore1-cpu-g2.json; existing per-frame outputs are kept by restore_bm3d.py.
Outcome: 14/16 shards completed. Shards T30.2 and T30.21 (indexes 5, 9) went Unknown on ucm-fiona01 (locks stale
from 15:11 UTC); the Group 1 session reran them in sm-restore1-cpu-g2t30-12040740 (ucm-fiona01 excluded) and redoes the
T30 bm3d merge + recons under tag g2t30. This job was deleted at that point so it would not compete for those shards.
