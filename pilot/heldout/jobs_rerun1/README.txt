December 3, 2026 rerun of failed held-out tasks (submitted from the "Group 1 first run" session at the user's request).
recon-gpu-rerun1: T30 gopro/rltv/sidd gs3d, dim_8ms_1600 gopro gs3d, 8ms_run2 sidd+rltv openmvs.
  The gs3d tasks crashed with "CUDA error: no kernel image is available" on V100 / RTX 2080 Ti (sm_70/75);
  the cached gsplat build in envs/torch_ext lacks those kernels. Restricted to Ampere-or-newer GPUs.
  Their partial outputs were renamed to recon/<chain>/gs3d.failed-nokernel-sm70-75 (kept, not deleted).
  openmvs failed earlier because recon/sidd+rltv did not exist yet (ran before restore2 finished).
recon-cpu-rerun1: 8ms_run2 sidd+rltv e2e (failed before the sidd+rltv variant existed).
group1.dim_8ms_1600.original.gs3d is marked failed in status/ but its output (timing.json) exists: a duplicate
  attempt refused to overwrite a finished run. Not rerun.
Task lists: jobs/tasks_recon-{gpu,cpu}-rerun1.json on the PVC (copies of the original task entries).
