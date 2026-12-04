Dec 3 2026 rerun of group1.T30.bm3d.gs3d (from jobs_bm3d2 index 4).
The first attempt (A10 node, 128 host cores) trained fine but its Open3D TSDF fusion ran 3+ h instead of ~1-10 min:
195 OpenMP threads under a 3-CPU limit, CFS-throttled almost continuously. That job was suspended, its output
renamed to recon/bm3d/gs3d.failed-omp-throttle-a10 (kept), and the task rerun with OMP_NUM_THREADS=3 set in the pod env.
Two copies (generic Ampere+ pool and A100 pool) share one task id; the status lock lets only one run it.
