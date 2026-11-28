New Model 3 timing replication accompanying the v9 revision.

The audit distinguishes training-loop, individual fit and subprocess elapsed times. The run reproduces the saved five-fold paired predictions, histories and results. Workstation paths are represented by <project>. Numerical values are unchanged.

To repeat the timing check, extract these files to a new timing-run directory at the same depth as work/results/reviewer_revision/v9/model3_timing in the full project with the original experiment code, results and dependencies. Run replicate_model3_timing.py with that environment. Each mode was measured once per fold. The fold summaries report timing variability, and the experiment was not designed to test which variant is faster.
