FROZEN INITIALIZATION CONTROLS

Scope
150 new simulation runs: five controls x ten plants (Drone_41-50) x three seeds
(590101, 590102, 590103), with exactly 1800 unique objective evaluations per run.
No retraining, new reference optimization, hardware replay, or manuscript changes.

Run/reproduce from the workspace root with the existing scientific environment:
  .\.venv\Scripts\python.exe initialization_controls\run_controls.py test
  .\.venv\Scripts\python.exe initialization_controls\run_controls.py run --workers 4
  .\.venv\Scripts\python.exe initialization_controls\analyze_controls.py
The run command resumes missing runs and never overwrites completed run JSONs.
prepare was run once to freeze the protocol and input hashes; do not rerun it.
The runner imports the existing frozen pipeline and its original study
backend. It is not a standalone replacement implementation.

Initializers
random_baseline, lhs_baseline, chaotic_baseline: original initial population,
with row zero replaced by the encoded nominal baseline. Replacing a point in
LHS intentionally no longer guarantees the original full Latin stratification.
obl_baseline: original 128-candidate screening pool with only row zero replaced.
All 128 candidates are charged; best-64 selection is unchanged. The baseline
need not survive screening, but its evaluation participates in global best.
nominal_neighborhood: baseline + 32 clipped sigma=.025 Gaussian perturbations
in normalized log-gain coordinates + the identical 31 guided global particles.
Noise RNG is seed+910000; global RNG, velocity RNG and update RNG are unchanged.

Outputs
protocol.json: frozen design and source/reference/result SHA-256 manifest.
plants.json, inputs.json: copies of frozen new-set inputs (no retraining).
runs/Drone_*/: per-run JSON metrics/gains/quality and compressed NPZ containing
1800-row ledger, screening pool, selected initial swarm and initial velocities.
AUDIT.json: unique counts, bounds, OBL screening/selection, initialization,
shared velocities, saved gain/cost/quality consistency and preservation checks.
comparison_all_12_arms.csv: old seven and new five arms, pass counts and costs.
hybrid_vs_controls_statistics.csv: five paired Wilcoxon comparisons with
separate Holm families at seed level and plant level. Plant-level observations
are mean final costs over the three seeds. Additional log-ratio whole-plant
sign-flip sensitivity retains the earlier analysis convention.
tolerance_sensitivity.csv and tolerance_per_run.csv: recounts at 1.00, 1.05,
1.10 of reference mean/worst settling, retaining both feasibility requirements
and no-fewer local/combined robustness passes. No simulation or optimization
is performed for this recount. First-set controls are explicitly not run.
new_runs.csv, final_gains.csv, summary.json, RESULTS.txt: aggregate exports.
status.json: current progress.
runtime_cache/: isolated disposable Numba cache; not a scientific output.

Original results are read-only inputs. Every output is inside initialization_controls/.
