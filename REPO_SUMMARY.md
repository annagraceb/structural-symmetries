# Repository Summary and Future Work

## Exploration Status

This repository is a mature research artifact for the current line of inquiry:
cross-model structural symmetries in small arithmetic transformers, how to
extract shared directions, and when those directions are causally load-bearing.
It should not be marked fully explored in the broader research sense. The
existing experiments answer the first hypothesis family well, and the current
artifact set is strong enough to support a paper-style handoff, but the repo
still has clear follow-up work in reproducibility, packaging, broader
replication, scale, and publication hygiene.

The practical status is:

- Current A1/A2/A3 methodology: substantially explored and documented.
- Arithmetic-transformer evidence base: explored across 4-layer, 6-layer,
  7-layer probe, 8-layer, mod-23, and permuted-output zoos.
- Generality beyond small arithmetic transformers: not fully explored.
- Engineering reproducibility from a clean machine: not fully explored.

## What This Repository Is

The project studies independently trained transformer models on arithmetic
tasks, especially 5-digit addition and mod-23 addition. It asks whether models
trained with different random seeds and frozen components converge on shared
activation geometry, whether that shared geometry is interpretable, and whether
subspace ablation shows it is causally important.

The headline result is methodological: naive CKA/shared-subspace causality
analysis can report the wrong sign. The repo documents three corrections:

- A1: restrict the generalized eigenproblem to a high-variance PCA subspace so
  the solution does not select near-dead axes.
- A2: compare structured directions against variance-matched random baselines
  instead of unit-norm random directions.
- A3: use joint ablation of shared and complementary directions to detect
  redundant causal load that single-subspace ablation misses.

With those corrections, the main result is that cross-model shared directions in
these arithmetic transformers are not simply inert. In the 4-layer main zoo they
are redundantly backed by complementary high-variance directions; in deeper
readout-adjacent layers, especially the 8-layer N-1 layer, shared directions
remain decodable and cross-model aligned while losing independent causal load.

## Main Artifacts

### Papers, Reports, and Registrations

- `README.md`: current top-level guide and reproduction command list.
- `PAPER_DRAFT.md`, `PAPER.pdf`, `PAPER_TMLR.pdf`: manuscript artifacts.
- `tmlr_submission/`: TeX submission files and helper scripts.
- `VARIANCE_CONFOUND_DERIVATION.md`: derivation for the A1/A2 confounds.
- `P1_PREREGISTRATION.md`, `MOD_P_PREREGISTRATION.md`,
  `PHASE2_PREREGISTRATION.md`, `PHASE3_PREREGISTRATION.md`,
  `PHASE4_A4_PREREGISTRATION.md`: locked plans for major experimental phases.
- `P1_SUMMARY.md`: detailed index of the P1 protocol, scripts, results, and
  headline findings.
- `PHASE4_REPORT.md`, `PHASE4_CRITIC_R11_ADDENDUM.md`: later phase evidence
  around decodable-but-causally-silent shared subspaces.
- `SESSION_HANDOFF.md`: historical narrative of the major investigation loop.

### Core Code

- `config.py`, `config_modp.py`, `config_deep.py`, `config_deep7.py`,
  `config_deep8.py`: task and architecture configurations.
- `data.py`, `data_modp.py`: arithmetic dataset generation and fixed eval set
  serialization.
- `model.py`: small decoder-only transformer, carry probe, and component
  freezing helpers.
- `train.py`, `train_modp.py`: training loops and exact-match evaluation.
- `collect_activations.py`: activation extraction from converged model zoos.
- `analysis.py`: original Steps 3-7 pipeline: CKA, Procrustes alignment,
  shared subspace extraction, probing, and ablation.
- `report.py`, `deep_p1_report.py`, `p1_report.py`, `p1_full_table.py`: result
  summarization and decision-rule reporting.

### Experiment Entry Points

- `run_zoo.py`: trains the main 4-layer, 5-digit addition zoo.
- `run_pipeline.py`: runs activation collection plus original Steps 3-7.
- `run_auxiliary.py`: optional auxiliary-loss follow-up.
- `step9_p1.py`: main corrected P1 extraction and ablation protocol.
- `step10_unit_norm_failure_mode.py` through `step23_kpca_external.py`:
  follow-up tests, controls, and robustness checks.
- `run_modp_zoo.py`, `step9_p1_modp.py`: mod-23 replication.
- `run_deep_zoo.py`, `step9_p1_deep.py`, `step16_deep_probing.py`: 6-layer
  replication and probing.
- `run_deep8_zoo.py`, `step9_p1_deep8.py`, `step17_deep8_probing.py`: 8-layer
  N-1 invariance test and probing.
- `run_deep7_zoo.py`: small 7-layer baseline probe.
- `run_deep8_permuted_zoo.py`: permuted-output null zoo used by Phase 4.
- `make_figures.py`, `make_fig5.py`, `make_fig6.py`,
  `make_fig_phase4.py`, `make_fig_phase4_composite.py`, `make_fig_r11.py`,
  `make_fig_dissociation.py`, `make_fig_null_sites.py`: figure builders.
- `build_pdf.py`, `build_phase4_pdf.py`: markdown-to-PDF helpers.

### Saved Data and Results

- `eval_sets/`, `eval_sets_modp/`: fixed evaluation sets used for training
  gates, activation extraction, and validation.
- `models/`: 33-model main zoo, 4-layer 5-digit addition.
- `models_modp/`: 33-model mod-23 replication zoo.
- `models_deep/`: 45-model 6-layer addition zoo.
- `models_deep7/`: 3-model 7-layer baseline probe.
- `models_deep8/`: 21-model 8-layer addition zoo.
- `models_deep8_permuted/`: 10-model 8-layer permuted-output null zoo.
- `results/`: JSON, markdown, and NumPy outputs from the original pipeline,
  P1 corrections, depth replications, probing, swap controls, and Phase 4
  checks.
- `figures/`: final paper figures, Phase 4 composites, defensive/reviewer
  figures, and null-site visualizations.
- `results_pre_bugfix/`: archived pre-bugfix outputs for comparison.

The repository currently includes trained weights and cached outputs. Large
alignment directories are intentionally ignored and can be regenerated from the
saved weights and the relevant `step9_p1*.py` scripts.

## Experimental Story

1. The original pipeline trained a zoo of arithmetic transformers and measured
   cross-model similarity using CKA. It then aligned models with Procrustes,
   extracted shared directions, probed those directions, and ablated them.
2. Early ablations suggested "shared < random" at some sites, which would imply
   that CKA-shared directions were not causal.
3. The P1 work found that this conclusion was confounded by dead-axis extraction
   and unit-norm random baselines. The corrected extraction and baseline
   protocol reversed the interpretation.
4. Joint ablation then showed that single-subspace ablation can miss causal load
   when the shared subspace is redundantly backed by its complement.
5. Mod-23, 6-layer, 8-layer, and permuted-output follow-ups tested how much of
   the pattern transfers across tasks, depth, and null settings.

## What Appears Complete

- The main 4-layer A1/A2/A3 correction story is documented by
  `P1_PREREGISTRATION.md`, `P1_SUMMARY.md`, `results/p1/p1_results.json`,
  `results/p1/joint_ablation.json`, and the paper figures.
- The mod-23 replication has a dedicated preregistration and result file under
  `results/modp/`.
- The 6-layer and 8-layer depth replications have preregistrations, result
  JSON, probing outputs, and figure builders.
- Phase 4 has a final report, preregistration, permuted-output null zoo, and
  result files for A4 k-sweep, unembedding geometry, complement CKA, swap
  sensitivity, logit margin, alignment strength, and external K_pca controls.
- The repository already preserves historical context: design spec, session
  handoff, preregistration amendments, pre-bugfix artifacts, logs, PDFs, and
  generated figures.

## Key Findings to Preserve

- In the main 4-layer zoo, corrected shared and complementary directions are
  both causally important at task-relevant sites, while low-CKA control sites
  remain silent.
- Main-zoo joint ablation reveals hidden load: jointly ablating shared plus
  complement hurts substantially more than ablating complement alone.
- The mod-23 zoo replicates the hidden-load pattern, but with smaller effect
  sizes, consistent with a simpler task carrying less redundant structure.
- The 6-layer and 8-layer zoos support a last-residual-before-unembed pattern:
  the N-1 layer is where shared directions become most decodable yet least
  independently causal.
- Phase 4 sharpens this into a "decodable but causally silent" regime at the
  8-layer N-1 layer: shared directions are aligned and linearly readable, but
  the causal readout pathway is concentrated in complementary directions.
- Cross-model swap controls suggest that, after alignment, some layer-3
  activations are interchangeable across independently trained models on the
  same input, supporting a stronger universality claim than direction sharing
  alone.

## Reproduction Notes

The repo does not currently provide a pinned `requirements.txt`,
`pyproject.toml`, or environment lockfile. The scripts import at least PyTorch,
NumPy, SciPy, scikit-learn, Matplotlib, and Markdown/PDF-related tooling.
Most long-running training and analysis paths prefer CUDA when available, and
full reproduction is GPU-oriented.

The README contains the canonical full reproduction order:

1. Train model zoos.
2. Collect activations and run the original Steps 3-7 pipeline.
3. Run P1 corrections and summaries.
4. Run supporting analyses and replication phases.
5. Generate figures and PDFs.

Because trained weights and result JSON are already committed, many reporting
and figure-generation tasks can run without retraining. Full clean
reproduction still requires GPU time and careful regeneration of ignored
alignment artifacts.

## Current Risks and Maintenance Gaps

- No pinned environment: exact package versions and CUDA/PyTorch combinations
  are implicit.
- No automated tests or CI: regressions in data shape, model forward pass,
  ablation hooks, or report schemas would be caught only by manual runs.
- Many analysis scripts duplicate extraction, ablation, bootstrap, and result
  aggregation logic.
- Some historical docs and scripts refer to older dimensions or intermediate
  plans; the current code uses `d_model = 64` for the main configs.
- Result provenance is mostly encoded by filenames, preregistrations, and
  narrative docs rather than a machine-readable experiment manifest.
- The repository is large for source control because it includes many model
  weights and generated outputs.
- Most scripts assume local relative paths and CUDA availability, which makes
  partial reproduction on CPU or fresh machines harder.
- The repo does not yet distinguish sharply between source files, canonical
  generated artifacts, exploratory outputs, and archival outputs.

## Potential Future Work

### Reproducibility and Engineering

- Add a pinned environment file and a short "known-good" CUDA/PyTorch matrix.
- Add smoke tests for tokenization, carry computation, model shape, component
  freezing, exact-match evaluation, activation extraction, and representative
  result JSON schemas.
- Add a lightweight CI path that runs CPU-only tests on tiny configs without
  training full zoos.
- Factor shared P1 utilities out of `step9_p1*.py` into a reusable module so
  future phases do not copy extraction and ablation code.
- Add an experiment manifest that records command, git commit, input artifacts,
  output paths, random seeds, and result checksums for each phase.
- Add checksum or artifact metadata for committed `model.pt`, eval sets, and
  major result files.
- Make scripts accept configurable `--device`, `--models-dir`,
  `--results-dir`, and `--eval-dir` flags consistently.
- Separate source, generated outputs, and archival artifacts more explicitly,
  possibly with a release bundle or external artifact store for weights.

### Research Extensions

- Replicate on additional algorithmic tasks beyond addition and mod-23
  arithmetic, such as multiplication, sorting, parentheses, copying, or modular
  composition tasks.
- Scale depth, width, number of heads, and training seeds to test whether the
  N-1 decodable-but-silent pattern survives larger architectures.
- Test whether the redundancy pattern appears in transformers trained without
  component-freezing perturbations.
- Compare Procrustes alignment against CCA, SVCCA-only, optimal transport, and
  nonlinear alignment methods on the same decision rules.
- Study whether hidden load depends on ablation type: mean ablation,
  resampling, causal scrubbing-style interventions, path patching, or
  activation steering.
- Investigate why complement directions concentrate in unembedding readspace
  while shared directions remain decodable but weakly causal at depth.
- Run more direct circuit-level analyses of which attention heads and MLPs
  write into shared versus complementary subspaces.
- Extend cross-model swap tests to deeper layers, additional token positions,
  and non-baseline model pairs.
- Quantify sample complexity: how many models, seeds, and activation examples
  are needed for stable shared/complement extraction.
- Explore whether the corrected A1/A2/A3 protocol applies to non-arithmetic
  mechanistic interpretability settings.

### Publication and Documentation

- Finish literature review and citation coverage for CKA, SVCCA, subspace
  interpretability, ablation confounds, redundancy/self-repair, and circuit
  universality.
- Convert the most important experimental claims into a concise checklist that
  maps preregistered hypotheses to result files and figure panels.
- Add a "minimum reproduction" guide that starts from committed weights and
  regenerates the main tables and figures without retraining.
- Add a "full reproduction" guide that starts from an empty artifact directory.
- Clarify which results are final, which are exploratory, and which were
  superseded by later bug fixes or preregistration amendments.

## Suggested Next Slice

The highest-leverage next engineering task is a reproducibility pass: add a
minimal environment file, CPU smoke tests for the core model/data/analysis
contracts, and a manifest for the committed artifacts. The highest-leverage next
research task is a non-addition replication using the corrected A1/A2/A3
protocol with the same preregistered structure.
