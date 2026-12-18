# Extrinsic apoptosis and conversion reaction model (Julia)

Code, data and saved results to reproduce the analyses and figures of:
**Nonlinear mixed-effects models and tailored parametrization schemes enable integration of single-cell and bulk data**

**Paper authors:** Dantong Wang, Manuel Huth, Fabian Fröhlich, Paul Stapor, Yannik Schälte, Roland Eils, Stefan M. Kallenberger, Jan Hasenauer

**Preprint:** bioRxiv, https://doi.org/10.64898/2026.04.06.716803  
**Paper:** DOI/URL: TBA  
**Archive:** https://doi.org/10.5281/zenodo.25383506  
**Code repository:** https://github.com/manuhuth/apoptosis_conversion_julia  
**MATLAB implementation:** https://github.com/ICB-DCM/Extrinsic-apoptosis-Conversion-reaction-model, archived at https://doi.org/10.5281/zenodo.18028185

---

## Purpose of this repository
This repository contains the Julia code, the data and the saved results used to generate the analyses, figures and tables of the manuscript. It is not intended as a general-purpose software package. A MATLAB implementation of the two models is archived separately under DOI 10.5281/zenodo.18028185.

Every computed figure and table of the manuscript (Figures 3 to 7, Supplementary Figures S1 to S7, Supplementary Tables S3 to S7) can be regenerated from the saved results in this repository on one machine. The fits can be rerun with the local run scripts (see "Rerunning the fits"). They are computationally expensive.

---

## Conceptual overview
The overview figure `img/conception.png` (Figure 1 of the manuscript) summarizes the framework:
- The three data types integrated in the study: single-cell time-lapse/time-to-event (SCTL), single-cell snapshot (SCSH) and population-average (PA) data.
- The two models used throughout the manuscript (conversion reaction model and extrinsic apoptosis model).
- The estimation pipeline: SCTL data enter through the first-order conditional estimation with interaction (FOCEI) approximation of NoLimits.jl, PA and SCSH data through Gauss-Hermite quadrature of the population moments, optimization with InteriorPointBFGS.jl, derivatives by ForwardDiff.

<img src="./img/conception.png"  />

---

## Repository structure and mapping to the paper
- `MixedEffectDataIntegration/`: Julia package (`Project.toml`, `Manifest.toml`, `src/`, experimental and synthetic data in `data/`) with the submodules `ExtrinsicApoptosis` and `ConversionReaction`.
- `conversion_reaction_model/`: one subfolder per figure or table of the conversion reaction model, plus `fits/` (fit scripts and saved fits).
- `extrinsic_apoptosis_model/`: the same for the extrinsic apoptosis model. Items that concern both models are stored here (Figure 3, Figure S1, Figure S3).
- `img/`: `conception.png` (Figure 1) and `icons/` (data-type icons used by the plot scripts).
- `install.jl`, `requirements.txt`: installation of the Julia environment and of the Python packages of the plot scripts.

Each item folder contains its scripts at the top level, `data/` (inputs), `results/` (saved results) and `figures/` (the figure files of the manuscript). Every file is stored once. A script that uses a file of another item reads it through a relative path. `file_info.txt` lists every script, the folders and these dependencies.

The last column of the table gives the runtime class of each item.
- **A** plot or table from saved results, seconds to minutes.
- **B** recomputation of the saved results, minutes to about one hour on a laptop.
- **C** hours on one machine.
- **D** days on one machine (parallelize over starts or tasks).

| Paper item | Folder | Script(s) | Runtime class |
|---|---|---|---|
| Figure 1 (overview) | `img/conception.png` | image only | - |
| Figure 2 (apoptosis model scheme) | not included | image only | - |
| Figure 3 (sigma points, Gauss-Hermite and Monte Carlo, both models) | `extrinsic_apoptosis_model/fig3_sigma_points_gauss_hermite_monte_carlo/` | `plot_figure3.py`, results with `run_all.sh` | A, results B |
| Figure 4 (conversion reaction model, seven data combinations) | `conversion_reaction_model/fig4_data_combinations/` | `plot_fig4_data_combinations.py`, `curves.jl`, fits in `conversion_reaction_model/fits/`, prediction errors from `figS4_tableS4_simulation_study/results/errors.csv` | A, curves B, fits C |
| Figure 5 (apoptosis model, data combinations) and Figure S5 (single-cell fits) | `extrinsic_apoptosis_model/fig5_figS5_data_combinations/` | `plot_figures.py`, `export_predictions.jl`, fits in `extrinsic_apoptosis_model/fits/` | A, exports C, fits D |
| Figure 6 (conversion reaction model profiles) | `conversion_reaction_model/fig6_profiles/` | `analyse_profile_checks.py`, `identifiability.py`, `plot_profiles.py`, `make_grids.py`, `profile.jl`, `reevaluate_tau.jl` | A, profiles D |
| Figure 7 (Hessian eigenvalues) | `extrinsic_apoptosis_model/fig7_hessian_eigenvalues/` | `hessian_floor.py`, `spectrum_five_rows.py`, `plot_spectrum.py`, `hessian.jl`, `hessian_all.jl`, `hessian_mc.jl`, `refit.jl` via `run_local.sh` | A, Hessians C per start |
| Figure S1 (gradient check, both models) | `extrinsic_apoptosis_model/figS1_gradient_check/` | `plot_figS1_gradient_check.py`, Julia scripts via `run_local.sh` | A, results C |
| Figure S2 (robustness of the inner optimization) | `extrinsic_apoptosis_model/figS2_inner_robustness/` | `analyse.py`, `study.jl` | A, study C |
| Figure S3 (multistart waterfalls, both models) | `extrinsic_apoptosis_model/figS3_multistart_waterfalls/` | `plot_figS3_multistart_waterfalls.py` | A |
| Figure S4 (interval width against noise) and Table S4 (conversion reaction model, parameter recovery) | `conversion_reaction_model/figS4_tableS4_simulation_study/` | `plot_ci_width_noise.py`, `make_table_s4.py`, `study.jl`, `collect.jl` | A, study D |
| Figure S6 and Table S5 (weighting, apoptosis model) | `extrinsic_apoptosis_model/figS6_tableS5_weighting/` | `analyse_apoptosis.py`, `plot_weighting.py` | A |
| Figure S7 and Table S6 (parameter recovery, apoptosis model) | `extrinsic_apoptosis_model/figS7_tableS6_recovery/` | `coverage.py`, `plot_recovery.py`, `study.jl`, `collect_results.py` | A, study D |
| Table S1, Table S2 | no computed result (model equations, data overview) | - | - |
| Table S3 (conversion reaction model estimates and intervals) | `conversion_reaction_model/tableS3_parameter_estimates/` | `tableS3_parameter_estimates.jl` | B (about 1 min) |
| Table S7 (apoptosis model estimates and intervals) | `extrinsic_apoptosis_model/tableS7_parameter_estimates/` | `table_s7.jl` | B (about 15 min) |
| Supplementary Results: inner optimization away from the estimate | `extrinsic_apoptosis_model/inner_optimization_away/` | `study.jl` via `run_local.sh`, `analyse.py` | study D |
| Supplementary Results: 27 near-best unweighted optima of the apoptosis model | `extrinsic_apoptosis_model/figS6_tableS5_weighting/` | `analyse_unweighted_near_best.py` | A |
| Supplementary Results: weighted against unweighted fit of the conversion reaction model | `conversion_reaction_model/weighting_unweighted_vs_weighted/` | `run_local.sh`, `collect.py`, `compare.jl` | analysis B, fits C |
| STAR Methods: Gauss-Hermite node check of the conversion moments | `conversion_reaction_model/node_check_gauss_hermite/` | `node_check.jl` | A |
| Fits, conversion reaction model (Figures 4, 6, S3) | `conversion_reaction_model/fits/` | `run_local.sh`, `collect.py` | C |
| Fits, apoptosis model (Figures 5, 7, S3, Tables S5 to S7) | `extrinsic_apoptosis_model/fits/` | `run_local.sh`, `collect_starts.py` | D |

---

## Requirements
**Julia:** 1.12 (tested with 1.12.2).  
**Python:** 3.14 (tested with 3.14.3) for the plot scripts, packages pinned in `requirements.txt`.  
**Julia packages:** the General registry versions fixed in `MixedEffectDataIntegration/Manifest.toml`, and two packages from GitHub, pinned to commits in `[sources]` of `Project.toml`:
- NoLimits.jl, `https://github.com/manuhuth/NoLimits.jl`, commit `75278dfe40e96dd3d6b9409380b04c4159fb88c5`.
- InteriorPointBFGS.jl, `https://github.com/manuhuth/InteriorPointBFGS.jl`, commit `ed307b3b6b9f6c9af31d4c94d3f7323f9630596f`.

The extrinsic apoptosis multistart and Figure 7 were computed with earlier versions of these two packages. The pinned versions reproduce the objective at the stored optima to about 1e-7.

The installation needs network access. The apoptosis Hessians and the sandwich computation need about 6 GiB of memory per process.

---

## Setup
Download and unpack the archive. Install the Julia environment from its top folder (about 7 minutes with an empty depot, including precompilation):
```shell
julia install.jl
```
`install.jl` activates `MixedEffectDataIntegration`, installs the pinned packages, precompiles, and checks that the installed NoLimits.jl and InteriorPointBFGS.jl are the pinned versions.

Python packages for the plot scripts:
```shell
python3 -m venv venv && venv/bin/pip install -r requirements.txt
```

Julia scripts are run from their folder with the package environment, for example
```shell
cd extrinsic_apoptosis_model/tableS7_parameter_estimates
julia -t 8 --project=../../MixedEffectDataIntegration table_s7.jl
```
The likelihood and gradient are threaded over cells, so Julia should be started with several threads (`-t 8`).

---

## Reproducing manuscript results

### Figures and tables from the saved results
Every plot script runs in place, independent of the working directory, and writes into the `figures/` and `results/` folders of its item. For example
```shell
cd extrinsic_apoptosis_model/fig5_figS5_data_combinations && python3 plot_figures.py         # Figure 5 and Figure S5
cd conversion_reaction_model/fig4_data_combinations && python3 plot_fig4_data_combinations.py # Figure 4
cd conversion_reaction_model/fig6_profiles && python3 analyse_profile_checks.py && python3 identifiability.py && python3 plot_profiles.py
cd extrinsic_apoptosis_model/fig7_hessian_eigenvalues && python3 hessian_floor.py && python3 spectrum_five_rows.py && python3 plot_spectrum.py
```
The command of each script is given in its header.

### Objective at the saved optimum
`tableS3_parameter_estimates.jl` first evaluates the objective at the saved optimum and writes the comparison with the stored value -72.806214390 to `results/objective_check.csv`. It then computes the sandwich intervals of Table S3. `table_s7.jl check` evaluates only the objective at the saved optimum and compares it with the reference value -52.776271209. Without `check`, it computes the sandwich intervals of Table S7.

A rerun of `tableS3_parameter_estimates.jl` reproduces its shipped files exactly. A rerun of `table_s7.jl` reproduces the estimate exactly and the objective to about 2e-7. The standard errors differ from the shipped ones by up to 0.8 % (median 0.002 %) because of threaded summation order and the tolerance of the inner mode solves. The shipped `results/` files are those of the manuscript.

### Rerunning the fits
Each fit is one local optimization from one start. The starts are independent, so a multistart is parallelized by running several starts at once (`run_local.sh` uses `xargs -P`, `NPAR` sets the number of parallel processes and `THREADS` the Julia threads per process). A single start is run with `./run_local.sh ROW k k` (apoptosis model, start `k` of the 600 start points), `bash run_task.sh SCEN k` (conversion reaction model, row `k` of `start_points_200.csv`) or `bash run_task.sh ARM k` (weighted or unweighted conversion fit).

| Fits | Command (from the folder) | Starts and settings | Expected runtime |
|---|---|---|---|
| Conversion reaction model, 7 data combinations | `cd conversion_reaction_model/fits && bash run_local.sh 8`, then `python3 collect.py` | 200 starts per combination (`MixedEffectDataIntegration/data/ConversionReaction/start_points_200.csv`), 1000 iterations, weighted, Gauss-Hermite 12 nodes, 1 thread per fit | about 200 s per fit with SCTL data, 13 s without, about 47 core-hours in total |
| Apoptosis model, 5 data combinations | `cd extrinsic_apoptosis_model/fits && NPAR=4 THREADS=8 ./run_local.sh sctl_pa 1 600` (rows `all`, `cd95`, `sctl_pa`, `sctl_scsh`, `pa_scsh`), then `python3 collect_starts.py out` | 600 starts per row (`MixedEffectDataIntegration/data/ExtrinsicApoptosis/start_points_600/`), 1000 iterations, weighted, Gauss-Hermite 6 nodes | 1 to 5 hours per start with SCTL data on 8 threads, minutes to 1 hour without, days in total |
| Conversion reaction model, weighted and unweighted fit | `cd conversion_reaction_model/weighting_unweighted_vs_weighted && bash run_local.sh 8`, then `python3 collect.py` and `julia -t 8 --project=../../MixedEffectDataIntegration compare.jl` | 50 starts per fit | about 250-310 s per start |
| Other studies | see the header of the scripts | the defaults of the scripts are the counts of the manuscript | see the runtime classes above |

The defaults of all scripts are the counts used for the manuscript. Where a script offers an environment variable for a count (for example `ITERATIONS`), smaller values give test runs only.

---

## Tested
The installation with an empty Julia depot, all plot scripts and the objective checks at the saved optima were rerun on macOS (Julia 1.12.2, Python 3.14.3) on a copy of this folder. The regenerated tables and figures are identical to the shipped files. Recomputing the saved results of runtime class B reproduces the shipped files exactly or up to small numerical differences. The fit and study scripts were run with reduced iterations or starts to check that they work.

## Not tested
- The full multistart fits, profiles and simulation studies (runtime classes C and D) were not rerun. The shipped results of these runs are those of the manuscript.
- `collect_results.py` of Figure S7 needs the raw output of all ten starts of a dataset and was run only on a partial raw output.

Limits of reproducibility are listed at the end of `file_info.txt`.

---

## License and usage
This repository is provided under the MIT License. See `LICENSE` for details.

---

## How to cite
Preprint: Wang D, Fröhlich F, Stapor P, Schälte Y, Huth M, Eils R, Kallenberger SM, Hasenauer J. Nonlinear mixed-effect models and tailored parametrization schemes enables integration of single cell and bulk data. bioRxiv (2026). https://doi.org/10.64898/2026.04.06.716803

Archive: Huth M. Nonlinear mixed-effects models and tailored parametrization schemes enable integration of single-cell and bulk data: Julia code, data and results. Zenodo (2026). https://doi.org/10.5281/zenodo.25383506

Paper DOI: TBA.
