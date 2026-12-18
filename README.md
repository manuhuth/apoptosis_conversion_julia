# Extrinsic apoptosis and conversion reaction models in Julia

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25383506.svg)](https://doi.org/10.5281/zenodo.25383506)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.04.06.716803-b31b1b.svg)](https://doi.org/10.64898/2026.04.06.716803)
[![Julia 1.12](https://img.shields.io/badge/Julia-1.12-9558b2.svg)](https://julialang.org)
[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, data and saved results for the analyses, figures and tables of

> **Nonlinear mixed-effects models and tailored parametrization schemes enable integration of single-cell and bulk data**  
> Dantong Wang, Manuel Huth, Fabian Fröhlich, Paul Stapor, Yannik Schälte, Roland Eils, Stefan M. Kallenberger, Jan Hasenauer

Every computed figure and table of the manuscript can be regenerated from the saved results on a single machine. The fits and simulation studies behind these results can be rerun with the included scripts and take hours to days.

| Resource | Link |
|---|---|
| Paper | to be added after publication |
| Preprint | [bioRxiv, doi 10.64898/2026.04.06.716803](https://doi.org/10.64898/2026.04.06.716803) |
| Archive of this repository | [Zenodo, doi 10.5281/zenodo.25383506](https://doi.org/10.5281/zenodo.25383506) |
| Source code | [github.com/manuhuth/apoptosis_conversion_julia](https://github.com/manuhuth/apoptosis_conversion_julia) |
| MATLAB implementation | [github.com/ICB-DCM/Extrinsic-apoptosis-Conversion-reaction-model](https://github.com/ICB-DCM/Extrinsic-apoptosis-Conversion-reaction-model), archived at [doi 10.5281/zenodo.18028185](https://doi.org/10.5281/zenodo.18028185) |

## Overview

<p align="center">
  <img src="img/conception.png" alt="Overview of the modelling framework, Figure 1 of the manuscript" width="820">
</p>

The framework integrates single-cell time-lapse or time-to-event data (SCTL), single-cell snapshot data (SCSH) and population-average data (PA) into nonlinear mixed-effects models. It is applied to a conversion reaction model and to an extrinsic apoptosis model. SCTL data enter the objective through the first-order conditional estimation with interaction (FOCEI) of [NoLimits.jl](https://github.com/manuhuth/NoLimits.jl). PA and SCSH data enter through Gauss-Hermite quadrature of the population moments. The objective is minimized with [InteriorPointBFGS.jl](https://github.com/manuhuth/InteriorPointBFGS.jl) using derivatives from ForwardDiff.jl.

## Quick start

All commands start in the top folder of the repository.

1. Install the Julia environment. This needs network access and takes about 7 minutes with an empty Julia depot.
   ```shell
   julia install.jl
   ```
   The script activates `MixedEffectDataIntegration`, installs the pinned packages, precompiles them and checks the versions of NoLimits.jl and InteriorPointBFGS.jl.

2. Install the Python packages of the plot scripts.
   ```shell
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Regenerate a figure from the saved results, for example Figure 5 and Figure S5.
   ```shell
   cd extrinsic_apoptosis_model/fig5_figS5_data_combinations
   python3 plot_figures.py
   ```

4. Evaluate the objective of the apoptosis model at the saved optimum.
   ```shell
   cd extrinsic_apoptosis_model/tableS7_parameter_estimates
   julia -t 8 --project=../../MixedEffectDataIntegration table_s7.jl check
   ```

Plot scripts run from any working directory and write into the `figures/` and `results/` folders of their item. Julia scripts are run from their folder with the package environment and several threads, because the likelihood and its gradient are threaded over cells. The header of every script gives its command.

## Repository layout

```text
.
├── MixedEffectDataIntegration/   Julia package with the submodules ConversionReaction and ExtrinsicApoptosis
│   ├── src/
│   └── data/                     experimental and synthetic data, start points
├── conversion_reaction_model/    one folder per manuscript item, fits/
├── extrinsic_apoptosis_model/    one folder per manuscript item, fits/, items that show both models
├── img/                          conception.png (Figure 1) and the data-type icons of the plots
├── install.jl                    installation of the Julia environment
├── requirements.txt              Python packages of the plot scripts
└── file_info.txt                 every script with its inputs and dependencies
```

Each item folder holds its scripts at the top level, its inputs in `data/`, its saved results in `results/` and the figure files of the manuscript in `figures/`. Every file is stored once. A script that uses a file of another item reads it through a relative path.

## Manuscript items

The tables below list the scripts that regenerate each item from the saved results. The scripts that recompute the saved results are listed in `file_info.txt`. The runtime column gives the class of the listed scripts and, in parentheses, the class of the recomputation.

| Class | Runtime |
|---|---|
| A | seconds to minutes |
| B | minutes to about one hour on a laptop |
| C | hours on one machine |
| D | days on one machine, parallelized over starts or tasks |

### Conversion reaction model

Folders in [`conversion_reaction_model/`](conversion_reaction_model).

| Item | Folder | Scripts | Runtime |
|---|---|---|---|
| Figure 4 | [`fig4_data_combinations`](conversion_reaction_model/fig4_data_combinations) | `plot_fig4_data_combinations.py` | A (B) |
| Figure 6 | [`fig6_profiles`](conversion_reaction_model/fig6_profiles) | `analyse_profile_checks.py`, `identifiability.py`, `plot_profiles.py` | A (D) |
| Figure S4, Table S4 | [`figS4_tableS4_simulation_study`](conversion_reaction_model/figS4_tableS4_simulation_study) | `plot_ci_width_noise.py`, `make_table_s4.py` | A (D) |
| Table S3 | [`tableS3_parameter_estimates`](conversion_reaction_model/tableS3_parameter_estimates) | `tableS3_parameter_estimates.jl` | B, about 1 min |
| Weighted and unweighted fit, Supplementary Results | [`weighting_unweighted_vs_weighted`](conversion_reaction_model/weighting_unweighted_vs_weighted) | `collect.py`, `compare.jl` | B (C) |
| Gauss-Hermite node check, STAR Methods | [`node_check_gauss_hermite`](conversion_reaction_model/node_check_gauss_hermite) | `node_check.jl` | A |
| Multistart fits for Figures 4, 6 and S3 | [`fits`](conversion_reaction_model/fits) | see [Rerunning the fits](#rerunning-the-fits) | C |

### Extrinsic apoptosis model

Folders in [`extrinsic_apoptosis_model/`](extrinsic_apoptosis_model). Figures 3, S1 and S3 show both models and are stored here.

| Item | Folder | Scripts | Runtime |
|---|---|---|---|
| Figure 3 | [`fig3_sigma_points_gauss_hermite_monte_carlo`](extrinsic_apoptosis_model/fig3_sigma_points_gauss_hermite_monte_carlo) | `plot_figure3.py` | A (B) |
| Figure 5, Figure S5 | [`fig5_figS5_data_combinations`](extrinsic_apoptosis_model/fig5_figS5_data_combinations) | `plot_figures.py` | A (C) |
| Figure 7 | [`fig7_hessian_eigenvalues`](extrinsic_apoptosis_model/fig7_hessian_eigenvalues) | `hessian_floor.py`, `spectrum_five_rows.py`, `plot_spectrum.py` | A (C per start) |
| Figure S1 | [`figS1_gradient_check`](extrinsic_apoptosis_model/figS1_gradient_check) | `plot_figS1_gradient_check.py` | A (C) |
| Figure S2 | [`figS2_inner_robustness`](extrinsic_apoptosis_model/figS2_inner_robustness) | `analyse.py` | A (C) |
| Figure S3 | [`figS3_multistart_waterfalls`](extrinsic_apoptosis_model/figS3_multistart_waterfalls) | `plot_figS3_multistart_waterfalls.py` | A |
| Figure S6, Table S5 | [`figS6_tableS5_weighting`](extrinsic_apoptosis_model/figS6_tableS5_weighting) | `analyse_apoptosis.py`, `plot_weighting.py` | A |
| Figure S7, Table S6 | [`figS7_tableS6_recovery`](extrinsic_apoptosis_model/figS7_tableS6_recovery) | `coverage.py`, `plot_recovery.py` | A (D) |
| Table S7 | [`tableS7_parameter_estimates`](extrinsic_apoptosis_model/tableS7_parameter_estimates) | `table_s7.jl` | B, about 15 min |
| Near-best unweighted optima, Supplementary Results | [`figS6_tableS5_weighting`](extrinsic_apoptosis_model/figS6_tableS5_weighting) | `analyse_unweighted_near_best.py` | A |
| Inner optimization away from the estimate, Supplementary Results | [`inner_optimization_away`](extrinsic_apoptosis_model/inner_optimization_away) | `run_local.sh`, then `analyse.py` | D |
| Multistart fits for Figures 5, 7, S3 and Tables S5 to S7 | [`fits`](extrinsic_apoptosis_model/fits) | see [Rerunning the fits](#rerunning-the-fits) | D |

Figure 1 is [`img/conception.png`](img/conception.png). Figure 2 and Tables S1 and S2 show the model scheme, the model equations and the data overview and contain no computed results.

### Saved optima

`table_s7.jl check` evaluates the objective of the apoptosis model at the saved optimum and compares it with the reference value -52.776271209. Without `check` the script computes the sandwich intervals of Table S7. `tableS3_parameter_estimates.jl` compares the objective of the conversion reaction model at the saved optimum with the reference value -72.806214390, writes the comparison to `results/objective_check.csv` and then computes the sandwich intervals of Table S3.

A rerun reproduces Table S3 exactly. For Table S7 it reproduces the estimate exactly and the objective to about 2e-7, and the standard errors differ by up to 0.8 % (median 0.002 %) because of the threaded summation order and the tolerance of the inner mode solves. The files in `results/` are those of the manuscript.

## Rerunning the fits

Each fit is one local optimization from one start. The starts are independent, so `run_local.sh` runs several of them in parallel. `NPAR` sets the number of parallel processes and `THREADS` the number of Julia threads per process.

| Fits | Commands in the folder | Starts and settings | Runtime |
|---|---|---|---|
| Conversion reaction model, 7 data combinations, [`conversion_reaction_model/fits`](conversion_reaction_model/fits) | `bash run_local.sh 8`<br>`python3 collect.py` | 200 starts per combination, 1000 iterations, weighted objective, Gauss-Hermite with 12 nodes, 1 thread per fit | about 200 s per fit with SCTL data and 13 s without, about 47 core-hours in total |
| Apoptosis model, 5 data combinations, [`extrinsic_apoptosis_model/fits`](extrinsic_apoptosis_model/fits) | `NPAR=4 THREADS=8 ./run_local.sh sctl_pa 1 600`<br>`python3 collect_starts.py out` | 600 starts per combination, 1000 iterations, weighted objective, Gauss-Hermite with 6 nodes | 1 to 5 hours per start with SCTL data on 8 threads, minutes to 1 hour without, days in total |
| Conversion reaction model, weighted and unweighted fit, [`conversion_reaction_model/weighting_unweighted_vs_weighted`](conversion_reaction_model/weighting_unweighted_vs_weighted) | `bash run_local.sh 8`<br>`python3 collect.py`<br>`julia -t 8 --project=../../MixedEffectDataIntegration compare.jl` | 50 starts per fit | about 250 to 310 s per start |

The first argument of the apoptosis `run_local.sh` selects the data combination (`all`, `cd95`, `sctl_pa`, `sctl_scsh`, `pa_scsh`), the other two the range of starts. A single start is run with `./run_local.sh ROW k k` for the apoptosis model, `bash run_task.sh SCEN k` for the conversion reaction model and `bash run_task.sh ARM k` for the weighted and unweighted conversion fit. The start points are stored in `MixedEffectDataIntegration/data/ConversionReaction/start_points_200.csv` and `MixedEffectDataIntegration/data/ExtrinsicApoptosis/start_points_600/`.

The defaults of all scripts are the counts used in the manuscript. Smaller values of count variables such as `ITERATIONS` give test runs only. The commands of the remaining studies are given in the headers of their scripts.

## Requirements

- Julia 1.12, tested with 1.12.2.
- Python 3.14 for the plot scripts, tested with 3.14.3, with the packages pinned in `requirements.txt`.
- The Julia packages in the versions of `MixedEffectDataIntegration/Manifest.toml`. Two of them are installed from GitHub at fixed commits, [NoLimits.jl at 75278df](https://github.com/manuhuth/NoLimits.jl/commit/75278dfe40e96dd3d6b9409380b04c4159fb88c5) and [InteriorPointBFGS.jl at ed307b3](https://github.com/manuhuth/InteriorPointBFGS.jl/commit/ed307b3b6b9f6c9af31d4c94d3f7323f9630596f), set in `[sources]` of `Project.toml`.
- About 6 GiB of memory per process for the apoptosis Hessians and the sandwich computation.

The apoptosis multistart and Figure 7 were computed with earlier versions of NoLimits.jl and InteriorPointBFGS.jl. The pinned versions reproduce the objective at the saved optima to about 1e-7.

## Citation

Please cite the paper. Until it is published, cite the preprint, which appeared under an earlier title. To cite the code, data and results, cite the archive.

```bibtex
@article{Wang2026preprint,
  author  = {Wang, Dantong and Fr{\"o}hlich, Fabian and Stapor, Paul and Sch{\"a}lte, Yannik and Huth, Manuel and Eils, Roland and Kallenberger, Stefan M. and Hasenauer, Jan},
  title   = {Nonlinear mixed-effect models and tailored parametrization schemes enables integration of single cell and bulk data},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.04.06.716803}
}

@software{Huth2026archive,
  author    = {Huth, Manuel},
  title     = {Nonlinear mixed-effects models and tailored parametrization schemes enable integration of single-cell and bulk data: Julia code, data and results},
  publisher = {Zenodo},
  version   = {1.0},
  year      = {2026},
  doi       = {10.5281/zenodo.25383506}
}
```

## License

MIT License, see [`LICENSE`](LICENSE).
