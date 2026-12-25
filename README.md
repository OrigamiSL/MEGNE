# MAGNE

**Tracking aircraft engine EGT margin across maintenance events with geometry and finite-dimensional memory**

The Maintenance-Aware Geometric Neural Estimator (MAGNE) tracks an aircraft engine's exhaust gas temperature (EGT) margin from flight sensor measurements, wash times and one initial margin per physical engine. The model combines geometry-driven attention, wash-response memory and recursive Gaussian fusion. The repository is named `MEGNE` and the model is named `MAGNE`.

[Data and dictionary](data/README.md) · [Paper results](#paper-results) · [Training](#training) · [References](REFERENCES.md) · [BibTeX](references.bib)

## Start here

Clone this repository and run the commands from its root. The Git checkout includes the processed data, predictions and selected MAGNE weights. If you cloned this repository, you can skip the [Zenodo download](#zenodo-data-archive). The workflows require no access to the operational database, TeX or PowerPoint.

```bash
git clone https://github.com/OrigamiSL/MEGNE.git
cd MEGNE
conda create -n magne python=3.11 pip -y
conda activate magne
python -m pip install -r requirements.txt
python reproduce.py --verify
```

The last command runs on CPU. It recomputes numerical results from the archived estimates, trained weights and controlled experiments, recreates Figs. 1–5 (see [Paper results](#paper-results) for file formats), and writes the six Extended Data tables as full-precision CSVs to `outputs/paper/`. It verifies the data files against [SHA256SUMS](SHA256SUMS), checks the archived [reference values](data/expected/) and cross-checks positional derivatives with PyTorch autograd. Use `python reproduce.py` to regenerate outputs without these checks.

For training or inference on an NVIDIA GPU, the study environment used Python 3.11.4, PyTorch 2.1.0 with CUDA 11.8 and an RTX 3090. For this environment, install the CUDA wheel before the remaining requirements in a fresh environment.

```bash
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

CPU inference is supported with `--device cpu`. GPU mixed precision and floating-point reductions introduce small differences between runs and platforms. Use the included predictions when comparing against exact reported numbers.

## Zenodo data archive

**Version 1.0** | [Zenodo DOI 10.5281/zenodo.25364071](https://doi.org/10.5281/zenodo.25364071). The DOI becomes active when the record is published.

The Zenodo copy contains the same 77 research files as this repository. To use it, download **all ten ZIP files**, from `MAGNE-data-v1.0-part01-of-10.zip` through `MAGNE-data-v1.0-part10-of-10.zip`. Each ZIP contains a different subset of the `data/` directory and can be extracted independently. The README inside part 01 refers to the original single ZIP. Follow the ten-file instructions here for this release.

1. Save all ten ZIPs in one folder. Extract each ZIP into the **same empty directory**, preserving the paths inside each archive. Keep the inner `.csv.gz` and `.npz` files compressed.
2. You should have one `data/` directory containing `observations.csv`, `wash_events.csv` and the other files listed below. Part 01 includes `data/MANIFEST.csv` with file sizes, SHA-256 hashes and dimensions where applicable.
3. To run the code with this copy, place the extracted `data/` directory alongside `reproduce.py` in a clean checkout. Back up any local changes first. After installing the [dependencies](#start-here), run `python reproduce.py --verify` from the repository root.

For example, from the directory containing all ten ZIPs, the following Python code extracts them into a new folder called `MAGNE-v1.0`:

```python
from pathlib import Path
from zipfile import ZipFile

parts = [Path(f"MAGNE-data-v1.0-part{i:02d}-of-10.zip") for i in range(1, 11)]
missing = [p.name for p in parts if not p.is_file()]
if missing:
    raise FileNotFoundError(", ".join(missing))

destination = Path("MAGNE-v1.0")
destination.mkdir()
for part in parts:
    with ZipFile(part) as archive:
        archive.extractall(destination)
```

| Path after extraction | Format and contents |
| --- | --- |
| `data/observations.csv` | 33,459 take-off observations, 32 columns, ten sensor channels and reference EGT margins in °C. Each row belongs to one installation of a physical engine. |
| `data/wash_events.csv` | 412 wash records with engine, installation, date and wash number. Multiple washes can fall between observations. |
| `data/splits/` | Four JSON files with lists of engine identifiers for fitting, validation, outer training and testing. |
| `data/predictions/` | One NumPy NPZ file per model configuration, 20 in total. Each contains the five single-seed estimates and the feedback ensemble. |
| `data/checkpoints/` | 20 PyTorch PT files for MAGNE, one per fold and seed. |
| `data/controls/`, `data/compression/` | CSV, gzip-compressed CSV, JSON and NPZ inputs for the controlled comparisons and wash-response analyses in Figs. 2 and 3. |
| `data/case/` | Two gzip-compressed input tables and one CSV of known-reference estimates and window flags for Fig. 5. |
| `data/expected/` | Six CSV files with unrounded results for Extended Data Tables 1–5 and the single-seed analysis. |

Engine, aircraft and installation identifiers are pseudonyms. All dates share a common shift that preserves elapsed times. To align a prediction array with the observations, keep rows with `is_initial_reference == 0` in their original order. This leaves 33,413 estimates per array. The [data dictionary](data/README.md) explains the fields and includes a Python example.

## Paper results

The main evaluation covers 33,413 non-initial observations. MAGNE obtained an **observation-level MAE of 3.2112 °C** and an **engine-balanced MAE of 3.0729 °C**. Fold MAEs were 3.4801, 2.9539, 2.3576 and 4.0286 °C. Engine-balanced MAE gives equal weight to each engine's MAE. Observation-level MAE gives equal weight to each scored observation.

In Fig. 3b, MAGNE has a strictly lower MAE than the marginal $W_2$ variant on **33 of 46 engines**. The script also reports a separate comparison that treats absolute MAE differences of at most 0.1 °C as ties. Under that rule, MAGNE has lower MAE on 32 engines, comparable MAE on 3 and higher MAE on 11.

| Paper item | Calculation and data | Generated files under `outputs/paper/` |
| --- | --- | --- |
| Fig. 1 | E006 flight sensors, reference EGT margins and recorded washes from the Fig. 5 case, combined with the MAGNE schematic | `Figure1.svg`, `Figure1_history.csv`, optional PDF and PNG |
| Fig. 2a,b | Illustrative sequences P0–P3, local standardization, marginal $W_2$ distances and common geometry from `data/controls/gdnn_*.csv` | `Figure2.pdf`, `Figure2.png` |
| Fig. 2c and Extended Data Table 1 | Four contrasts on 96 sensor segments, five channels and five models trained with different seeds. Average within engine before taking the mean and sample s.d. across engines. | `Table1.csv` |
| Fig. 3a–d and Extended Data Table 2 | Estimated versus reference EGT margins, paired engine errors, engine distributions, fold results and all 15 representation comparisons | `Figure3.pdf`, `Figure3.png`, `engines.csv`, `folds.csv`, `Table2.csv`, `members.csv` |
| Fig. 4a | Daily median margins relative to the preceding seven days for 17 selected examples, E022 history and 327 complete assessment pairs | `Figure4.pdf`, `Figure4.png` |
| Fig. 4b | Normalized exponential responses and maximum normalized error. The axes use scaled elapsed time $\lambda_c u$ and relative decay rate $\lambda/\lambda_c$. The largest learned ratio $\rho/\lambda_c$ across the 20 checkpoints is 0.89469. | `basis_error.csv` |
| Fig. 4c and Methods | Three-mode mixtures at 3, 20 and 120 days. Reconstruct the fixed order-16 reference from initial and event coefficients, then truncate the same expansion. | `truncation.csv` and console diagnostics |
| Fig. 4d and Extended Data Table 3 | Observation-level MAE overall, following postwash observation gaps and after closely spaced washes, for memory orders 0, 1, 2, 4, 8 and 16 | `Table3.csv`, `scored.csv.gz` |
| Fig. 5 | E006 history, wash and reinstallation windows, known-reference estimates and observation calendar | `Figure5.pdf`, `Figure5.png`, `case.csv`, `case_metrics.csv` |
| Extended Data Table 4 | Observation intervals and installation ages stratified by each fold's fitting-set quantiles | `Table4.csv` |
| Extended Data Table 5 | Equal-weight averages across gaps, for returning observations 1, 2–5, 6–10 and 11–20 | `Table5.csv` |
| Extended Data Table 6 | Minimum absolute difference between positional derivatives for each fold and seed, computed across four first-layer temporal-attention heads and 45 pairs of positions per head | `Table6.csv` |

### How Fig. 1 relates to Fig. 5

**Fig. 1a uses the same engine history as Fig. 5a.** Both cover E006 across installations I006 and I007, including all ten recorded washes. The curve in Fig. 1a shows the reference EGT margins. Fig. 5 compares the reference with the two models. Fig. 1a includes the initial margin used to start tracking. The other 723 timestamps and reference values are checked against `case.csv` when the figures are generated.

[overview.py](overview.py) reads `data/observations.csv` and `data/wash_events.csv`. It standardizes each channel using the weighted median and interquartile range of the outer training engines in fold 4, clips the colour scale at ±2 and uses a shared margin scale across installations. The heat map and margin curve use the same linear elapsed-time axis. Grey bands mark gaps longer than seven days, including 250 days within installation I and 514 days between installations. The temperature and fan-speed insets show the same gaps within their selected windows. The temperature trend is smoothed separately on each uninterrupted segment. Both phase-angle windows correspond to the distributional shape inset. The circular insets show the third and fourth washes. The fourth is the wash examined in Fig. 5b. The small sensor displays in Fig. 1b,c also use E006.

The script inserts the regenerated data graphics into [the fixed framework layout](overview_layout.svg) and writes a self-contained SVG. If Chrome, Chromium or Edge is installed, it also exports `Figure1.pdf` and `Figure1.png`. Set `MAGNE_BROWSER` to the browser executable if it is outside the standard locations. The SVG requires no browser installation to generate. [figures.py](figures.py) exports Figs. 2–5 as PDF and PNG. The figures use the same engine identifiers and shifted dates as the manuscript. Typography and layout can differ.

### Geometry controls

```bash
python -m scripts.experiments.geometry_mechanism_validation.final_geometry_controls
python reproduce.py --pairs outputs/geometry/all_pair_summaries.csv --verify
```

This optional calculation runs on CPU with the 20 frozen MAGNE checkpoints. It extracts the same ten-observation segments and evaluates location shift, rescaling, shape change at matched moments and reversal of nonlinear temporal evolution at identical empirical marginals. The controlled channel varies while the other channels and installation age remain fixed. The first temporal-attention kernel gives D1, D2 and D3. The comparisons using squared marginal $W_2$ distances and standardized Volterra features (Volterra) use the same pairs. The default workflow reads the archived pair results instead.

### Wash analyses

The recorded histories include 325 intervals between washes within engine observation spans. The median is 99 days and 95.1% exceed 30 days. In Fig. 4b, $\lambda_c$ is the centre of the decay-rate interval and $\rho$ is its half-width. In Fig. 4c the mean absolute truncation differences for orders 3, 4 and 8 are 0.015086, 0.0085936 and 0.002068 °C. Order 4 first meets the 0.01 °C mean-distortion budget. [bounds.py](bounds.py) computes the separate continuous-time certificate of 0.15254855 °C. The reference coefficients come from the retained order-16 analysis with seed 2029. This calculation holds the reference fixed. Table 3 compares separately trained models.

* **Postwash observation gaps**. Use the first gap of at least seven days within a postwash interval, with the preceding reading no later than day 7 and resumption no later than day 14. Score the first three days from resumption, excluding the upper endpoint. There are 28 observations across 8 events.
* **Closely spaced washes**. The preceding wash was at most 30 days earlier. Score days 0 to 7 after the latest wash, excluding day 7. There are 100 observations across 16 events. Both analyses stay within the current wash interval and installation.
* **All long gaps**. Table 5 uses 109 gaps of at least seven days with twenty returning observations, including 26 gaps containing a wash. It has a different denominator from Fig. 4d.

These are retrospective scenario analyses. Candidate time windows were explored using the recorded results.

## Training

### Replay the fitted MAGNE ensemble

```bash
python train.py replay --device cuda:0
```

This restores all 20 selected checkpoints from [data/checkpoints](data/checkpoints/). It writes individual estimates and synchronized ensemble predictions from five models by fold, then combines the four held-out folds into `outputs/replay/MAGNE.npz`. Supply `--folds 1` for a single fold. The printed MAEs summarize the new inference run.

### Fit all models from scratch

```bash
python train.py fit --device cuda:0
python reproduce.py --predictions outputs/fit --out outputs/retrained
```

The first command runs **20 configurations × 4 folds × 5 seeds** sequentially. It writes each selected state dictionary, validation trace and held-out estimates under `outputs/fit/<model>/fold_<n>/`. Completed folds with `estimates.csv.gz` are reused. Supply a new `--out` directory for an independent run. A model's combined NPZ is written once all four folds exist. The second command expects the complete set of 20 NPZ files. It uses the frozen geometry controls, analytic reference and case comparator unless overridden separately.

To run a subset, use any of the following commands. Each invocation defaults to all four folds. The complete-model key MAGNE also represents order four.

```bash
python train.py fit --models MAGNE --device cuda:0
python train.py fit --models wasserstein2 volterra2 euclidean manhattan cosine
python train.py fit --models nonstationary timemixer cfc smolk tphate
python train.py fit --models only_d1 only_d2 only_d3 no_gdnn
python train.py fit --models p_0 p_1 p_2 p_8 p_16
```

| Model keys | Experimental change |
| --- | --- |
| `MAGNE` | GDNN, four-state wash memory, sensor correction and recursive Gaussian fusion |
| `wasserstein2`, `only_d1` | Distribution statistics and their causal differences. Wasserstein includes quantiles, D1 retains means and standard deviations. |
| `volterra2` | First- and second-order normalized feature interactions |
| `euclidean`, `manhattan`, `cosine` | Alternative comparisons of learned content |
| `nonstationary`, `timemixer`, `cfc`, `smolk`, `tphate` | Alternative historical encoders adapted to the observation model |
| `only_d2`, `only_d3` | Quantile shape or conditional-representation contribution alone |
| `no_gdnn` | Sensor-free model using the initial margin and wash history |
| `p_0` | Remove wash modelling and associated correction pathways |
| `p_1`, `p_2`, `p_8`, `p_16` | Resize the wash-response representation at its actual order |

Use `python train.py check --device cpu --folds 1` for a short construction and forward-pass check. The validation protocol assigns all installations of an engine to one split. Fitting-set records define the scalers and observation initialization. Each fold has the same split for seeds 2026–2030. The outer test groups contain 12, 10, 12 and 12 engines.

Each run uses 20 epochs, eight engines per batch, chunks of 64 and up to 200 past readings. AdamW uses a learning rate of 0.0003 and weight decay of 0.0001. Observation models use five initial observation-likelihood epochs. Sensor-free training skips that stage. Selection minimizes validation MSE averaged equally across engines. The selection window closes after five consecutive epochs without strict improvement and at least five eligible epochs. Ties retain the earlier checkpoint. The paper runs used validation scores for the final checkpoint decisions. Earlier exploration of selection rules included inspection of test trajectories.

At each observation, the ensemble averages the five estimates in physical units and feeds the shared margin back into each model. Other state coordinates remain private. The Table 2 single-seed columns report the mean and sample standard deviation of the five independent fourfold MAEs. An average of their saved trajectories does not reproduce feedback inference.

### Known-reference comparison for Fig. 5

```bash
python reference.py --device cuda:0
python reproduce.py --reference outputs/reference/reference.csv --out outputs/new_case
```

Fig. 5 uses a separately trained known-reference model with access to expert-assessed postwash reference margins. The two inputs in [data/case](data/case/) preserve the original twelve-channel input streams and the alternative initialization after reinstallation. Training uses fold 4, seed 2026, a 30-epoch ceiling, patience 5, validation mean per-engine RMSE and a refit on the outer training engines. The archived runs selected 16 and 24 epochs. The displayed curve keeps 622 original estimates and uses the restart model only for the 101 observations in the second installation before its first wash. The first reference margin after reinstallation resets the time origin for the known-reference model. MAGNE keeps the original engine-level initialization. The first installation excludes the supplied first point. Postwash references are retrospective and some precede the availability of their report in this comparison.

Run `python reference.py --check --device cpu` to exercise both data paths without fitting. The default results workflow uses the archived curve. The wash window has 29 points and MAEs of 1.51 °C for MAGNE and 5.16 °C for the comparator. The interruption across installations lasted 513.88 days.

## Code map and references

* [magne/](magne/) contains the GDNN backbone, signal processing, observation, memory and filtering components.
* [scripts/experiments/](scripts/experiments/) contains the model variants, auxiliary objectives, synchronized ensemble and geometry controls. [train.py](train.py) selects the final routes.
* [sage/](sage/) and [scripts/evaluation/](scripts/evaluation/) implement the case comparator.
* [positional_response.py](positional_response.py) checks the positional-response condition of Theorem 2 at a length-ten zero segment. Run `python positional_response.py --verify` to regenerate Table 6 on CPU.
* [reproduce.py](reproduce.py) defines the cohort, metrics, scenario windows and table calculations. Generated files stay in `outputs/` and leave the archived data unchanged.

The [full reference list](REFERENCES.md) and [BibTeX file](references.bib) contain all 47 references in manuscript order, including the dataset. The code license is provided in [LICENSE](LICENSE). This is a research implementation. No operational certification is implied.

