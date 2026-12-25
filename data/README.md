# MAGNE data

These processed research files accompany *Tracking aircraft engine EGT margin across maintenance events with geometry and finite-dimensional memory*. They are sufficient to use the training and analysis entry points without access to the operational database.

## Using the Zenodo archive

The [Zenodo dataset (v1.0)](https://doi.org/10.5281/zenodo.25364071) consists of **ten independent ZIP archives**. Download `MAGNE-data-v1.0-part01-of-10.zip` through `MAGNE-data-v1.0-part10-of-10.zip` and extract them all into the same empty directory. Each archive contributes files to a single `data/` directory. Leave the inner `.csv.gz` and `.npz` files compressed. See the [extraction example](https://github.com/OrigamiSL/MEGNE#zenodo-data-archive) for the complete procedure.

Part 01 contains `data/MANIFEST.csv` and an earlier copy of this guide that refers to a single ZIP. The manifest covers the 77 research files and the archived README. The repository's `SHA256SUMS` covers the 77 research files. If you cloned the repository, you already have those files. Run `python reproduce.py --verify` from the repository root after installing the dependencies.

CSV files have a header row and comma-separated fields. Read gzip-compressed tables with `pandas.read_csv` and NumPy archives with `numpy.load(..., allow_pickle=False)`. JSON files contain engine lists or fitted parameters. The PyTorch checkpoints are used by the inference and geometry scripts. Calendar dates use `YYYY-MM-DD`, with times appended as `HH:MM:SS` where available. Durations are in days unless otherwise indicated.

## Observations and events

[observations.csv](observations.csv) contains 33,459 take-off records for 46 physical engines, 48 installations and 16 aircraft. Engine, aircraft and installation keys are pseudonyms. All calendar fields share a shifted time origin, preserving elapsed times, event order and gaps. The manuscript and the reproduction scripts use the same pseudonyms and shifted dates. E022 is the Fig. 4a example. Figs. 1 and 5 use the same two installations of E006. No lookup table back to operational identifiers is included.

| Fields | Meaning |
| --- | --- |
| `physical_engine_id`, `installation_id`, `aircraft_id`, `engine_position` | Engine, installation, aircraft and mounting position |
| `observation_datetime`, `observation_index` | Shifted observation time and within-installation index |
| `days_since_install`, `delta_days_since_previous` | Installation age and elapsed interval in days |
| `wash_datetime`, `wash_interval_id`, `prior_wash_count`, `has_wash`, `days_since_wash` | Most recent wash and interval descriptors. A missing wash time denotes no applicable prior wash. |
| `wash_since_previous`, `wash_events_since_previous`, `same_day_as_wash` | Event flags and count between observations |
| `ZT49` | High-pressure-turbine discharge total temperature under the recorded operating conditions |
| `ZPCN12`, `ZPCN25` | Fan and core rotational speeds |
| `ZVSV`, `ZVBV` | Variable stator-vane and bleed-valve positions |
| `ZVB1F`, `ZVB1R`, `ZVB2F` | N1-tracked front and rear vibration amplitudes and N2-tracked front amplitude |
| `ZPHSF`, `ZPHSR` | N1-tracked phase angles at the front and rear pickups |
| `target_egthdm_c` | Assessed EGT margin in °C. Used as a label and for the one initial reference. |
| `initial_egthdm_c`, `initial_observation_datetime`, `initial_installation_id`, `is_initial_reference`, `days_since_initial_observation` | First reference per physical engine and elapsed days |

[wash_events.csv](wash_events.csv) lists 412 individual wash events, including the installation, engine, time and wash number. Multiple events can occur within one interval. [splits/](splits/) records the four physical-engine splits. Each JSON defines `fit`, `validation`, `outer_train` and `test`. All records for an engine stay together.

## Reuse the estimates

Each [predictions](predictions/) NPZ stores six arrays of length 33,413. Row order follows the observations file after excluding the 46 initial references. The five `seed_2026` through `seed_2030` arrays are independent estimates. The `ensemble` array is the synchronized feedback result. All values are in °C.

```python
import numpy as np
import pandas as pd

obs = pd.read_csv("data/observations.csv")
scored = obs.loc[obs.is_initial_reference.eq(0)].copy()
with np.load("data/predictions/MAGNE.npz", allow_pickle=False) as results:
    scored["estimate_c"] = results["ensemble"]
error = (scored.estimate_c - scored.target_egthdm_c).abs()
print(error.mean(), error.groupby(scored.physical_engine_id).mean().mean())
```

## Supporting files

* [checkpoints/](checkpoints/) holds the selected MAGNE weights, scalers, initialization parameters and split metadata. Only predictions are retained for ablation models.
* [controls/](controls/) includes the illustrative Fig. 2 series and distances, segment coordinates, measured pair responses, selected wash events, daily availability mask and heatmap values, recorded pre/post pairs, propagation coefficients, dimensionless probe grid and controlled mixture inputs. The thermal response mixtures are synthetic. The wash assessments are empirical.
* [compression/](compression/) contains the fixed order-16 response parameters and initial and event coefficients in °C for each fold. This is a separate reference from the order sensitivity ensemble.
* [case/](case/) contains the two processed input tables and the published Fig. 5 comparator curve. The reference and score flags, report dates and wash-local indices apply only to this comparator. The `restart` mask selects the pre-first-wash segment of installation II. The `wash` and `reinstallation` masks select the two local views.
* [expected/](expected/) contains the unrounded Extended Data values and single-seed metrics used as numerical checks. The default workflow obtains the estimates from the prediction arrays.

The [reproduction guide](https://github.com/OrigamiSL/MEGNE#paper-results) links every experimental figure and Extended Data table to its inputs and commands.

