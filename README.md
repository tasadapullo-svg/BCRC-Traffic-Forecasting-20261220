# BCRC for traffic speed forecasting

**When do downstream traffic observations improve asymmetric prediction intervals for freeway speeds at congestion onset?**

## Current analysis · SCI R4

[Figures and tables](paper/SCI_R4/00_R4_Review.pdf) · [Individual files, plot data and audit](paper/SCI_R4/) · [Study protocol](results_m5/protocol.txt) · [Experiment outputs](results_m5/README.md)

On I-24W, the prespecified Graph WaveNet comparison used a one-minute grid and a five-minute horizon. Calibration selected zero gain for both downstream rules. All three methods had mean loss 0.85017 across 995,952 targets. Fixing the physical gain at one raised onset coverage from 56.10% to 66.77% and increased overall loss to 0.86313. The physical correction reduced loss against both controls in 60 CTM test scenarios. This result applies to the simulated setting.

Use R4 for the current manuscript. Figure 7 compares backbones on both grids. Table S7 reports computing costs. For the bounded California comparisons see Figure 3 and Table S2.

To rebuild, copy the entire paper/SCI_R4 directory next to the repository folder named BCRC-Traffic-Forecasting-20261220. Regenerate the prediction caches as described in the experiment instructions and follow the README in the 06 directory of the copy. Raw radar files and prediction caches are excluded. SHA256SUMS in directory 07 covers the distributed R4 files.

## Historical analyses · R2 and R3

The [SCI R3 figure and table review](paper/SCI_R3/) accompanies the archived R2 workflow below. With identical output bounds, the saved California intervals match asymmetric CQR-PID exactly at all three horizons. The original p-values below compare against the unbounded implementation. The [diagnostic results](i24_audit.json) separate event triggers from dynamic wave alignment and record a zero-difference GPU replay after matching input strides. Historical flags remain in the original tables.

### Additional westbound radar observations

[M5.1 results and reproduction instructions](results_m5_1/README.md) cover causal one- and five-minute grids, station quality and retrospective queue-front estimates. Of 89 temporally separated episodes, 55 yielded an upstream propagation estimate. These observations describe the traffic process. They do not measure a forecasting gain.

The [manifest](data_external/radar_FAST_R3/manifest.csv) lists 49 days from 11 September through 29 October 2023 and one overlap day on 13 November. These are 50 westbound mileposts from the [Vanderbilt FAST RDS raw archive](https://vanderbilt.app.box.com/s/w0x5qxua9u8b6hi225w8xn2l5gm36upf/folder/334090660405). They are excluded from the historical figures. Preserve missing values and exclude provider-smoothed columns. No independent hardware health flag is supplied.

Raw provider files stay local. With requests, pandas and numpy installed, run `python data_external/radar_FAST_R3/fetch.py` to retrieve the listed days. With the original 13 November R3 file under data_external/radar, run `python data_external/radar_FAST_R3/verify.py` to rebuild the manifest and [lane comparison](data_external/radar_FAST_R3/overlap.json). Compare regenerated hashes with the committed manifest.

This repository accompanies a study of observability-aware conformal calibration for highway speed forecasts. It records how interval width, missed speed drops and warning changes vary across traffic conditions. The primary evidence is the **SCI R2** analysis of METR-LA, PEMS-BAY and both directions of Tennessee I-24.

**Start with the [404 metric checks](paper/audit/metrics.csv), [paired tests](paper/audit/tests.csv) and [backbone table](paper/audit/table.csv).** The figures and CSV files can be read directly on GitHub. The sample archive is complete in revisions that contain [samples/index.json](samples/index.json).

## Results at 60 minutes

Graph WaveNet, five-minute grid. Lower net loss is better. The 95% intervals describe BCRC loss. The two-sided tests compare BCRC with asymmetric CQR-PID.

| Test series | Valid station-times | BCRC loss | 95% block interval | Holm-adjusted p | Blocks |
|---|---:|---:|---:|---:|---:|
| METR-LA | 1,240,051 | 0.9524 | 0.9247–0.9836 | 0.0050 | 24 |
| PEMS-BAY | 3,376,208 | 0.9219 | 0.8740–0.9670 | 0.0050 | 37 |
| I-24 westbound | 30,183 | 0.7098 | 0.4641–1.0659 | 0.3133 | 6 |
| I-24 eastbound | 27,969 | 1.0155 | 0.8581–1.1846 | 1.0000 | 6 |

The two California series show small differences from asymmetric CQR-PID (Cliff’s delta −0.059 and −0.032). Neither I-24 comparison establishes a difference at 0.05. Results depend on the comparator, dataset and calibration setting. The analysis does not establish a causal effect of the wave component or a benefit from human intervention.

## Evidence by figure

| Figure | Question | Data and analysis |
|---|---|---|
| [1](paper/Fig1_SCI.png) | How are forecasts calibrated? | [Calibration implementation](results_step4_final_package/m4_obs_aware_core.py), [method diagram](paper/audit/Fig1.pdf) |
| [2](paper/Fig2_SCI.png) | How do pooled and station-level speed distributions differ? | [Counts](paper/audit/summary.csv), [stations](paper/audit/stations.csv), [density curves](paper/audit/kde.csv), [bin sensitivity](paper/audit/Fig2_sensitivity.csv) |
| [3](paper/Fig3_SCI.png) | How do coverage, width and loss change with horizon? | [Estimates and intervals](paper/audit/metrics.csv), [51 comparisons](paper/audit/tests.csv) |
| [4](paper/Fig4_SCI.png) | What happens at a speed drop? | [36 target times at sensor 717486](paper/audit/Fig4_event.csv), 5 June 2012 |
| [5](paper/Fig5_SCI.png) | How does the wave front move? | [Seven stations](paper/audit/Fig5_front.csv), [one-minute experiment](results_step4_final_package/review7/short.json) |
| [6](paper/Fig6_SCI.png) | What changes under review costs and missing sensors? | [27 cost settings](paper/audit/gate.csv), [40 outage rows](paper/audit/outage.csv) |
| [7](paper/Fig7_SCI.png) | How sensitive are results to backbone and runtime? | [Table](paper/audit/table.csv), [PDF](paper/audit/table.pdf), [CPU control](results_step4_final_package/review7/control.json) |

The [audit directory](paper/audit/) includes print PDFs and [PNG checksums](paper/audit/files.csv). In Figure 2 the series IDs 0–4 denote METR-LA, PEMS-BAY, I-24W five-minute, I-24W one-minute and I-24E five-minute data. The columns old05 and old01 preserve earlier counts.

## Reproduce the statistics without training

Use a full checkout for the sample audit. Allow about 9 GB of free space for Git history, working files and restored arrays. Python 3.14 was used for the audit. The commands below assume an activated Python environment.

~~~sh
git clone --depth 1 https://github.com/tasadapullo-svg/BCRC-Traffic-Forecasting-20261220.git
cd BCRC-Traffic-Forecasting-20261220
python -m pip install -r requirements.txt
python restore.py
cd results_step4_final_package/review7
python verify.py
cd ../..
~~~

[restore.py](restore.py) reconstructs 179 original NPZ files from deduplicated ZIP records in samples/. Each record and each restored file is checked against SHA-256. A differing existing file stops restoration. The records need no Git LFS client. [verify.py](results_step4_final_package/review7/verify.py) recomputes 404 estimates and intervals, checks denominators and tests, and writes metrics.csv and tests.csv under generated/Fig1-7_核查与矢量/. A successful run leaves an empty list in review7/problems.txt. The tolerance against four-decimal source results is 0.00011.

## Regenerate Figures 1–7

From the repository root, after restoring the arrays, run the following commands. The first downloads the four California inputs if absent and verifies their SHA-256 values. Preprocessed Tennessee arrays are included. The original rendering used Times New Roman on Windows. Fonts and software versions can change pixels or image metadata.

~~~sh
python inputs.py --fetch
cd results_step4_final_package/review7
python revision.py data check 1 2 3 4 5 6 7 final
cd ../..
python check_paper.py
~~~

The output directory is generated/SCI_R2/. [check_paper.py](check_paper.py) checks the seven archived PNG hashes, compares RGB pixels with the regenerated images, compares ten CSV tables and checks every outage estimate against seeds 42, 123 and 2026. The archived PDFs and images in paper/ remain unchanged.

## Data sources and preprocessing

[inputs.csv](inputs.csv) records the expected paths, byte sizes and SHA-256 values of eleven third-party inputs. Original source files remain with their providers. This archive includes the processed radar grids, measurements used for evaluation, model outputs and analysis tables.

* **California.** Semin Kwak, [PEMS-BAY and METR-LA in csv, v6](https://doi.org/10.5281/zenodo.5724362). Two speed matrices and two graph adjacency files. See also [Li et al., DCRNN, ICLR 2018](https://github.com/liyaguang/DCRNN). Use only verified adjacency files when loading pickle data. The study uses the last 8,064 five-minute steps for the California analyses described here.
* **Tennessee.** Tennessee Department of Transportation, [I-24 MOTION data access](https://i24motion.org/access_data), Tennessee Radar Detector Data, 13–19 November 2023. To rebuild the grids, place the seven original Region 3 daily R3_TSS files in data_external/radar/YYYY-MM-DD/ as listed in inputs.csv. Run python inputs.py --radar to verify all eleven files. The radar source differs from the I-24 trajectory dataset. Five-minute grids are in [data_processed](data_processed/) and one-minute grids in [data_m1](results_step3_falsification/data_m1/). I-40 arrays are retained from preprocessing.

## Experiment provenance

Use a separate checkout for training or preprocessing because the research scripts write to their original result locations. The audit dependencies above cover saved predictions. Training additionally uses PyTorch, scikit-learn and a Parquet engine such as PyArrow. The archived runs use chronological training, validation, calibration and test windows.

1. [scripts](scripts/) contains the C03 radar aggregation, C04 checks, C05–C07 attribution and stress experiments, and M1–M4 drivers. Run c03_tennessee_radar_audit.py before m1_data_and_dip_audit.py when rebuilding radar grids. Intermediate audits, residuals, ablations and per-sample Parquet files are in [results_step3_falsification](results_step3_falsification/).
2. [results_step4_final_package](results_step4_final_package/) contains the earlier M4 A–F outputs and calibration core. Earlier values differ from the subsequent rerun. Use the [comparison](paper/prior_vs_rerun.csv) to trace changes. Do not combine earlier values with R2 figures.
3. [review7](results_step4_final_package/review7/) contains the rerun scripts and evidence. From that directory rerun.py produces run.json and Graph WaveNet samples, short.py handles the one-minute persistence control, dltest.py exports Quantile-DLinear samples, ctrl.py records the control and bench.py benchmarks calibration. The standard Graph WaveNet uses 10 epochs with batch size 64 on California data and 20 epochs with batch size 32 on I-24. Training variability can affect estimates. The audit reproduces saved predictions without retraining.

## Reading the samples and tests

The raw, dl and short filename prefixes indicate Graph WaveNet, Quantile-DLinear and persistence. Horizons are in steps. A step is five minutes for raw and dl and one minute for short. The arrays include target speed (y), validity mask (m), current speed (c), lower and upper bounds (l, u), and where available point forecast (p), reference width (w), time index (t) and block losses (b). Speeds are in mph. The bench archives hold timing and memory observations.

* A shock onset requires current speed above 55 mph, target speed below 45 mph and a drop of at least 15 mph. State groups can overlap. The 40 mph front-tracking threshold serves a separate purpose.
* Net loss weights lower misses by 10 and upper misses by 1, adds half the width divided by the reference width floored at 1 mph, and charges 0.3 for a change in the lower-bound warning state.
* Intervals use 2,000 time-block resamples, summing numerators and denominators before division. Paired sign flips weight blocks equally. Holm correction is applied within each dataset. The nine exploratory one-minute comparisons use Bonferroni correction.
* The five-minute-ahead persistence comparison has 22 versus 4 hits among 153 events, with six blocks and unadjusted p = 0.25. All 27 gate settings produced zero reviews. Outage seeds vary the input mask only.
* The strict GPU zero-difference diagnostic failed for I-24W Quantile-DLinear (maximum difference about 7.63e-6). A limited CPU check returned zero. The GPU flag remains in the table. Runtime covers calibration alone on 325 simulated stations.

## Citation and reuse

For reproducibility, cite this repository with the exact commit hash obtained from git rev-parse HEAD and cite the original data providers separately. No publication DOI or software license is asserted here. The original datasets retain their respective terms.
