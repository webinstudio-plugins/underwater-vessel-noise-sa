# South African vessel acoustics

Use the single notebook in `submission_writeup/` for an independent reproduction. The sources here support audit, individual stages and fast CPU inference. Start commands from the project root. Official files and usage conditions are on the [Zindi data page](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/data).

## Inputs

Keep the original files unchanged in `data/`. The scripts expect `acoustics_raw/` with the ten station files, checksum list, data dictionary, README and both metadata CSVs. The notebook also accepts the official archive instead of the extracted folder. The two challenge CSVs are required for final inference only. No external training data, AIS, coordinates, timestamp or station ID enter the predictor.

## CPU environment

The working copy uses a local CPU environment. In a separate copy, use 64-bit Python 3.12.10. Install PyTorch from the official CPU wheel index and the other pins in `requirements.txt`. Use a directory for temporary files and caches within the working copy. No GPU runtime is needed.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.local\uv'
$env:TEMP = Join-Path (Get-Location) '.local\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
uv venv --no-project --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --no-deps --default-index https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
~~~

All fitting and inference modules set an empty CUDA device list before package imports and require a CPU PyTorch build. The seed is 42. On PowerShell versions that remove empty environment variables, the project startup module and the first lines of Python enforce the empty value again.

## Reproduce

The local workflow supports direct Python execution, including Windows systems that disable PowerShell script files. No execution policy change is needed. From the project root, use the project interpreter for each command below.

~~~powershell
& .\.venv\Scripts\python.exe -B run_cpu.py test
~~~

In the stage list, `python` stands for that same interpreter. The optional `run_cpu.ps1` convenience wrapper uses the same Python launcher on systems that permit local PowerShell scripts.

* `python -B run_cpu.py infer` checks layout and reproduces the primary CSV from `models/submission_cpu.joblib`. Only load checkpoints created by this project. Weights are verified against the local fold manifest.
* `python -B run_cpu.py training` audits all inputs, recreates the controlled arrays and features, fits every primary fold and writes matched validation and unaltered station predictions. Allow several CPU hours. To resume a specific fold use `.\.venv\Scripts\python.exe -B src/train_and_eval.py --fold 13`. Fold 0 is the all-station early model.
* `python -B run_cpu.py transfer` runs the measured-reference stress tests, fits the independent exploratory time-only model, scores three paired views and writes a second file only if the SA criteria pass.
* `python -B run_cpu.py transfer-loso` repeats the broader reference comparison at all ten held sites. The analysis stage runs it automatically when the results are missing. Its outputs live in `outputs/transfer_loso/`. This study never changes the two submission models or reads the challenge CSVs. The standalone notebook includes both the time and station comparisons. The cross-recorder experiment is an additional diagnostic in the modular code.
* `python -B run_cpu.py cross` runs an additional exploratory experiment after the transfer stage. It uses different recorders, measured and simulated references, and an independent late-period comparison. It writes a prediction file only if the mean squared error across the three existing time views improves, the original-view RMSE penalty stays at or below 0.015, and RMSE improves by at least 0.003 on the extra trial. These checks compare with the broader transfer model. They cannot establish leaderboard rank.
* `python -B run_cpu.py analysis` builds the statistics, five figures, HTML and PDF after both model stages. HTML printing uses WeasyPrint 70.0 with Pango, Georgia and Times New Roman. PDF checks use pypdf 7.3.1, pdfplumber 0.11.11 and Poppler. Local printing dependencies are in the workspace. The analysis notebook creates the embedded HTML without requiring any print libraries. A fresh analysis includes ten additional station fits for the broader model.
* `python -B run_cpu.py notebook` regenerates the standalone notebook. `python -B run_cpu.py test` runs the invariant and data checks. `python -B run_cpu.py all` runs the stages above. Use `python -B run_cpu.py replay --slot fresh_check` to retrain and compare outputs in an empty directory inside `.local/`. Use a new slot name for a new run.
* `python -B run_cpu.py verify` requires a completed full check, PDF and analytical outputs. It builds the participant report, private review archive and checksum list, then recomputes the validation statistics separately. Its independent input check also runs with `python -B src/audit_lineage.py` after the two station studies.

## Audit trail

The early, calibration and late periods are defined inside each station, with a one-hour exclusion gap. Calibration is divided again for fitting the blend and for interval scaling. Exact raw window IDs have the form `S01.R01.20171005T101600`. The numeric site comes from the leading source token, the recorder number is the one-based row in `recorders.csv`, and the suffix is the original export timestamp. A controlled example adds the split and draw index. `cache/windows.parquet` maps each ID to recorder, start, last observed minute, provenance files and observed support. `cache/*_design.parquet` lists background IDs, donor IDs, masks, type, draw, imposed share and parameters. Per-window missingness is preserved in the cached arrays.

The single notebook rebuilds its own weights. Keep `data/`, `cache/`, `outputs/` and `.local/` private. The challenge measurements are for competition use only. The [challenge rules](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge) govern sharing. All timing uses the original export clock. The paper’s pressure measures are relative and cannot establish calibrated sound pressure, ship count, ship size or natural vessel presence.

`outputs/lineage_audit.json` records the independent source check. It indexes the original recorder files by timestamp, compares every cached 25-band minute to the release, then looks for identical signals across sites and periods. In each saved mixture it recomputes the energy share from the ratio of background to total energy on the retained cells. Rounding limits follow the precision of the saved dB values. The stored mixture count includes reuse of the same background and imposed share under the secondary training procedure.

## Reading the station outputs

* `pressure_by_site.csv` supplies the map and Table 1. Its level is the median of all observed **minute** levels inside eligible windows, each formed by summing linear energy in the six bands from 50.1 to 158.5 Hz. `burden` is the mean fraction of excess over the louder flank for coherent peaks, including zeros for windows that fail the screen. Unverified hydrophone and recorder calibration limits cross-site level comparisons.
* `pressure_intervals.csv` gives intervals for the window means of excess, prediction and smooth baseline. The ancillary level field here is the median of **window medians**. Date and week resampling keep repeated observations together. Limits are unavailable when fewer than five clusters support a cell. Hour and month refer to the start of each eligible window.
* `profile_by_group.csv` uses all screened minute records, including minutes that do not fill a window. Levels are centred within recorder and sites contribute equally when observed. The port comparison covers Richards Bay, Durban and Saldanha Bay. The coastal comparison covers Cape Recife, Bird Island and St Croix. The release identifies sites with candidate coordinates. It supplies no verified habitat boundaries, traffic counts or chart of legal protection.
* `field_ranks.csv` compares paired events with controls from the same recorder and day. A value of 0.5 corresponds to half of events ranked above controls, counting ties half. This fraction describes the response to peaks at 20 and 25.1 Hz, neither of which enters estimation. A higher value cannot establish the source of a peak.
