# EECS E6893 Final Project — Handover


## 1. Completed Work

Data collection, cleaning, zone-hour aggregation, weather and policy integration, EDA, congestion pricing analysis, feature engineering, Spark MLlib prediction, weather enhancement, feature ablation, robustness analysis, D3 dashboard, SQL assistant, policy RAG and LLM evaluation.

## 2. Folder Structure

| Folder | Contents |
|---|---|
| 01_Notebooks | Final versions of Part 1–4 only; the old Project_Setup.ipynb is not required |
| 02_Data_Backups | Step 03–10 ZIP backups, plus optional Step 02 backup if available |
| 03_Dashboard | 12_Dashboard_Website.zip and optionally its extracted contents |
| 04_Policy_Documents | Seven official TLC/MTA/NYC policy PDFs used in Part 4 |
| 05_Handover | README.md and the latest 16_Project_Handover_Backup.zip |

Keep notebook outputs and original ZIP filenames. Do not rename internal archive paths.

## 3. Key Results

| Item | Value |
|---|---:|
| Raw taxi records | 89,892,322 |
| Strictly valid taxi records | 83,151,970 |
| Taxi zones | 263 |
| Zone-hour records before feature filtering | 4,614,072 |
| Final modeling records | 4,171,180 |
| Training records | 3,098,403 |
| Validation records | 580,704 |
| Test records | 492,073 |
| Primary predictors | 60 |
| Additional weather predictors | 16 |

| Test metric | Original LR | Weather-enhanced LR |
|---|---:|---:|
| MAE | 4.0448 | 4.0373 |
| RMSE | 11.8504 | 11.8541 |
| R² | 0.956767 | 0.956741 |
| WAPE (%) | 20.3151 | 20.2777 |

Weather-enhanced LR was selected using validation MAE. Its improvement is small; RMSE and R² are slightly worse on the test period.

Part 4 used hybrid retrieval and 38 evidence passages, including 34 official document chunks. The 48-question evaluation reported the following:

| Metric | Rule-based + retrieval | Qwen + tools |
|---|---:|---:|
| SQL accuracy | 100% | 15.79% |
| Retrieval source hit rate | 100% | 0% |
| Citation hit rate | 100% | 39.58% |
| Abstention precision | 100% | 20% |
| Abstention recall | 100% | 100% |
| P50 latency (ms) | 1.49 | 1451.70 |
| P95 latency (ms) | 25.04 | 3671.13 |

These are results on the existing question set, not general semantic accuracy. The LLM requires improvement. See `results/part4_summary.json` inside the Step 16 archive.

## 4. Running Notebooks in Google Colab

1. Open https://colab.research.google.com/ and choose File > Upload notebook (or the Upload tab in the notebook opening dialog).
2. Select the required `.ipynb` file from `01_Notebooks`.
3. Connect to the runtime. Use CPU for Spark processing and T4 GPU, if available, for Qwen or LSTM. Select Runtime > Change runtime type before uploading data, since changing runtime may erase local files.
4. Run cells from top to bottom using the play button or Shift+Enter. When a cell calls `files.upload()`, click Choose Files in its output and select the requested ZIPs or PDFs from the local computer. No sidebar upload or Google Drive mount is required.
5. When a cell calls `files.download()`, save the output to the local computer. If the call is commented out, remove the leading `#` and run that cell only when needed.
6. Save the notebook with outputs. Use File > Download > Download .ipynb to keep a local copy.

Colab's `/content` storage is temporary. After a runtime reset, restore the necessary archives again. Do not assume notebooks share a runtime.

## 5. Environment Setup and Part 1–4 Reproduction Guide

No local installation of Python, Java, Spark or Jupyter is required when using Google Colab. Dependencies must be available in each Colab runtime. Installing a package in one runtime does not install it in another runtime.

The final Part 1 already includes `Environment Setup`, which checks and installs PySpark 4.0.5 if necessary, before creating project directories and initializing Spark. Do not run the older `Project_Setup.ipynb` (it installs PySpark 3.5.3). If starting Part 2, Part 3 or a Spark-based Part 5 in a fresh runtime, run this cell before importing PySpark:

```python
%pip install -q pyspark==4.0.5
```

If an incompatible version has already been imported, restart the runtime after installation and then run the notebook from the beginning, before uploading large files. If Spark fails to start, check `!java -version` (Spark 4 requires a compatible Java runtime, such as Java 17). Common scientific packages are usually available in Colab; install missing packages as needed (e.g., `geopandas` for Part 1 or `statsmodels` for Part 2). The environment instructions are based on code inspection, not a new end-to-end run on a fresh runtime.

For Part 4, install missing RAG/LLM libraries in a new code cell at the top of the notebook, before Step 11, if needed:

```python
%pip install -q pypdf rank_bm25 sentence-transformers transformers accelerate
```

This is a reproduction aid; there is no need to modify the submitted notebooks or rerun successful experiments. Colab normally supplies PyTorch and common data libraries. Choose a GPU runtime before uploads if reproducing the local LLM evaluation.

### Exact upload and download map

Full reproduction is optional. The following map is based on the final notebook code. Use exact archive filenames, without browser-added duplicate suffixes such as `(1)`.

| Notebook | Steps | Upload point and files | Downloads |
|---|---|---|---|
| Final_Project1.ipynb | 1–6 | No manual input uploads; downloads raw and external data through code | 02 (optional), 03, 04, 05, 06 |
| Final_Project2.ipynb | 7–8 | Near the top, `# Upload backup archives`: 05 and 06 ZIPs | 07, 08 |
| Final_Project3.ipynb | 9–10 | Step 9.2, `# Upload feature engineering backup`: 08 ZIP only | 09, 10 |
| Final_Project4.ipynb | 11–16 | Step 11.2: 05, 06, 07, 09, 10 ZIPs; Step 14.1: seven PDF documents | 12, 16 |

### Part 1 — Setup, download, cleaning, aggregation, external data and EDA

Use the final `Final_Project1.ipynb` (the cleaned revision previously named `Final_Project1(2).ipynb`). Open it in Colab and use CPU. Run Environment Setup first, then the project directory and Spark initialization cells. Steps 2–6 download and process data in the same runtime. No manual data upload is required. Allow sufficient disk space and internet access for all 24 monthly TLC Parquet files and the external datasets.

| Download location | ZIP filename | Notes |
|---|---|---|
| 2.3 Optional Data Backup | `02_Data_Download_Backup.zip` | Optional; download call is commented out. Contains results and zone lookup, not the 24 raw Parquet files. |
| Step 3, after Data Quality Visualization | `03_Data_Quality_Backup.zip` | Active download call |
| 4.7 Aggregated Dataset Backup | `04_Zone_Hour_Backup.zip` | Active download in following cell |
| 5.13 External Data and Integrated Dataset Backup | `05_External_Data_Backup.zip` | Active download in following cell |
| 6.10 Exploratory Data Analysis Backup | `06_EDA_Backup.zip` | Active download in following cell |

Keep the existing backups; downloading them again is only necessary if reproducing or changing the experiments. Part 1 does not need the separate setup notebook.

### Part 2 — Policy analysis and feature engineering

Use CPU. If the runtime is fresh, install PySpark as described above before running the notebook. Run the initial project environment cell, then the cell labeled `# Upload backup archives`. Click **Choose Files** and select both `05_External_Data_Backup.zip` and `06_EDA_Backup.zip` together. Run the restore and validation cells. The restored dataset should have 4,614,072 rows, 263 zones, 17,544 hours and 83,151,970 strict pickups. Continue through Steps 7 and 8. Download `07_Policy_Analysis_Backup.zip` at Step 7.8 and `08_Feature_Engineering_Backup.zip` at Step 8.8 if regenerating these outputs.

### Part 3 — Baseline ML and enhancement

Use CPU; install PySpark first if the runtime is fresh.

- At Step 9.2 (`# Upload feature engineering backup`), select `08_Feature_Engineering_Backup.zip`.
- Step 9 restores the data and trains the baseline models; Step 10 reuses those files for enhancement and ablation.
- Download `09_Machine_Learning_Backup.zip` and `10_Model_Enhancement_Backup.zip` only if regenerating the experiments. Existing backups can be used instead.

### Part 4 — Dashboard, SQL, RAG and evaluation

Use a T4 GPU if available for local Qwen inference. Install missing dependencies before the first cell.

At Step 11.2, select these five files together (or only those requested as missing):

- `05_External_Data_Backup.zip`
- `06_EDA_Backup.zip`
- `07_Policy_Analysis_Backup.zip`
- `09_Machine_Learning_Backup.zip`
- `10_Model_Enhancement_Backup.zip`

At Step 14.1, with `UPLOAD_POLICY_DOCUMENTS=True`, upload the seven original PDFs from `04_Policy_Documents` directly, not as a ZIP: Yellow Taxi Data Dictionary, Trip Record User Guide, TLC Taxi Fare, TLC Congestion Surcharge, NYC Congestion Pricing Program, TLC Industry Notice 24-10, and MTA Congestion Pricing Factsheet.

At Step 14.3, use `ENABLE_LOCAL_LLM=True`, `ENABLE_REMOTE_LLM=False`, and `RUN_LLM_EVAL=True` to reproduce the local Qwen evaluation. The model and embedding weights may require internet access for download. No paid API is required. Run Step 14.4 and Step 15 for evaluation. At Step 12.3, uncomment `files.download(str(website_zip))` to export the dashboard (or run `files.download(str(website_zip))` in a separate cell in the same runtime); Step 16.2 downloads the handover archive. The existing website ZIP can be used without regenerating it.

Expected downloads: `12_Dashboard_Website.zip` and `16_Project_Handover_Backup.zip`. Existing final copies are already supplied.

## 6. Recommended Starting Point for the Third Contributor

There is no need to rerun Parts 1–4 before starting GPU/LSTM/streaming work. Create a new Colab notebook (suggested name: `Final_Project5.ipynb`) and restore only the relevant archives:

| Task | Suggested input |
|---|---|
| LSTM | 08 feature backup; 09 and 10 for comparison results |
| GPU aggregation benchmark | 04/05 for existing reference aggregates; raw trip Parquet or a documented raw subset for the actual aggregation benchmark |
| Structured Streaming | Raw trip Parquet for trip replay; 04/05 for reference counts |
| Airflow / integration | Existing notebooks, backup files and Step 16 handover archive |
| Dashboard review | 12 website ZIP (extract and open index.html locally) |
| SQL/RAG review | 16 handover ZIP; Part 4 notebook for executable assistant code |

Example restore cell for a new Colab notebook (upload only the archives required by the task):

```python
from pathlib import Path
from zipfile import ZipFile
from google.colab import files

root = Path('/content/EECS6893_Final_Project')
root.mkdir(parents=True, exist_ok=True)

uploaded = files.upload()
for name in uploaded:
    if not name.lower().endswith('.zip'):
        continue
    with ZipFile(name) as archive:
        assert archive.testzip() is None, name
        archive.extractall(root)
    print('Restored:', name)
del uploaded
```

Use this example for trusted Step 04–10 project archives with project-relative paths. Extract the Step 12 website and Step 16 handover archives into separate folders, not directly over the project root.

## 7. Key Project Paths

All paths below are relative to `/content/EECS6893_Final_Project/`.

| File or directory | Purpose |
|---|---|
| `data/processed/enriched_zone_hour_dataset.parquet` | Enriched panel (Step 5) |
| `data/features/model_features.parquet` | Modeling features and chronological splits (Step 8) |
| `data/features/extended_weather_features.parquet` | Weather predictors (Step 8) |
| `data/features/feature_metadata.json` | Feature definitions (Step 8) |
| `models/preprocessing_pipeline/` | Spark preprocessing (Step 9) |
| `models/linear_regression/` | Original LR (Step 9) |
| `models/random_forest/` | RF (Step 9) |
| `models/gradient_boosted_trees/` | GBT (Step 9) |
| `results/machine_learning/test_model_comparison.csv` | Baseline test metrics (Step 9) |
| `models/enhanced_models/` | Enhancement and ablation pipelines (Step 10) |
| `results/model_enhancement/final_model_test_predictions.parquet` | Final predictions (Step 10) |
| `results/model_enhancement/final_enhancement_summary.json` | Final model configuration and metrics (Step 10) |

## 8. Suggested Remaining Work

- GPU acceleration with measured CPU/GPU speedup, including transfer overhead.
- LSTM demand prediction and comparison with existing baselines.
- Spark Structured Streaming using chronological trip replay.
- Airflow DAG and final system integration.
- Final report, presentation and demo (joint work).

Confirm the revised allocation with all three members. The original proposal assigned some integration tasks differently.

## 9. Environment and Limitations

- Google Colab, Python, PySpark 4.0.5, Spark MLlib, D3.js, SQLite, BM25/dense retrieval and Qwen2.5-1.5B-Instruct.
- Colab and SQLite replace the proposed GCP/BigQuery architecture. Local inference is not a deployed LLM endpoint. Public hosting remains separate.
- Preserve chronological splits: train through June 2025, validation July–September 2025, test October–December 2025 (with existing history/DST filtering). Do not tune on the test set.
- Build LSTM sequences within each zone in time order; do not bridge missing hours without explicit treatment.
- Historical demand and weather availability require verification for real-time deployment. Upstream weather interpolation may use future observations.
- CRZ comparisons are observational; nonparallel pre-trends and spillovers limit causal interpretation.
- CPU/GPU benchmarks must use comparable workloads, data, repetitions and hardware documentation.
- The Step 16 archive contains the dashboard and assistant data/results, not all earlier training data, model weights or original policy PDFs. Keep the other backups.
- Open the extracted dashboard in a browser to verify interactions before the demo.

## 10. Final Handover Checklist

- [ ] `01_Notebooks/Final_Project1.ipynb` (latest cleaned revision with Environment Setup)
- [ ] `01_Notebooks/Final_Project2.ipynb`
- [ ] `01_Notebooks/Final_Project3.ipynb`
- [ ] `01_Notebooks/Final_Project4.ipynb` (latest policy PDF and LLM run)
- [ ] `02_Data_Backups/03_Data_Quality_Backup.zip`
- [ ] `02_Data_Backups/04_Zone_Hour_Backup.zip`
- [ ] `02_Data_Backups/05_External_Data_Backup.zip`
- [ ] `02_Data_Backups/06_EDA_Backup.zip`
- [ ] `02_Data_Backups/07_Policy_Analysis_Backup.zip`
- [ ] `02_Data_Backups/08_Feature_Engineering_Backup.zip`
- [ ] `02_Data_Backups/09_Machine_Learning_Backup.zip`
- [ ] `02_Data_Backups/10_Model_Enhancement_Backup.zip`
- [ ] `03_Dashboard/12_Dashboard_Website.zip`
- [ ] `04_Policy_Documents/` — all seven original PDFs
- [ ] `05_Handover/16_Project_Handover_Backup.zip`
- [ ] `05_Handover/README.md` — this guide

Optional: Step 02 summary backup. Keep `Project_Setup.ipynb` locally as an early test; it is not part of the required handover. The checklist is a packing guide, not confirmation that every archive is present on the recipient's computer. Preserve notebook outputs and original archive names.
