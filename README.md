# Big Data-Driven NYC Taxi Demand Analysis and Prediction Using Apache Spark and Machine Learning

**Columbia University — EECS E6893 Big Data Analytics, Fall 2026**  
**Group 15 | Project ID: 202612-15**

| Team member | Columbia UNI |
| --- | --- |
| Qiangqiang Shang | qqs2000 |
| Yixi Li | yl6186 |
| Ziyi Lyu | zl3708 |

## 1. Project Overview

This project develops an integrated big data analytics system for New York City yellow taxi demand using trip records from January 2024 to December 2025. Apache Spark is used to process large-scale trip data, construct hourly demand observations by taxi zone, integrate external information, and prepare features for forecasting.

The project addresses four main objectives:

- Analyze temporal and spatial patterns of yellow taxi pickup demand.
- Examine demand changes associated with congestion pricing in the Congestion Relief Zone (CRZ) relative to Manhattan North.
- Predict one-hour-ahead taxi pickups using historical baselines, machine learning and LSTM models.
- Integrate GPU benchmarking, historical streaming replay, workflow orchestration, interactive visualization, and a SQL/RAG-based question-answering assistant.

The system uses recorded taxi pickups as a measure of observed demand. It demonstrates the integration of data engineering, statistical analysis, forecasting and interactive applications rather than a deployed production service.

## 2. Datasets

| Dataset | Source and purpose |
| --- | --- |
| Yellow taxi trip records | [NYC Taxi and Limousine Commission (TLC)](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page); 24 monthly Parquet files covering January 2024–December 2025 |
| Taxi-zone lookup and boundaries | NYC TLC; spatial aggregation, zone classification and maps |
| Hourly weather | [NOAA Local Climatological Data](https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data); Central Park station (USW00094728) |
| Calendar information | U.S. federal holidays and time-based features |
| Congestion pricing and policy documents | Official TLC, MTA and NYC sources; policy analysis and evidence retrieval |

### Data Processing Summary

| Data stage | Records |
| --- | ---: |
| Raw taxi trip records | 89,892,322 |
| Pickup-valid records | 89,642,446 |
| Strictly valid trips | 83,151,970 |
| Integrated zone-hour observations | 4,614,072 |
| Final modeling observations | 4,171,180 |
| Taxi zones | 263 |

Spark handles schema standardization, data validation, filtering, aggregation, external-data joins and feature engineering. Zero-demand zone-hours are retained in the integrated grid. The forecasting dataset uses 60 primary predictors and 16 additional weather predictors for model enhancement.

### Chronological Split

| Split | Period | Observations |
| --- | --- | ---: |
| Training | January 2024–June 2025 | 3,098,403 |
| Validation | July–September 2025 | 580,704 |
| Test | October–December 2025 | 492,073 |

The counts reflect the existing history-coverage and daylight-saving-time filtering. The LSTM comparison uses a common set of 485,761 eligible test observations.

## 3. Project Components

| Notebook | Steps | Main work |
| --- | --- | --- |
| [Final_Project1.ipynb](01_Notebooks/Final_Project1.ipynb) | 1–6 | Environment setup, data collection, validation, zone-hour aggregation, external-data integration and exploratory analysis |
| [Final_Project2.ipynb](01_Notebooks/Final_Project2.ipynb) | 7–8 | Congestion pricing analysis and feature engineering |
| [Final_Project3.ipynb](01_Notebooks/Final_Project3.ipynb) | 9–10 | Historical baselines, Spark MLlib forecasting, weather enhancement, ablation and robustness analysis |
| [Final_Project4.ipynb](01_Notebooks/Final_Project4.ipynb) | 11–16 | D3 dashboard, SQLite queries, policy retrieval, RAG and LLM evaluation |
| [Final_Project5.ipynb](01_Notebooks/Final_Project5.ipynb) | 17–21 | CPU/GPU benchmarking, LSTM, Spark Structured Streaming, Airflow and final system integration |

### Technology Stack

- **Data processing and storage:** Python, Apache Spark, PySpark, Parquet, CSV and SQLite
- **Statistical analysis and forecasting:** NumPy, Pandas, Statsmodels, Spark MLlib and PyTorch
- **GPU computing:** Numba CUDA and CUDA-enabled PyTorch
- **Streaming and orchestration:** Spark Structured Streaming and Apache Airflow
- **Question answering:** parameterized SQL, BM25, MiniLM embeddings, reciprocal rank fusion and Qwen2.5-1.5B-Instruct
- **Visualization:** D3.js, HTML, CSS and JavaScript
- **Development environments:** Google Colab, local Python, Windows and WSL Ubuntu

## 4. Repository Structure

```text
.
├── README.md
├── 01_Notebooks/
│   ├── Final_Project1.ipynb
│   ├── Final_Project2.ipynb
│   ├── Final_Project3.ipynb
│   ├── Final_Project4.ipynb
│   └── Final_Project5.ipynb
├── 02_Data_Backups/
├── 03_Dashboard/
│   ├── Final_Dashboard_Website/
│   └── 12_Dashboard_Website.zip
├── 04_Policy_Documents/
├── 05_Handover/
│   ├── 16_Project_Handover_Backup.zip
│   └── README.md
└── 06_Part5/
    ├── dags/
    ├── dashboard/
    ├── src/
    ├── 17_GPU_Acceleration_Backup.zip
    ├── 18_LSTM_Backup.zip
    ├── 19_Streaming_Backup.zip
    ├── 20_Airflow_Backup.zip
    ├── Final_Project5.ipynb
    ├── README.md
    └── run_airflow.sh
```

This is the intended code-directory layout; the four large ZIP archives listed below are distributed separately as Release assets. The Part 5 notebook is also kept in its original directory for local execution and packaging. The original Step 12 dashboard and Step 16 handover archives are retained as inputs to the final system.

## 5. Large Data and System Backups

Four archives are available from the [v1.0 Release — Final Project Data and System Backups](https://github.com/Sapphirine/202612-15-NYC-Taxi-Demand-Analysis-and-Prediction/releases/tag/v1.0).

| Download | Place the downloaded ZIP in |
| --- | --- |
| [04_Zone_Hour_Backup.zip](https://github.com/Sapphirine/202612-15-NYC-Taxi-Demand-Analysis-and-Prediction/releases/download/v1.0/04_Zone_Hour_Backup.zip) | `02_Data_Backups/` |
| [05_External_Data_Backup.zip](https://github.com/Sapphirine/202612-15-NYC-Taxi-Demand-Analysis-and-Prediction/releases/download/v1.0/05_External_Data_Backup.zip) | `02_Data_Backups/` |
| [08_Feature_Engineering_Backup.zip](https://github.com/Sapphirine/202612-15-NYC-Taxi-Demand-Analysis-and-Prediction/releases/download/v1.0/08_Feature_Engineering_Backup.zip) | `02_Data_Backups/` |
| [21_Final_System_Backup.zip](https://github.com/Sapphirine/202612-15-NYC-Taxi-Demand-Analysis-and-Prediction/releases/download/v1.0/21_Final_System_Backup.zip) | `06_Part5/` |

Release assets are not automatically included when cloning the repository or downloading its source-code ZIP. Download the archives separately and preserve their filenames and directory structure. The original monthly TLC Parquet files are obtained from the public source by the data-download code rather than stored in the repository.

## 6. How to Use the Project

### View the Results and Dashboard

The notebooks retain saved experimental outputs, so viewing the results does not require rerunning the full pipeline.

1. Download the repository from the main branch or clone it locally.
2. Open `03_Dashboard/Final_Dashboard_Website/index.html` in a web browser. Keep the HTML, JavaScript, CSS and figures together in their original directory.
3. Explore historical demand, taxi-zone maps, policy comparisons, forecasting results, GPU performance, streaming playback, Airflow status and saved assistant examples.

Alternatively, download the Step 21 final system archive and extract it into the project root. Its internal paths already start with `06_Part5/`, and it contains `06_Part5/results/` and `06_Part5/site/index.html`. The archived results include model metrics, plots, predictions, weights, timing trials and workflow logs. The original `12_Dashboard_Website.zip` is the earlier dashboard, not the final Part 5 website.

The offline dashboard uses saved outputs. New assistant questions requiring backend processing use the local service described in the Part 5 README.

### Reproduce the Notebook Experiments

Open the notebooks in [Google Colab](https://colab.research.google.com/) and run the required sections in order. Select a GPU runtime before uploading files for GPU-dependent experiments.

Existing intermediate backups can be uploaded when prompted rather than repeating all earlier steps.

| Notebook | Required inputs for restoring previous work |
| --- | --- |
| Part 1 | Downloads raw taxi and external data through its own code |
| Part 2 | Step 05 and 06 ZIP archives |
| Part 3 | Step 08 ZIP archive |
| Part 4 | Step 05, 06, 07, 09 and 10 ZIP archives; seven original policy PDFs at Step 14.1 |
| Part 5 | Step 21 final system archive to view saved results; Steps 08–10 for LSTM reruns, Step 05 for the Airflow external-data stage, and Steps 12 and 16 for rebuilding the website/assistant |

If a policy PDF is missing from the repository, obtain the original document from its official source before rerunning the Part 4 document-ingestion section. The saved Step 16 and Step 21 evidence corpora also support inspection of the existing assistant outputs.

Parts 1–4 were prepared using PySpark 4.0.5. Part 5 used Spark 3.5.7, Java 17, PyTorch 2.7.1 with CUDA 12.6 for LSTM, and Airflow 3.1.8. Use the environment instructions corresponding to the particular experiment; do not assume that one runtime configuration reproduces every component.

For Part 5, follow the original notebook instructions to restore Step 21 and enable `RERUN` only when a new experiment is required. When running local scripts, use the repository root as the working directory and restore the corresponding backups first.

Detailed reproduction instructions:

- [Parts 1–4 handover and notebook instructions](05_Handover/README.md)
- [Part 5 environment, standalone scripts, Airflow and local service instructions](06_Part5/README.md)

The detailed READMEs were prepared during different project stages. Part 5 has since been completed; use the current root README for the overall repository layout and Release download locations.

## 7. Key Experimental Results

### Historical Demand and Congestion Pricing

- Strictly valid pickups increased by 11.52% from 2024 to 2025, with growth concentrated in Flex Fare trips.
- Peak pickup demand occurred at 18:00 in both years. The top ten demand zones had a 90% overlap across years.
- The level difference-in-differences estimate was +36.68 pickups per zone-day (p = 0.130); the transformed log-model estimate was -20.82% (p = 0.009).
- Pre-policy trends and sensitivity to fare composition limit causal interpretation. These findings are observational associations.

### Demand Forecasting

The full-test comparison used 492,073 observations. Linear regression achieved MAE 4.0448, and weather-enhanced linear regression achieved MAE 4.0373, a small improvement of approximately 0.18%.

The following comparison uses the same 485,761 eligible test observations for all models:

| Model | MAE | RMSE | R² | WAPE |
| --- | ---: | ---: | ---: | ---: |
| LSTM | 3.606 | 10.401 | 0.9668 | 18.08% |
| Weather-enhanced LR | 4.040 | 11.868 | 0.9568 | 20.26% |
| Linear Regression | 4.047 | 11.865 | 0.9568 | 20.30% |
| Random Forest | 4.489 | 14.914 | 0.9317 | 22.51% |
| Gradient-Boosted Trees | 4.715 | 14.354 | 0.9368 | 23.65% |
| Persistence | 5.278 | 15.902 | 0.9224 | 26.47% |
| Weekly Seasonal Naive | 5.883 | 20.202 | 0.8747 | 29.50% |
| Daily Seasonal Naive | 6.065 | 20.843 | 0.8667 | 30.41% |
| 168-hour Rolling Mean | 12.028 | 35.524 | 0.6127 | 60.31% |

LSTM reduced matched-test MAE by 10.75% relative to weather-enhanced linear regression. The two tree models used a 10% training sample under the available computational constraints. Removing historical demand features substantially worsened validation MAE, highlighting the importance of recent demand.

### GPU, Streaming and Airflow

- **GPU aggregation:** For five million raw records, NumPy and Numba CUDA produced identical counts. Counting speedup was 1.73× including GPU transfers, and approximately 1.01× after shared preparation was included. Timings exclude file reads and warm-up.
- **LSTM device benchmark:** GPU training on the same 65,536 windows achieved 4.67× median speedup (1.754 s CPU versus 0.376 s GPU). The hardware was AMD Ryzen 7 4800H and NVIDIA RTX 2060.
- **Streaming:** Spark replayed 117,084 validated pickups in 12 batches. All 2,947 zone-hour and 3,695 two-hour rolling counts matched batch results. Median trigger time was 1.145 s and median throughput was 9,793 pickups/s.
- **Airflow:** All seven tasks of the single-day demonstration DAG completed successfully.

### SQL and RAG Assistant

On the existing 48-question benchmark (38 structured SQL, four retrieval and six unanswerable questions), the deterministic assistant returned the correct SQL value for 38 of 38 questions; Qwen with tools did so for six of 38. Both abstained on all six unanswerable questions. BM25, dense and hybrid retrieval retrieved the expected source first on all four retrieval questions in the separate retrieval benchmark. These results measure performance on the existing benchmark, not general semantic answer accuracy.

## 8. Limitations and Future Work

Forecasting is evaluated retrospectively using rolling one-hour-ahead predictions. Weather interpolation and feature availability require further checks before operational deployment. Policy estimates should not be interpreted as definitive causal effects. The streaming and Airflow experiments are historical replay and single-day demonstrations, rather than continuous production services. Future work includes larger distributed workloads, sustained streaming benchmarks, prediction-time data availability, trip-level congestion-policy exposure, broader assistant evaluation and production deployment.

## 9. Contributions and AI Usage

- **Qiangqiang Shang:** Parts 1–4, focusing on Spark data ingestion, validation, aggregation, documentation and system architecture.
- **Yixi Li:** Parts 1–4, focusing on external-data integration, demand and policy analysis, forecasting, visualization and the SQL/RAG assistant.
- **Ziyi Lyu:** Part 5, including GPU benchmarking, LSTM, streaming, Airflow and final system integration.

