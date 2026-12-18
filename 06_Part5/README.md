# NYC Yellow Taxi Demand · Part 5

Part 5 接着做 Step 17–21。实验结果在 `Final_Project5.ipynb`，演示从 `site/index.html` 开始。交接整个 Part 5 用 `21_Final_System_Backup.zip`。只演示网页的话，解压 `Final_Dashboard_Website.zip`，再打开里面的 `index.html`。

## 交付文件

| 文件 | 内容 |
|---|---|
| `Final_Project5.ipynb` | Step 17–21 的代码入口、运行结果、表和图 |
| `17_GPU_Acceleration_Backup.zip` | Numba CUDA 源码、四种规模的逐次计时、汇总图和 500 万条样本的聚合结果 |
| `18_LSTM_Backup.zip` | PyTorch 权重、训练曲线、逐条测试预测、同一测试样本上的模型对比和 CPU/GPU 训练计时 |
| `19_Streaming_Backup.zip` | Spark 回放代码、当日输入样本、分区统计、吞吐量，以及与批量计算的核对结果 |
| `20_Airflow_Backup.zip` | DAG 和任务代码、依赖图、实际调度记录和各任务的输出 |
| `Final_Dashboard_Website.zip` | 保留原 D3 地图和图表的离线网站，加入 LSTM、GPU、回放、Airflow 和问答 |
| `21_Final_System_Backup.zip` | Part 5 的 Notebook、独立源码、结果、本地网站和运行说明 |

## 演示顺序

1. 打开 `site/index.html`。在原页面切换地图年份、选择出租车区域，查看历史需求、拥堵定价和原预测曲线。
2. 从 **System overview** 往下看。在同一批测试记录上对比 LSTM、Weather-enhanced LR 和其他基线，再切到 GPU 计时。
3. 在 **Streaming demand monitor** 点 **Play replay**。拖动滑块可以跳到某一批，查看最繁忙的区域、两小时订单量和 Spark 吞吐量。
4. 看完 Airflow 的任务状态，试一个 SQL 问题和一个政策问题。网页离线时可以点选已有示例，现场提问要启动本地服务。

## 实验口径

- **Step 17** 使用 2025 年 1 月和 2 月的纽约黄出租车原始 Parquet。数据按 Part 1 的严格规则校验，NumPy 和 Numba CUDA 都用同一组区域小时键计数。每种规模测七次。GPU 计时包含数据来回传输，预热和文件读取排除在外。把两边都有的清洗和编码也算进去，整体加速比单看计数时小。逐次计时见 `results/17_gpu/timing_trials.csv`。 [NYC TLC 原始数据](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- **Step 18** 沿用 Step 08 按纽约本地小时做的切分。训练到 2025 年 6 月底，7–9 月验证，10–12 月测试。每条预测用同一区域此前 24 个连续小时的需求和日历特征，中间有缺口就重新凑满 24 小时。LSTM 在覆盖 263 个区域的 485,761 条共同测试记录上取得 MAE 3.6055，Weather-enhanced LR 为 4.0397。完整指标和 Part 3 原来的全测试集结果都在 `results/18_lstm/`。CPU/GPU 计时都用同样的 65,536 个训练窗口，模型初始化和批顺序也相同。
- **Step 19** 按上车时间回放 2025 年 1 月 15 日通过严格校验的 117,084 条订单，共 12 批。各区域的小时订单数和两小时滚动订单数都与单独做的批量计算一致。这个试验的文件源和检查点只用于当天的回放。 [Spark Structured Streaming 文档](https://spark.apache.org/docs/3.5.7/structured-streaming-programming-guide.html)
- **Step 20** 的七个任务在 WSL Ubuntu 的 Airflow 3.1.8 上都跑通了。单日 Ridge 模型用于检查整条 DAG，取当天早些时候至 15:59 的样本训练，16–19 点验证，20–23 点测试。Airflow 发布的严格订单数与 Spark 回放一致。
- **Step 21** 的本地 SQL 只执行参数化模板。政策问答用 BM25 和 MiniLM 检索 Part 4 的 38 段证据，再用倒数排名融合合并结果。这次复核了 SQL 模板和混合检索。Qwen 的 48 题指标沿用 Part 4 保存的结果，本地生成可按下文开启。 [MiniLM 模型](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Qwen 模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

## 复跑

在原项目根目录执行下面的命令。Part 1–4 直接用已有备份。GPU 测试用的是 Windows 上的 RTX 2060，LSTM 用 PyTorch 2.7.1+cu126。Spark 3.5.7 和 Airflow 3.1.8 跑在 WSL Ubuntu 24.04 上，Spark 使用 Java 17。先装基础依赖，再按需添加 CUDA、PyTorch 或 Spark。

```bash
python -m pip install numpy pandas pyarrow matplotlib rank-bm25
```

### Colab Notebook

先切换到 GPU runtime，再上传 Notebook。运行首个单元格时上传 `21_Final_System_Backup.zip`。默认读取已保存的完整结果。要复跑，把 `RERUN` 设为 `True` 后运行对应节。Step 17 需要 `numba-cuda[cu12]`，或者按当前 CUDA 工具包版本安装对应的 Numba CUDA 依赖。Step 18 需要有 CUDA 的 PyTorch，并按单元格提示上传 Step 08、09、10 三个 ZIP。Step 18 的树模型打分和 Step 19 需要 PySpark 3.5.7 和 Java 17。 [Numba CUDA 安装说明](https://nvidia.github.io/numba-cuda/user/installation.html)

### 命令行复跑 Steps 17–19

```bash
python 06_Part5/src/gpu_benchmark.py --raw-dir data/raw_tlc --out rerun/17_gpu
python 06_Part5/src/lstm.py --out rerun/18_lstm
python 06_Part5/src/score_saved_trees.py --out rerun/18_lstm
python 06_Part5/src/lstm.py --out rerun/18_lstm --tree-predictions rerun/18_lstm/saved_tree_test_predictions.parquet
python 06_Part5/src/streaming.py --raw-dir data/raw_tlc --out rerun/19_streaming
```

Step 17 和 Step 19 缺少原始文件时会下载。Step 17 用两个整月的文件提供足够行数，Step 19 只回放 1 月 15 日。Step 18 用原项目 `02_Data_Backups` 下的 08、09、10 ZIP。复跑参数默认与保存的训练一致。

### WSL 或 Linux 复跑 Airflow

新建一个 Python 3.12 环境。DAG 从交付包读取单日 Parquet，从原项目 Step 05 ZIP 读取天气和区域分类。`test` 直接跑 DAG，`scheduler` 会短时启动本机 API Server、DAG Processor 和 Scheduler，触发 DAG 并记录每个任务的状态。用 WSL 时，把 `AIRFLOW_HOME` 留在 Linux 家目录，让 Airflow 的 SQLite 元数据也留在 Linux 文件系统上。项目输出仍写到命令里指定的位置。 [Airflow 3.1.8 安装说明](https://airflow.apache.org/docs/apache-airflow/3.1.8/start.html)

```bash
python3.12 -m venv .venv-airflow
source .venv-airflow/bin/activate
python -m pip install 'apache-airflow==3.1.8' \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.1.8/constraints-3.12.txt
python -m pip install numpy pandas pyarrow
export AIRFLOW_HOME="$HOME/eecs6893-airflow-demo"
bash 06_Part5/run_airflow.sh rerun/20_airflow/runs test
bash 06_Part5/run_airflow.sh rerun/20_airflow/runs scheduler
```

`dag_test.log` 保存本地测试输出，`scheduler_run.json` 保存调度器执行结果，`dag_graph.dot` 和 `dag_dependencies.json` 保存任务依赖。仓库中的 `dag_graph.png` 由同一份依赖数据渲染。

### 本地问答和实时回放

```bash
python 06_Part5/src/serve_demo.py --dense-model
```

启动后打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。`--dense-model` 会用 MiniLM，首次运行下载模型，需先安装 `transformers>=4.57,<5` 和 PyTorch。去掉这个参数可以离线用 SQL 和 BM25。加 `--llm-model` 可让本地 Qwen 根据检索到的材料回答政策问题。离线网页上的示例可以直接点开。

另开一个有 Spark 的终端运行下列命令。在网页点击 **Follow local Spark**，即可跟随实际批次更新。

```bash
python 06_Part5/src/streaming.py --raw-dir data/raw_tlc --out rerun/19_streaming \
  --pause 1 --live-file 06_Part5/results/19_streaming/live_stream.json
```

SQLite 和政策证据来自 Step 16 的交接备份。原 Qwen 结果可在 Part 4 Notebook、`results/21_system/assistant/part4_summary.json` 和 `part4_llm_evaluation.csv` 查阅。

