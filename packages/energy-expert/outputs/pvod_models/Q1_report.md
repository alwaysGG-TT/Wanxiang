# 第一题：路线 B（Agentic Workflow）滚动评测复现

## 1. 预测信息与工作流机制

### 预测时可用的信息

PVOD 数据以 `power` 作为目标功率（映射为 `y`），`date_time` 作为时间戳（映射为 `ds`）。数据中的 `lmd_*` 是本地历史气象观测，可作为历史协变量；`nwp_*` 是数值天气预报，可作为未来协变量。未来协变量必须是在每个预测起点已经发布并可获得的预报，不能以预测之后才观测到的实况天气代替。项目 README 也指出，需按预测起点对齐预报发布时间/版本。

本次指定的两个候选模型在产物 `selection.json` 中均标记为不使用历史或未来协变量。因此，上述 H/F 信息说明的是项目数据协议与一般可用信息；本次 SeasonalNaive 和 AutoRidge 的实际预测依赖功率历史与模型配置，没有使用 `lmd_*` 或 `nwp_*`。

### 滚动评测流程

工作流按时间顺序划分训练、验证和测试区间。本次边界为：训练结束 `2019-04-08 19:30:00`；验证区间 `2019-04-08 19:45:00` 至 `2019-05-11 17:30:00`；测试区间 `2019-05-11 17:45:00` 至 `2019-06-13 15:45:00`。

模型超参数仅在训练集内部滚动窗口上搜索，本次记录 91 个 inner windows。随后固定候选配置，在验证集上按误差指标排序并选择 top-k；测试集用于最终评估，不参与前述模型选择。最终测试包含 32 个预测起点、3072 个预测点。项目 README 对该机制的说明为：训练集内调参、验证集选型、测试集只做最终报告。LLM 负责解释实验结果；候选排名由验证集误差指标决定，本次排名依据 MAE、RMSE 和 MASE 输出。

## 2. 复现记录与结果

### 版本、环境与命令

- 项目版本：EneygyExpert 0.1.0（`pyproject.toml`）。
- Python：3.10.5；uv：0.14.0 (5fa93ac02 2026-12-17 x86_64-pc-windows-msvc)。
- 本地副本无 `.git` 元数据，commit hash 不可得。
- 自检命令：`uv run python examples/quickstart.py`。输出：weekly frozen mae=0.000000；daily frozen mae=2.285714；Selected: weekly。
- 评测命令：`uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot`。
- 关键参数：`h=96`、`step=96`、`season-length=96`、`num-samples=3`、`top-k=2`；15 分钟数据下 `h=96` 对应 24 小时预测。`--plot` 采用默认 5 个绘图窗口，随机种子 42。
- 详细命令和关键终端输出记录见 [run_log_q1.txt](run_log_q1.txt)。README 中项目方法、输入字段及工作流机制的描述均来自项目根目录 `README.md`。

### 验证集排名

下表按 MAE 从低到高展示；指标数值与 `validation_scores.csv` 一致。

| 排名 | 模型 | MAE | RMSE | MASE（mean_mase） |
|---:|---|---:|---:|---:|
| 1 | AutoRidge | 0.499290 | 0.961381 | 1.972805 |
| 2 | SeasonalNaive | 0.508167 | 1.031854 | 2.000066 |

AutoRidge 验证 MAE 略优（0.499290 vs 0.508167），因此在本次验证排名中排在 SeasonalNaive 之前。

### 测试集误差

| 方法 | MAE | RMSE | MASE（mean_mase） |
|---|---:|---:|---:|
| SeasonalNaive | 0.372719 | 0.775818 | 1.257609 |
| AutoRidge | 0.350358 | 0.697265 | 1.178954 |
| MedianEnsemble | 0.351025 | 0.713859 | 1.183023 |
| WeightedEnsemble | 0.350945 | 0.713504 | 1.182736 |

测试汇总对应 `test_comparison_scores.csv`；单模型记录也见 `test_scores.csv`。每个方法的测试统计覆盖 32 个起点、3072 个预测点。

### 选型与权重

验证集 top-k 选出的模型为 AutoRidge、SeasonalNaive。WeightedEnsemble 使用的权重为 AutoRidge `0.5044054244939632`、SeasonalNaive `0.4955945755060368`（约 0.5044 / 0.4956）。

### 测试窗口对比图

绘图文件为 [test_windows.png](test_windows.png)。`plotted_test_windows.csv` 列出的五个窗口起点为：2019-05-13 17:30:00、2019-05-24 17:30:00、2019-05-30 17:30:00、2019-06-02 17:30:00、2019-06-11 17:30:00。选取典型窗口：预测起点 `2019-05-30 17:30:00`，预测点覆盖 `2019-05-30 17:45:00` 至 `2019-05-31 17:15:00`，共 96 个 15 分钟点；图中对比实测功率与两种方法预测功率。

