# 第二题：按 NWP 辐照度波动分场景的滚动评测

## 1. 运行设置与数据字段

沿用第一题路线 B 的时间顺序滚动评测，使用 PVOD `station00.csv`，对比 SeasonalNaive、AutoRidge、AutoLGBM。第二题原始三模型设置为：

```powershell
uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge AutoLGBM --h 96 --step 96 --season-length 96 --context 672 --num-samples 3 --top-k 3 --plot
```

本次修复只重新运行 AutoLGBM；SeasonalNaive 与 AutoRidge 的已有有效预测和指标原样保留。为避免覆盖其余模型，AutoLGBM 先运行到独立目录（候选集只有一个模型，临时排名使用 `--top-k 1`，不改变 AutoLGBM 的验证/测试窗口和指标），再按同一验证集 MAE 排序和原始三模型 `top_k=3` 口径合并：

```powershell
uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models AutoLGBM --h 96 --step 96 --season-length 96 --context 672 --num-samples 3 --top-k 1 --output outputs/pvod_models_autolgbm_rerun
uv run python outputs/pvod_models/q2_analysis/merge_autolgbm_rerun.py
uv run python outputs/pvod_models/q2_analysis/analyze_q2.py
```

预测步长 `h=96`、步进 `step=96`，采样间隔 15 分钟，因此每个测试窗口包含 24 小时、96 个预测点；季节长度为 96，context 为 672，搜索样本数为 3。工作流记录 91 个训练内窗口。统一数据边界为训练结束 `2019-04-08 19:30:00`、验证 `2019-04-08 19:45:00` 至 `2019-05-11 17:30:00`、测试 `2019-05-11 17:45:00` 至 `2019-06-13 15:45:00`。验证集确定候选与排序，测试集仅用于报告表现。完整命令与终端输出保存在 [run_log_q2.txt](run_log_q2.txt) 和 [run_log_q2_autolgbm_rerun.txt](run_log_q2_autolgbm_rerun.txt)。

### AutoLGBM 的未来协变量接入

修复后的 AutoLGBM 使用专用未来协变量适配器，实际进入模型的未来特征为 7 个 `nwp_*` 列：

`nwp_globalirrad`、`nwp_directirrad`、`nwp_temperature`、`nwp_humidity`、`nwp_windspeed`、`nwp_winddirection`、`nwp_pressure`。

训练、内层滚动交叉验证、最终重拟合和冻结预测均使用这些列。每个内层验证窗口使用对应时间戳的 NWP；最终预测通过 `X_df` 传入对应 96 步 horizon 的 NWP。`lmd_*` 历史/实测气象列不作为未来已知特征传入模型。

需要明确的信息边界是：PVOD CSV 没有 NWP 的预报发布时间、预报批次或 vintage 字段。当前实现和数据能够验证 NWP 与预测时间戳、horizon 的对齐，但不能仅凭该文件完全证明每个历史预测起点当时实际可获得对应版本的天气预报，因此不能宣称已经完全排除信息泄漏。

合并后验证 MAE 排名为 AutoLGBM `0.361183`、AutoRidge `0.499290`、SeasonalNaive `0.508167`，验证优胜模型由 AutoRidge 变为 AutoLGBM。三模型 `top_k=3` 的集成权重为 AutoLGBM `0.410821`、AutoRidge `0.297185`、SeasonalNaive `0.291994`。

本次 AutoLGBM 重跑环境：Python 3.11.18；NumPy 1.26.4；pandas 2.1.4；scikit-learn 1.6.1；LightGBM 4.6.0；MLForecast 1.0.2；Optuna 4.5.0。Optuna 使用 TPESampler(seed=0)，绘图 seed=42；项目未额外设置全局 NumPy 或 LightGBM 的随机种子。数据集 SHA-256 为 `d2bbc9f43c657d311df92b47b9d022679be9e47a8937dd7ab18d76e50cf47235`，详细配置见 `q2_analysis/autolgbm_rerun_metadata.json`。

本地读取并打印的原始列名包括 `date_time`、`power`、`nwp_globalirrad`、`nwp_directirrad`、`nwp_temperature`、`nwp_humidity`、`nwp_windspeed`、`nwp_winddirection`、`nwp_pressure`，以及 `lmd_totalirrad`、`lmd_diffuseirrad`、`lmd_temperature` 等。原始文件没有单位说明，本报告不推断其单位。预测文件与原始气象序列按时间戳连接。

## 2. 场景划分与误差

### 划分规则

针对每个测试预测窗口，取预测时间戳处于 06:00（含）至 18:00（不含）的 `nwp_globalirrad`，计算其标准差。该时段跨越窗口覆盖到的日期边界时，仍按窗口内所有符合时段的记录一起计算。以 32 个测试窗口标准差的中位数 `288.080288197` 为阈值：标准差小于或等于阈值归为“稳定日”，大于阈值归为“高波动日”。这是按 NWP 辐照度窗口内波动强度定义的场景，不是独立的晴/阴天气标签。两类各有 16 个窗口；每个窗口 96 点，同一场景内三模型使用相同窗口和指标。

### 测试场景误差表

MAE、RMSE 均由 `test_comparison_forecasts.csv` 按窗口场景分组计算；RMSE 为该场景所有点平方误差均值开根号。每行 16 个窗口、1536 个预测点。

| 场景 | 方法 | 窗口数 | 预测点数 | MAE | RMSE |
|---|---|---:|---:|---:|---:|
| 稳定日 | SeasonalNaive | 16 | 1536 | 0.445383 | 0.851374 |
| 稳定日 | AutoRidge | 16 | 1536 | 0.401212 | 0.787974 |
| 稳定日 | AutoLGBM | 16 | 1536 | 0.387219 | 0.733933 |
| 高波动日 | SeasonalNaive | 16 | 1536 | 0.300055 | 0.692061 |
| 高波动日 | AutoRidge | 16 | 1536 | 0.299505 | 0.592836 |
| 高波动日 | AutoLGBM | 16 | 1536 | 0.234690 | 0.393741 |

接入 NWP 未来协变量后，新版 AutoLGBM 在稳定组和高波动组的 MAE、RMSE 均最低：稳定组 MAE `0.387219` 低于 AutoRidge 的 `0.401212`，高波动组 MAE `0.234690` 低于 AutoRidge 的 `0.299505`。该结果只适用于当前场站、测试区间和场景阈值。

![AutoLGBM 稳定天气组预测](q2_analysis/autolgbm_stable_forecast.png)

![AutoLGBM 高波动天气组预测](q2_analysis/autolgbm_high_volatility_forecast.png)

## 3. 典型大误差窗口

本次以新版 AutoLGBM 自身窗口 MAE 最大的窗口作为“最大误差窗口”（旧版按三模型窗口 MAE 均值选取，旧窗口和旧结论不再沿用）。最大窗口起点为 `2019-05-25 17:30:00`，预测覆盖 `2019-05-25 17:45:00` 至 `2019-05-26 17:30:00`。此窗口按上述阈值属于稳定日，窗口日间 NWP 辐照度标准差为 `258.702782`，不高于阈值 `288.080288197`。

| 方法 | 窗口 MAE | 窗口 RMSE | 实测功率最大值 | 预测功率最大值 |
|---|---:|---:|---:|---:|
| SeasonalNaive | 0.356250 | 0.683260 | 3.779297 | 3.846094 |
| AutoRidge | 0.338658 | 0.666700 | 3.779297 | 4.221250 |
| AutoLGBM | 0.814337 | 1.262995 | 3.779297 | 3.679473 |

该窗口日间 `nwp_globalirrad` 均值为 `173.118750`，窗口内全时段均值为 `161.004896`；同期 `lmd_totalirrad` 日间均值为 `107.958333`，两列日间逐时段 MAE 为 `67.437917`，NWP 日间均值比 LMD 日间均值高约 `65.16`。NWP 日间辐照度范围为 0 至 `694.35`。与前一版错误结果不同，本次最大误差窗口属于稳定日，说明按 NWP 辐照度标准差定义的“稳定”并不等于实际功率曲线平滑或预报准确。

功率曲线上，AutoLGBM 的实测峰值出现于 `2019-05-26 04:45:00`（`3.779297`），预测峰值出现于 `2019-05-26 07:15:00`（`3.679473`）：峰值高度接近，但峰位滞后约 2.5 小时，且预测曲线未能复现实测日间的多段波动。该窗口的 AutoLGBM MAE/RMSE 均高于 SeasonalNaive 和 AutoRidge，属于新版 AutoLGBM 自身最差的测试窗口。单窗口数据不能证明误差具体来自预报偏差、云况非线性、功率映射或响应滞后；这里只能确认该窗口 NWP 与 LMD 存在明显偏差，且 AutoLGBM 的时序形状拟合不足。

![AutoLGBM 最大误差窗口分析](q2_analysis/autolgbm_worst_window.png)

## 4. 方法适用条件

- **SeasonalNaive**：在日内季节形态重复、历史功率具有稳定周期时可作为简单基线；对日间功率形态突然改变的窗口难以主动响应。
- **AutoRidge**：本次两个场景的误差较低且较稳定，适合用作稳健的线性基准；复杂云况造成的非线性关系可能限制线性模型表达能力。
- **AutoLGBM**：接入 7 个 NWP 未来协变量后，本次验证、测试及两个场景的 MAE/RMSE 均优于两个基线，说明正确输入可用预报特征后模型表现发生了实质变化。但最大误差窗口仍显示峰值相位滞后和日间波动拟合不足，且 NWP 与 LMD 存在偏差；不能仅凭本次结果推断其在其他场站、季节或预报版本上同样有效。

## 5. 可复跑分析产物

原始 AutoLGBM-only 重跑结果在 `outputs/pvod_models_autolgbm_rerun`，合并脚本为 [merge_autolgbm_rerun.py](q2_analysis/merge_autolgbm_rerun.py)，分析脚本为 [analyze_q2.py](q2_analysis/analyze_q2.py)。从已有测试预测 CSV 和原始 PVOD CSV 计算场景阈值、场景误差表、最大 AutoLGBM 误差窗口，并导出 `window_scenes.csv`、`scene_metrics.csv`、`worst_window_metrics.csv`、`worst_window_forecasts.csv`、`q2_analysis_metadata.json`、`autolgbm_rerun_metadata.json` 及四张 AutoLGBM 图。复跑命令：

```powershell
uv run python outputs/pvod_models/q2_analysis/merge_autolgbm_rerun.py
uv run python outputs/pvod_models/q2_analysis/analyze_q2.py
```

合并后的三模型预测与集成图保存在 [test_windows.png](test_windows.png)。原始数据未被修改；SeasonalNaive 与 AutoRidge 的既有预测和指标未重跑。
