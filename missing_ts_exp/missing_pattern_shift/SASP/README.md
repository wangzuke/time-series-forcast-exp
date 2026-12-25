# SASP 实验工作区

## 研究交接入口

新 agent 或迁移工作区后，先阅读以下文件。

| 文件 | 用途 |
|---|---|
| [AGENTS.md](AGENTS.md) | 新 agent 的项目目标、当前约束与阅读顺序 |
| [HANDOFF_PROMPT.md](HANDOFF_PROMPT.md) | 迁移后可直接交给新 Agent 的接手任务提示词 |
| [00-研究交接与当前状态](docs/00-研究交接与当前状态.md) | 研究思路、方法演进、已有证据、完成度和后续路线 |
| [05-SASP 正式方法设计 v2.0](docs/05-SASP正式方法设计-v2.0.md) | 当前联合模型的完整数学定义、S4 主干、可靠性控制与实验协议 |
| [06-实验代码与迁移指南](docs/06-实验代码与迁移指南.md) | 现有函数及接口、配置、依赖、运行方式和联合版实现任务 |
| [历史资料与代码参考](reference/README.md) | 已归档的前期论证、数值探针、OCPE 报告与原 S4 参考代码 |

正式方法 v2.0 已确定，联合模型尚待实现。以下为现有独立统计版实验框架的运行说明。完整 SASP 目录包含关键交接资料，重要历史链接已指向目录内的参考快照。

研究问题是固定历史观测预算、只在一种缺失机制下拟合和选参时，怎样稳定预测另一种未见布局下的未来。先验证统计投影、日内局部共享和稳定性约束。详细定义见 [实验方案](docs/01-实验设计与执行协议.md)。

当前为 NumPy CPU 参考实现。公开数据已下载至本机并校验。代码仅做静态检查，尚未运行单元测试、训练、验证或测试集评估。父项目的原始代码保持不变。

| 入口 | 用途 |
|---|---|
| [data.py](exp/data.py) | 固定版本数据下载、校验、自然无效值标识、时间切分和逐通道 P/B 掩码 |
| [model.py](exp/model.py) | 标签尺度与日历均值、联合矩估计、相位共享、子空间预测和稳定性约束 |
| [run.py](exp/run.py) | 一个数据集和一个种子的两组源拟合、四格评测与指标保存 |
| [launch.py](exp/launch.py) | 生成运行计划，按配置串行调度 |
| [configs](exp/configs) | 调试、开发、正式、短预测长度四份配置 |
| [test_sasp.py](exp/test_sasp.py) | 脱离真实数据检查掩码、时间边界、不可见值、聚合与线性求解 |
| [summary.py](exp/summary.py) | 汇总多个种子，配对时间块区间 |

## 运行约定

建议 Python 3.10 及以上，依赖见 [requirements.txt](exp/requirements.txt)。以下命令均在本目录下使用。当前阶段只需阅读配置。下列两条预览命令只打印计划，不会拟合、访问数据或写出结果。

```powershell
python exp/launch.py development
python exp/launch.py main
```

### 后续获准启动时的顺序

以下为操作手册，尚未执行。新环境需要先安装依赖。在其他机器上可用 `python exp/data.py` 下载并校验四个文件，单个文件可写 `python exp/data.py ETTh1`。数据和结果不提交 Git。

```powershell
python -m pip install -r exp/requirements.txt
python exp/test_sasp.py
python exp/launch.py smoke --execute --tag pilot01
python exp/launch.py development --datasets ETTh1 --execute --tag dev01
python exp/summary.py exp/results/dev01/development/ETTh1 --reference V1-share
```

确认假设、模型、超参范围和评价口径后再使用正式测试。在更换配置或代码后用新标签，已存在的单次运行目录会被拒绝覆盖。中断后不应将没有 manifest.json 的目录当作完成结果。

```powershell
python exp/launch.py main --datasets ETTh1 --execute --final --tag frozen01
python exp/summary.py exp/results/frozen01/main/ETTh1 --reference V0-CW
python exp/summary.py exp/results/frozen01/main/ETTh1 --reference V1-share
```

省略正式命令中的 `--datasets ETTh1` 会列入四个数据集，默认三个种子，运算量大。先测时间和内存。主实验和短期实验在独立标签下保存，分别使用 main 和 short24。只用于单次调用的底层入口为 run.py，套件统一用 launch.py。

## 结果文件约定

每次运行保存至 `exp/results/<tag>/<配置>/<数据集>/<seed>/`。

- `manifest.json` 最后写入，包含源文件版本、切分、掩码指纹、代码摘要、种子和运行环境。
- `scores.csv` 含模型、方向、标准化 MAE/MSE 与固定测试条件的错配差。
- `per_channel.csv` 用于核对每个通道的原尺度误差、有效观测率、共观测统计和源验证选参。重视 kind、width 和 rho，V3 有可能退化成普通投影。
- `paired.npz` 中的 origins 是原始行号，按窗口及预测步分别记录有效计数、绝对误差和、平方误差和。
- `summary.py` 在数据集目录写出相对指定基线的汇总 CSV。负的 delta_mse 表示优于基线，负的 gap_mse 表示该方向优于同一目标布局的匹配训练。
