# SASP 的前序研究与代码参考快照

本目录将原父项目中与 SASP 直接相关的文件集中归档，便于单独迁移 SASP 时追溯研究来源。文件保存原有相对目录结构，均为历史材料与参考代码，当前实验入口位于 ../exp。原文中的外部链接及旧项目其他资料引用予以保留。部分扩大调研范围或图片、旧运行产物仍需要原父项目才能访问。

本次交接已对照原件逐字节校验 16 个快照文件，可使用 [SHA256SUMS.txt](SHA256SUMS.txt) 检查迁移后的完整性。

## 研究来源

| 文件 | 用途 |
|---|---|
| [开放式文献调研与研究构想](docs/1223-开放式文献调研与研究构想.md) | 源研究领域、扩展论文库和八条构想的来源 |
| [八条研究路线深化与模型方案](docs/1223-八条研究路线深化与模型方案.md) | 候选 A 的前期形成过程 |
| [方案 A 观测子空间预测可行性论证](docs/1223-方案A-观测子空间预测可行性论证.md) | 理论、已知创新边界、数值探针和可识别性 |
| [会议论文方法设计与合成预检](docs/方案A-会议论文方法设计与合成预检.md) | 局部共享和方向稳定性的最初设计、旧合成预检结果 |
| [OCPE 方法记录](docs/ocpe/1123-方法-OCPE观测条件后验编码.md) | 上一研究方向的机制及项目背景 |
| [OCPE 三数据集报告](docs/ocpe/1120-实验结果-OCPE-S4-三数据集-r50-2x2矩阵.md) | 已执行的上一方向实验结果 |
| [OCPE 关键机制验证](docs/ocpe/1121-实验结果-OCPE补充编码与关键机制验证.md) | 对角/完整求解/方差的控制实验，供 SASP 研究取舍 |
| [OCPE 运行记录](docs/ocpe/1120-运行记录-OCPE补充编码与关键机制验证.md) | 前序模型的软件、CUDA 与实验执行背景 |

## 可复现的旧合成证据

- [support_projection_probe.py](docs/literature_sources/1223_scheme_a/support_projection_probe.py) 为原报告使用的掩码支持枚举和投影机制探针。
- [scheme_a_local_pilot.py](docs/literature_sources/1223_scheme_a/scheme_a_local_pilot.py) 为随后的局部统计共享和 oracle 融合上限预检，依赖同目录上一个脚本。
- [scheme_a_local_pilot.csv](docs/literature_sources/1223_scheme_a/scheme_a_local_pilot.csv) 保留已执行的三种子数值。这些数值是独立合成数据结果。

## 主干和旧协议参考代码

- [posterior_s4.py](exp/models/posterior_s4.py) 定义 ModelConfig、S4ResidualBlock、interpolate_history 和 make_optimizer。它从外部 S4M 代码内的 S4 模块导入 S4Block。
- [ocpe_fusion_s4.py](exp/models/ocpe_fusion_s4.py) 的 FusionS4-F0 即正式 SASP v2.0 的普通 S4 主干参考路径。
- [ocpe_fusion_common.py](exp/scripts/ocpe_fusion_common.py) 的 FusionDataset、自然有效性处理和 B_u 掩码是现行 SASP 规则的历史来源。
- [protocol.py](exp/scripts/protocol.py) 记录旧项目的数据集名称、种子稳定哈希和时间切分。
- [父项目实验 README](exp/README.md) 记录官方基线版本及旧实验入口。S4M 记录的提交为 a718823addd3606e763dfc261174e0135b2535f4。

快照代码原来依赖父项目其他脚本、PyTorch 和外部基线，作为阅读、移植和掩码审计参考使用。此前父项目 S4_ROOT 指向 exp/baselines/S4M/s4m/model/S4/s4，当前本机没有该外部目录。后续联合模型需要在目标运行机恢复并记录实际依赖路径和版本。正式方法的具体操作和模型接口以 [SASP v2.0](../docs/05-SASP正式方法设计-v2.0.md) 为准。
