<img src="assets/banner_hero.svg" width="100%" alt="ThermoPore — Thermodynamically Consistent Porous-Material Foundation Model">

<p align="center"><a href="#abstract"><img src="assets/badge0.svg" alt="Paper Study"></a> <a href="https://yonganzhang.github.io/ThermoPore-Process/"><img src="assets/badge1.svg" alt="Interactive Portal"></a> <a href="#video"><img src="assets/badge2.svg" alt="Video Overview"></a><br>
<a href="https://github.com/YonganZhang/ThermoPore-Process/releases"><img src="assets/badge3.svg" alt="v1.1 Weights 37 ckpts"></a> <a href="LICENSE"><img src="assets/badge4.svg" alt="License MIT"></a> <a href="https://www.python.org/"><img src="assets/badge5.svg" alt="Python 3.12"></a></p>

<p align="center"><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

<a id="navigation"></a>

## <img src="assets/icon0.svg" width="23" alt=""> 快速导航

[快速开始](#start) · [结果与交互验证](#proof) · [科普问答与动态流程图](#questions) · [常见问题与排障](#faq) · [仓库结构与资源](#resources) · [引用与许可](#citation)

<a id="video"></a>

## <img src="assets/icon1.svg" width="23" alt=""> 视频概览

<a href="docs/assets/thermopore_overview.mp4"><img src="docs/assets/thermopore_overview_poster.png" width="100%" alt="ThermoPore overview preview — hMOF-5032952"></a>

<a id="abstract"></a>

## <img src="assets/icon2.svg" width="23" alt=""> 摘要

吸附量更高的晶体，解吸时可能需要更多能量。ThermoPore 从晶体结构预测随压力变化的吸附量与吸附热，再用循环固定床检验候选材料。你可以在这里追踪排名反转、比较吸附剂单价，或逐个压力点检查预测。

<a id="overview"></a>

## <img src="assets/icon3.svg" width="23" alt=""> 项目速览

- **结构** · 融合周期原子配位与气体和骨架相互作用探针。
- **平衡** · 六个正参数位点给出单调非递减的纯气等温线及导数计算的吸附热。
- **工艺** · 在相同循环下比较纯度、回收率与比功。工艺模型另行拟合竞争双位点方程。

<a id="start"></a>

## <img src="assets/icon4.svg" width="23" alt=""> 快速开始

**1. 克隆仓库**，准备 Python 3.12。

```bash
git clone https://github.com/YonganZhang/ThermoPore-Process.git
cd ThermoPore-Process
```

**2. 回放三个温度**。仅需标准库，在测试机上耗时不到两秒，读取已保存的 CPU 预测。

```bash
python sandbox/demo.py
```

**3. 使用随仓提供的纯气权重运行 CPU 前向推理**。

```bash
python -m pip install -r requirements.txt
python src/predict_cif.py examples/hMOF-3001056.cif --weights examples/unified_97862.pt --geometry examples/hMOF-3001056.geometry.json
```

以下 15 行输出温度（K）、2.5 至 0.1 bar 工作容量（mol/kg）和 0.1 bar 吸附热（kJ/mol）。

```python
import json
from pathlib import Path
data = json.loads(Path("docs/data/portal_data.json").read_text())
crystal = "hMOF-3001056"
runs = [r for r in data["curves"] if r["crystal_id"] == crystal]
for run in runs:
    pressure = run["pressure_bar"]
    uptake = run["q_co2"]
    assert pressure[0] == uptake[0] == 0
    assert all(x < y for x, y in zip(uptake, uptake[1:]))
    high = pressure.index(2.5)
    low = pressure.index(0.1)
    delivery = uptake[high] - uptake[low]
    heat = run["qst_co2"][low]
    print(run["T_K"], round(delivery, 4), round(heat, 2))
```

<a id="questions"></a>

## <img src="assets/icon5.svg" width="23" alt=""> 科普问答与动态流程图

**孔道如何关联工艺预测？** 原子与探针分支共同输入六位点模型。床层依次经历吸附、降压、抽空与再加压。

![Crystal to bed](assets/arch_flow.svg)

**排名为何反转？** 在 2.5 bar 下，hMOF-5032952 吸附量第四，比功在达标材料中第一。hMOF-5032614 从第三变为第六。右侧比较 198 个配对记录上的独立方案。Iso 和 6Site 分别修复同一原始基线。

![Rank reversal and work errors](assets/disconnect_flow.svg)

<a id="proof"></a>

## <img src="assets/icon6.svg" width="23" alt=""> 结果与交互验证

[打开交互工作台](https://yonganzhang.github.io/ThermoPore-Process/#bench) · [JSON](docs/data/portal_data.json) · [curl](sandbox/curl_verification_receipt.json)

| 核心指标 | 实证结果 | 验证范围 |
|---|---:|---|
| 盲测吸附误差降幅（对比 SpbNet） | −35% 至 −70% | 29 个有标签未见家族晶体；277 / 277 全量零违规 |
| 燃煤 VSA 比功误差降幅 | −86.8%（54.3 对比 409.4 kWh/t） | 198 组非等温循环重放；六位点投影立减 77.1% |
| 晶体特异性吸附热上限 | 27 对比 38 kJ/mol | 固定等温线 80 网格回收率阈值（5032952 对比 5032614） |
| 干基燃煤捕集最低比功 | 114.1 kWh/t（降 7.2%–9.7%） | 对比 13X 沸石与 CALF-20；对 13X 盈亏平衡 17–26 USD/kg |

<details><summary>燃煤 VSA 比功 MAE 明细（kWh/t CO₂）</summary>

| 方法 | 198 全样本 | 197 严格有效 | 142 单调洁净 |
|---|---:|---:|---:|
| SpbNet | 409.44 | 411.35 | 38.18 |
| SpbNet-Iso | 378.03 | 379.78 | 38.18 |
| SpbNet-6Site | 93.68 | 93.97 | 32.82 |
| TP-4.9k | 87.89 | 88.15 | 34.24 |
| TP-98k | 54.25 | 54.34 | 24.13 |

197 严格有效列在全部方法中统一剔除一条六位点重放纯度微超 100% 的记录；142 单调洁净列仅保留原始 SpbNet 等温线严格单调的样本。煤层气 PVSA（四组吸附热下 IXURID 4/4、XILLEL 2/4 达标）与 77 K 储氢迁移数据完整归档于 `data_summary/`。

</details>

<a id="faq"></a>

## <img src="assets/icon7.svg" width="23" alt=""> 常见问题与排障

**为什么页面标记为预计算？** 静态站点提供九组已记录的响应。若需实时运行，请将校验后的 v1.1 归档放在仓库根目录，执行下方命令，在本机打开 http://127.0.0.1:8765/ 。

```bash
python sandbox/server.py --weights ThermoPore-Process-v1.1-weights.tar.gz
```

**高温点有实测标签吗？** 308 和 318 K 曲线由 298 K 外推。使用配套几何文件须保持 CIF 字节一致。文件变化后需重新计算几何。

<a id="resources"></a>

## <img src="assets/icon8.svg" width="23" alt=""> 仓库结构与资源

[源码](src/) · [沙盒](sandbox/) · [官网](docs/) · [切分](splits/) · [数据](data_summary/) · [测试](tests/) · [图件](figures/) · [复现指南](REPRODUCE.md) · [校验清单](SHA256SUMS.txt)

```bash
python src/verify_paper_tables.py
sha256sum -c SHA256SUMS.txt
```

<a id="citation"></a>

## <img src="assets/icon9.svg" width="23" alt=""> 引用与许可

Yongan Zhang, An Gong, Youzhuang Sun, Wei Lin. *Thermodynamically consistent porous-material foundation model resolves the material–process disconnect in energy gas separations*.

代码采用 [MIT 许可](LICENSE)。上游条款见[数据归属](DATA_LICENSES.md)。
