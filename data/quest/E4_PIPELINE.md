# E4 — IBM Quest 合成大规模基准设计（W1），2026-12-05

## 目的
回应 W1（现有工作负载太小、挖掘成本被固定开销淹没），用受控合成数据给出
端到端 N 伸缩与 d 伸缩曲线。生成器：acdmammoths/datasetgenerator（Riondato 的
IBM Quest 现代移植，Agrawal–Srikant VLDB'94 模型），本地 MSVC 构建
datasets/quest_gen/gen.exe，-ascii 输出经 awk 转置为每行一事务。

## 几何约束（遵 T1：N 大、d 适中、密度利于长 K，但阈值要使挖掘非平凡）
- N 系列（长 K + split-k 几何）：tlen=20, nitems=20k, npats=2000, patlen=8, corr=0.25
  - synN1M:  -ntrans 1000   → ~1M 事务
  - synN4M:  -ntrans 4000   → ~4M 事务
  - synN16M: -ntrans 16000  → ~16M 事务
- d 系列：ntrans=4000, tlen=20, npats=2000, patlen=8
  - synd5k:  -nitems 5   → 5k 项
  - synd20k: -nitems 20  → 20k 项（与 synN4M 同配置，可复用）
  - synd80k: -nitems 80  → 80k 项
- 阈值试点：每个数据集在 3–4 个候选 minsup 上数幸存项，选使幸存项数落入
  目标带（N 系列 512–1024；d 系列分别 ~256 / ~1024 / ~2048）的最高阈值
  （挖掘工作量最大化且 B 不爆显存：B = dpad × N/32 × 4 B，16M×1024 → 2 GB ✓）。

## 测量
- 端到端：AnyFIM 逐节点基线 vs TensorFIM，干净协议 5 次交错取中位
  （16M 基线若超 20 min 则 3 次）。
- 相位：prep / mask / count(bmma+copy+scatter) / trav。
- 曲线图：总时间 vs N（log-log）、总时间 vs d；加速比标注。

## 注意
- 合成数据仅用于规模伸缩证据，不进主对比表（主表仍真实数据）。
- 生成命令、种子（默认）、转换管线全部留档于本目录，保证可复现。
