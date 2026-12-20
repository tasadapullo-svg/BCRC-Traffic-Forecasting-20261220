# Fig. 1–7 复算与审稿记录

## 结论

七图采用本轮 GWNet 标准骨干和 Quantile-DLinear 重跑数据。原始归档保留。支持两个速度数据集上的小幅净损失改善，不能据此证明 LWR 模块具有普遍因果效应、所有路段均有改善或人工干预有效。论文旧表和旧图不能与本套结果混用。未更改正文。

## 三轮核查

1. 核对输入、时间与单位。逐项检查 M1 条件样本、M4 正式测试窗口、有效掩码、真实未来速度、交通方向和代码中的阈值。5 min 主实验按原代码的训练、验证、校准、测试顺序分段。只重跑图中涉及的标准 GWNet 和第二骨干，未重跑未展示的 5 倍转移加权骨干。
2. 独立计算。根据保存的逐样本上下界重新统计 404 条指标及其区间，见 metrics.csv。比较未舍入值和程序四位小数记录，核对样本数，最大允许偏差 0.00011。另复算逐块损失检验、27 个经济情形的无复核损失及差值、三组失效种子汇总、事件起点和波前斜率。经济对照的固定 Top-5% 结果取自本轮实验，没有另做独立人工标注。三轮核查分别检验不同环节，未将单次模型训练解释为三次独立训练。
3. 核对成图、图间引用与主张。检查预览、字体缺字、画布边界、白底、600 dpi 和 4134 px 宽，核查 PDF、SVG 和压缩包。files.csv 记录导出尺寸和 SHA-256。按 175 mm Origin 风格排版，生成工具为 Matplotlib，无原生 OPJU 文件。

## 逐图证据与限制

1. 方法图。密度用 veh/km，计算速度用 km/h，预警阈值和区间用 mph。波速幅值限制为 8–25 km/h，前馈位移限制为 0–24 mph，下界不低于 0，上界不高于 85。占有率用于判断数据可用性，未在波速公式中作为连续解释变量。7.2 和 7.3 分别对应 Fig. 5 和 Fig. 3，不可把两者视为同一实验。
2. 分布图。条件为当前 25–55 mph、预测 60 min，METR-LA 与 PEMS-BAY 采用 M1 的最后 8064 步，其他按全部有效样本。KDE 固定 3 mph 高斯带宽。VPR 为 30–45 mph 最小分箱密度除以两侧峰值密度几何均值。MP 四站沿用原稿筛选的例子。有效样本至少 30 个才做单站检验。站点中位数排除无法计算的 VPR，I-24W 和 I-24E 五分钟数据各排除一站，零值可能源于空箱。单站 Dip 检验用固定种子和 2000 次模拟，名义检验未校正时间依赖与跨站多重比较，拒绝单峰性不等于确定双峰。Fig2_summary 中 old05、old01 是旧计数。ID 0–4 按图中行顺序。分箱敏感性测试中 I-24E 的 VPR 为 0.834–1.279，不能判定其稳定处于掩蔽一侧。I-24W 两种采样间隔在四种分箱下均超过 1。
3. 主结果。比较 11 种方法。图中点为全样本估计，区间按时间块重采样 2000 次后对分子与分母分别求和再取比值。检验对每个时间块赋等权，双侧配对符号翻转 2000 次，每个数据集内部对全部基准作 Holm 校正。Cliff’s δ 按 BCRC 减对照方向计算。检验对象是平均块差，和按样本数加权的总体差值可能略有不同。相对 Asym. CQR-PID，METR-LA 为 0.9524 对 0.9548，PEMS-BAY 为 0.9219 对 0.9229，校正 p 均约 0.005，δ 分别为 −0.059 和 −0.032。METR-LA 与 Asym. CQR 的 p 为 0.063。I-24W 与 I-24E 相对 Asym. CQR-PID 的校正 p 分别为 0.313 和 1.000。不同骨干、不同训练种子的显著性不能由本检验推出。旧稿两组主方法损失 0.9473 和 0.9231 本次未精确复现，原因未确定。见 prior_vs_rerun.csv。
4. 状态与案例。自由流取未来速度大于 55，过渡取未来速度 25–55，高风险取预测速度不高于 55。激波条件为当前速度高于 55、未来速度低于 45、下降至少 15 mph。样本为站点与时间的配对观测，分组可重叠。旧图 3 月案例不在本轮全长测试期。维持站点索引 98，使用真实 ID 717486，选取有完整前后窗口且此前 12 步无符合样本的首个合格时点。横轴为目标时间，2012-06-05 07:00 首次符合，36 个观测。案例只作描述，不从单例推断显著性。
5. 物理机制。选定 I-24W 2023-11-15 MP 53.3–55.3 七站，用 06:30 之后首次低于 40 mph 的时刻做 Theil–Sen 拟合。上游速度幅值 5.36 km/h，低于算法 8 km/h 截断值，属于个案诊断。全量 q–k 图保留流量计数大于 2、速度在 (4,85] mph 内、密度在 (1,220]、小时流量不超过 6500 的 803840 个站时观测。A 选 80–100 km/h 且流量在该组 65–85 分位，B 选 10–24 km/h 且密度至少 125。用未舍入中位数算出割线 −25.7 km/h，不作为单次激波估计。1 min 数据以持续性预测为基线，采用 Moderate 档。5 min 预测时主方法命中 22/153，对照 4/153。以六个连续 360 分钟块的命中数差做双侧精确符号翻转，p=0.25。tests.csv 的 I24W_1min 对九项探索性比较用 Bonferroni 校正。样本有限不能宣称显著因果效应。图 f 另用 5 min 网格预测 60 min，校准选 Strict。
6. 复核与失效。热图差值为门控减固定复核策略。27 种设定全为零复核，与不复核的损失相同。没有正触发的收益证据。连续失效仅扰动测试输入，保留原真值与掩码，在线校准仍有延迟反馈。种子为 42、123、2026，带为总体标准差，不是置信区间。40% I-24W 失效时 Asym. PID 平均 0.8210 低于 BCRC 的 0.9492。仅作描述。
7. 迁移与运行。GWNet 和 DLinear 仅比较图示两数据集。I-24W DLinear 在 GPU 上严格未来扰动检查最大差 7.63×10⁻⁶，差异在预测分位数已出现，事件特征差为 0。另一次 CPU 推理检查在两个时点、两种扰动下均为零，不能据此将 GPU 判定改成通过。未证明存在泄漏或已彻底排除泄漏。CPU 为 Intel Xeon W-11855M。校准模块用合成 325 站、200 步，预热 5 次，正式计时 100 次，按每次耗时除以 200 求均值及 P95。另用 tracemalloc 测 5 次取峰值。BCRC 均值 0.0950 ms/步，P95 0.1090，峰值 1.527 MiB。未包含预测骨干和通信，不代表端到端部署时延。

## English captions

**Fig. 1.** Observation-aware prediction interval calibration, conditional queue warnings and budget-constrained review. The empirical panels illustrate distinct short-horizon and network-level evaluations.

**Fig. 2.** Conditional speed distributions at a 60-min horizon given a current speed of 25–55 mph. Station medians and pooled valley-to-peak ratios are shown alongside nominal dip-test rejection rates. Blue ranges indicate sensitivity to bin width.

**Fig. 3.** Interval width, shock-onset coverage and net engineering loss for Graph WaveNet forecasts. Insets report widths for the two closely overlapping methods. Holm-adjusted tests compare block losses against Obs-Aware BCRC within each dataset.

**Fig. 4.** Coverage in overlapping traffic regimes and a selected 60-min forecasting example. Times refer to target observations. The vertical dotted line marks the first observation satisfying the shock-onset definition in the displayed window.

**Fig. 5.** Westbound traffic dynamics, a selected threshold-crossing front and pooled flow–density states. The seven-station estimate and the pooled secant describe different quantities. The short-horizon comparison uses persistence forecasts and six time blocks.

**Fig. 6.** Simulated review costs and loss under continuous input outages. The gate selected no reviews in all 27 settings. Shaded bands summarize variation across three dropout masks.

**Fig. 7.** Net loss across two forecasting backbones and calibration-only CPU benchmarks. Runtime percentiles refer to run averages. The exact-zero future-perturbation diagnostic failed for the I-24W DLinear GPU run.

