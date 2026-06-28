你现在位于一个 LLM 归因研究代码仓库中。你的第一项任务是深入阅读两个参考实现，理解它们的算法流程、可复用组件、数据接口、评估方式与工程约定，并据此给出一份足够具体的实施计划，然后再实施。

# 一、参考代码位置

请重点阅读以下两个目录及其依赖、调用入口、测试和示例：

1. MExGen / ICX360：

   * `baselines/ICX360-main/icx360/algorithms/mexgen`

2. ProxySPEX / shapiq：

   * `baselines/shapiq-main/src/shapiq/approximator/proxy/proxyspex.py`

必要时请沿着 import 和调用链继续阅读相关文件，不要只看这两个目录中的单个文件。尤其要找到：

* MExGen 的输入表示、文本分割方式、扰动/遮蔽方式；
* scalarizer 的具体实现与接口；
* C-LIME、LOO、SHAP 或多层级细化的实现位置；
* MExGen 的实验与评估脚本、指标计算方式；
* ProxySPEX 的 mask/coalition 输入形式；
* GBT proxy 如何训练、其输入和标签分别是什么；
* Fourier 系数或 interaction 的提取过程；
* ProxySPEX 的采样策略、输出格式、评估指标与 query-budget 统计方式；
* 两个项目中已经存在、可以直接复用的工具函数、数据结构、日志模块、结果保存机制和可视化组件。

# 二、先确认的关键认识

请以如下理解为准，并在阅读代码后明确指出其与实际实现的对应关系或差异。

## 1. 设想的工作流

对于每一个待解释样本 `x`，都单独执行局部解释：

1. 对当前样本的粗粒度文本单元采样多个 binary masks；
2. 对每个 mask 构造扰动后的上下文；
3. 调用目标 LLM；
4. 使用 MExGen 风格 scalarizer，将扰动输出与原始输出比较，得到一个实值；
5. 使用当前样本自己的 `(mask, scalarized_value)` 数据训练一个局部 GBT proxy；
6. 从该局部 proxy 中提取当前样本的主效应与二阶交互；
7. 用这些结果决定哪些文本区域值得进一步细化。

因此，GBT 的输入不是句子、段落或短语的原始文本，而是二值 mask 向量：

```python
z = [1, 0, 1, 1, 0]
```

其中第 `i` 维表示第 `i` 个句子或段落是否被保留。目标标签是：

```python
scalarizer(masked_llm_output, original_llm_output)
```

请特别检查 ProxySPEX 是否确实按照“mask 向量 -> 目标模型输出”的方式训练 proxy，并说明其实际代码中的输入、输出、采样和 Fourier extraction 对应在哪里。

## 2. 我们希望解决的问题

现有 MExGen 式多层级解释通常根据单元的边际重要性，选择 top-k 文本区域继续细化。

但在多跳 QA、跨句推理、RAG 证据链等任务中，可能存在两个单元：

[
|\phi_i| \approx 0,\qquad |\phi_j| \approx 0,\qquad |\phi_{ij}| \gg 0,
]

即它们各自边际作用较弱，但必须联合出现才能支持生成结果。仅按主效应细化，可能漏掉这类“联合关键证据”。

我们的目标是提出一个小而清晰的方法：

> 使用 ProxySPEX 风格的局部 GBT proxy 发现粗粒度文本单元间的稀疏二阶 interaction；再将 interaction 信号用于指导 MExGen 的多层级细化，从而在固定 LLM query budget 下，更有效地定位协同证据。

请注意：我们的核心不是恢复完整高阶 Fourier spectrum，也不是训练全局 GBT，更不是替代 MExGen 的 scalarizer。核心是：

```text
coarse interaction discovery
    -> interaction-guided refinement
    -> fine-grained evidence localization
```

# 三、拟做方法：请据此设计具体实现计划

暂定方法名：

```text
IG-MExGen
Interaction-Guided Multi-Level Explanations for Generative Language Models
```

请先按以下最小可行版本设计，不要擅自扩大成复杂系统。

## A. Coarse stage：句子级 interaction discovery

对一个输入样本：

1. 将上下文切分为句子级单元：

[
x = (u_1, u_2, \ldots, u_d).
]

2. 调用目标 LLM 获得原始输出：

[
y^o = f(x).
]

3. 采样 `m_coarse` 个句子级 binary masks：

[
z^{(r)} \in {0,1}^d.
]

4. 对每个 mask：

   * 根据 mask 构造句子级扰动文本；
   * 调用目标 LLM；
   * 使用 MExGen scalarizer 计算：

[
\nu_x(z^{(r)}) = \mathcal{S}(f(x_{z^{(r)}}), y^o).
]

5. 使用当前样本的：

[
{(z^{(r)}, \nu_x(z^{(r)}))}*{r=1}^{m*{\text{coarse}}}
]

训练局部 GBT proxy：

[
g_x^{\text{coarse}}(z) \approx \nu_x(z).
]

6. 复用或适配 ProxySPEX，从 `g_x^{coarse}` 中提取：

   * 一阶主效应；
   * 二阶 interaction；
   * 暂时只保留最高到二阶，不做高阶 interaction。

即输出至少应包括：

```python
main_effects: dict[int, float]
pair_interactions: dict[tuple[int, int], float]
proxy_fidelity: float
```

## B. Interaction-guided refinement score

对每个粗粒度单元 `u_i`，定义细化优先级：

[
R_i =
\alpha |\widehat F({i})|
+
(1-\alpha)
\sum_{j \in \mathrm{TopQ}(i)}
|\widehat F({i,j})|.
]

其中：

* 第一项是主效应；
* 第二项是该单元参与的 strongest pairwise interactions；
* `TopQ(i)` 只保留最强的少数交互邻居，避免大量弱 interaction 累积；
* 从 `R_i` 中选择 top-k 句子进行短语级细化；
* 同时选择 top-k strongest sentence pairs 做跨句联合细化。

请考虑将主效应、interaction、refinement score 和最终选择结果存为结构化结果，方便后续分析和可视化。

## C. Fine stage：保持简单，不要过度设计

### C1. 单句细化

对被选中的 top-k 句子：

1. 将句子切分为短语；
2. 固定其他上下文，只遮蔽该句中的短语；
3. 使用 MExGen 已有 C-LIME、LOO 或最接近的可复用实现，得到短语级主效应。

第一版优先考虑：

```text
sentence-level ProxySPEX
+
phrase-level C-LIME
```

而不是在每个句子内部再次运行完整 ProxySPEX。

### C2. 高交互句对的联合细化

对最强的 top-1 或 top-k sentence pair：

1. 分别将两个句子切分为短语；
2. 只对这两个句子的少量候选短语执行联合遮蔽；
3. 使用有限差分或其他简单、可解释的二阶量来评估短语对交互：

[
\Delta_{pq}
===========

## \nu(p,q)

## \nu(p,\bar q)

\nu(\bar p,q)
+
\nu(\bar p,\bar q).
]

目标是定位：

```text
哪两个跨句短语共同构成证据链？
```

第一版不要求对所有短语对做穷举。请在计划中提出一个明确、预算受控的候选筛选方法，例如仅保留各句 C-LIME top-r 短语后再做联合遮蔽。

# 四、工程与代码质量要求

## 1. 最大化复用参考工作

不要重新实现已经存在且可靠的组件。

优先检查并复用：

* MExGen 的 scalarizer；
* MExGen 的文本分割、masking、C-LIME、LOO、多层级逻辑；
* ProxySPEX 的 GBT fitting；
* ProxySPEX 的 Fourier / interaction extraction；
* 已有的 sampling、random seed、结果保存和 metric 工具。

若因为接口不兼容而不能直接复用，请明确说明：

1. 哪个模块不能直接复用；
2. 为什么不能复用；
3. 是应该写 adapter，还是抽取最小逻辑；
4. 新实现与参考代码的对应关系。

不要复制粘贴大段参考代码后再修改；优先用清晰的封装、适配器和组合方式调用已有代码。

## 2. 可读性和注释

参考工作的代码质量较高。请学习其实现风格，并为新增代码写清楚注释。
避免只写“train model”“compute score”这类无信息注释。

## 3. 所有配置落成 YAML

所有可变实验参数必须使用 `.yaml` 文件管理，不要把超参数散落在 Python 文件中。

至少应包括：

* 数据集与数据切分；
* 目标 LLM 和 generation 参数；
* scalarizer 配置；
* coarse/fine segmentation；
* mask 策略；
* coarse/fine query budget；
* GBT / ProxySPEX 参数；
* interaction 阶数上限；
* top-k、top-q、top-r；
* random seed；
* 输出目录；
* 评估配置；
* 缓存开关与缓存目录。

请设计合理的默认配置、数据集配置和模型配置的层次结构，而不是只有一个巨大的 YAML 文件。

## 4. 数据集

第一阶段数据集固定为：

```text
HotpotQA
SQuAD
XSum
```

建议把它们抽象成统一的数据接口，但不要抹平任务差异：

* HotpotQA：主任务，重点验证 multi-hop / cross-sentence interaction；
* SQuAD：单跳 QA 对照；
* XSum：摘要任务，验证方法并非只适用于 QA。

请在计划中说明每个数据集样本如何转换为：

```python
context
question_or_prompt
reference_or_target_output
metadata
```

并说明目标 LLM prompt 如何构造。

## 5. 评估与参考工作对齐

评估优先对齐 MExGen 和 ProxySPEX 已实现或论文报告的指标，不要凭空发明一组不相关指标。

请先从代码中确认两项工作实际提供了哪些指标和评估脚本，并在计划中明确：

* 哪些指标可直接复用；
* 哪些需要适配到生成式文本归因；
* 每个指标衡量什么；
* 哪些指标用于最终文本解释 fidelity；
* 哪些指标用于 proxy fidelity；
* 如何在固定 LLM query budget 下公平比较。

预期至少覆盖以下几类，但必须以代码和论文实现为准：

```text
1. Explanation faithfulness
   - deletion / insertion 或 AUPC 类指标
   - sufficiency
   - comprehensiveness
   - 输出相似度下降曲线

2. Proxy fidelity
   - GBT 对 mask-space target value 的 R^2 或等价指标
   - 在 held-out mask 上评估，而不是只报告训练拟合

3. Efficiency（必须包含！）
   - 每个样本的目标 LLM 调用次数
   - scalarizer 调用次数
   - wall-clock time
   - coarse 和 fine stage 的预算拆分

4. Interaction-specific evaluation
   - 在可控短上下文子集上，以高预算或近似穷举方式构造 interaction oracle
   - top-k pair recall / precision 或 ranking agreement
   - interaction-guided refinement 是否更常覆盖 oracle-important 单元或句对
```

基线至少考虑：

```text
MExGen LOO
MExGen C-LIME
MExGen 的原始主效应驱动多层级细化
random refinement
adjacent-pair refinement
ProxySPEX without interaction-guided refinement
IG-MExGen
```

所有方法必须使用匹配或明确报告的 query budget。

# 五、你这一步必须输出的内容

现在请不要写实现代码。请输出一份 `docs/task_1_plan.md`，中文撰写，内容必须具体，至少包含以下部分：

## 1. 参考代码阅读报告

分别说明：

* MExGen 的关键模块、入口、数据流、核心类/函数；
* ProxySPEX 的关键模块、入口、数据流、核心类/函数；
* 每个关键模块的文件路径；
* 可以直接复用的部分；
* 需要 adapter 的部分；
* 可能存在的接口、依赖或许可风险；
* 你对 MExGen 和 ProxySPEX 实际实现与上述方法设想之间的差异理解。

不要只总结论文，请结合仓库中的实际代码路径、类名、函数名和数据结构。

## 2. 预期目录结构

请给出准备新增或修改后的具体目录树。注意，不要 import 参考实现，这会导致依赖。

## 3. 逐步骤实现计划

按实际代码执行顺序说明：

1. 数据加载；
2. prompt 构造；
3. 原始输出生成与缓存；
4. coarse segmentation；
5. mask sampling；
6. masked generation 与 scalarization；
7. local GBT proxy fitting；
8. interaction extraction；
9. refinement score；
10. phrase-level C-LIME；
11. cross-sentence joint masking；
12. 结果序列化；
13. 评估；
14. 可视化与日志；
15. 测试。

每一步都要说明：

* 输入；
* 输出；
* 依赖哪个现有组件；
* 是否需要新增适配器；
* 关键配置项；
* 失败或边界情况如何处理。

## 4. 实验与评估计划

请列出：

* HotpotQA、SQuAD、XSum 的第一版实验设置；
* 每个数据集的样本数建议；
* 固定 query-budget 下的比较方案；
* 推荐的 coarse/fine budget 初值；
* 如何构造小规模 oracle interaction evaluation；
* 需要哪些消融；
* 预期保存哪些原始中间结果，以支持论文作图和错误分析。


# 六、计划质量标准

计划必须达到“另一位研究者看完就能按目录和步骤直接开始实现”的程度。

请避免以下行为：

* 只给高层概述；
* 未读代码就假设 API；
* 把局部 proxy 错写成跨样本训练；
* 把 GBT 错写成直接处理句子文本；
* 提出没有预算控制的全组合 interaction 搜索；
* 忽略结果缓存；
* 忽略随机种子与重复实验；
* 在没有确认参考实现前重造 MExGen 或 ProxySPEX。

最后，请先给出计划报告，等待我确认后再开始编码。
