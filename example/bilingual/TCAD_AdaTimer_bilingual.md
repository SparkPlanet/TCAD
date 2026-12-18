# Pre-Routing Timing Prediction Across Different Technology Nodes (IEEE TCAD 期刊扩展版 — 中英对照)

## Abstract / 摘要

In the domain of Very-Large-Scale Integration (VLSI) design, the accuracy of pre-routing timing prediction is of paramount importance for ensuring the performance and reliability of integrated circuits. Traditional methods based on machine learning necessitate the availability of extensive and high-quality datasets. However, this requirement poses significant challenges for advanced technology nodes due to the laborious and time-intensive nature of data preparation. To address this critical issue, we introduce a novel transfer learning framework that leverages data from preceding technology nodes to facilitate learning and prediction on the target node. Our methodology commences with the disentanglement and alignment of timing path features across different nodes, ensuring the preservation and effective translation of intrinsic timing path properties. Subsequently, we employ a Bayesian-based model to predict the arrival times of individual timing paths. This model is particularly adept at managing the high variability inherent in arrival times and exhibits strong generalization capabilities to novel design scenarios. Moreover, we propose a new algorithm to reweight the preceding node data during training by estimating their transferability through the cell type distribution. We validate the efficacy of our proposed framework through comprehensive experimental evaluations, demonstrating successful transfer learning from $130nm$ or $45nm$ to $7nm$ technology nodes. The results underscore the potential of our approach to significantly mitigate the dependency on extensive data preparation while maintaining high accuracy in timing prediction for cutting-edge VLSI designs.

> **中文**：在超大规模集成电路（VLSI）设计领域，布线前时序预测（pre-routing timing prediction）的准确性对于保障集成电路的性能与可靠性至关重要。基于机器学习的传统方法通常需要大量高质量的数据集作为支撑；然而，对于先进工艺节点（advanced technology nodes）而言，由于数据准备过程极为繁琐且耗时，这一要求带来了严峻挑战。为解决这一关键问题，本文提出了一种新颖的迁移学习框架，利用既有工艺节点（preceding technology nodes）的数据来辅助目标工艺节点上的模型学习与预测。我们的方法首先对不同工艺节点的时序路径特征进行解耦（disentanglement）与对齐（alignment），从而确保时序路径内在属性得以保留并有效迁移。随后，我们采用一种基于贝叶斯的模型来预测各条时序路径的到达时间（arrival times）；该模型尤其擅长应对到达时间固有的高度变异性，并对全新的设计场景展现出强大的泛化能力。此外，我们还提出了一种新算法，通过单元类型分布（cell type distribution）估计既有工艺节点数据的可迁移性（transferability），并在训练过程中对源节点数据进行重加权（reweight）。我们通过全面的实验评估验证了所提框架的有效性，展示了从 $130nm$ 或 $45nm$ 工艺节点向 $7nm$ 工艺节点的成功迁移学习。实验结果充分表明，本文方法能够在大幅降低对大规模数据准备依赖的同时，为前沿 VLSI 设计保持高精度的时序预测性能。

---

## I. Introduction / 引言

The design of contemporary integrated circuits (ICs) imposes stringent demands on timing constraints to ensure optimal performance and reliability. To adhere to these rigorous timing requirements, the placement and routing (PnR) processes are frequently conducted in an iterative manner, necessitating multiple iterations to meet the specified timing objectives. This iterative nature of PnR can be highly time-consuming and resource-intensive, often prolonging the design cycle significantly. As a consequence, researchers are actively developing methodologies to predict the timing report prior to the completion of the routing step. This 'look-ahead' mechanism provides preliminary feedback that can be utilized for early-stage timing optimization, potentially expediting the overall chip design process and reducing the number of required iterations.

> **中文**：现代集成电路（IC）设计对时序约束提出了极为严苛的要求，以确保芯片具备最优的性能与可靠性。为满足这些严格的时序需求，布局布线（placement and routing, PnR）流程通常需要以迭代方式进行，往往要经历多轮反复才能达成既定的时序目标。PnR 流程的这种迭代特性非常耗时且消耗大量计算资源，常常显著拉长芯片设计周期。因此，研究人员正积极开发在布线步骤完成之前预测时序报告的方法。这种“前瞻式”（look-ahead）机制能够提供初步反馈，用于早期阶段的时序优化，从而有望加速整体芯片设计流程并减少所需的迭代次数。

**Fig. 1.** (a) Trained on limited 7nm netlist data. (b) Trained on both limited 7nm netlist data and 130nm netlist data.

> **中文**：**图 1.** (a) 仅在有限的 7nm 网表数据上进行训练。(b) 同时在有限的 7nm 网表数据和 130nm 网表数据上进行训练。

The widely-used timing prediction approach is the linear RC static timing analysis (STA) model, e.g., Elmore's model [rubinstein1983signal], which quickly evaluates timing using placement results. However, the efficacy of such models is compromised by the absence of detailed routing information, which is indispensable for precise timing analysis. Recent studies have achieved remarkable achievements in pre-routing timing prediction by leveraging machine learning (ML) methodologies. For instance, Barboza *et al.* [barboza2019machine] introduced a method to predict local net/cell delay and slew using features derived from high-level placement results. Similarly, Guo *et al.* [guo2022timing] proposed an end-to-end graph neural network (GNN) framework for predicting pre-routing arrival time and slack values at critical timing endpoints. Additionally, Wang *et al.* [wang2023restructure] developed an endpoint embedding framework that integrates both netlist and layout information to enhance timing optimization.

> **中文**：目前广泛使用的时序预测方法是线性 RC 静态时序分析（static timing analysis, STA）模型，例如 Elmore 模型 [rubinstein1983signal]，该方法利用布局结果快速评估时序。然而，由于缺乏精确时序分析所不可或缺的详细布线信息，此类模型的有效性大打折扣。近期研究借助机器学习（ML）方法在布线前时序预测领域取得了显著成果。例如，Barboza 等人 [barboza2019machine] 提出了一种利用高层布局结果中提取的特征来预测局部线网/单元延迟（net/cell delay）和转换时间（slew）的方法。类似地，Guo 等人 [guo2022timing] 提出了一种端到端图神经网络（GNN）框架，用于预测关键时序端点（timing endpoints）的布线前到达时间和时序裕量（slack）。此外，Wang 等人 [wang2023restructure] 开发了一种融合网表与版图信息的端点嵌入框架，以进一步提升时序优化效果。

Despite the considerable progress achieved through these ML-based approaches, a critical challenge persists: training a precise and highly generalizable ML-based timing model necessitates a substantial volume of training data at the target technology node. When trained on limited data, the performance of the timing predictor can deteriorate markedly, as illustrated in Fig. 1(a). This issue is exacerbated by the rapid advancement of technology nodes, where the collection of comprehensive timing data necessitates the execution of a series of computationally intensive tools, rendering the data collection process exceptionally time-consuming and resource-demanding. This presents a formidable challenge for training accurate timing predictors for advanced technology nodes. To address this issue, we propose a transfer learning framework to leverage extensive data from preceding technology nodes in conjunction with limited data from the target node. This approach aims to enhance the performance of timing prediction at the target node, as depicted in Fig. 1(b).

> **中文**：尽管上述基于机器学习的方法取得了长足进步，但一个关键挑战依然存在：要训练一个精确且具有强泛化能力的机器学习时序模型，需要在目标工艺节点上获取海量训练数据。当仅使用有限数据进行训练时，时序预测器的性能会显著下降，如图 1(a) 所示。随着工艺节点的快速演进，这一问题愈发突出——收集全面的时序数据需要运行一系列计算密集型工具，使得数据采集过程极其耗时且消耗资源，这为面向先进工艺节点训练高精度时序预测器带来了巨大挑战。为解决这一问题，本文提出了一种迁移学习框架，将既有工艺节点的大量数据与目标节点的有限数据相结合，旨在提升目标工艺节点上的时序预测性能，如图 1(b) 所示。

In the context of transfer learning for VLSI timing prediction, three primary challenges must be addressed to ensure efficacy and reliability. First, transfer learning endeavors to exploit common and transferable knowledge across disparate data distributions. Netlist data intrinsically comprises two distinct types of knowledge: node-dependent and design-dependent. Node-dependent knowledge pertains to the characteristics of standard cell types, which can vary markedly across different technology nodes, including variations in cell libraries and electrical properties. Conversely, design-dependent knowledge encapsulates the intrinsic functionalities of timing paths, which remain consistent irrespective of the technology node. These two types of knowledge are intricately interwoven within the netlist graph, complicating the isolation and utilization of the transferable components across different nodes. The effective disentanglement of these intertwined features is paramount for successful transfer learning. Second, the arrival time values of different timing paths in VLSI circuits can exhibit substantial variability, sometimes differing by one or even two orders of magnitude. This significant variability poses a formidable challenge for machine learning-based regression models, which must accurately predict timing across a wide range of values. Third, the limited data availability at the target technology node exacerbates the difficulty of training a reliable timing predictor. With only a sparse dataset available for the target node, there is a heightened risk of overfitting the model to the training designs. Overfitting impairs the model's ability to generalize to new and unseen designs, thereby limiting its practical applicability. This scarcity of data necessitates innovative approaches to maximize the utility of the available information and enhance the model's generalization capabilities.

> **中文**：在面向 VLSI 时序预测的迁移学习中，必须解决三大主要挑战以确保方法的有效性与可靠性。首先，迁移学习旨在跨越不同数据分布挖掘共享且可迁移的知识。网表数据本质上包含两类截然不同的知识：工艺节点相关知识（node-dependent knowledge）与设计相关知识（design-dependent knowledge）。工艺节点相关知识涉及标准单元类型的特性，在不同工艺节点间差异显著，包括单元库和电气特性的变化；相反，设计相关知识表征时序路径的内在逻辑功能，无论处于何种工艺节点都保持一致。这两类知识在网表图中紧密交织在一起，使得跨节点分离并利用可迁移成分变得十分困难。因此，有效解耦这些相互交织的特征是实现成功迁移学习的关键。其次，VLSI 电路中不同时序路径的到达时间数值往往存在极大差异，有时甚至相差一到两个数量级。这种显著的变异性给基于机器学习的回归模型带来了严峻挑战，因为模型必须在极为宽广的数值范围内实现精准的时序预测。第三，目标工艺节点上有限的数据量进一步加剧了训练可靠时序预测器的难度。在目标节点仅有稀疏数据集的情况下，模型极易对训练设计产生过拟合（overfitting），从而削弱其向未见新设计泛化的能力，限制实际应用价值。这种数据稀缺性要求我们提出创新方法，以最大化已有信息的利用效率并增强模型的泛化能力。

To mitigate these challenges, we propose a novel framework tailored for timing prediction that first disentangles the features of the timing path into node-dependent and design-dependent parts in the latent feature space, then, we align these two parts separately by minimizing a node-based contrastive loss and a design-based discrepancy loss. Subsequently, with the disentangled features, we propose a new Bayesian machine learning-based framework that can adapt to highly variable arrival time values and generalize well to new designs. We further provide a new algorithm to estimate data transferability by calculating the discrepancy between the distributions of the cell type. With this estimation, we reweight the data from source technology nodes, leading to better transfer learning efficacy.

> **中文**：为缓解上述挑战，我们提出了一种专门面向时序预测的新型框架。该框架首先在潜在特征空间（latent feature space）中将时序路径特征解耦为工艺节点相关部分和设计相关部分，随后通过最小化基于节点的对比损失（node-based contrastive loss）和基于设计的差异损失（design-based discrepancy loss）分别对这两部分特征进行对齐。接着，利用解耦后的特征，我们提出了一种全新的基于贝叶斯机器学习的预测框架，能够自适应地处理高度变化的到达时间数值，并对新设计保持良好的泛化能力。此外，我们还提出了一种通过计算单元类型分布之间差异来估计数据可迁移性的新算法。借助这一可迁移性估计，我们对来自源工艺节点的数据进行重加权，从而获得更优异的迁移学习效果。

To validate the effectiveness of our proposed method, we collect abundant data at the $130nm$ and $45nm$ node and limited data at the $7nm$ node as our training set, then test its performance using the $7nm$ data. The experimental results show that our method outperforms its counterparts by a significant margin. The main contribution can be summarized as follows:

> **中文**：为验证所提方法的有效性，我们在 $130nm$ 和 $45nm$ 工艺节点收集了大量数据，并在 $7nm$ 工艺节点收集了有限数据作为训练集，随后在 $7nm$ 数据上测试模型性能。实验结果表明，本文方法以显著优势超越了现有同类方法。本文的主要贡献可总结如下：

- To the best of our knowledge, we are the first to investigate transfer learning from different technology nodes in timing prediction.
  > **中文**：据我们所知，本文首次研究了时序预测领域中跨不同工艺节点的迁移学习问题。

- A new feature disentanglement framework is proposed, which first decouples the timing path features into node-dependent and design-dependent parts and aligns them separately.
  > **中文**：提出了一种新的特征解耦框架，首先将时序路径特征分解为工艺节点相关部分与设计相关部分，并分别对其进行对齐。

- To enable effective generalization to new designs, we propose a novel Bayesian machine learning-based timing predictor.
  > **中文**：为实现对新设计的有效泛化，提出了一种新颖的基于贝叶斯机器学习的时序预测器。

- We also propose a new algorithm to estimate the data transferability by calculating the optimal transport distance between the cell-type distributions of different technology nodes.
  > **中文**：提出了一种通过计算不同工艺节点单元类型分布之间的最优传输距离（optimal transport distance）来估计数据可迁移性的新算法。

- With the transferability estimation, we assign different importance to data from source technology nodes during training to further improve the transfer learning efficacy.
  > **中文**：基于可迁移性估计结果，在训练阶段为来自源工艺节点的数据赋予不同的重要度权重，以进一步提升迁移学习效果。

- The experimental results on transfer learning from $130nm$ or $45nm$ node to $7nm$ node verify the effectiveness of our method.
  > **中文**：在从 $130nm$ 或 $45nm$ 节点向 $7nm$ 节点进行迁移学习的实验结果充分验证了所提方法的有效性。

The remainder of this article is organized as follows. Section II lists some preliminaries about timing prediction and illustrates the problem formulation. Section III gives an overview of our pre-routing timing prediction across different technology nodes. Sections IV--VI illustrate the details of each part, including the feature disentanglement and alignment, Bayesian-based prediction method, and transferability estimation. Section VII presents our experimental results, followed by a conclusion in Section VIII.

> **中文**：本文其余部分组织如下：第 II 节介绍时序预测相关的预备知识并阐述问题建模；第 III 节概述本文跨工艺节点的布线前时序预测框架；第 IV 节至第 VI 节详细阐述各组成部分的设计细节，包括特征解耦与对齐、基于贝叶斯的预测方法以及可迁移性估计；第 VII 节展示实验结果；第 VIII 节对全文进行总结。

---

## II. Preliminaries / 预备知识

### A. ML-based Timing Prediction / 基于机器学习的时序预测

Before the machine learning era, traditional methods [qiu2010fast, liu2004pre, bodapati2000pre] for timing prediction have been used for years. With the rapid development of machine learning, ML-based timing prediction techniques have been explored and proven to be successful. These approaches leverage large datasets and utilize ML algorithms to model the circuit timing. For routed wire timing estimation, [cheng2020fast] adopts XGBoost [chen2016xgboost] to predict the wire timing based on the tree and non-tree RC networks. Later, [ye2023fast] adopts a tailored GNN to model the complex paths in RC networks. Meanwhile, [kahng2019unobserved] and [xing2023total] investigate timing prediction across different process-voltage-temperature (PVT) corners. For pre-routing timing prediction, the missing routed wire information poses challenges for accurate timing estimation. Early attempts [barboza2019machine, he2022accurate] mainly leverage ML algorithms to model local timing delay with physical information from the placement stage. In [barboza2019machine], the authors propose a random forest model that first utilizes extracted placement features to predict routed net delay and slew. Then, relying on PERT traversals [chang2003statistical], the overall circuit timing is determined based on the prediction results output by the random forest model. Following [barboza2019machine], [he2022accurate] incorporates the FLUTE algorithm [chu2007flute] to construct a look-ahead RC network that provides a fast estimation for the routed wire information and significantly improves the pre-routing timing estimation accuracy. Later, many end-to-end pre-routing timing prediction methods [guo2022timing, Cao2023tf, he2024optimization, song2023critical, wang2023restructure] have been proposed. To further accelerate the timing prediction, Guo *et al.* [guo2022timing] propose a timing engine-inspired GNN model. By representing netlists as graphs, GNNs can capture the relationships and dependencies between circuit elements. The proposed GNN model predicts global timing metrics at timing endpoints in an end-to-end fashion, eliminating the need for additional feature engineering and invoking STA tools. Meanwhile, [Cao2023tf] incorporate transformers [vaswani2017attention] to predict the timing delay for each path. Specifically, by modeling each timing path as a sequence, the attention mechanism in transformers can effectively capture the timing information encoded in various cells and netlist structures. Following [Cao2023tf], [he2024optimization] proposes a new automatic feature extractor that leverages a customized heterogeneous GNN as the encoder. Besides, [he2024optimization] also considers timing optimization techniques, for example, gate sizing [zhou2022heterogeneous, nath2022transsizer], to further boost the performance. Song *et al.* [song2023critical] utilizes multilayer perceptrons (MLPs) to encode the pre-routing path delay and PVT features to compensate for the sequence-based features.

> **中文**：在机器学习时代到来之前，传统的时序预测方法 [qiu2010fast, liu2004pre, bodapati2000pre] 已被沿用多年。随着机器学习的快速发展，基于机器学习的时序预测技术得到了广泛探索并被证明行之有效。这类方法借助大规模数据集，利用机器学习算法对电路时序进行建模。在布线后互连线时序估计方面，文献 [cheng2020fast] 采用 XGBoost [chen2016xgboost] 基于树形及非树形 RC 网络预测线网时序；随后，文献 [ye2023fast] 采用定制的图神经网络（GNN）对 RC 网络中的复杂路径进行建模。与此同时，文献 [kahng2019unobserved] 与 [xing2023total] 研究了跨不同工艺-电压-温度（process-voltage-temperature, PVT）角（corners）的时序预测问题。对于布线前时序预测，由于缺乏实际布线后的互连线信息，精确估计时序面临较大挑战。早期探索 [barboza2019machine, he2022accurate] 主要利用机器学习算法结合布局阶段的物理信息对局部时序延迟进行建模。在文献 [barboza2019machine] 中，作者提出了一种随机森林模型，首先利用提取的布局特征预测布线后的线网延迟与转换时间，随后依托 PERT 遍历（PERT traversals）[chang2003statistical] 基于随机森林模型的预测结果推算整体电路时序。继文献 [barboza2019machine] 之后，文献 [he2022accurate] 引入 FLUTE 算法 [chu2007flute] 构建前瞻式 RC 网络，为布线后的互连线信息提供快速估计，显著提升了布线前时序估计精度。此后，众多端到端布线前时序预测方法相继被提出 [guo2022timing, Cao2023tf, he2024optimization, song2023critical, wang2023restructure]。为进一步加速时序预测，Guo 等人 [guo2022timing] 提出了一种受时序引擎启发的 GNN 模型。通过将网表表示为图结构，GNN 能够有效捕捉电路元件之间的关联与依赖关系；该模型以端到端方式直接预测时序端点的全局时序指标，无需额外的特征工程，也不必调用 STA 工具。与此同时，文献 [Cao2023tf] 引入 Transformer [vaswani2017attention] 预测每条路径的时序延迟——具体而言，通过将每条时序路径建模为序列，Transformer 中的注意力机制可以有效捕获蕴含在各类单元及网表结构中的时序信息。继文献 [Cao2023tf] 之后，文献 [he2024optimization] 提出了一种采用定制异构 GNN 作为编码器的新型自动特征提取器，并进一步考虑了门尺寸调整（gate sizing）[zhou2022heterogeneous, nath2022transsizer] 等时序优化技术以提升预测性能。Song 等人 [song2023critical] 则利用多层感知机（MLP）对布线前路径延迟和 PVT 特征进行编码，以补充基于序列的特征表示。

However, most previous ML-based timing predictors rely solely on the provided pre-routing netlist structures, which do not align with the optimized sign-off structures. Consequently, these methods often yield inaccurate timing prediction results. In order to address this issue, Wang *et al.* [wang2023restructure] introduced a timing optimization-aware predictor capable of handling netlist restructuring. By recognizing that timing endpoints remain unchanged during timing optimization, the authors focus on global endpoint-level prediction instead of the previously utilized local cell-level prediction. They also propose incorporating supplementary information from the layout to model the impact of timing optimization. This study demonstrates that adopting a global endpoint-wise perspective from both the netlist and layout significantly enhances optimization-aware timing estimation. Following [wang2023restructure], our proposed timing model is also timing optimization-aware.

> **中文**：然而，此前大多数基于机器学习的时序预测器仅依赖于给定的布线前网表结构，而该结构与经过优化后的签核（sign-off）网表结构并不一致，因此这些方法往往会产生不准确的时序预测结果。为解决这一问题，Wang 等人 [wang2023restructure] 提出了一种能够处理网表重构（netlist restructuring）的时序优化感知预测器。鉴于时序端点在时序优化过程中保持不变，作者将预测粒度从以往的局部单元级转向全局端点级，并提出引入版图中的补充信息来建模时序优化的影响。该研究表明，从网表与版图双重视角出发采用全局端点级建模方式，能够显著提升优化感知的时序估计精度。沿袭文献 [wang2023restructure] 的思路，本文所提出的时序模型同样具备时序优化感知能力。

### B. Graph Model in EDA / EDA 中的图模型

Since the circuit can be intuitively represented by a graph, where gates are depicted as nodes and wires as edges, the graph model is extensively utilized in various applications within the modern design process, offering significant simplification of problem formulation and algorithm analysis. Moreover, it effectively addresses numerous challenges present in typical EDA flow, such as technology mapping [chen1992dag, francis1991chortle], testability analysis [cheng1995timing], circuit partitioning [caldwell1999hypergraph, selvakkumaran2006multiobjective], placement [hu2004fine, yu2015methodology], and more. Besides, different graph algorithms can be employed based on specific application characteristics. For example, Bryant *et al.* [bryant1986graph] present a new algorithm for efficiently representing and manipulating Boolean functions using directed acyclic graphs in logic design verification. Constructing a power network with minimal wire length can be modeled as a minimum tree construction (MST) problem [wang2009electronic]. In global routing, Jason *et al.* [cong1997performance] develop a global router for standard cell design, which optimizes interconnect topologies and wire sizes to reduce critical path delays, employing either a channel graph model [cong1997performance] or grid graph model [albrecht2000provably]. In detailed routing, to represent the relative positions of different nets within a channel routing instance, horizontal and vertical constraint graphs are utilized in [yoshimura1982efficient]. Other commonly used graph algorithms in EDA include network flow for placement [lin2017mrdp], graph partitioning [alpert2000hypergraph] and graph coloring for layout decomposition [yu2014layout], etc.

> **中文**：由于电路可以直观地表示为图结构（其中逻辑门作为节点、互连线作为边），图模型在现代芯片设计流程的各类应用中得到了广泛使用，极大地简化了问题建模与算法分析。此外，图模型能够有效应对典型 EDA 流程中的诸多挑战，如工艺映射（technology mapping）[chen1992dag, francis1991chortle]、可测性分析（testability analysis）[cheng1995timing]、电路划分（circuit partitioning）[caldwell1999hypergraph, selvakkumaran2006multiobjective]、布局（placement）[hu2004fine, yu2015methodology] 等。同时，针对不同的应用特点，可以选用相应的图算法。例如，Bryant 等人 [bryant1986graph] 在逻辑设计验证中提出了一种利用有向无环图（DAG）高效表示与操作布尔函数的新算法；构建线长最短的电源网络可被建模为最小生成树（minimum spanning tree, MST）构造问题 [wang2009electronic]；在全局布线中，Cong 等人 [cong1997performance] 针对标准单元设计开发了一种全局布线器，采用通道图模型（channel graph model）[cong1997performance] 或网格图模型（grid graph model）[albrecht2000provably]，通过优化互连拓扑与线宽来降低关键路径延迟；在详细布线中，文献 [yoshimura1982efficient] 利用水平约束图与垂直约束图来表示通道布线实例中不同线网之间的相对位置关系。EDA 中其他常用的图算法还包括用于布局的网络流算法 [lin2017mrdp]、图划分算法 [alpert2000hypergraph] 以及用于版图分解的图着色算法 [yu2014layout] 等。

### C. Multimodal Learning / 多模态学习

Multimodal learning [ramachandram2017deep] is one kind of machine learning strategy, which offers an innovative pathway to understanding data complexity. It thrives on the very tenet of diverse data sources being interoperable, exploiting meaningful interactions between numerous modalities. Traditional machine learning approaches often fall short when dealing with multifarious data, typically defaulting to treating different modalities separately. Multimodal learning, alternatively, leverages several data types in an integrative fashion, ushering data analysis towards more comprehensive insight. A multimodal representation entails utilizing information from multiple such entities to represent the data. In this work, we leverage multimodal information, namely the layout images and the netlist graph, for timing path representation.

> **中文**：多模态学习（multimodal learning）[ramachandram2017deep] 是一类机器学习策略，为理解数据的复杂性提供了创新途径。其核心理念在于不同数据源之间的互操作性，旨在充分挖掘多种模态之间富有意义的交互关系。传统机器学习方法在面对多源异构数据时往往力不从心，通常默认将不同模态分开处理；相比之下，多模态学习以融合的方式综合利用多种数据类型，从而引导数据分析获得更为全面的洞察。多模态表示意味着融合来自多个此类实体的信息以共同表征数据。在本文中，我们结合版图图像与网表图这两种多模态信息来进行时序路径表征。

### D. Transfer Learning / 迁移学习

In machine learning, when we do not have enough data on the target domain, an effective solution is transfer learning, which leverages data from other domains to aid the learning on the target domain. The critical issue in transfer learning is how to design a learning framework for learning the transferrable knowledge between the source and target domains. A widely used technique is pretraining-then-finetuning [devlin-etal-2019-bert], which first trains the model on the source domain with abundant data to learn a good feature extractor and then finetunes the model with much fewer steps on the target domain to transfer the knowledge. Another effective approach is the parameter-sharing strategy [zhang2014facial] that lets some parameters of the neural networks be shared by data from different domains while the other parameters are learned separately. In EDA, [wang2020gcn] proposes a transfer learning-based framework for transistor sizing that transfers knowledge in different circuits. In the case of timing prediction, collecting the timing data requires running a long, time-consuming toolchain. Consequently, the ability to transfer knowledge from one technology node to another becomes increasingly important. To the best of our knowledge, the application of transfer learning in the field of timing prediction has not been previously discussed.

> **中文**：在机器学习中，当目标领域缺乏充足数据时，一种行之有效的解决方案是迁移学习（transfer learning），即利用其他领域的数据来辅助目标领域的学习。迁移学习的核心问题在于如何设计一个学习框架，以提取源域与目标域之间的可迁移知识。一种广泛使用的技术是“预训练-微调”（pretraining-then-finetuning）[devlin-etal-2019-bert]，即先在数据丰富的源域上训练模型以学习良好的特征提取器，再在目标域上以少得多的步数进行微调从而完成知识迁移。另一种有效方法是参数共享策略（parameter-sharing strategy）[zhang2014facial]，使神经网络的部分参数由不同领域的数据共享，而其余参数则分别独立学习。在 EDA 领域，文献 [wang2020gcn] 提出了一种用于晶体管尺寸优化的迁移学习框架，在不同电路之间实现了知识迁移。在时序预测场景下，采集时序数据需要运行冗长且耗时的工具链，因此跨工艺节点的知识迁移能力显得愈发重要。据我们所知，迁移学习在时序预测领域的应用此前尚未得到探讨。

### E. Bayesian-based Machine Learning / 基于贝叶斯的机器学习

Bayesian-based machine learning is a paradigm that integrates Bayesian inference with traditional machine learning techniques to enhance model robustness and interpretability. By representing uncertainty through probability distributions over model parameters, this approach allows for more nuanced and adaptive learning processes. Bayesian methods update beliefs in response to new data, providing a principled framework for incorporating prior knowledge and mitigating overfitting. As a key technique in Bayesian-based ML, Bayesian neural networks (BNNs) [goan2020bayesian] integrate Bayesian inference with traditional neural network models to provide a probabilistic framework for learning. Unlike conventional networks that yield point estimates, BNNs maintain distributions over their weights, effectively capturing model uncertainty. This probabilistic approach enhances robustness to overfitting and allows for improved uncertainty quantification in predictions. By leveraging advanced techniques such as variational inference [blei2017variational], BNNs approximate the intractable posterior distributions. In this work, we propose a Bayesian-based timing prediction module for robust and adaptive timing delay regression.

> **中文**：基于贝叶斯的机器学习是将贝叶斯推断（Bayesian inference）与传统机器学习技术相结合的一种范式，旨在增强模型的鲁棒性与可解释性。通过在模型参数上引入概率分布来表征不确定性，该方法能够实现更加精细且具备自适应能力的学习过程。贝叶斯方法根据新观测数据不断更新信念，为融入先验知识和缓解过拟合提供了严谨的理论框架。作为基于贝叶斯的机器学习中的核心技术，贝叶斯神经网络（Bayesian neural networks, BNNs）[goan2020bayesian] 将贝叶斯推断与传统神经网络相结合，提供了一种概率化的学习框架。与仅产生点估计的常规神经网络不同，BNN 在权重上维护概率分布，从而有效捕捉模型不确定性。这种概率化建模方式不仅增强了模型抵御过拟合的鲁棒性，还能够更准确地量化预测结果的不确定性。借助变分推断（variational inference）[blei2017variational] 等先进技术，BNN 能够对难以直接求解的后验分布进行近似。在本文中，我们提出了一种基于贝叶斯的时序预测模块，以实现鲁棒且自适应的时序延迟回归。

### F. Optimal Transport / 最优传输

Optimal transport [villani2009optimal] is a mathematical framework that determines the most efficient way to transform one probability distribution into another. It quantifies the cost of transporting mass between distributions, providing a powerful tool for comparing them. This framework has broad applications across fields such as computer vision and machine learning, where it aids in tasks like domain adaptation, image processing, and generative modeling. By leveraging its ability to compare distributions in a geometrically meaningful manner, optimal transport offers deep insights into data alignment and structural similarities. In this work, we leverage optimal transport to measure the cell type distribution gap between two different netlists.

> **中文**：最优传输（optimal transport）[villani2009optimal] 是一种用于确定将一个概率分布转换为另一个概率分布之最高效方式的数学框架。它通过量化在分布之间搬运概率质量的代价，为分布比较提供了强有力的工具。该框架在计算机视觉与机器学习等领域有着广泛应用，助力领域自适应（domain adaptation）、图像处理和生成式建模等任务。凭借以具有几何意义的方式比较分布的能力，最优传输能够为数据对齐与结构相似性分析提供深刻洞见。在本文中，我们利用最优传输来度量两个不同网表之间的单元类型分布差异。

### G. Central Moment Discrepancy / 中心矩差异

Central moment discrepancy (CMD) [zellinger2017central] quantifies the difference in central tendencies between two probability distributions. It is crucial in contexts where aligning these central characteristics enhances model performance and ensures consistency across datasets. CMD is particularly effective when the central alignment of distributions is prioritized, offering computational efficiency compared to more complex metrics.

> **中文**：中心矩差异（central moment discrepancy, CMD）[zellinger2017central] 用于量化两个概率分布在中心趋势特征上的差异。在通过对齐分布中心特性来提升模型性能并保障跨数据集一致性的场景中，CMD 具有重要作用。当任务优先关注分布的中心对齐时，CMD 尤为有效，且相较于更为复杂的度量指标具有更高的计算效率。

### H. Problem Formulation / 问题建模

**Problem 1 (Transferrable Timing Prediction).** Given a large netlist set $\mathcal{N}_{S}$ at the source preceding technology node and a limited netlist set $\mathcal{N}_{T}$ at the target advanced technology node, our goal is to learn a model which accurately predicts endpoint arrival time on test netlist data at advanced technology node, achieving high $\mathrm{R}^2$ score and demanding low computation cost.

> **中文**：**问题 1（可迁移时序预测）。** 给定源既有工艺节点上的大规模网表集合 $\mathcal{N}_{S}$ 以及目标先进工艺节点上的有限网表集合 $\mathcal{N}_{T}$，我们的目标是学习一个预测模型，使其能够在先进工艺节点的测试网表数据上准确预测端点到达时间，在取得高 $\mathrm{R}^2$ 决定系数的同时保持较低的计算开销。

---

# Part 2: Methodology, Experimental Results, and Conclusion / 第二部分：方法论、实验结果与结论

## Overview / 方法概述

We build our timing prediction model in an endpoint-based manner. The main idea is first to disentangle the node-dependent and design-dependent features for each timing path. Then, we try to make the node-dependent features consistent in one technology node and distinguishable in different nodes. Meanwhile, since the design-dependent features are node-agnostic, we try to minimize the gap between the design-dependent features in different nodes. These two objectives serve as the target of feature alignment. Later, we propose a Bayesian-based timing predictor to output the highly variable timing delay for each endpoint. Then, we estimate the transferability for each timing path in source technology nodes by calculating the cell type distribution discrepancy. With the estimated transferability, we reweight the samples in the source node to improve the transfer learning efficacy. The overview of our method is shown in Fig. 1 (`fig:overview-method`). We detail our methods in the following sections.

> **中文**：我们以基于时序终点（endpoint-based）的方式构建时序预测模型。核心思想是首先对每条时序路径解耦（disentangle）出工艺节点相关特征（node-dependent features）和设计相关特征（design-dependent features）。随后，我们使工艺节点相关特征在同一工艺节点内保持一致，而在不同工艺节点间具有可区分性。与此同时，由于设计相关特征与工艺节点无关（node-agnostic），我们致力于最小化不同节点间设计相关特征的分布差异。这两个目标共同构成了特征对齐（feature alignment）的优化方向。接着，我们提出了一种基于贝叶斯的时序预测器，用于输出每个时序终点具有高度可变性的时序延迟。此外，我们通过计算标准单元类型分布的差异来估计源工艺节点中每条时序路径的可迁移性（transferability），并依据所估计的可迁移性对源节点样本进行重加权（reweight），以提升迁移学习的效果。本方法的整体框架如 Fig. 1 所示，具体细节将在后续章节中逐一阐述。

---

## Feature Disentanglement and Alignment / 特征解耦与对齐

The feature disentanglement and alignment process consists of three parts: feature extraction, node-based contrastive learning, and design-based discrepancy minimization.

> **中文**：特征解耦与对齐过程包含三个部分：特征提取、基于工艺节点的对比学习（node-based contrastive learning）以及基于设计的差异最小化（design-based discrepancy minimization）。

**Figure (`fig:overview-method`)**: Overview of the method. Timing path feature alignment and the re-weighting are only computed during the training stage.

> **中文**：**图（`fig:overview-method`）**：方法整体框架图。时序路径特征对齐与样本重加权仅在训练阶段进行计算。

### Timing Path Feature Extractor / 时序路径特征提取器

Following [Wang et al., DAC'23], we build a multimodal timing path feature extractor $F(\cdot)$ that is capable of handling netlist restructuring, as shown in Fig. 2 (`fig:feature_extrac`). The netlist is first transformed into a heterogeneous graph $\mathcal{G}$, where each pin is treated as a node, and each net edge and cell edge is represented as an edge in the graph. Besides, the output of cell edges is referred as cell nodes, and the sink of net edges is regarded as net nodes. We denote the set of all the timing paths as $\mathrm{Path}(\mathcal{G})=\{\mathcal{G}'_{i}\}_{i=1}^{M}$, where $\mathcal{G}'$ represents a timing path and $M$ is the total number of timing paths. Here $\mathcal{G}'$ is the whole fanin cone for the timing endpoint, a sub-graph of the netlist $\mathcal{G}$. Each timing path graph $\mathcal{G}'$ consists of pin and net information. Besides, we also collect the corresponding layout image set $\mathcal{X}$ for each timing path.

> **中文**：沿用 [Wang et al., DAC'23] 的方法，我们构建了一个能够处理网表重构（netlist restructuring）的多模态时序路径特征提取器 $F(\cdot)$，如 Fig. 2 所示。首先，将网表转换为异构图 $\mathcal{G}$，其中每个引脚（pin）被视为一个节点，每条线网边（net edge）和单元边（cell edge）表示为图中的边。此外，单元边的输出端被称为单元节点（cell nodes），线网边的接收端（sink）被称为线网节点（net nodes）。我们将所有时序路径的集合记为 $\mathrm{Path}(\mathcal{G})=\{\mathcal{G}'_{i}\}_{i=1}^{M}$，其中 $\mathcal{G}'$ 表示一条时序路径，$M$ 为时序路径总数。这里 $\mathcal{G}'$ 指代时序终点的整个扇入锥（fanin cone），即网表 $\mathcal{G}$ 的一个子图。每条时序路径图 $\mathcal{G}'$ 包含引脚与线网信息。此外，我们还为每条时序路径收集了对应的版图图像集合（layout image set）$\mathcal{X}$。

The heterogeneous graph $\mathcal{G}'$ has two types of edge, the net edge and the cell edge. The nodes in $\mathcal{G}'$ represent the pins in the netlist. The net distance, cell driving strength, gate type, and pin capacitance are used as the node features. Note that we use one-hot representation for the gate type and merge all the gates in different technology nodes as the total gate set. Then, we use a GNN to propagate on $\mathcal{G}'$ from the primary inputs to the endpoints to obtain the feature for each timing path. The GNN model propagates information in topological order, eventually gathering at the timing endpoints. The final netlist embeddings for the endpoint $e$ is denoted as $\vec{u}_{n}^{e}$.

> **中文**：异构图 $\mathcal{G}'$ 包含两种类型的边：线网边和单元边。$\mathcal{G}'$ 中的节点表示网表中的引脚，节点特征包括线网距离（net distance）、单元驱动强度（cell driving strength）、逻辑门类型（gate type）和引脚电容（pin capacitance）。需要注意的是，我们对逻辑门类型采用独热编码（one-hot representation），并将不同工艺节点中的所有逻辑门合并作为总逻辑门集合。随后，我们使用图神经网络（GNN）在 $\mathcal{G}'$ 上从主输入端向时序终点进行传播，以获取每条时序路径的特征。GNN 模型按拓扑顺序传播信息，最终汇聚于时序终点。终点 $e$ 最终的网表嵌入表示记为 $\vec{u}_{n}^{e}$。

The layout image set $\mathcal{X}$ includes the cell density map, rectangular uniform wire density map, and the macro cells region map. Considering that the impact of timing optimization varies for different endpoints, an endpoint-wise masking technique is proposed, which consists of two steps: path-finding and mask generation. The path-finding is to search the longest path $P_e$ for the endpoint $e$, which can be solved by depth-first-search (DFS). After obtaining the longest path $P_e$ for each endpoint $e$, the critical region $\mathbf{M}^e$ of endpoint $e$ will be constructed, which is achieved by taking the union region covered by the bounding boxes of the two-pin net edges along $P_e$. Then, with the region mask $\mathbf{M}^e$ and the layout information map $\mathbf{M}^L$, the endpoint-wise layout embedding $\mathbf{u}_l^{e}$ can be calculated as follows,

$$\mathbf{u}_l^{e} = \mathrm{CNN}(\mathbf{M}^e \odot \mathbf{M}^L),$$

where $\mathrm{CNN}(\cdot)$ denotes a convolution neural network. The final output of the multimodal feature extractor $\vec{u}$ is the concatenation of $\vec{u}_{n}^{e}$ and $\vec{u}_{l}^{e}$.

> **中文**：版图图像集合 $\mathcal{X}$ 包含单元密度图（cell density map）、矩形均匀布线密度图（rectangular uniform wire density map）以及宏单元区域图（macro cells region map）。考虑到时序优化对不同终点的影响存在差异，本文提出了一种面向终点的掩码技术（endpoint-wise masking technique），包含路径搜索与掩码生成两个步骤。路径搜索旨在通过深度优先搜索（DFS）寻找终点 $e$ 的最长路径 $P_e$。在获得每个终点 $e$ 的最长路径 $P_e$ 后，通过取沿 $P_e$ 的各两引脚线网边外接矩形（bounding boxes）所覆盖区域的并集，构建终点 $e$ 的关键区域 $\mathbf{M}^e$。接着，结合区域掩码 $\mathbf{M}^e$ 与版图信息图 $\mathbf{M}^L$，终点级版图嵌入 $\mathbf{u}_l^{e}$ 可按上式计算，其中 $\mathrm{CNN}(\cdot)$ 表示卷积神经网络。多模态特征提取器的最终输出 $\vec{u}$ 为 $\vec{u}_{n}^{e}$ 与 $\vec{u}_{l}^{e}$ 的拼接。

**Figure (`fig:feature_extrac`)**: Timing path feature extractor.

> **中文**：**图（`fig:feature_extrac`）**：时序路径特征提取器结构图。

### Timing Path Feature Disentanglement / 时序路径特征解耦

**Figure (`fig:motivation-disentangle`)**: A netlist can be characterized by two parts of information: the functionality and the standard cell information.

> **中文**：**图（`fig:motivation-disentangle`）**：网表可由两部分信息刻画：逻辑功能信息与标准单元信息。

**Figure (`fig:feature-alignment`)**: Timing path feature alignment.

> **中文**：**图（`fig:feature-alignment`）**：时序路径特征对齐示意图。

**Figure (`fig:arrival-time`)**: Kernel density estimation of the different designs' arrival time distribution.

> **中文**：**图（`fig:arrival-time`）**：不同电路设计的到达时间（arrival time）分布的核密度估计图。

As shown in Fig. 3 (`fig:motivation-disentangle`), each netlist contains two parts of information: the functionality information encoded in the design specification and the standard cell information, including its structures and parameters, such as the load and capacitance. For a given design, mapping to different technology nodes may produce two utterly different netlist graphs, but they will share the same logical functionality. Inspired by this, we aim to separate these two kinds of knowledge to facilitate transfer learning. However, these two pieces of knowledge are highly coupled in the netlist graphs, which is infeasible to separate directly from the raw input. Therefore, we propose disentangling the design-dependent knowledge and the node-dependent knowledge from the feature space of the timing path.

> **中文**：如 Fig. 3 所示，每个网表都包含两部分信息：编码在设计规范中的逻辑功能信息，以及标准单元信息（包括单元结构及其负载、电容等参数）。对于给定的电路设计，映射到不同工艺节点可能会生成截然不同的两张网表图，但它们共享相同的逻辑功能。受此启发，我们旨在将这两种知识分离开来以促进迁移学习。然而，这两类知识在网表图中高度耦合，无法直接从原始输入中分离。因此，我们提出在时序路径的特征空间中解耦设计相关知识与工艺节点相关知识。

Since we aim to learn a performant timing predictor from only limited data in the target advanced technology node and abundant data in the source preceding technology node, we may assume that our training set is composed of two parts $\mathcal{N}_{S}=\{\mathcal{G}^{S}_1, \cdots, \mathcal{G}^{S}_{L_S}\}$ and $\mathcal{N}_{T}=\{\mathcal{G}^{T}_1, \cdots, \mathcal{G}^{T}_{L_T}\}$, where $\mathcal{N}_{S}$ and $\mathcal{N}_{T}$ represent the source preceding node and target advanced technology node netlist set, respectively, and we have $L_S \gg L_T$. For any path feature $\vec{u}$, we further adopt two multi-layer perceptrons ($\mathrm{MLP}(\cdot)$) to disentangle the equal-sized node-dependent features $\vec{u}^n$ and design-dependent features $\vec{u}^d$ by:

$$\vec{u}^{n}=\mathrm{MLP}_{n}(\vec{u}) \in \mathbb{R}^{m/2}, \quad \vec{u}^{d}=\mathrm{MLP}_{d}(\vec{u}) \in \mathbb{R}^{m/2}.$$

Each layer of $\mathrm{MLP}$ is parameterized by two learnable weights $\vec{W}$ and $\vec{b}$, which can be characterized by:

$$\phi(\vec{u}) = \mathrm{ReLU}(\vec{W}\vec{u} +\vec{b}).$$

Then, the total MLP function can be defined as

$$\mathrm{MLP}(\cdot) = (\phi_L \circ \cdots \circ \phi_1)(\cdot),$$

where $L$ is the number of layers. To save the number of parameters, we set $L$ to 2. Moreover, for $\mathrm{MLP}_d$, we append one extra $\tanh(\cdot)$ activation after the MLP to limit the range of the design-dependent feature, which will be used for feature alignment detailed in the following section.

> **中文**：由于我们的目标是仅利用目标先进工艺节点的少量数据和源前代工艺节点的大量数据来学习一个高性能的时序预测器，我们可以假设训练集由两部分组成：$\mathcal{N}_{S}=\{\mathcal{G}^{S}_1, \cdots, \mathcal{G}^{S}_{L_S}\}$ 和 $\mathcal{N}_{T}=\{\mathcal{G}^{T}_1, \cdots, \mathcal{G}^{T}_{L_T}\}$，其中 $\mathcal{N}_{S}$ 和 $\mathcal{N}_{T}$ 分别表示源前代工艺节点与目标先进工艺节点的网表集合，且满足 $L_S \gg L_T$。对于任意路径特征 $\vec{u}$，我们进一步采用两个多层感知机（$\mathrm{MLP}(\cdot)$）将其解耦为等维度的工艺节点相关特征 $\vec{u}^n$ 与设计相关特征 $\vec{u}^d$（如上式所示）。$\mathrm{MLP}$ 的每一层由两个可学习参数 $\vec{W}$ 和 $\vec{b}$ 参数化，整体 $\mathrm{MLP}$ 函数定义为 $L$ 层变换的复合。为节省参数量，我们将层数 $L$ 设为 2。此外，对于 $\mathrm{MLP}_d$，我们在 MLP 之后额外附加了一个 $\tanh(\cdot)$ 激活函数，以限制设计相关特征的取值范围，供下一节详述的特征对齐使用。

### Timing Path Feature Alignment / 时序路径特征对齐

Following feature disentanglement, the target of feature alignment is to design a proper loss function to encode our designated disentanglement of the node- and design-dependent knowledge into an end-to-end machine learning framework. With this in mind, we propose two loss functions, node-based contrastive loss and design-based discrepancy loss, to align the node- and design-dependent features, respectively. The overview of timing path feature alignment is shown in Fig. 4 (`fig:feature-alignment`).

> **中文**：在特征解耦之后，特征对齐的目标是设计合适的损失函数，将我们所期望的节点相关知识与设计相关知识的解耦编码进端到端的机器学习框架中。基于此，我们提出了两种损失函数——基于工艺节点的对比损失（node-based contrastive loss）和基于设计的差异损失（design-based discrepancy loss）——分别用于对齐节点相关特征与设计相关特征。时序路径特征对齐的整体流程如 Fig. 4 所示。

#### Node-based contrastive loss / 基于工艺节点的对比损失

The intuition to align the node-dependent features is that the netlist on the same node should share the same standard cells, including the gate structures and the configuration parameters for pins and nets. On the contrary, the node-dependent features should be distinguishable for netlists at different nodes. For this purpose, we propose a node-based contrastive loss.

> **中文**：对齐工艺节点相关特征的直观动机在于：同一工艺节点上的网表应当共享相同的标准单元库特性（包括逻辑门结构以及引脚和线网的配置参数）；相反，不同工艺节点上网表的节点相关特征应当具有可区分性。为此，我们提出了一种基于工艺节点的对比损失。

Specifically, in each batch of training data, we first sample some designs $\mathcal{N}'_{S} \subseteq \mathcal{N}_{S}$ and $\mathcal{N}'_{T} \subseteq \mathcal{N}_T$. Then, we sample some paths from both nodes to construct the batch-wise training data. We denote the paths from the source node as $\mathcal{B}_{S}=\{\mathcal{G}'^{S}_{i}\}_{i=1}^{P}$ and the paths from the target node as $\mathcal{B}_{T}=\{\mathcal{G}'^{T}_{i}\}_{i=1}^{P}$, where $P$ is the batch size for each node. Each batch of data consists of data from both the source and target nodes, which can be defined as:

$$\mathcal{B}=\mathcal{B}_{S} + \mathcal{B}_T.$$

Then, we can obtain the disentangled path feature sets, i.e., node- and design-dependent features, for the source preceding node, denoted as $\mathcal{U}^{n}_{S}$ and $\mathcal{U}^{d}_{S}$. The feature extraction process for the source technology node can be formulated as:

$$\mathcal{U}^{n}_{S} = \{\mathrm{MLP}_{n}(F(\mathcal{G}')) \mid \mathcal{G}' \in \mathcal{B}_{S} \},$$

and

$$\mathcal{U}^{d}_{S} = \{\mathrm{MLP}_{d}(F(\mathcal{G}')) \mid \mathcal{G}' \in \mathcal{B}_{S} \}.$$

Similarly, we can obtain the node-dependent path features and design-dependent path features of the target advanced node, denoted as $\mathcal{U}^{n}_T$ and $\mathcal{U}^{d}_T$. The feature extraction process can be characterized by:

$$\mathcal{U}^{n}_{T} = \{\mathrm{MLP}_{n}(F(\mathcal{G}')) \mid \mathcal{G}' \in \mathcal{B}_{T} \},$$

and

$$\mathcal{U}^{d}_{T} = \{\mathrm{MLP}_{d}(F(\mathcal{G}')) \mid \mathcal{G}' \in \mathcal{B}_{T} \}.$$

Denote the set of all the node-dependent features as $\mathcal{A}=\mathcal{U}^{n}_{S} \cup \mathcal{U}^{n}_{T}$. Given any node-dependent feature set $\mathcal{U}^{n}$ ($\mathcal{U}^{n}_S$ or $\mathcal{U}^{n}_{T}$), the contrastive loss for the feature set can be defined as:

$$\mathcal{L}_{Set}(\mathcal{U}^n)=\sum_{\vec{u} \in \mathcal{U}^{n}}\frac{-1}{|\mathcal{U}^n|-1}\sum_{\vec{m} \in \mathcal{U}^n \setminus \{\vec{u}\}}\frac{\exp(\vec{u} \cdot \vec{m}/\tau)}{\sum_{\vec{a} \in \mathcal{A} \setminus \{\vec{u}\}}\exp(\vec{u} \cdot \vec{a} / \tau)},$$

and the total contrastive loss can be formulated as:

$$\mathcal{L}_{CLR}=\frac{1}{|\mathcal{U}^{n}_{S}|}\mathcal{L}_{Set}(\mathcal{U}^{n}_{S}) + \frac{1}{|\mathcal{U}^{n}_{T}|}\mathcal{L}_{Set}(\mathcal{U}^{n}_{T}).$$

Node-based contrastive loss aims to pull together the features from the same node while pushing apart those from different nodes. With this loss, the node-dependent features on the same node will be approximately consistent and differ in different nodes.

> **中文**：具体而言，在每个训练批次中，我们首先采样部分设计 $\mathcal{N}'_{S} \subseteq \mathcal{N}_{S}$ 和 $\mathcal{N}'_{T} \subseteq \mathcal{N}_T$，然后从两个节点中分别采样若干条路径来构建批次训练数据。我们将源节点的路径记为 $\mathcal{B}_{S}=\{\mathcal{G}'^{S}_{i}\}_{i=1}^{P}$，目标节点的路径记为 $\mathcal{B}_{T}=\{\mathcal{G}'^{T}_{i}\}_{i=1}^{P}$，其中 $P$ 为每个节点的批次大小。每个批次同时包含来自源节点和目标节点的数据 $\mathcal{B}=\mathcal{B}_{S} + \mathcal{B}_T$。随后，通过解耦网络分别提取源前代节点的节点相关特征集合 $\mathcal{U}^{n}_{S}$ 与设计相关特征集合 $\mathcal{U}^{d}_{S}$，以及目标先进节点的对应特征集合 $\mathcal{U}^{n}_T$ 与 $\mathcal{U}^{d}_T$。记所有节点相关特征的并集为 $\mathcal{A}=\mathcal{U}^{n}_{S} \cup \mathcal{U}^{n}_{T}$。对于任意节点相关特征集 $\mathcal{U}^{n}$（即 $\mathcal{U}^{n}_S$ 或 $\mathcal{U}^{n}_{T}$），可按上式定义集合对比损失 $\mathcal{L}_{Set}(\mathcal{U}^n)$ 以及总对比损失 $\mathcal{L}_{CLR}$。基于工艺节点的对比损失旨在拉近同一工艺节点内的特征距离，同时推远不同工艺节点间的特征距离。在该损失的约束下，同一节点内的节点相关特征将趋于近似一致，而不同节点间的特征则表现出明显区分度。

#### Design-based discrepancy loss / 基于设计的差异损失

The design-dependent features represent the abstract logical functionality of each netlist. For each design, we can opt for different technology nodes to synthesize various netlists but with the same functionality. Therefore, the overall distribution of the design-dependent features in different nodes should be consistent.

> **中文**：设计相关特征表征了每个网表的抽象逻辑功能。对于同一电路设计，尽管在不同工艺节点下综合出的网表各不相同，但它们具有相同的逻辑功能。因此，不同工艺节点下设计相关特征的整体分布应当保持一致。

To align the design-dependent features, we optimize the central moment discrepancy (CMD) between the feature sets from different nodes, which can be formulated as:

$$\mathcal{L}_{CMD}(\mathcal{U}^{d}_S, \mathcal{U}^{d}_T) = \frac{1}{b-a}\left\|\mathbb{E}(\mathcal{U}^d_S)-\mathbb{E}(\mathcal{U}^{d}_T)\right\| + \sum_{k=2}^{\infty}\frac{1}{|b-a|^k}\left\|c_{k}(\mathcal{U}^d_S)-c_k(\mathcal{U}^d_T)\right\|,$$

where $[a,b]$ is the interval that bounds $\mathcal{U}^d_S$ and $\mathcal{U}^d_T$, $\mathbb{E}(\cdot)$ denotes the expectation and $c_k(\cdot)$ is the $k$-th order moment. Since we apply a $\tanh$ activation function after $\mathrm{MLP}_d$, we limit the value of the node-dependent features in $(-1,1)$. Therefore, we can set $a$ and $b$ to $-1$ and $1$, respectively. In practice, we set the maximum moment order to 5. In essence, minimizing $\mathcal{L}_{CMD}$ equals minimizing the gap between the statistics in different orders of the design-dependent features from different nodes. According to [Zellinger et al., 2017], we have the following properties:

> **中文**：为对齐设计相关特征，我们优化不同工艺节点特征集之间的中心矩差异（Central Moment Discrepancy, CMD），其公式如上所示。其中 $[a,b]$ 为约束 $\mathcal{U}^d_S$ 和 $\mathcal{U}^d_T$ 取值的有界区间，$\mathbb{E}(\cdot)$ 表示数学期望，$c_k(\cdot)$ 表示 $k$ 阶中心矩。由于我们在 $\mathrm{MLP}_d$ 之后施加了 $\tanh$ 激活函数，特征值被限制在 $(-1,1)$ 区间内（注：原文此处笔误写为 node-dependent features，实际指 design-dependent features），因此可将 $a$ 和 $b$ 分别设为 $-1$ 和 $1$。在实践中，我们将最大阶数设为 5。本质上，最小化 $\mathcal{L}_{CMD}$ 等价于最小化来自不同工艺节点的设计相关特征在各阶统计量上的差距。根据 [Zellinger et al., 2017]，我们具有如下理论性质：

**Theorem 1.** Let $\mathcal{U}^{d}_S$ and $\mathcal{U}^{d}_T$ be two probability distributions on a compact interval, then we have:

$$CMD(\mathcal{U}^{d}_S, \mathcal{U}^{d}_T)\rightarrow 0 \implies \mathcal{U}^{d}_S \rightarrow \mathcal{U}^{d}_T$$

Such a property can guarantee that minimizing the loss function formulated in $\mathcal{L}_{CMD}$ can align the overall distribution of the design-dependent features from netlists at different technology nodes.

> **中文**：**定理 1**：设 $\mathcal{U}^{d}_S$ 和 $\mathcal{U}^{d}_T$ 为紧区间上的两个概率分布，则有 $CMD(\mathcal{U}^{d}_S, \mathcal{U}^{d}_T)\rightarrow 0 \implies \mathcal{U}^{d}_S \rightarrow \mathcal{U}^{d}_T$。该性质从理论上保证了最小化 $\mathcal{L}_{CMD}$ 损失函数能够有效对齐不同工艺节点网表的设计相关特征的整体分布。

---

## Bayesian-based Timing Prediction / 基于贝叶斯的时序预测

Given a timing path feature $\vec{u}$, the conventional approach is to feed the timing path feature $\vec{u}$ into a linear layer with weight $\vec{W} \in \mathbb{R}^{1 \times m}$ to output the arrival time. However, the value of the arrival time for different endpoints can be significantly different even in one netlist, as shown in Fig. 5 (`fig:arrival-time`), which poses a huge challenge for accurate timing prediction with only a fixed $\vec{W}$. Besides, since we only have very limited data on our target technology node, the ML-based model is prone to overfitting the training design. This can dramatically limit the timing prediction performance on the unknown test netlists, which may possess a large distribution gap with the training set as shown in Fig. 5 (`fig:arrival-time`). To address these issues, we propose a Bayesian-based timing prediction model, as shown in Fig. 6 (`fig:bayesian-prediction`).

> **中文**：给定一条时序路径的特征 $\vec{u}$，传统方法是将 $\vec{u}$ 输入一个权重为 $\vec{W} \in \mathbb{R}^{1 \times m}$ 的线性层以输出到达时间。然而，即使在同一个网表中，不同时序终点的到达时间也可能存在显著差异（如 Fig. 5 所示），这给仅使用固定权重 $\vec{W}$ 进行精确时序预测带来了巨大挑战。此外，由于目标工艺节点上的数据极为有限，基于机器学习的模型很容易对训练设计产生过拟合，从而严重限制其在未知测试网表上的预测性能（如图中所示，未知测试网表与训练集之间可能存在较大的分布差异）。为解决上述问题，我们提出了一种基于贝叶斯的时序预测模型，如 Fig. 6 所示。

Under the Bayesian ML framework, the model parameters are considered as a distribution instead of fixed parameters. This feature allows us to condition the model parameters on any inputs, allowing the model to adapt to different inputs easily. In our timing prediction task, we model the final readout linear layer $\vec{W}$ as a distribution to obtain better flexibility. Moreover, an ideal and well-generalizable timing predictor should make predictions based on the input timing path feature and the distribution of all the timing paths on the target node. However, common ML-based timing prediction methods [Wang et al., DAC'23; Guo et al., DAC'22] only consider the input timing path while ignoring the global distributions.

> **中文**：在贝叶斯机器学习框架下，模型参数被视为一个概率分布而非固定数值。这一特性允许我们将模型参数条件化于任意输入，从而使模型能够轻松适应不同的输入样本。在本文的时序预测任务中，我们将最终的读出线性层（readout linear layer）$\vec{W}$ 建模为一个概率分布，以获得更高的灵活性。此外，一个理想且具有良好泛化能力的时序预测器应当同时结合输入的时序路径特征以及目标工艺节点上所有时序路径的全局分布来进行预测。然而，现有的常见机器学习时序预测方法 [Wang et al., DAC'23; Guo et al., DAC'22] 仅考虑输入的单条时序路径，而忽略了全局分布信息。

Therefore, following common practice in Bayesian ML [Xiao et al., 2022; Zhang et al., 2019], we can formulate our learning objective as:

$$\log p(y \mid \mathcal{G}', \mathcal{N}) = \log \int p(y \mid \mathcal{G}', \vec{W}) p(\vec{W} \mid \mathcal{N}) \, d\vec{W},$$

where $y$ denotes the ground truth arrival time, $\mathcal{N}$ represents the overall distribution for all the timing paths at the technology node, and we condition $\vec{W}$ on this true global timing path distribution with a probability density function $p(\vec{W} \mid \mathcal{N})$, also known as the prior distribution. However, computing this probability in real practice is infeasible since the real timing path distribution of the whole target node $\mathcal{N}$ is intractable when we only have limited timing paths from the netlists on the target advanced technology node. Therefore, we adopt variational inference [Kingma & Welling, 2013; Xiao et al., 2022; Zhang et al., 2019] to approximate the prior distribution.

> **中文**：因此，遵循贝叶斯机器学习的通用范式 [Xiao et al., 2022; Zhang et al., 2019]，我们将学习目标形式化为上述对数边际似然函数，其中 $y$ 表示真实的到达时间，$\mathcal{N}$ 表示该工艺节点上所有时序路径的全局分布，我们将 $\vec{W}$ 条件化于该真实全局分布，其概率密度函数 $p(\vec{W} \mid \mathcal{N})$ 即为先验分布（prior distribution）。然而，在实际应用中，当我们在目标先进工艺节点上仅拥有少量网表的有限时序路径时，整个目标节点的真实全局分布 $\mathcal{N}$ 是难以求解的，因此无法直接计算该概率。为此，我们采用变分推断（variational inference）来近似该分布。

Specifically, we introduce a variational posterior distribution $q(\vec{W} \mid \mathcal{G}')$ which only conditions on single timing path input and is easy to compute to simulate the prior distribution. Then, we can derive the evidence lower bound (ELBO) of the objective function by:

$$\begin{aligned}
\log p(y \mid \mathcal{G}', \mathcal{N}) &= \log \int p(y \mid \mathcal{G}', \vec{W}) p(\vec{W} \mid \mathcal{N}) \, d\vec{W} \\
&= \log \int p(y \mid \mathcal{G}', \vec{W}) \frac{p(\vec{W} \mid \mathcal{N})}{q(\vec{W} \mid \mathcal{G}')} q(\vec{W} \mid \mathcal{G}') \, d\vec{W} \\
&= \log \mathbb{E}_{q}\left[ p(y \mid \mathcal{G}', \vec{W}) \frac{p(\vec{W} \mid \mathcal{N})}{q(\vec{W} \mid \mathcal{G}')} \right] \\
&\geq \mathbb{E}_{q}\left[ \log p(y \mid \mathcal{G}', \vec{W}) \frac{p(\vec{W} \mid \mathcal{N})}{q(\vec{W} \mid \mathcal{G}')} \right] \\
&= \mathbb{E}_{q}\left[\log p(y \mid \mathcal{G}', \vec{W})\right] - \mathrm{KL}\left(q(\vec{W} \mid \mathcal{G}') \,\|\, p(\vec{W} \mid \mathcal{N})\right).
\end{aligned}$$

> **中文**：具体而言，我们引入一个仅条件化于单条输入时序路径且易于计算的变分后验分布（variational posterior distribution）$q(\vec{W} \mid \mathcal{G}')$ 来逼近先验分布，进而推导出上述目标函数的证据下界（Evidence Lower Bound, ELBO）。

**Figure (`fig:bayesian-prediction`)**: Bayesian machine learning-based timing prediction.

> **中文**：**图（`fig:bayesian-prediction`）**：基于贝叶斯机器学习的时序预测模块结构图。

The first term in the ELBO is the log-likelihood with the variational posterior. Minimizing the first term equals narrowing down the gap between the timing prediction conditioned on the input path features and the ground truth, which is the same as previous ML-based timing prediction methods [Guo et al., DAC'22; Wang et al., DAC'23]. The second term in the ELBO is the KL divergence between the variational posterior and the prior distribution, which regularizes the prediction conditioned on single paths and the prior knowledge from the global distribution. This regularizer can help alleviate the overfitting issue and benefit the model's generalization ability [Xiao et al., 2022]. In all, with the ELBO objective, we can learn a network with parameters only conditioned on the input timing path $\mathcal{G}'$ but with good generalization ability. Besides, this design also fits the feature of high variability of the arrival time of different timing paths.

> **中文**：ELBO 中的第一项是基于变分后验的对数似然项；优化该项等价于缩小基于输入路径特征的时序预测值与真实标签之间的差距，这与先前的机器学习时序预测方法一致 [Guo et al., DAC'22; Wang et al., DAC'23]。ELBO 中的第二项是变分后验分布与先验分布之间的 KL 散度，用于对基于单条路径的预测和来自全局分布的先验知识进行正则化约束。该正则项有助于缓解过拟合问题并提升模型的泛化能力 [Xiao et al., 2022]。总体而言，借助该 ELBO 目标，我们可以学习到一个参数仅以输入时序路径 $\mathcal{G}'$ 为条件、却兼具优异泛化能力的网络；同时，这种设计也天然契合不同时序路径到达时间高度可变的特点。

Now, we introduce the construction of $p$ and $q$ for optimization. Following common practice in variational inference [Kingma & Welling, 2013; Xiao et al., 2022], we can model the variational posterior distribution as a Gaussian formulated by:

$$\vec{W}_{q} \sim \mathcal{N}\left(\mu([\vec{u}^n, \vec{u}^d]), \Sigma([\vec{u}^n, \vec{u}^d])\right),$$

where $\vec{W}_q$ is the linear layer generated by distribution $q$, $\vec{u}^n$ and $\vec{u}^d$ are the disentangled node-dependent and design-dependent features for the timing path $\mathcal{G}'$, and $\mu(\cdot)$ and $\Sigma(\cdot)$ are two MLPs. In other words, we use the two learnable small networks, $\mu(\cdot)$ and $\Sigma(\cdot)$, to output the mean and variance of the distribution of $\vec{W}_q$, as shown in Fig. 6 (`fig:bayesian-prediction`). Similarly, using the amortization trick [Kingma & Welling, 2013], we can model the prior as:

$$\vec{W}_{p} \sim \mathcal{N}\left(\mu(\tilde{\vec{u}}(\mathcal{N})), \Sigma(\tilde{\vec{u}}(\mathcal{N}))\right),$$

where $\vec{W}_p$ is the linear layer generated by the prior distribution $p$, and $\tilde{\vec{u}}(\mathcal{N}) \in \mathbb{R}^{m}$ is a dummy timing path feature that represents the true distribution of all the timing paths within the whole technology node $\mathcal{N}$. To construct a representative $\tilde{\vec{u}}$ for the target technology node with only limited data, we leverage the disentangled node- and design-dependent features. Specifically, since the node-dependent features are approximately consistent within one technology node, we can simply use the mean of all the node-dependent features to represent the node information. As for the design-related information, we can collect all the design-dependent features in both the source preceding technology node and the target advanced technology node since the design-based discrepancy loss has already brought them to the same distribution, and we can take the mean of them as the representative feature for all the designs.

> **中文**：接下来，我们介绍用于优化的分布 $p$ 和 $q$ 的构建方法。遵循变分推断的常见做法 [Kingma & Welling, 2013; Xiao et al., 2022]，我们将变分后验分布建模为高斯分布 $\vec{W}_{q} \sim \mathcal{N}(\mu([\vec{u}^n, \vec{u}^d]), \Sigma([\vec{u}^n, \vec{u}^d]))$，其中 $\vec{W}_q$ 是由分布 $q$ 生成的线性层参数，$\vec{u}^n$ 和 $\vec{u}^d$ 分别是时序路径 $\mathcal{G}'$ 解耦后的节点相关特征与设计相关特征，$\mu(\cdot)$ 和 $\Sigma(\cdot)$ 为两个小型可学习 MLP 网络，分别输出 $\vec{W}_q$ 分布的均值与方差（如 Fig. 6 所示）。类似地，利用摊销技巧（amortization trick）[Kingma & Welling, 2013]，我们将先验分布建模为 $\vec{W}_{p} \sim \mathcal{N}(\mu(\tilde{\vec{u}}(\mathcal{N})), \Sigma(\tilde{\vec{u}}(\mathcal{N})))$，其中 $\vec{W}_p$ 为先验分布 $p$ 生成的线性层参数，$\tilde{\vec{u}}(\mathcal{N}) \in \mathbb{R}^{m}$ 是一个虚拟时序路径特征（dummy timing path feature），用于表征整个工艺节点 $\mathcal{N}$ 内所有时序路径的真实全局分布。为了在目标工艺节点数据有限的情况下构造出具有代表性的 $\tilde{\vec{u}}$，我们利用解耦后的节点相关特征与设计相关特征：具体而言，由于同一工艺节点内的节点相关特征近似一致，可以直接取所有节点相关特征的均值来表征工艺节点信息；而对于设计相关信息，鉴于基于设计的差异损失已将源前代节点与目标先进节点的设计相关特征对齐至同一分布，我们可以汇集两个节点的所有设计相关特征并取其均值，作为所有设计的代表性特征。

Since we adopt batch-wise stochastic gradient descent (SGD) for optimization, we update $\tilde{\vec{u}}$ via moving average. Specifically, for each batch of features, we first calculate the batch means of the node-dependent features of the source technology node as follows:

$$\vec{u}_{S}^{\prime n} = \frac{1}{|\mathcal{U}_{S}^{n}|}\sum_{\vec{u} \in \mathcal{U}_{S}^{n}}\vec{u}.$$

Similarly, the batch mean of the node-dependent features of the target technology node can be calculated by:

$$\vec{u}_{T}^{\prime n} = \frac{1}{|\mathcal{U}_{T}^{n}|}\sum_{\vec{u} \in \mathcal{U}_{T}^{n}}\vec{u}.$$

For the design-dependent features, we calculate the overall batch mean from both the source and target nodes, which can be formulated as follows:

$$\vec{u}^{\prime d} = \frac{1}{|\mathcal{U}_{T}^{d}|+|\mathcal{U}_{S}^{d}|}\sum_{\vec{u} \in \mathcal{U}_{T}^{d} \cup \mathcal{U}_{S}^{d}}\vec{u}.$$

Then, the total batch mean for the source node can be constructed as:

$$\vec{u}'_{S} = \left[\vec{u}^{\prime n}_{S}, \vec{u}^{\prime d} \right]$$

and the batch mean for the target node can be constructed as:

$$\vec{u}'_{T} = \left[\vec{u}^{\prime n}_{T}, \vec{u}^{\prime d} \right],$$

where $[\cdot]$ denotes feature concatenation. With these batch means, the moving average update of the dummy feature $\tilde{\vec{u}}$ can be denoted as:

$$\tilde{\vec{u}}(\mathcal{N}_{S}) = (1-\mathrm{m})\cdot\tilde{\vec{u}}(\mathcal{N}_{S}) + \mathrm{m}\cdot\vec{u}'_{S},$$

and

$$\tilde{\vec{u}}(\mathcal{N}_{T}) = (1-\mathrm{m})\cdot\tilde{\vec{u}}(\mathcal{N}_{T}) + \mathrm{m}\cdot\vec{u}'_{T},$$

where $\mathrm{m}$ is the momentum factor. We set $\mathrm{m}$ to $0.001$ in our experiment, and $\tilde{\vec{u}}$ is initialized to the first batch mean.

> **中文**：由于优化过程采用分批随机梯度下降（SGD），我们通过滑动平均（moving average）的方式更新 $\tilde{\vec{u}}$。具体来说，对于每个批次的特征，我们首先分别计算源工艺节点和目标工艺节点中节点相关特征的批次均值 $\vec{u}_{S}^{\prime n}$ 和 $\vec{u}_{T}^{\prime n}$；对于设计相关特征，则计算源节点与目标节点合并后的整体批次均值 $\vec{u}^{\prime d}$（注：原文公式下标中 $\mathcal{U}_T^d \cup \mathcal{U}_T^d$ 为笔误，实际应为 $\mathcal{U}_T^d \cup \mathcal{U}_S^d$）。随后，通过特征拼接 $[\cdot]$ 分别构造源节点和目标节点的批次均值向量 $\vec{u}'_{S}$ 和 $\vec{u}'_{T}$，并按上述滑动平均公式更新虚拟特征 $\tilde{\vec{u}}(\mathcal{N}_{S})$ 与 $\tilde{\vec{u}}(\mathcal{N}_{T})$。其中 $\mathrm{m}$ 为动量因子，在实验中设为 $0.001$，且 $\tilde{\vec{u}}$ 初始化为首个批次的均值。

Combining the Gaussian posterior, Gaussian prior, and the construction of $\tilde{\vec{u}}$, we can explicitly calculate $\mathrm{KL}(q(\vec{W} \mid \mathcal{G}') \,\|\, p(\vec{W} \mid \mathcal{N}))$. To calculate the first term in the ELBO, we use Monte Carlo sampling to sample $K$ samples from $q(\vec{W} \mid \mathcal{G}')$, denoted as $\{\vec{W}_q^{i}\}_{i=1}^{K}$, and with each sampled $\vec{W}_q^{i}$, we can obtain a timing prediction $\hat{y}_i$, which are then averaged to obtain the final timing prediction $\hat{y}=\frac{1}{K}\sum_{i=1}^{K}\hat{y}_i$. The ELBO objective can be formulated as:

$$\mathcal{L}_{ELBO}(y, \mathcal{G}', \mathcal{N}) = \frac{1}{K}\sum_{i=1}^{K} \log p(y \mid \mathcal{G}', \vec{W}_q^{i}) - \mathrm{KL}\left(q(\vec{W} \mid \mathcal{G}') \,\|\, p(\vec{W} \mid \mathcal{N})\right).$$

Overall, the first term in $\mathcal{L}_{ELBO}$ represents the timing prediction loss, and the second term describes the distribution discrepancy between the variational posterior and prior distribution.

> **中文**：结合高斯后验、高斯先验以及 $\tilde{\vec{u}}$ 的构造方式，我们可以显式计算出 KL 散度 $\mathrm{KL}(q(\vec{W} \mid \mathcal{G}') \,\|\, p(\vec{W} \mid \mathcal{N}))$。为了计算 ELBO 中的第一项，我们采用蒙特卡洛采样（Monte Carlo sampling）从 $q(\vec{W} \mid \mathcal{G}')$ 中抽取 $K$ 个样本 $\{\vec{W}_q^{i}\}_{i=1}^{K}$；利用每个采样得到的权重 $\vec{W}_q^{i}$ 计算出一个时序预测值 $\hat{y}_i$，再对其求平均得到最终的时序预测结果 $\hat{y}=\frac{1}{K}\sum_{i=1}^{K}\hat{y}_i$。由此可得上述蒙特卡洛形式的 ELBO 目标函数 $\mathcal{L}_{ELBO}$。总体而言，第一项表示时序预测损失，第二项刻画了变分后验分布与先验分布之间的分布差异。

---

## Transferability-based Re-weighting / 基于可迁移性的样本重加权

The efficacy of transfer learning is not universally guaranteed. When the source and target domains lack sufficient similarity, transferring knowledge from a weakly related source can adversely impact performance in the target domain, a phenomenon commonly referred to as negative transfer [Wang et al., CVPR'19]. Therefore, we propose a standard cell similarity-aware transfer learning that re-weights the samples from previous technology nodes by estimating their transferability. Specifically, we first construct the standard cell type distribution for each timing path. Then, we estimate the transferability by calculating the discrepancy between the data from the source nodes and that from the target nodes using optimal transport (OT) distance. Finally, we re-weight the source data based on the estimation. Note that other factors, such as the netlist graph structure, may affect the similarity between the source and target data. However, these are hard to quantify and calculate. We adopt cell type distribution as it is an important and easily calculable indicator to measure the similarity between the source and target data.

> **中文**：迁移学习的有效性并非在所有情况下都能得到保证。当源域与目标域之间缺乏足够相似度时，从弱相关的源域迁移知识反而会对目标域性能产生负面影响，这种现象通常被称为负迁移（negative transfer）[Wang et al., CVPR'19]。因此，我们提出了一种感知标准单元相似度的迁移学习方法，通过估计前代工艺节点样本的可迁移性来对其进行重加权。具体而言，我们首先为每条时序路径构建标准单元类型分布；接着，利用最优传输（Optimal Transport, OT）距离计算源节点数据与目标节点数据之间的分布差异，从而估计样本的可迁移性；最后，依据估计结果对源节点样本进行重加权。需要注意的是，尽管网表图结构等其他因素也可能影响源数据与目标数据之间的相似性，但这些因素难以量化与计算。我们选用标准单元类型分布，是因为它是衡量源、目标数据相似性的一个重要且易于计算的指标。

### Standard cell type distribution construction / 标准单元类型分布构建

For each timing path, we first calculate the distribution of different types of cells. Specifically, during GNN propagating from the primary inputs to the timing endpoints, we count the frequency for each cell type and normalize them to construct the cell type distribution, as shown in Fig. 7 (`fig:dist_cell`).

> **中文**：对于每条时序路径，我们首先计算不同类型标准单元的分布。具体来说，在 GNN 从主输入端向时序终点传播的过程中，我们统计每种单元类型的出现频次并对其进行归一化处理，从而构建该路径的标准单元类型分布，如 Fig. 7 所示。

**Figure (`fig:dist_cell`)**: An example of cell type distribution construction.

> **中文**：**图（`fig:dist_cell`）**：标准单元类型分布构建示例。

### Transferability estimation / 可迁移性估计

The key idea for transferability estimation is to measure the cell type distribution discrepancy. Considering that the support of the cell type distribution of different nodes may be different due to the different cell libraries, we leverage OT to calculate the discrepancy. OT distance is a commonly utilized metric for comparing distributions that may have different support. In this work, we only focus on the discrete case because of the nature of the cell type distribution. Suppose we have two sets of features; the discrete distributions can be represented as follows:

$$k = \sum_{i=1}^{M} a_i \delta_{\vec{f}_i} \quad \text{and} \quad l = \sum_{j=1}^{N} b_j \delta_{\vec{g}_j},$$

where $k$ and $l$ are two $M$ and $N$ dimensional discrete probability distributions, respectively. $\vec{a}$ and $\vec{b}$ are discrete probability vectors summing to 1, and $\delta$ is a Dirac delta function. In our case, $\vec{f}$ and $\vec{g}$ are the representations of cell types from different technology nodes, and $\vec{a}$ and $\vec{b}$ denote the probability density. The transport distance is then expressed as:

$$\langle \vec{T}, \vec{C} \rangle = \sum_{i=1}^{M} \sum_{j=1}^{N} \vec{T}_{i,j} \vec{C}_{i,j},$$

where $\vec{C}$ represents the cost between points $\vec{f}_i$ and $\vec{g}_j$, and $\vec{T}$ represents the transport plan. Given a fixed cost matrix $\vec{C}$, different plan $\vec{T}$ will lead to different transport distances. The OT distance is defined as the minimal transport distance, which can be defined as solving the following optimization problem:

$$\begin{aligned}
\mathrm{OT}(k, l) &= \min_{\vec{T}} \langle \vec{T}, \vec{C} \rangle \\
\text{s.t.} \quad &\vec{T} \vec{1}_N = \vec{a}, \quad \vec{T}^\top \vec{1}_M = \vec{b}, \quad \vec{T} \in \mathbb{R}_{+}^{M \times N},
\end{aligned}$$

where $\mathrm{OT}(\cdot, \cdot)$ denotes the optimal distance.

> **中文**：可迁移性估计的核心思想是度量标准单元类型分布之间的差异。考虑到不同工艺节点采用不同的标准单元库，其单元类型分布的支撑集（support）可能各不相同，我们借助最优传输（OT）来计算分布差异。OT 距离是衡量可能具有不同支撑集的概率分布之间差异的常用度量。鉴于标准单元类型分布的离散特性，本文仅关注离散情形。设 $k$ 和 $l$ 分别为 $M$ 维和 $N$ 维离散概率分布，$\vec{a}$ 和 $\vec{b}$ 为和为 1 的离散概率向量，$\delta$ 为狄拉克 $\delta$ 函数。在本文场景下，$\vec{f}$ 和 $\vec{g}$ 表示不同工艺节点的标准单元类型表征，$\vec{a}$ 和 $\vec{b}$ 表示对应的概率密度。给定代价矩阵 $\vec{C}$（其中元素表示 $\vec{f}_i$ 与 $\vec{g}_j$ 之间的传输代价）与传输方案 $\vec{T}$，传输距离表示为 $\langle \vec{T}, \vec{C} \rangle$。OT 距离定义为上述约束优化问题的最小传输距离。

Since directly optimizing this objective is often computationally expensive, we apply the Sinkhorn distance [Cuturi, NeurIPS'13] which incorporates an entropic constraint for faster optimization. The optimization problem with an entropic regularization term is defined as:

$$\begin{aligned}
\mathrm{OT}_{\gamma}(k, l) &= \min_{\vec{T}} \langle \vec{T}, \vec{C} \rangle - \gamma h(\vec{T}) \\
\text{s.t.} \quad &\vec{T} \vec{1}_N = \vec{a}, \quad \vec{T}^\top \vec{1}_M = \vec{b}, \quad \vec{T} \in \mathbb{R}_{+}^{M \times N},
\end{aligned}$$

where $h(\cdot)$ denotes the entropy function and $\gamma \geq 0$ is a regularization parameter. This leads to a more efficient solution through iterative updates:

$$\vec{T}^* = \mathrm{diag}(\vec{a}^{(t)}) \exp\left(\frac{-\vec{C}}{\gamma}\right) \mathrm{diag}(\vec{b}^{(t)}),$$

where $t$ represents the iteration step. At each iteration, the updates are:

$$\vec{a}^{(t)} = \frac{\vec{a}}{\exp\left( \frac{-\vec{C}}{\gamma} \right) \vec{b}^{(t-1)}}$$

and

$$\vec{b}^{(t)} = \frac{\vec{b}}{\exp\left( \frac{-\vec{C}}{\gamma} \right)^\top \vec{a}^{(t)}},$$

starting with the initialization $\vec{b}^{(0)} = \vec{1}$.

> **中文**：由于直接求解该优化目标往往计算开销较大，我们采用引入熵正则项的 Sinkhorn 距离 [Cuturi, NeurIPS'13] 以加速优化。在带熵正则化的优化问题中，$h(\cdot)$ 表示熵函数，$\gamma \geq 0$ 为正则化参数。该方法可通过上述交替迭代更新公式（以 $\vec{b}^{(0)} = \vec{1}$ 初始化）高效求得最优传输方案 $\vec{T}^*$。

The OT distance is conditioned on the definition of the cost matrix $\vec{C}$. In the context of the cell type distribution, we split the cell libraries for each node into two parts: (1) the cells with common logical functions in both nodes denoted as $\mathcal{Q}$, and (2) the cells with specific logical function on the given node. For example, there may be cells with $\mathrm{INV}\_1\mathsf{x}1$ functionality in both nodes. Suppose the source and target nodes have $M$ and $N$ cells, respectively. We denote $\{\vec{f}_i\}_{i=1}^{M}$ and $\{\vec{g}_i\}_{i=1}^{N}$ as the cell representation for the source and target nodes, respectively. By further letting $\mathrm{logical}(\cdot)$ represent the logical function of a given cell, we can define the cost matrix as:

$$\vec{C}_{i,j} = \begin{cases}
0.1, & \text{if } \mathrm{logical}(\vec{f}_i) = \mathrm{logical}(\vec{g}_j), \\
0.5, & \text{if } \mathrm{logical}(\vec{f}_i) \neq \mathrm{logical}(\vec{g}_j) \text{ and } \vec{f}_i, \vec{g}_j \in \mathcal{Q}, \\
1, & \text{otherwise}.
\end{cases}$$

The intuition behind this cost matrix is that we assign small cost to cells with identical logical functions in both nodes. We assign larger weights for cells with different logical functions but appearing in the common cell set $\mathcal{Q}$. For cells not in $\mathcal{Q}$, which means they only appear in one node, we assign the highest cost.

> **中文**：OT 距离的计算依赖于代价矩阵 $\vec{C}$ 的定义。在标准单元类型分布的语境下，我们将每个工艺节点的标准单元库划分为两部分：（1）两个节点共有的逻辑功能单元集合，记为 $\mathcal{Q}$；（2）仅在特定节点上存在的专有逻辑功能单元。例如，两个节点中可能都存在具有 $\mathrm{INV}\_1\mathsf{x}1$ 功能的单元。假设源节点与目标节点分别包含 $M$ 种和 $N$ 种单元，记 $\{\vec{f}_i\}_{i=1}^{M}$ 与 $\{\vec{g}_i\}_{i=1}^{N}$ 分别为源节点与目标节点的单元表征，并令 $\mathrm{logical}(\cdot)$ 表示给定单元的逻辑功能，则代价矩阵 $\vec{C}$ 如上定义。该定义的直观含义在于：对于两个节点中具有相同逻辑功能的单元，赋予最小的传输代价（$0.1$）；对于逻辑功能不同但均属于共有单元集合 $\mathcal{Q}$ 的单元，赋予较大的代价（$0.5$）；而对于不属于 $\mathcal{Q}$、即仅在单一工艺节点中出现的单元，则赋予最高的传输代价（$1$）。

### Sample Re-weighting / 样本重加权

We re-assign different weights to samples in the source technology node based on the transferability estimation, as illustrated above. Specifically, for each batch, we first calculate the average cell type distribution for the target data, denoted as $k^{T}$. Then, for each timing path in the source node, we calculate the OT distance between its cell distribution $l^{S}_{i}$ and $k^{T}$, as formulated by:

$$\alpha_{i} = \mathrm{OT}_{\gamma}(k^{T}, l^{S}_{i}), \quad \forall i \in \{1, \cdots, |\mathcal{B}_{S}|\}.$$

Considering the construction of the cost matrix, we can see that $0.1 \leq \alpha_i \leq 1$. Therefore, we define the weight as:

$$\beta_i = 1 - \alpha_i, \quad \forall i \in \{1, \cdots, |\mathcal{B}_{S}|\}.$$

Then, the total loss for each batch can be defined as:

$$\mathcal{L} = \sum_{i=1}^{|\mathcal{B}_T|}\mathcal{L}_{ELBO}(y^{T}_i, \mathcal{G}^{\prime T}_i, \mathcal{N}_T) + \sum_{i=1}^{|\mathcal{B}_S|}\beta_i \mathcal{L}_{ELBO}(y^{S}_i, \mathcal{G}^{\prime S}_i, \mathcal{N}_S) + \gamma_1 \mathcal{L}_{CLR} + \gamma_2 \mathcal{L}_{CMD},$$

where $\gamma_1$ and $\gamma_2$ are two hyper-parameters.

> **中文**：基于上述可迁移性估计结果，我们为源工艺节点中的样本重新分配不同的权重。具体而言，在每个训练批次中，我们首先计算目标节点数据的平均标准单元类型分布，记为 $k^{T}$；随后，对源节点中的每条时序路径，计算其单元类型分布 $l^{S}_{i}$ 与 $k^{T}$ 之间的 Sinkhorn OT 距离 $\alpha_i$。根据代价矩阵的构造方式，易知 $0.1 \leq \alpha_i \leq 1$，因此定义样本权重为 $\beta_i = 1 - \alpha_i$。最终，每个训练批次的总损失函数 $\mathcal{L}$ 由目标节点的 ELBO 损失、经可迁移性加权后的源节点 ELBO 损失，以及对比损失 $\mathcal{L}_{CLR}$ 和中心矩差异损失 $\mathcal{L}_{CMD}$ 共同构成，其中 $\gamma_1$ 和 $\gamma_2$ 为两个超参数。

---

## Experimental Results / 实验结果

### Implementation Details / 实现细节

We implement our entire framework with the widely used deep learning library, DGL [Wang et al., 2019] and PyTorch [Paszke et al., 2019]. The model is trained and tested on a Linux system with a 2.3GHz Intel Xeon CPU and a single NVIDIA GeForce RTX 3090 GPU. Regarding the hyperparameters of our model in the experiments, we implement all the MLPs with a hidden dimension of 256 for the GNN. As for the CNN, we set the input size to $3\times512\times512$. Besides, the dimension of endpoint-wise netlist and layout embedding is set to 128. The weights for the node-based contrastive loss $\gamma_1$ and the design-based discrepancy loss $\gamma_2$ are set to 10 and 100, respectively. Our model is trained with a learning rate of 0.0001 and batch size of 2048 for 200 epochs.

> **中文**：我们基于广泛使用的深度学习框架 DGL [Wang et al., 2019] 和 PyTorch [Paszke et al., 2019] 实现了整个方法框架。模型的训练与测试均在配备 2.3GHz Intel Xeon CPU 和单张 NVIDIA GeForce RTX 3090 GPU 的 Linux 系统上进行。在实验超参数设置方面，GNN 中所有 MLP 的隐藏层维度均设为 256；CNN 的输入尺寸设为 $3\times512\times512$；终点级网表嵌入与版图嵌入的维度均设为 128。基于工艺节点的对比损失权重 $\gamma_1$ 和基于设计的差异损失权重 $\gamma_2$ 分别设为 10 和 100。模型以 0.0001 的学习率和 2048 的批次大小共训练 200 个 epoch。

We use $7nm$ node as our target node. As for preceding node data, we collect netlists from two nodes, $130nm$ and $45nm$. Therefore, our experiments include two settings, $130nm$-to-$7nm$ and $45nm$-to-$7nm$. For each setting, we use four $130nm$ or $45nm$ netlists and one $7nm$ netlist as the training set, and five $7nm$ netlists as the test set. The statistics of all the designs are shown in Table I (`tab:data-stats`). Specifically, we collect open-source designs from Freecores and Chipyard. In the dataset generation workflow, we employ Cadence Genus with $130nm$ SkyWater, $45nm$ Nangate and $7nm$ ASAP7 PDK for synthesis. We further adopt Cadence Innovus for placement, timing optimization, routing and static timing analysis. Note that timing constraints for each design in the PnR phase are derived from estimated values provided by Cadence Genus during synthesis to ensure effective timing optimization. DEF files and netlists are acquired at each phase of the flow, enabling the retrieval of pin and cell locations, as well as other available features, in accordance with PDK rules. The prediction is performed at pre-CTS stage for all the methods. Besides, we employ the `routeDesign -globalDetail` command with default settings as the final step in our flow, without further power/timing optimization.

> **中文**：我们将 $7nm$ 工艺节点作为目标节点，并从 $130nm$ 和 $45nm$ 两个前代工艺节点收集网表数据。因此，实验包含 $130nm$-to-$7nm$ 和 $45nm$-to-$7nm$ 两种迁移设置。在每种设置下，我们均使用 4 个源节点（$130nm$ 或 $45nm$）网表与 1 个 $7nm$ 网表作为训练集，并使用 5 个 $7nm$ 网表作为测试集。所有电路设计的统计信息如 Table I 所示。具体而言，开源设计收集自 Freecores 与 Chipyard。在数据集生成流程中，我们采用 Cadence Genus 配合 $130nm$ SkyWater、$45nm$ Nangate 以及 $7nm$ ASAP7 PDK 进行逻辑综合；随后使用 Cadence Innovus 完成布局、时序优化、布线及静态时序分析（STA）。需要注意的是，布局布线（PnR）阶段各设计的时序约束均基于综合阶段 Cadence Genus 给出的估计值，以确保有效的时序优化。我们在流程的每个阶段导出 DEF 文件与网表，以便依据 PDK 规则提取引脚和单元位置以及其他可用特征。所有方法的预测均在时钟树综合前（pre-CTS）阶段执行。此外，我们将采用默认设置的 `routeDesign -globalDetail` 命令作为流程的最后一步，不再进行额外的功耗/时序优化。

**Table I (`tab:data-stats`)**: Statistics of the dataset (edp stands for endpoint, $e_n$ and $e_c$ denote net edge and cell edge, respectively).

> **中文**：**表 I（`tab:data-stats`）**：数据集统计信息（edp 表示时序终点，$e_n$ 和 $e_c$ 分别表示线网边和单元边）。

| Split | Benchmark | Tech Node | #pin | #edp | #$e_n$ | #$e_c$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **train** | smallboom | $7nm$ | 694,441 | 61,764 | 488,052 | 423,344 |
| **train** | jpeg | $130nm$ | 1,527,166 | 39,783 | 1,150,173 | 749,294 |
| **train** | linkruncca | $130nm$ | 186,546 | 17,796 | 151,617 | 84,393 |
| **train** | spiMaster | $130nm$ | 99,507 | 4,739 | 75,718 | 44,917 |
| **train** | usbf\_device | $130nm$ | 48,104 | 4,777 | 37,557 | 21,706 |
| **train** | jpeg | $45nm$ | 606,729 | 39,801 | 400,746 | 440,820 |
| **train** | linkruncca | $45nm$ | 118,687 | 17,916 | 86,043 | 67,125 |
| **train** | spiMaster | $45nm$ | 71,616 | 4,752 | 51,853 | 41,142 |
| **train** | usbf\_device | $45nm$ | 48,104 | 4,777 | 37,557 | 21,706 |
| **test** | arm9 | $7nm$ | 44,469 | 2,500 | 33,065 | 29,287 |
| **test** | chacha | $7nm$ | 35,687 | 1,986 | 25,117 | 23,083 |
| **test** | hwacha | $7nm$ | 1,357,798 | 61,313 | 985,057 | 922,085 |
| **test** | or1200 | $7nm$ | 1,165,114 | 172,401 | 844,443 | 658,961 |
| **test** | sha3 | $7nm$ | 794,720 | 60,323 | 552,021 | 485,596 |
| **Avg** | train | $7nm$ & $130nm$ | 511,153 | 25,772 | 380,623 | 264,731 |
| **Avg** | test | $7nm$ | 679,558 | 59,705 | 487,941 | 423,802 |

To verify the effectiveness of our proposed learning strategy, we set the following baselines for comparison. By default, all the baseline models are the previous state-of-the-art (SOTA) model published in DAC23 [Wang et al., DAC'23], but trained with different strategies. (1) The first baseline is only trained with limited advanced $7nm$ node netlist data, denoted as **DAC23-AdvOnly**. (2) The second baseline is simply merging the $7nm$ and the $130nm$ or $45nm$ netlist data as the training set, denoted as **DAC23-SimpleMerge**. (3) The third baseline is parameter sharing [Zhang et al., 2014], which is a common practice in transfer learning and multi-task learning, denoted as **DAC23-ParamShare**. For the source node and target node data, they share the same feature extractor, but adopt a node-specific linear layer for the final prediction. (4) The fourth baseline is pretraining-then-finetuning [Devlin et al., 2019], denoted as **DAC23-PT-FT**. As a widely used technique in transfer learning, this strategy first trains the timing prediction model with $130nm$ or $45nm$ netlist data and then fine-tunes it with $7nm$ netlist data.

> **中文**：为验证所提出学习策略的有效性，我们设置了以下基线方法进行对比。默认情况下，所有基线模型均采用此前发表于 DAC23 的最先进（SOTA）模型 [Wang et al., DAC'23]，但分别使用不同的训练策略：（1）第一个基线仅使用有限的 $7nm$ 先进节点网表数据进行训练，记为 **DAC23-AdvOnly**；（2）第二个基线直接将 $7nm$ 与 $130nm$（或 $45nm$）网表数据简单合并作为训练集，记为 **DAC23-SimpleMerge**；（3）第三个基线采用迁移学习与多任务学习中常用的参数共享策略 [Zhang et al., 2014]，记为 **DAC23-ParamShare**，即源节点与目标节点数据共享同一特征提取器，但在最终预测时采用各自节点专属的线性层；（4）第四个基线采用迁移学习中广泛使用的“先预训练再微调”策略 [Devlin et al., 2019]，记为 **DAC23-PT-FT**，即先使用 $130nm$ 或 $45nm$ 网表数据预训练时序预测模型，再用 $7nm$ 网表数据进行微调。

### Main Results / 主要实验结果

**Table II (`tab:main-results-130`)**: The evaluation results on transfer learning in the $130nm$-to-$7nm$ setting. Here runtime denotes the model inference time.

> **中文**：**表 II（`tab:main-results-130`）**：$130nm$-to-$7nm$ 迁移学习设置下的评估结果。表中 runtime 表示模型推理时间（秒）。

| Benchmark | DAC23-AdvOnly ($R^2$ / runtime) | DAC23-SimpleMerge ($R^2$ / runtime) | DAC23-ParamShare ($R^2$ / runtime) | DAC23-PT-FT ($R^2$ / runtime) | DAC24 ($R^2$ / runtime) | Ours ($R^2$ / runtime) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| arm9 | 0.603 / 2.546 | -2.069 / 2.546 | 0.567 / 2.546 | 0.837 / 2.546 | 0.864 / 2.621 | **0.898** / 2.621 |
| chacha | 0.624 / 1.188 | -1.983 / 1.188 | 0.568 / 1.188 | 0.726 / 1.188 | **0.890** / 1.234 | 0.868 / 1.234 |
| hwacha | 0.170 / 5.229 | -2.203 / 5.229 | 0.499 / 5.229 | 0.818 / 5.229 | 0.828 / 5.400 | **0.832** / 5.400 |
| or1200 | 0.156 / 14.257 | -6.037 / 14.257 | 0.240 / 14.257 | 0.209 / 14.257 | 0.682 / 14.793 | **0.747** / 14.793 |
| sha3 | 0.425 / 1.690 | -4.741 / 1.690 | 0.195 / 14.257 | 0.284 / 1.690 | 0.785 / 1.725 | **0.821** / 1.725 |
| **average** | 0.396 / 4.982 | -3.407 / 4.982 | 0.414 / 4.982 | 0.575 / 4.982 | 0.810 / 5.154 | **0.833** / 5.154 |

**Table III (`tab:main-results-45`)**: The evaluation results on transfer learning in the $45nm$-to-$7nm$ setting. Here, runtime denotes the model inference time.

> **中文**：**表 III（`tab:main-results-45`）**：$45nm$-to-$7nm$ 迁移学习设置下的评估结果。表中 runtime 表示模型推理时间（秒）。

| Benchmark | DAC23-AdvOnly ($R^2$ / runtime) | DAC23-SimpleMerge ($R^2$ / runtime) | DAC23-ParamShare ($R^2$ / runtime) | DAC23-PT-FT ($R^2$ / runtime) | DAC24 ($R^2$ / runtime) | Ours ($R^2$ / runtime) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| arm9 | 0.603 / 2.546 | -1.774 / 2.546 | 0.530 / 2.546 | 0.854 / 2.546 | 0.857 / 2.621 | **0.862** / 2.621 |
| chacha | 0.624 / 1.188 | -1.364 / 1.188 | 0.619 / 1.188 | 0.656 / 1.188 | 0.838 / 1.234 | **0.883** / 1.234 |
| hwacha | 0.170 / 5.229 | -1.335 / 5.229 | 0.549 / 5.229 | 0.699 / 5.229 | 0.820 / 5.400 | **0.863** / 5.400 |
| or1200 | 0.156 / 14.257 | -4.132 / 14.257 | 0.297 / 14.257 | 0.606 / 14.257 | **0.782** / 14.793 | 0.775 / 14.793 |
| sha3 | 0.425 / 1.690 | -2.709 / 1.690 | 0.369 / 1.690 | -0.056 / 1.690 | 0.766 / 1.725 | **0.810** / 1.725 |
| **average** | 0.396 / 4.982 | -2.263 / 4.982 | 0.473 / 4.982 | 0.552 / 4.982 | 0.813 / 5.154 | **0.839** / 5.154 |

The main results for the $130nm$-to-$7nm$ and $45nm$-to-$7nm$ settings are shown in Table II (`tab:main-results-130`) and Table III (`tab:main-results-45`), respectively. First of all, we can observe that only training with limited $7nm$ data (DAC23-AdvOnly) achieves poor performance, indicating the necessity of massive training data belonging to the same distribution as the test data. The rest of the baselines investigate different approaches to leveraging the data from the $130nm$ or $45nm$ node to help the learning on the $7nm$ node. The most intuitive one is to merge the limited data on the target node and the abundant data on the source node. However, since the arrival time on target and source nodes suffer from a large distribution discrepancy, as shown in Fig. 5 (`fig:arrival-time`), this strategy is infeasible to handle them simultaneously, leading to negative $R^2$ scores in both $130nm$-to-$7nm$ and $45nm$-to-$7nm$ settings. The next baseline parameter sharing (DAC23-ParamShare), as a common practice in transfer learning, obtains some improvements compared with DAC23-AdvOnly, specifically 0.018 in the $130nm$-to-$7nm$ setting and 0.077 in the $45nm$-to-$7nm$ setting. This demonstrates that it somehow leverages the knowledge from the source node data to help the learning for target node data. Another common practice in transfer learning, pretraining-then-finetuning (DAC23-PT-FT), achieves superior regression performance compared with DAC23-ParamShare with a substantial margin (0.161 in the $130nm$-to-$7nm$ setting and 0.079 in the $45nm$-to-$7nm$ setting), indicating its effective knowledge transfer capability.

> **中文**：$130nm$-to-$7nm$ 与 $45nm$-to-$7nm$ 两种设置下的主要实验结果分别展示在 Table II 和 Table III 中。首先可以观察到，仅使用有限 $7nm$ 数据训练的 DAC23-AdvOnly 性能较差，这表明与测试数据同分布的大规模训练数据至关重要。其余基线探索了利用 $130nm$ 或 $45nm$ 节点数据辅助 $7nm$ 节点学习的不同策略。最直观的方法是将目标节点的有限数据与源节点的海量数据直接合并（DAC23-SimpleMerge）；然而，由于目标节点与源节点的到达时间存在巨大的分布差异（如 Fig. 5 所示），该策略无法同时拟合两种分布，导致在 $130nm$-to-$7nm$ 和 $45nm$-to-$7nm$ 设置下均出现了负的 $R^2$ 分数。作为迁移学习的常用手段，参数共享基线（DAC23-ParamShare）相比 DAC23-AdvOnly 取得了一定提升（在 $130nm$-to-$7nm$ 设置下提升 0.018，在 $45nm$-to-$7nm$ 设置下提升 0.077），说明其在一定程度上利用了源节点数据的知识来辅助目标节点的学习。另一种常见的迁移学习方法——先预训练再微调（DAC23-PT-FT）——相比 DAC23-ParamShare 取得了显著更高的回归性能（在 $130nm$-to-$7nm$ 和 $45nm$-to-$7nm$ 设置下分别高出 0.161 和 0.079），体现出较强的知识迁移能力。

Our method outperforms all the baselines by a significant margin, with improvements of about 41% and 47% in the $R^2$ score compared to its best counterpart, DAC23-PT-FT, in the $130nm$-to-$7nm$ and $45nm$-to-$7nm$ settings, respectively. This validates that our method is effective in handling the distribution shifts between the source and target node data and is capable of transferring knowledge to different technology nodes. Meanwhile, our method requires only about 4% additional runtime to achieve this remarkable improvement due to the added parameters. Note that all the baseline models share the same runtime since they only differ in training strategy, and they are the same during inference. Moreover, compared to DAC24 [Zhang et al., DAC'24], we observe further improvements on most benchmarks, with the average $R^2$ score increasing by around 2.8% and 3.2% in the $130nm$-to-$7nm$ and $45nm$-to-$7nm$ settings, respectively. This indicates the effectiveness of the proposed transferability-based re-weighting algorithm.

> **中文**：本文提出的方法以显著优势超越了所有基线模型：在 $130nm$-to-$7nm$ 和 $45nm$-to-$7nm$ 设置下，相较于最强的基线 DAC23-PT-FT，平均 $R^2$ 分数分别提升了约 41% 和 47%。这验证了本文方法在处理源节点与目标节点分布偏移以及跨工艺节点知识迁移方面的有效性。与此同时，由于新增参数量极少，本文方法仅引入约 4% 的额外推理时间便实现了如此显著的精度提升（注：所有 DAC23 基线模型仅在训练策略上不同，推理阶段结构完全一致，因此推理耗时相同）。此外，与前序工作 DAC24 [Zhang et al., DAC'24] 相比，我们在绝大多数基准电路上取得了进一步提升，$130nm$-to-$7nm$ 和 $45nm$-to-$7nm$ 设置下的平均 $R^2$ 分数分别提高了约 2.8% 和 3.2%，这充分证明了所提出的基于可迁移性的样本重加权算法的有效性。

### Runtime Analysis / 运行时间分析

**Table IV (`tab:runtime-test`)**: Runtime (s) comparison with commercial tools.

> **中文**：**表 IV（`tab:runtime-test`）**：与商业 EDA 工具的运行时间（秒）对比。

| Design | Commercial Tool (20 threads): Timing Opt. | Routing | STA | Total | Ours: Data Processing | Inference | Total | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| arm9 | 305 | 1,825 | 16 | 2,146 | 0.88 | 2.62 | 3.50 | **613**$\times$ |
| chacha | 1,621 | 1,794 | 23 | 3,438 | 0.82 | 1.23 | 2.05 | **1674**$\times$ |
| hwacha | 43,883 | 136,946 | 241 | 181,070 | 23.89 | 5.40 | 29.29 | **6182**$\times$ |
| or1200 | 28,641 | 40,291 | 339 | 69,271 | 112.20 | 14.79 | 118.72 | **583**$\times$ |
| sha3 | 18,785 | 16,870 | 185 | 35,840 | 24.95 | 1.73 | 126.99 | **545**$\times$ |
| **Average** | 18,647 | 39,545.20 | 160.8 | 58,353 | 32.50 | 5.15 | 37.70 | **2072**$\times$ |

**Table V (`tab:runtime-train`)**: Training time (hrs) comparison.

> **中文**：**表 V（`tab:runtime-train`）**：训练时间（小时）对比。

| Setting | DAC23-SimpleMerge | DAC24 | Ours |
| :--- | :---: | :---: | :---: |
| $130nm$-to-$7nm$ | 32 | 35 | 39 |
| $45nm$-to-$7nm$ | 30 | 33 | 36 |

The runtime analysis is shown in Table IV (`tab:runtime-test`) and Table V (`tab:runtime-train`). First of all, since our method is used for pre-routing timing predictions, we do not have to run time-consuming timing optimization and routing to get detailed wire information for the timing information. Therefore, we compare our method with an advanced commercial tool, which requires running complex timing optimization and routing. As shown in Table IV (`tab:runtime-test`), given the results from the placement stage, the following timing optimization and routing stage will take up much time for commercial tool usage. Moreover, the post-routing static timing analysis stage also consumes some extra time. As for our method, with the netlist and layout as the input, we only need two steps to get the final timing prediction. First, we process the data to the required multimodal format, and then we only need a single model inference to output the timing delay. As we can see in Table IV (`tab:runtime-test`), for smaller designs the data processing time is neglectable, while it will increase as the design gets larger and will dominate the whole test-time runtime for large designs, for example, or1200. The inference time also increases with the design size but with a much smaller speed compared with the data processing time. In all, the total test-time runtime for our method is much smaller than that required by the commercial tools to run full timing optimization and routing process. We can get on average 2000 times acceleration for timing prediction, which validates the efficiency and necessity of ML-based pre-routing timing prediction methods.

> **中文**：运行时间分析如 Table IV 和 Table V 所示。首先，由于本文方法用于布线前（pre-routing）时序预测，无需执行耗时的时序优化和布线流程来获取精确的互连线信息。因此，我们将本文方法与需要执行复杂时序优化和布线的先进商业 EDA 工具进行对比。如 Table IV 所示，在获得布局结果之后，商业工具后续的时序优化与布线阶段会耗费大量时间，且布线后静态时序分析（STA）阶段也会消耗额外开销。相比之下，本文方法以网表和版图作为输入，仅需两步即可得到最终的时序预测结果：首先将数据预处理为所需的多模态格式，然后仅通过单次模型推理即可输出时序延迟。从 Table IV 中可以看出，对于较小规模的设计，数据预处理时间几乎可以忽略；但随着设计规模增大，数据预处理时间逐渐增加，并在大规模设计（如 or1200）中主导了整个测试阶段的总耗时。模型推理时间同样随设计规模增长，但增速远低于数据预处理时间。总体而言，本文方法的测试总耗时远低于商业工具执行完整时序优化与布线流程所需的时间，平均可实现超过 2000 倍的时序预测加速，充分验证了基于机器学习的布线前时序预测方法的高效性与必要性。

We also show the training time comparison in Table V (`tab:runtime-train`). Compared with our baseline model [Wang et al., DAC'23], in the $130nm$-to-$7nm$ setting, the proposed feature disentanglement and Bayesian prediction framework introduces around 9% extra training time. Compared with DAC24 [Zhang et al., DAC'24], our proposed transferability estimation algorithm requires solving an optimal transport problem for each iteration, which further introduces another 11% training time. In the $45nm$-to-$7nm$ setting, we can observe similar time consumption difference. The transferability estimation algorithm takes around 9% more training time. The overall training time for $45nm$-to-$7nm$ setting is slightly shorter than that of $130nm$-to-$7nm$ because the $45nm$ netlist sizes are smaller than that of the $130nm$ netlists, as shown in Table I (`tab:data-stats`). Generally, the training on one $7nm$ design and four $130nm$ or $45nm$ designs ends in less than two days with only one Nvidia 3090 GPU.

> **中文**：我们在 Table V 中进一步展示了训练时间的对比。与基线模型 [Wang et al., DAC'23] 相比，在 $130nm$-to-$7nm$ 设置下，所提出的特征解耦与贝叶斯预测框架约增加了 9% 的训练时间。与 DAC24 [Zhang et al., DAC'24] 相比，本文提出的可迁移性估计算法需要在每次迭代中求解一个最优传输问题，从而进一步引入了约 11% 的训练开销。在 $45nm$-to-$7nm$ 设置下也能观察到类似的耗时变化，可迁移性估计算法约增加 9% 的训练时间。$45nm$-to-$7nm$ 设置的总训练时间略短于 $130nm$-to-$7nm$ 设置，这是因为 $45nm$ 网表的规模小于 $130nm$ 网表（见 Table I）。总体而言，仅使用单张 NVIDIA 3090 GPU，在 1 个 $7nm$ 设计与 4 个 $130nm$ 或 $45nm$ 设计上的训练均可在两天内完成。

### Ablation Study / 消融实验

To further validate the effectiveness of our method, we conduct two ablation studies to show (1) the effectiveness of each module in our method and (2) the effect of the number of preceding node netlist data. We conduct the ablation study experiments in the $130nm$-to-$7nm$ setting.

> **中文**：为进一步验证本文方法的有效性，我们在 $130nm$-to-$7nm$ 设置下开展了两组消融实验，分别评估：（1）框架中各个模块的有效性；（2）前代工艺节点网表数据数量对性能的影响。

#### Effectiveness of different modules / 各模块有效性分析

**Figure (`fig:ablation-module`)**: Ablation study on the effectiveness of each module.

> **中文**：**图（`fig:ablation-module`）**：各模块有效性的消融实验结果。

To verify the effectiveness of the feature disentanglement and alignment (DA), the Bayesian-based timing prediction module (Bay.), and the transferability-based re-weighting algorithm (Re.), we conduct ablation studies as shown in Fig. 8 (`fig:ablation-module`). For the two core modules, DA and Bayesian-based timing prediction module, the performance drops by a substantial margin without any of them, demonstrating the effectiveness of both of them. In addition, these two modules lead to different improvements on different designs. For instance, the model with DA only outperforms the model with Bayesian only on or1200 and sha3, but on arm9 and chacha model with Bayesian only owns substantial advantages. Moreover, the transferability-based re-weighting algorithm further boosts the performance of our proposed transfer learning framework.

> **中文**：为验证特征解耦与对齐模块（DA）、基于贝叶斯的时序预测模块（Bay.）以及基于可迁移性的样本重加权算法（Re.）的有效性，我们进行了如 Fig. 8 所示的消融实验。对于 DA 和贝叶斯时序预测这两个核心模块，移除其中任意一个都会导致模型性能大幅下降，证明了二者各自的有效性。此外，这两个模块在不同电路设计上带来的增益各有侧重：例如，仅包含 DA 的模型在 or1200 和 sha3 上优于仅包含贝叶斯模块的模型，而在 arm9 和 chacha 上仅包含贝叶斯模块的模型则具有明显优势。进一步地，引入基于可迁移性的样本重加权算法能够再次提升整个迁移学习框架的预测性能。

#### The number of source node netlist data / 源工艺节点网表数据数量的影响

**Table VI (`tab:ablation-130data`)**: Ablation study on the number of $130nm$ designs. We report the $R^2$ score.

> **中文**：**表 VI（`tab:ablation-130data`）**：$130nm$ 源节点设计数量的消融实验结果（汇报指标为 $R^2$ 分数）。

| jpeg | linkruncca | spiMaster | usbf\_device | arm9 | chacha | hwacha | or1200 | sha3 | average |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ✓ | | | | 0.675 | 0.601 | 0.684 | 0.372 | 0.631 | 0.593 |
| ✓ | ✓ | | | 0.770 | 0.653 | 0.440 | 0.544 | 0.673 | 0.616 |
| ✓ | ✓ | ✓ | | 0.861 | 0.718 | 0.794 | 0.637 | 0.733 | 0.749 |
| ✓ | ✓ | ✓ | ✓ | **0.898** | **0.868** | **0.832** | **0.747** | **0.821** | **0.833** |

We also investigate how the number of source node data used in transfer learning affects the performance of the timing predictor. As shown in Table VI (`tab:ablation-130data`), when we increase the number of source node data, the timing prediction performance improves consistently. This indicates that, on the one hand, our method is effective in transferring the knowledge in different nodes to enhance the performance on the target node; on the other hand, the involvement of more source node data can improve the timing predictor's generalization ability on various $7nm$ designs.

> **中文**：我们还研究了迁移学习中使用的源节点数据数量对时序预测器性能的影响。如 Table VI 所示，随着源节点训练设计数量的增加，时序预测性能持续稳步提升。这一方面表明本文方法能够有效地将不同工艺节点中的知识迁移至目标节点以增强其性能；另一方面也说明引入更多源节点数据有助于提升时序预测器在各类 $7nm$ 测试设计上的泛化能力。

---

## Conclusion / 结论

ML-based methods [Wang et al., DAC'23; Guo et al., DAC'22] have achieved remarkable success in pre-routing timing prediction. To ensure precise prediction, they demand extensive data from the designated technology node. However, the data collection process is time-consuming, posing a challenge in acquiring adequate data for advanced technology nodes. To mitigate this issue, we propose a novel transfer learning framework that leverages abundant data from preceding technology nodes to enhance learning on the target technology node. Specifically, our method first disentangles the timing path features into node- and design-dependent parts and aligns them separately. Then, we use a Bayesian machine learning-based model to predict the arrival time of each timing path, which can handle its high variability and generalize to new designs in the test set. Moreover, we re-weight the samples from preceding technology nodes based on their transferability to further enhance the transfer learning efficacy. Experimental results on transfer learning from $130nm$ or $45nm$ node to $7nm$ node validate the effectiveness of our method.

> **中文**：基于机器学习的方法 [Wang et al., DAC'23; Guo et al., DAC'22] 在布线前时序预测任务中取得了显著成功。然而，为保证预测精度，这类方法需要来自目标工艺节点的大量训练数据；而数据收集过程极为耗时，使得在先进工艺节点上获取充足数据成为一大难题。为缓解这一问题，本文提出了一种新颖的迁移学习框架，利用前代工艺节点的丰富数据来增强目标先进工艺节点上的模型学习。具体而言，本方法首先将时序路径特征解耦为工艺节点相关特征与设计相关特征，并对两部分特征分别进行对齐；随后，采用基于贝叶斯机器学习的模型预测每条时序路径的到达时间，从而有效应对到达时间的高度可变性，并提升模型对测试集中未知新设计的泛化能力；此外，本文进一步根据样本的可迁移性对来自前代工艺节点的样本进行重加权，以提升迁移学习效果。在 $130nm$-to-$7nm$ 和 $45nm$-to-$7nm$ 两种跨工艺节点迁移设置下的实验结果充分验证了所提方法的有效性。

