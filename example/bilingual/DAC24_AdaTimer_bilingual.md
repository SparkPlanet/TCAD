# Disentangle, Align and Generalize: Learning A Timing Predictor from Different Technology Nodes
# 解耦、对齐与泛化：跨不同工艺节点学习时序预测器

> **会议 / Venue**：61st ACM/IEEE Design Automation Conference (DAC '24), June 23–27, 2024, San Francisco, CA, USA  
> **作者 / Authors**：Xinyun Zhang\*, Binwu Zhu\*, Fangzhou Liu, Ziyi Wang, Peng Xu, Hong Xu, Bei Yu (The Chinese University of Hong Kong)  
> **DOI**：`10.1145/3649329.3656251`

---

## Abstract / 摘要

In VLSI design, accurate pre-routing timing prediction is paramount. Traditional machine learning-based methods require extensive data, posing challenges for advanced technology nodes due to the time-consuming data preparation. To mitigate this issue, we propose a novel transfer learning framework that uses data from previous nodes for learning on the target node. Our method initially disentangles and aligns timing path features across different nodes, then predicts each path's arrival time employing a Bayesian-based model capable of handling highly variable arrival time and generalizing to new designs. Experimental results on transfer learning from $130nm$ to $7nm$ nodes validate our method's effectiveness.

> **中文**：在超大规模集成电路（VLSI）设计中，精确的布线前时序预测至关重要。传统的基于机器学习的方法需要大量数据，但由于数据准备过程极为耗时，这给先进工艺节点带来了严峻挑战。为缓解这一问题，本文提出了一种新颖的迁移学习框架，利用先前工艺节点的数据来辅助目标工艺节点的学习。该方法首先对跨不同节点的时序路径特征进行解耦与对齐，随后采用一种基于贝叶斯的模型来预测每条路径的到达时间，该模型能够处理高度变化的到达时间并泛化到新的电路设计。在从 $130nm$ 工艺节点迁移至 $7nm$ 工艺节点的实验结果验证了所提方法的有效性。

---

## 1. Introduction / 引言

Modern chips impose stringent demands on timing constraints. To comply with these rigorous timing constraints, placement and routing (PnR) processes are frequently performed in an iterative manner, which can be highly time-consuming. As a result, researchers are endeavoring to predict the timing report before the routing step. This 'look-ahead' mechanism provides preliminary feedback for timing optimization, potentially expediting the chip design process.

> **中文**：现代芯片对时序约束提出了极为严格的要求。为了满足这些严苛的时序约束，布局布线（PnR）过程通常需要迭代执行，这一过程非常耗时。因此，研究人员致力于在布线步骤之前预测时序报告。这种“前瞻性”机制为时序优化提供了初步反馈，有望显著加速芯片设计流程。

The widely-used timing prediction approach is the linear RC static timing analysis (STA) model, e.g., Elmore's model [1], which quickly evaluates timing using placement results. However, its efficacy is compromised due to the absence of routing information. Recent studies have achieved remarkable achievements for pre-routing timing prediction by leveraging machine learning (ML) methodologies. Barboza *et al.* [2] predict local net/cell delay and slew from high-level placement result features. Guo *et al.* [3] propose an end-to-end graph neural network (GNN) for predicting pre-routing arrival time and slack values at timing endpoints. Considering the impact of timing optimization, Wang *et al.* [4] develop an endpoint embedding framework that integrates both netlist and layout information.

> **中文**：目前广泛使用的时序预测方法是线性 RC 静态时序分析（STA）模型（例如 Elmore 模型 [1]），它能够利用布局结果快速评估时序。然而，由于缺乏布线信息，其预测效果大打折扣。近期研究借助机器学习（ML）方法在布线前时序预测方面取得了显著成果。Barboza 等人 [2] 从高层布局结果特征出发预测局部线网/单元延迟和转换时间（slew）。Guo 等人 [3] 提出了一种端到端的图神经网络（GNN），用于预测时序端点的布线前到达时间和裕量（slack）值。考虑到时序优化的影响，Wang 等人 [4] 开发了一种融合网表与版图信息的端点嵌入框架。

Albeit great success has been made, the training of a precise and highly generalizable ML-based timing model necessitates a substantial volume of training data at the target technology node. When only trained on limited data, the timing predictor may suffer from severe performance drop, as shown in Fig. 1(a). However, with the rapid development of the technology node, collecting complete timing data requires running a series of tools, which may be extremely time-consuming for extensive data. This presents substantial challenges for training a timing predictor for the advanced technology node. To address this issue, we propose a transfer learning framework that leverages extensive data at the preceding node and limited data at the target node to enhance the performance at the target node, as shown in Fig. 1(b).

> **中文**：尽管取得了巨大成功，训练一个精确且具有高泛化能力的基于 ML 的时序模型仍需要在目标工艺节点上获取大量训练数据。当仅在有限数据上训练时，时序预测器可能会遭遇严重的性能下降，如图 1(a) 所示。然而，随着工艺节点的快速发展，收集完整的时序数据需要运行一系列 EDA 工具，对于大规模数据而言极为耗时。这为针对先进工艺节点训练时序预测器带来了巨大挑战。为解决这一问题，本文提出了一种迁移学习框架，利用先前工艺节点的大量数据和目标工艺节点的有限数据来提升模型在目标节点上的性能，如图 1(b) 所示。

**Figure 1:** (a) Trained on limited 7nm netlist data; (b) Trained on both limited 7nm netlist data and 130nm netlist data.

> **中文**：**图 1**：(a) 仅在有限的 7nm 网表数据上训练；(b) 同时在有限的 7nm 网表数据和 130nm 网表数据上训练。

Under the transfer learning setting, there are three main challenges. First, transfer learning aims to exploit common and transferable knowledge in different data distributions. Netlist data consists of two kinds of knowledge: node-dependent and design-dependent. The former refers to the standard cell types and characteristics that vary across technology nodes, while the latter captures the functionalities of timing paths independent of the nodes. However, these two kinds of knowledge are highly intertwined in the netlist graph, making it difficult to leverage the common and transferable parts across different nodes. Second, the arrival time values of different timing paths can vary dramatically, even by one or two orders of magnitude, which poses significant challenges for the ML-based regression model. Third, the limited target node data makes the timing predictor susceptible to overfitting the training designs, which hinders the broad application of the learned model. To mitigate these challenges, we propose a novel framework tailored for timing prediction that first disentangles the features of the timing path into node-dependent and design-dependent parts in the latent feature space, then, we align these two parts separately by minimizing a node-based contrastive loss and a design-based discrepancy loss. Subsequently, with the disentangled features, we propose a new Bayesian machine learning-based framework that can adapt to highly variable arrival time values and generalize well to new designs.

> **中文**：在迁移学习设定下，主要存在三大挑战。首先，迁移学习旨在挖掘不同数据分布中共有的、可迁移的知识。网表数据包含两类知识：节点相关（node-dependent）知识与设计相关（design-dependent）知识。前者指随工艺节点变化的标准单元类型及特性，后者则刻画独立于工艺节点的时序路径逻辑功能。然而，这两类知识在网表图中高度交织，导致难以直接利用跨节点的共有可迁移部分。其次，不同时序路径的到达时间值差异极大，甚至可能相差一到两个数量级，这对基于 ML 的回归模型构成了严峻挑战。第三，目标工艺节点数据有限，使得时序预测器极易过拟合训练设计，从而阻碍所学模型的广泛应用。为应对这些挑战，我们提出了一种专门面向时序预测的新型框架：首先在潜在特征空间中将时序路径特征解耦为节点相关部分和设计相关部分；随后通过最小化基于节点的对比损失和基于设计的差异损失，分别对这两部分特征进行对齐；最后，基于解耦后的特征，我们提出了一种全新的贝叶斯机器学习框架，能够适应高度变化的到达时间值并良好地泛化到新设计。

To validate the effectiveness of our proposed method, we collect abundant data at the $130nm$ node and limited data at the $7nm$ node as our training set, then test its performance using the $7nm$ data. The experimental results show that our method outperforms its counterparts by a significant margin. The main contribution can be summarized as follows:

> **中文**：为了验证所提方法的有效性，我们收集了 $130nm$ 工艺节点的大量数据和 $7nm$ 工艺节点的有限数据作为训练集，并在 $7nm$ 数据上测试模型性能。实验结果表明，我们的方法以显著优势超越了现有对比方法。本文的主要贡献可总结如下：

- To the best of our knowledge, we are the first to investigate transfer learning from different technology nodes in timing prediction.
  > **中文**：据我们所知，我们首次在时序预测领域研究了跨不同工艺节点的迁移学习问题。

- A new feature disentanglement framework is proposed, which first decouples the timing path features into node-dependent and design-dependent parts and aligns them separately.
  > **中文**：提出了一种新的特征解耦框架，首先将时序路径特征解耦为节点相关部分和设计相关部分，并对它们分别进行对齐。

- To enable effective generalization to new designs, we propose a novel Bayesian machine learning-based timing predictor.
  > **中文**：为实现对新设计的有效泛化，提出了一种新颖的基于贝叶斯机器学习的时序预测器。

- The experimental results on transfer learning from $130nm$ node to $7nm$ node verify the effectiveness of our method.
  > **中文**：在从 $130nm$ 工艺节点迁移到 $7nm$ 工艺节点的实验结果验证了所提方法的有效性。

---

## 2. Preliminaries / 预备知识

### 2.1 ML-based Timing Prediction / 基于机器学习的时序预测

With the rapid development of machine learning, ML-based timing prediction techniques have been explored and proven to be successful. These approaches leverage large datasets and utilize ML algorithms to model the circuit timing. In [2], the authors propose a random forest model that first utilizes extracted placement features to predict routed net delay and slew. Then, relying on PERT traversals [5], the overall circuit timing is determined based on the prediction results output by the random forest model. To further accelerate the timing prediction, Guo *et al.* [3] propose a timing engine-inspired GNN model. By representing netlists as graphs, GNNs can capture the relationships and dependencies between circuit elements. The proposed GNN model predicts global timing metrics at timing endpoints in an end-to-end fashion, eliminating the need for additional feature engineering and invoking STA tools.

> **中文**：随着机器学习的快速发展，基于 ML 的时序预测技术得到了广泛探索并被证明行之有效。这类方法利用大规模数据集，借助 ML 算法对电路时序进行建模。在 [2] 中，作者提出了一种随机森林模型，首先利用提取的布局特征来预测布线后的线网延迟和转换时间；随后，基于随机森林模型的预测结果，通过 PERT 遍历 [5] 确定整体电路时序。为了进一步加速时序预测，Guo 等人 [3] 提出了一种受时序引擎启发的 GNN 模型。通过将网表表示为图，GNN 能够捕捉电路元件之间的关系与依赖性。该 GNN 模型以端到端的方式预测时序端点的全局时序指标，无需额外的特征工程，也不必调用 STA 工具。

However, most previous ML-based timing predictors rely solely on the provided pre-routing netlist structures, which do not align with the optimized sign-off structures. Consequently, these methods often yield inaccurate timing prediction results. In order to address this issue, Wang *et al.* [4] introduce a timing optimization-aware predictor capable of handling netlist restructuring. By recognizing that timing endpoints remain unchanged during timing optimization, the authors focus on global endpoint-level prediction instead of the previously utilized local cell-level prediction. Besides, they propose incorporating supplementary information from the layout to model the impact of timing optimization. This study demonstrates that adopting a global endpoint-wise perspective from both the netlist and layout significantly enhances optimization-aware timing estimation. Following [4], our proposed timing model is also timing optimization-aware.

> **中文**：然而，此前大多数基于 ML 的时序预测器仅依赖给定的布线前网表结构，而该结构与经过优化的签核（sign-off）网表结构并不一致。因此，这些方法往往会产生不准确的时序预测结果。为解决这一问题，Wang 等人 [4] 提出了一种能够处理网表重构的时序优化感知预测器。作者认识到时序端点在时序优化过程中保持不变，因而将预测重点从此前采用的局部单元级预测转向全局端点级预测。此外，他们提出引入来自版图的补充信息来建模时序优化的影响。该研究表明，从网表和版图两方面采用全局端点视角能够显著提升优化感知的时序估计精度。沿袭 [4] 的思路，本文提出的时序模型同样具备时序优化感知能力。

### 2.2 Transfer Learning / 迁移学习

In machine learning, when we do not have enough data on the target domain, an effective solution is transfer learning, which leverages data from other domains to aid the learning on the target domain. The critical issue in transfer learning is how to design a learning framework for learning the transferrable knowledge between the source and target domains. A widely used technique is pretraining-then-finetuning [6], which first trains the model on the source domain with abundant data to learn a good feature extractor and then finetunes the model with much fewer steps on the target domain to transfer the knowledge. Another effective approach is the parameter-sharing strategy [7] that lets some parameters of the neural networks be shared by data from different domains while the other parameters are learned separately. In EDA, [8] proposes a transfer learning-based framework for transistor sizing that transfers knowledge in different circuits. In the case of timing prediction, collecting the timing data requires running a long time-consuming toolchain. Consequently, the ability to transfer knowledge from one technology node to another becomes increasingly important. To the best of our knowledge, the application of transfer learning in the field of timing prediction has not been previously discussed.

> **中文**：在机器学习中，当目标领域缺乏足够数据时，迁移学习是一种有效的解决方案，它借助其他领域的数据来辅助目标领域的学习。迁移学习的核心问题是如何设计一个学习框架，以提取源领域与目标领域之间可迁移的知识。一种广泛使用的技术是“预训练-微调”（pretraining-then-finetuning）[6]，即先在数据充足的源领域上训练模型以学习良好的特征提取器，再在目标领域上以少得多的步数对模型进行微调，从而实现知识迁移。另一种有效方法是参数共享策略（parameter-sharing）[7]，使神经网络的部分参数在不同领域的数据之间共享，而其余参数则分别学习。在 EDA 领域，[8] 提出了一种用于晶体管尺寸优化的迁移学习框架，可在不同电路之间迁移知识。在时序预测场景下，收集时序数据需要运行漫长而耗时的工具链，因此跨工艺节点迁移知识的能力变得愈发重要。据我们所知，迁移学习在时序预测领域的应用此前尚未被探讨过。

### 2.3 Problem Formulation / 问题定义

**Problem 1 (Transferrable Timing Prediction):** Given a large netlist set $\mathcal{N}_{S}$ at the source preceding technology node and a limited netlist set $\mathcal{N}_{T}$ at the target advanced technology node, our goal is to learn a model which accurately predicts endpoint arrival time on test netlist data at advanced technology node, achieving high $\mathrm{R}^2$ score and demanding low computation cost.

> **中文**：**问题 1（可迁移时序预测）**：给定源先前工艺节点上的大规模网表集合 $\mathcal{N}_{S}$ 以及目标先进工艺节点上的有限网表集合 $\mathcal{N}_{T}$，我们的目标是学习一个模型，能够在先进工艺节点的测试网表数据上精确预测端点到达时间，实现高 $\mathrm{R}^2$ 分数并保持较低的计算开销。

---

## 3. Algorithm / 算法

We build our timing prediction model in an endpoint-based manner. The main idea is to disentangle the node-dependent and design-dependent features for each timing path. Then, we try to make the node-dependent features consistent in one technology node and distinguishable in different nodes. Meanwhile, since the design-dependent features are node-agnostic, we try to minimize the gap between the design-dependent features in different nodes. These two objectives serve as the target of feature alignment.

> **中文**：我们以端点（endpoint）为粒度构建时序预测模型。其核心思想是将每条时序路径的特征解耦为节点相关特征和设计相关特征。随后，我们力求使同一工艺节点内的节点相关特征保持一致，而在不同节点之间具有可区分性。与此同时，由于设计相关特征与工艺节点无关，我们努力最小化不同节点间设计相关特征的分布差距。这两个目标共同构成了特征对齐的优化方向。

**Figure 2:** Overview of the method. Timing path feature alignment is only computed during the training stage.

> **中文**：**图 2**：方法总览。时序路径特征对齐仅在训练阶段进行计算。

### 3.1 Timing Path Feature Extractor / 时序路径特征提取器

Following [4], we build a timing path feature extractor $F(\cdot)$ that is capable of handling netlist restructuring, as shown in Fig. 3. Given any netlist $\mathcal{G}$, we denote the set of all the timing paths as $\mathrm{Path}(\mathcal{G})=\{\mathcal{G}^\prime_{i}\}_{i=1}^{M}$, where $\mathcal{G}^\prime$ represents a timing path and $M$ is the total number of timing paths. Here $\mathcal{G}^\prime$ is the whole fanin cone for the timing endpoint, a sub-graph of the netlist $\mathcal{G}$. For each timing path $\mathcal{G}^\prime$, we can collect two types of input: the graph consisting of pin and net information $\mathcal{H}$ and the corresponding layout image set $\mathcal{X}$.

> **中文**：沿袭 [4] 的设计，我们构建了一个能够处理网表重构的时序路径特征提取器 $F(\cdot)$，如图 3 所示。给定任意网表 $\mathcal{G}$，我们将所有时序路径的集合记为 $\mathrm{Path}(\mathcal{G})=\{\mathcal{G}^\prime_{i}\}_{i=1}^{M}$，其中 $\mathcal{G}^\prime$ 表示一条时序路径，$M$ 为时序路径的总数。此处 $\mathcal{G}^\prime$ 是该时序端点的完整扇入锥（fanin cone），即网表 $\mathcal{G}$ 的一个子图。对于每条时序路径 $\mathcal{G}^\prime$，我们可以收集两类输入：包含引脚和线网信息的图 $\mathcal{H}$，以及对应的版图图像集合 $\mathcal{X}$。

Specifically, the layout image set $\mathcal{X}$ includes the cell density map, rectangular uniform wire density map, and the macro cells region map. Besides, $\mathcal{H}$ is a heterogeneous graph with two types of edges: the net edge connecting a net's drive pin and one of its sink pins, and the cell edge connecting one of a cell's input pins and its output pin. The nodes in $\mathcal{H}$ represent the pins in the netlist. The net distance, cell driving strength, gate type, and pin capacitance are used as the node features. Note that we use one-hot representation for the gate type and merge all the gates in different technology nodes as the total gate set. Then, we use a GNN to propagate on $\mathcal{H}$ from the primary inputs to the endpoints to obtain the feature for each timing path $\mathcal{G}^\prime$. Meanwhile, we mask each timing path with the pin locations on the layout image and use a convolution neural network (CNN) to extract the features of the timing path there. The final feature of a given timing path is the concatenation of these two parts, which can be denoted as:

$$\vec{u}=F(\mathcal{G}^\prime) = \left[\mathrm{GNN}(\mathcal{H}), \mathrm{CNN}(\mathcal{X})\right] \in \mathbb{R}^m. \tag{1}$$

> **中文**：具体而言，版图图像集合 $\mathcal{X}$ 包括单元密度图、矩形均匀走线密度图（RUDY）以及宏单元区域图。此外，$\mathcal{H}$ 是一个包含两类边的异构图：连接线网驱动引脚与其某个负载引脚的线网边（net edge），以及连接单元某个输入引脚与其输出引脚的单元边（cell edge）。$\mathcal{H}$ 中的节点表示网表中的引脚，线网距离、单元驱动强度、逻辑门类型和引脚电容被用作节点特征。需要注意的是，我们对逻辑门类型采用独热（one-hot）编码，并将不同工艺节点中的所有逻辑门合并作为总门集合。接着，我们使用 GNN 在 $\mathcal{H}$ 上从主输入向端点进行消息传播，以获得每条时序路径 $\mathcal{G}^\prime$ 的特征。同时，我们利用版图图像上的引脚位置对每条时序路径进行掩码处理，并使用卷积神经网络（CNN）提取对应的版图特征。给定一条时序路径，其最终特征为这两部分的拼接，可表示为式 (1)。

**Figure 3:** Timing path feature extractor.

> **中文**：**图 3**：时序路径特征提取器。

### 3.2 Timing Path Feature Disentanglement / 时序路径特征解耦

**Figure 4:** A netlist can be characterized by two parts of information: the functionality and the standard cell information.

> **中文**：**图 4**：一个网表可由两部分信息刻画：逻辑功能信息与标准单元信息。

As shown in Fig. 4, each netlist contains two parts of information: the functionality information encoded in the design specification and the standard cell information, including its structures and parameters, such as the load and capacitance. For a given design, mapping to different technology nodes may produce two utterly different netlist graphs, but they will share the same logical functionality. Inspired by this, we aim to separate these two kinds of knowledge to facilitate transfer learning. However, these two pieces of knowledge are highly coupled in the netlist graphs, which is infeasible to separate directly from the raw input. Therefore, we propose disentangling the design-dependent knowledge and the node-dependent knowledge from the feature space of the timing path.

> **中文**：如图 4 所示，每个网表都包含两部分信息：编码在设计规范中的功能信息，以及标准单元信息（包括其结构和负载、电容等参数）。对于给定的电路设计，映射到不同工艺节点可能会生成两个截然不同的网表图，但它们共享相同的逻辑功能。受此启发，我们希望分离这两类知识以促进迁移学习。然而，这两类知识在网表图中高度耦合，无法直接从原始输入中分离。因此，我们提出在时序路径的特征空间中对设计相关知识和节点相关知识进行解耦。

Since we aim to learn a performant timing predictor from only limited data in the target advanced technology node and abundant data in the source preceding technology node, we may assume that our training set is composed of two parts $\mathcal{N}_{S}=\{\mathcal{G}^{S}_1, \cdots, \mathcal{G}^{S}_{L_S}\}$ and $\mathcal{N}_{T}=\{\mathcal{G}^{T}_1, \cdots, \mathcal{G}^{T}_{L_T}\}$, where $\mathcal{N}_{S}$ and $\mathcal{N}_{T}$ represent the source preceding node and target advanced technology node netlist set, respectively, and we have $L_S \gg L_T$. For any path feature $\vec{u}$, we further adopt two multi-layer perceptrons ($\mathrm{MLP}(\cdot)$) to disentangle the equal-sized node-dependent features $\vec{u}^n$ and design-dependent features $\vec{u}^d$ by:

$$\vec{u}^{n}=\mathrm{MLP}_{n}(\vec{u}) \in \mathbb{R}^{m/2}, \quad \vec{u}^{d}=\mathrm{MLP}_{d}(\vec{u}) \in \mathbb{R}^{m/2}. \tag{2}$$

For $\mathrm{MLP}_n$, we use two linear layers and one ReLU activation in between. For $\mathrm{MLP}_d$, we append one extra $\tanh$ activation after the MLP to limit the range of the design-dependent feature, which will be used for feature alignment detailed in the following section.

> **中文**：由于我们的目标是仅利用目标先进工艺节点上的有限数据和源先前工艺节点上的大量数据来学习一个高性能的时序预测器，因此可假设训练集由两部分组成：$\mathcal{N}_{S}=\{\mathcal{G}^{S}_1, \cdots, \mathcal{G}^{S}_{L_S}\}$ 和 $\mathcal{N}_{T}=\{\mathcal{G}^{T}_1, \cdots, \mathcal{G}^{T}_{L_T}\}$，其中 $\mathcal{N}_{S}$ 和 $\mathcal{N}_{T}$ 分别表示源先前节点和目标先进工艺节点的网表集合，且满足 $L_S \gg L_T$。对于任意路径特征 $\vec{u}$，我们进一步采用两个多层感知机（$\mathrm{MLP}(\cdot)$），按式 (2) 将其解耦为等维的节点相关特征 $\vec{u}^n$ 和设计相关特征 $\vec{u}^d$。对于 $\mathrm{MLP}_n$，我们使用两层线性层并在中间加入一个 ReLU 激活函数；对于 $\mathrm{MLP}_d$，我们在 MLP 之后额外附加一个 $\tanh$ 激活函数，以限制设计相关特征的取值范围，便于下一节详述的特征对齐操作。

**Figure 5:** Timing path feature alignment.

> **中文**：**图 5**：时序路径特征对齐。

### 3.3 Timing Path Feature Alignment / 时序路径特征对齐

Following feature disentanglement, the target of feature alignment is to design a proper loss function to encode our designated disentanglement of the node- and design-dependent knowledge into an end-to-end machine learning framework. With this in mind, we propose two loss functions, node-based contrastive loss and design-based discrepancy loss, to align the node- and design-dependent features, respectively. The overview of timing path feature alignment is shown in Fig. 5.

> **中文**：在特征解耦之后，特征对齐的目标是设计合适的损失函数，将我们对节点相关知识与设计相关知识的解耦意图编码到端到端机器学习框架中。基于此，我们提出了两种损失函数——基于节点的对比损失（node-based contrastive loss）和基于设计的差异损失（design-based discrepancy loss），分别用于对齐节点相关特征和设计相关特征。时序路径特征对齐的总体流程如图 5 所示。

**Node-based contrastive loss.** The intuition to align the node-dependent features is that the netlist on the same node should share the same standard cells, including the gate structures and the configuration parameters for pins and nets. On the contrary, the node-dependent features should be distinguishable for netlists at different nodes. For this purpose, we propose a node-based contrastive loss.

> **中文**：**基于节点的对比损失。** 对齐节点相关特征的直观出发点在于：同一工艺节点上的网表共享相同的标准单元，包括逻辑门结构以及引脚与线网的配置参数；相反，不同工艺节点上网表的节点相关特征应当具有可区分性。为此，我们提出了一种基于节点的对比损失。

Specifically, in each batch of training data, we first sample some designs $\mathcal{N}^{\prime}_{S} \subseteq \mathcal{N}_{S}$ and $\mathcal{N}^{\prime}_{T} \subseteq \mathcal{N}_T$. Then, following Eq. (1) and Eq. (2), we can obtain the disentangled path feature sets, i.e., node- and design-dependent features, for the source preceding node, denoted as $\mathcal{U}^{n}_{S}$ and $\mathcal{U}^{d}_{S}$. Similarly, we can obtain the node-dependent path features and design-dependent path features of the target advanced node, denoted as $\mathcal{U}^{n}_T$ and $\mathcal{U}^{d}_T$.

> **中文**：具体而言，在每一批训练数据中，我们首先采样部分设计 $\mathcal{N}^{\prime}_{S} \subseteq \mathcal{N}_{S}$ 和 $\mathcal{N}^{\prime}_{T} \subseteq \mathcal{N}_T$。随后，根据式 (1) 和式 (2)，可以得到源先前节点解耦后的路径特征集合（即节点相关特征与设计相关特征），分别记为 $\mathcal{U}^{n}_{S}$ 和 $\mathcal{U}^{d}_{S}$。类似地，可以得到目标先进节点的节点相关路径特征集合 $\mathcal{U}^{n}_T$ 和设计相关路径特征集合 $\mathcal{U}^{d}_T$。

Denote the set of all the node-dependent features as $\mathcal{A}=\mathcal{U}^{n}_{S} \cup \mathcal{U}^{n}_{T}$. Given any node-dependent feature set $\mathcal{U}^{n}$ ($\mathcal{U}^{n}_S$ or $\mathcal{U}^{n}_{T}$), the contrastive loss for the feature set can be defined as:

$$\mathcal{L}_{Set}(\mathcal{U}^n)=\sum_{\vec{u} \in \mathcal{U}^{n}}\frac{-1}{|\mathcal{U}^n|-1}\sum_{\vec{m} \in \mathcal{U}^n \setminus \{\vec{u}\}}\frac{\exp(\vec{u} \cdot \vec{m}/\tau)}{\sum_{\vec{a} \in \mathcal{A} \setminus \{\vec{u}\}}\exp(\vec{u} \cdot \vec{a} / \tau)}, \tag{3}$$

and the total contrastive loss can be formulated as:

$$\mathcal{L}_{CLR}=\frac{1}{|\mathcal{U}^{n}_{S}|}\mathcal{L}_{Set}(\mathcal{U}^{n}_{S}) + \frac{1}{|\mathcal{U}^{n}_{T}|}\mathcal{L}_{Set}(\mathcal{U}^{n}_{T}). \tag{4}$$

Node-based contrastive loss aims to pull together the features from the same node while pushing apart those from different nodes. With this loss, the node-dependent features on the same node will be approximately consistent and differ in different nodes.

> **中文**：将所有节点相关特征的集合记为 $\mathcal{A}=\mathcal{U}^{n}_{S} \cup \mathcal{U}^{n}_{T}$。给定任意节点相关特征集合 $\mathcal{U}^{n}$（$\mathcal{U}^{n}_S$ 或 $\mathcal{U}^{n}_{T}$），该特征集合的对比损失如式 (3) 所定义，而总对比损失如式 (4) 所示。基于节点的对比损失旨在拉近来自同一工艺节点的特征，同时推远来自不同节点的特征。借助该损失函数，同一工艺节点上的节点相关特征将近似一致，而在不同节点之间则呈现出明显差异。

**Design-based discrepancy loss.** The design-dependent features represent the abstract logical functionality of each netlist. For each design, we can opt for different technology nodes to synthesize various netlists but with the same functionality. Therefore, the overall distribution of the design-dependent features in different nodes should be consistent.

> **中文**：**基于设计的差异损失。** 设计相关特征表征每个网表的抽象逻辑功能。对于同一电路设计，我们可以选择不同工艺节点综合出结构各异但功能完全相同的网表。因此，不同工艺节点上设计相关特征的整体分布应当保持一致。

To align the design-dependent features, we optimize the Central Moment Discrepancy (CMD) between the feature sets from different nodes, which can be formulated as:

$$\mathcal{L}_{CMD}(\mathcal{U}^{d}_S, \mathcal{U}^{d}_T) = \frac{1}{b-a}\left\|\mathbb{E}(\mathcal{U}^d_S)-\mathbb{E}(\mathcal{U}^{d}_T)\right\| + \sum_{k=2}^{\infty}\frac{1}{|b-a|^k}\left\|c_{k}(\mathcal{U}^d_S)-c_k(\mathcal{U}^d_T)\right\|, \tag{5}$$

where $\left[a,b\right]$ is the interval that bounds $\mathcal{U}^d_S$ and $\mathcal{U}^d_T$, $\mathbb{E}(\cdot)$ denotes the expectation and $c_k(\cdot)$ is the $k$-th order moment. Since we apply a $\tanh$ activation function after $\mathrm{MLP}_d$, we limit the value of the design-dependent features in $\left(-1,1\right)$. Therefore, we can set $a$ and $b$ to $-1$ and $1$, respectively. In practice, we set the maximum moment order to $5$. In essence, minimizing Eq. (5) equals minimizing the gap between the statistics in different orders of the design-dependent features from different nodes. According to [9], we have the following properties:

> **中文**：为对齐设计相关特征，我们优化来自不同节点的特征集合之间的中心矩差异（Central Moment Discrepancy, CMD），其形式如式 (5) 所示，其中 $\left[a,b\right]$ 是界定 $\mathcal{U}^d_S$ 和 $\mathcal{U}^d_T$ 取值的区间，$\mathbb{E}(\cdot)$ 表示数学期望，$c_k(\cdot)$ 表示 $k$ 阶中心矩。由于我们在 $\mathrm{MLP}_d$ 之后施加了 $\tanh$ 激活函数，特征值被限制在 $\left(-1,1\right)$ 区间内，因此可将 $a$ 和 $b$ 分别设为 $-1$ 和 $1$。在实际实现中，我们将最大矩阶数设为 $5$。本质上，最小化式 (5) 等价于最小化来自不同工艺节点的设计相关特征在各阶统计量上的差距。根据 [9]，我们具有如下性质：

**Theorem 1.** Let $\mathcal{U}^{d}_S$ and $\mathcal{U}^{d}_T$ be two probability distributions on a compact interval, then we have:

$$CMD(\mathcal{U}^{d}_S, \mathcal{U}^{d}_T)\rightarrow 0 \implies \mathcal{U}^{d}_S \rightarrow \mathcal{U}^{d}_T. \tag{6}$$

Such a property can guarantee that minimizing the loss function formulated in Eq. (5) can align the overall distribution of the design-dependent features from netlists at different technology nodes.

> **中文**：**定理 1**：设 $\mathcal{U}^{d}_S$ 和 $\mathcal{U}^{d}_T$ 为紧区间上的两个概率分布，则有式 (6) 成立（即当中心矩差异趋近于 $0$ 时，两个分布趋于一致）。这一性质保证了最小化式 (5) 中的损失函数能够有效对齐不同工艺节点网表的设计相关特征的整体分布。

### 3.4 Bayesian-based Timing Prediction / 基于贝叶斯的时序预测

**Figure 6:** Kernel density estimation of the arrival time.

> **中文**：**图 6**：到达时间的核密度估计分布。

Given a timing path feature $\vec{u}$, the conventional approach is to feed the timing path feature $\vec{u}$ into a linear layer with weight $\vec{W} \in \mathbb{R}^{1 \times m}$ to output the arrival time. However, the value of the arrival time for different endpoints can be significantly different even in one netlist, as shown in Fig. 6, which poses a huge challenge for accurate timing prediction with only a fixed $\vec{W}$. Besides, since we only have very limited data on our target technology node, the ML-based model is prone to overfitting the training design. This can dramatically limit the timing prediction performance on the unknown test netlists, which may possess a large distribution gap with the training set as shown in Fig. 6. To address these issues, we propose a Bayesian-based timing prediction model, as shown in Fig. 7. Under the Bayesian ML framework, the model parameters are considered as a distribution instead of fixed parameters. This feature allows us to condition the model parameters on any inputs, allowing the model to adapt to different inputs easily. In our timing prediction task, we model the final readout linear layer $\vec{W}$ as a distribution to obtain better flexibility. Moreover, an ideal and well-generalizable timing predictor should make predictions based on the input timing path feature and the distribution of all the timing paths on the target node.

> **中文**：给定时序路径特征 $\vec{u}$，传统方法是将其输入权重为 $\vec{W} \in \mathbb{R}^{1 \times m}$ 的线性层以输出到达时间。然而，即便在同一个网表中，不同端点的到达时间值也可能存在显著差异（如图 6 所示），这给仅使用固定权重 $\vec{W}$ 实现精确时序预测带来了巨大挑战。此外，由于目标工艺节点上的数据非常有限，基于 ML 的模型极易过拟合训练设计，从而严重限制其在未知测试网表上的预测性能——如图 6 所示，测试网表与训练集之间可能存在较大的分布差异。为解决这些问题，我们提出了一种基于贝叶斯的时序预测模型，如图 7 所示。在贝叶斯机器学习框架下，模型参数被视为概率分布而非固定数值。这一特性允许我们以任意输入为条件来生成模型参数，使模型能够轻松适应不同的输入。在我们的时序预测任务中，我们将最终的读出线性层 $\vec{W}$ 建模为概率分布，以获得更高的灵活性。此外，一个理想且泛化能力强的时序预测器应当同时结合输入时序路径特征以及目标节点上所有时序路径的整体分布来进行预测。

Therefore, following common practice in Bayesian ML [10, 11], we can formulate our learning objective as:

$$\log p(y|\mathcal{G}^\prime,\mathcal{N})=\log \int p(y|\mathcal{G}^\prime, \vec{W})p(\vec{W}|\mathcal{N})d\vec{W}, \tag{7}$$

where $y$ denotes the ground truth arrival time, $\mathcal{N}$ represents the overall distribution for all the timing paths at the technology node, and we condition $\vec{W}$ on this true global timing path distribution with a probability density function $p(\vec{W}|\mathcal{N})$, also known as the prior distribution. However, computing this probability in real practice is infeasible since the real timing path distribution of the whole target node $\mathcal{N}$ is intractable when we only have limited timing paths from the netlists on the target advanced technology node. Therefore, we adopt variational inference [10, 11, 12] to approximate the prior distribution.

> **中文**：因此，遵循贝叶斯机器学习中的常见做法 [10, 11]，我们可以将学习目标表述为式 (7)，其中 $y$ 表示真实到达时间，$\mathcal{N}$ 表示该工艺节点上所有时序路径的整体分布，而我们以该真实全局时序路径分布为条件，通过概率密度函数 $p(\vec{W}|\mathcal{N})$（亦称先验分布）来建模 $\vec{W}$。然而，在实际中直接计算该概率并不可行，因为当我们在目标先进工艺节点上仅拥有来自少数网表的有限时序路径时，整个目标节点的真实时序路径分布 $\mathcal{N}$ 是难以求解的。因此，我们采用变分推断（variational inference）[10, 11, 12] 来近似先验分布。

Specifically, we introduce a variational posterior distribution $q(\vec{W}|\mathcal{G}^\prime)$ which only conditions on single timing path input and is easy to compute to simulate the prior distribution. Then, we can derive the evidence lower bound (ELBO) of the objective function by:

$$\begin{aligned}
\log p(y|\mathcal{G}^\prime,\mathcal{N}) &= \log \int p(y|\mathcal{G}^\prime, \vec{W})p(\vec{W}|\mathcal{N})d\vec{W} \\
&= \log \int p(y|\mathcal{G}^\prime, \vec{W})\frac{p(\vec{W}|\mathcal{N})}{q(\vec{W}|\mathcal{G}^\prime)}q(\vec{W}|\mathcal{G}^\prime)d\vec{W} \\
&= \log \mathbb{E}_{q}\left[p(y|\mathcal{G}^\prime, \vec{W}) \frac{p(\vec{W}|\mathcal{N})}{q(\vec{W}|\mathcal{G}^\prime)}\right] \\
&\geq \mathbb{E}_{q}\left[\log p(y|\mathcal{G}^\prime,\vec{W})\right] - \mathrm{KL}\left(q(\vec{W}|\mathcal{G}^\prime) \| p(\vec{W}|\mathcal{N})\right).
\end{aligned} \tag{8}$$

> **中文**：具体而言，我们引入一个仅以单条时序路径输入为条件且易于计算的变分后验分布 $q(\vec{W}|\mathcal{G}^\prime)$ 来逼近先验分布。由此，我们可以推导出目标函数的证据下界（ELBO），如式 (8) 所示。

**Figure 7:** Bayesian machine learning-based timing prediction.

> **中文**：**图 7**：基于贝叶斯机器学习的时序预测。

The first term in Eq. (8) is the log-likelihood with the variational posterior, while the second term is the KL divergence between the variational posterior and the prior distribution. Eq. (8) shows that we can learn a network with parameters only conditioned on the input timing path $\mathcal{G}^\prime$ but with good generalization ability. Besides, this design also fits the feature of high variability of the arrival time of different timing paths.

> **中文**：式 (8) 的第一项是基于变分后验的对数似然，第二项则是变分后验与先验分布之间的 KL 散度。式 (8) 表明，我们可以学习一个参数仅以输入时序路径 $\mathcal{G}^\prime$ 为条件、但同时具备良好泛化能力的网络。此外，这种设计也天然契合不同时序路径到达时间高度变化的特点。

Now, we introduce the construction of $p$ and $q$ for optimization. Following common practice in variational inference [10, 12], we can model the variational posterior distribution as a Gaussian formulated by:

$$\vec{W}_{q} \sim N(\mu([\vec{u}^n,\vec{u}^d ]), \Sigma([\vec{u}^n,\vec{u}^d])), \tag{9}$$

where $\vec{W}_q$ is the linear layer generated by distribution $q$, $\vec{u}^n$ and $\vec{u}^d$ are the disentangled node-dependent and design-dependent features for the timing path $\mathcal{G}^\prime$, and $\mu(\cdot)$ and $\Sigma(\cdot)$ are two MLPs. In other words, we use the two learnable small networks, $\mu(\cdot)$ and $\Sigma(\cdot)$, to output the mean and variance of the distribution of $\vec{W}_q$, as shown in Fig. 7. Similarly, using the amortization trick [12], we can model the prior as:

$$\vec{W}_{p} \sim N(\mu(\tilde{\vec{u}}(\mathcal{N})), \Sigma(\tilde{\vec{u}}(\mathcal{N}))), \tag{10}$$

where $\vec{W}_p$ is the linear layer generated by the prior distribution $p$, and $\tilde{\vec{u}}(\mathcal{N}) \in \mathbb{R}^{m}$ is a dummy timing path feature that represents the true distribution of all the timing paths within the whole technology node $\mathcal{N}$. To construct a representative $\tilde{\vec{u}}$ for the target technology node with only limited data, we leverage the disentangled node- and design-dependent features. Specifically, since the node-dependent features are consistent within one technology node, we can simply use the mean of all the node-dependent features to represent the node information. As for the design-related information, we can collect all the design-dependent features in both the source preceding technology node and the target advanced technology node since the design-based discrepancy loss has already brought them to the same distribution, and we can take the mean of them as the representative feature for all the designs.

> **中文**：接下来，我们介绍用于优化的分布 $p$ 和 $q$ 的构造方式。遵循变分推断的常用做法 [10, 12]，我们将变分后验分布建模为式 (9) 所示的高斯分布，其中 $\vec{W}_q$ 是由分布 $q$ 生成的线性层权重，$\vec{u}^n$ 和 $\vec{u}^d$ 分别是时序路径 $\mathcal{G}^\prime$ 解耦后的节点相关特征和设计相关特征，$\mu(\cdot)$ 和 $\Sigma(\cdot)$ 是两个 MLP。换言之，如图 7 所示，我们使用两个可学习的小型网络 $\mu(\cdot)$ 和 $\Sigma(\cdot)$ 来输出 $\vec{W}_q$ 分布的均值和方差。类似地，借助摊销技巧（amortization trick）[12]，我们可以将先验分布建模为式 (10)，其中 $\vec{W}_p$ 是由先验分布 $p$ 生成的线性层权重，$\tilde{\vec{u}}(\mathcal{N}) \in \mathbb{R}^{m}$ 是一个虚拟时序路径特征，用于表征整个工艺节点 $\mathcal{N}$ 内所有时序路径的真实分布。为了在目标工艺节点数据有限的情况下构造出具有代表性的 $\tilde{\vec{u}}$，我们充分利用解耦后的节点相关特征和设计相关特征：具体来说，由于节点相关特征在同一工艺节点内保持一致，只需取所有节点相关特征的均值即可表征该节点信息；而对于设计相关信息，由于基于设计的差异损失已将源先前工艺节点和目标先进工艺节点的设计相关特征对齐至同一分布，我们可以汇集两个节点上所有的设计相关特征并取其均值，作为所有设计的代表性特征。

Combining Eq. (9), Eq. (10) and the construction of $\tilde{\vec{u}}$, we can explicitly calculate $\mathrm{KL}(q(\vec{W}|\mathcal{G}^\prime) \| p(\vec{W}|\mathcal{N}))$. To calculate the first term in Eq. (8), we use Monte Carlo sampling to sample $K$ samples from $q(\vec{W}|\mathcal{G}^\prime)$, denoted as $\{\vec{W}_q^{i}\}_{i=1}^{K}$, and with each sampled $\vec{W}_q^{i}$, we can obtain a timing prediction $\hat{y}_i$, which are then averaged to obtain the final timing prediction $\hat{y}=\frac{1}{K}\sum_{i=1}^{K}\hat{y}_i$. The ELBO objective can be formulated as:

$$\mathcal{L}_{ELBO}(y, \mathcal{G}^\prime, \mathcal{N})=\frac{1}{K}\sum_{i=1}^{K}\log p(y|\mathcal{G}^\prime, \vec{W}_q^{i}) - \mathrm{KL}\left(q(\vec{W}|\mathcal{G}^\prime) \| p(\vec{W}|\mathcal{N})\right). \tag{11}$$

Overall, the first term in Eq. (11) represents the timing prediction loss, and the second term describes the distribution discrepancy between the variational posterior and prior distribution. Finally, the total loss is defined as:

$$\mathcal{L} =\sum_{\mathcal{N} \in \{\mathcal{N}_S, \mathcal{N}_T\}}\sum_{\mathcal{G} \in \mathcal{N}}\sum_{(y, \mathcal{G}^\prime) \in \mathrm{Path}(\mathcal{G})}\mathcal{L}_{ELBO}(y, \mathcal{G}^\prime,\mathcal{N}) + \gamma_1 \mathcal{L}_{CLR} + \gamma_2 \mathcal{L}_{CMD}, \tag{12}$$

where $\gamma_1$ and $\gamma_2$ are two hyper-parameters.

> **中文**：结合式 (9)、式 (10) 以及 $\tilde{\vec{u}}$ 的构造方法，我们可以显式计算出 $\mathrm{KL}(q(\vec{W}|\mathcal{G}^\prime) \| p(\vec{W}|\mathcal{N}))$。对于式 (8) 中的第一项，我们采用蒙特卡洛采样从 $q(\vec{W}|\mathcal{G}^\prime)$ 中抽取 $K$ 个样本，记为 $\{\vec{W}_q^{i}\}_{i=1}^{K}$；利用每个采样得到的 $\vec{W}_q^{i}$ 可获得一个时序预测值 $\hat{y}_i$，对其取平均即得最终预测结果 $\hat{y}=\frac{1}{K}\sum_{i=1}^{K}\hat{y}_i$。ELBO 目标函数可表述为式 (11)。总体而言，式 (11) 的第一项代表时序预测损失，第二项刻画变分后验分布与先验分布之间的差异。最终，总损失函数定义为式 (12)，其中 $\gamma_1$ 和 $\gamma_2$ 为两个超参数。

---

## 4. Experimental Results / 实验结果

### 4.1 Implementation Details / 实现细节

**Table 1:** Statistics of the dataset (edp stands for endpoint, $e_n$ and $e_c$ denote net edge and cell edge, respectively).

> **中文**：**表 1**：数据集统计信息（edp 表示端点，$e_n$ 和 $e_c$ 分别表示线网边和单元边）。

| Split | Benchmark | Tech Node | #pin | #edp | #$e_n$ | #$e_c$ |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **train** | smallboom | $7nm$ | 694,441 | 61,764 | 488,052 | 423,344 |
| **train** | jpeg | $130nm$ | 1,527,166 | 39,783 | 1,150,173 | 749,294 |
| **train** | linkruncca | $130nm$ | 186,546 | 17,796 | 151,617 | 84,393 |
| **train** | spiMaster | $130nm$ | 99,507 | 4,739 | 75,718 | 44,917 |
| **train** | usbf\_device | $130nm$ | 48,104 | 4,777 | 37,557 | 21,706 |
| **test** | arm9 | $7nm$ | 44,469 | 2,500 | 33,065 | 29,287 |
| **test** | chacha | $7nm$ | 35,687 | 1,986 | 25,117 | 23,083 |
| **test** | hwacha | $7nm$ | 1,357,798 | 61,313 | 985,057 | 922,085 |
| **test** | or1200 | $7nm$ | 1,165,114 | 172,401 | 844,443 | 658,961 |
| **test** | sha3 | $7nm$ | 794,720 | 60,323 | 552,021 | 485,596 |
| **Avg** | train | $7nm$ & $130nm$ | 511,153 | 25,772 | 380,623 | 264,731 |
| **Avg** | test | $7nm$ | 679,558 | 59,705 | 487,941 | 423,802 |

**Table 2:** The evaluation results on $7nm$ netlist data.

> **中文**：**表 2**：在 $7nm$ 网表数据上的评估结果。

| Benchmark | DAC23-AdvOnly ($R^2$ / runtime) | DAC23-SimpleMerge ($R^2$ / runtime) | DAC23-ParamShare ($R^2$ / runtime) | DAC23-PT-FT ($R^2$ / runtime) | Ours ($R^2$ / runtime) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| arm9 | 0.603 / 2.546 | -2.069 / 2.546 | 0.567 / 2.546 | 0.837 / 2.546 | **0.864** / 2.621 |
| chacha | 0.624 / 1.188 | -1.983 / 1.188 | 0.568 / 1.188 | 0.726 / 1.188 | **0.890** / 1.234 |
| hwacha | 0.170 / 5.229 | -2.203 / 5.229 | 0.499 / 5.229 | 0.818 / 5.229 | **0.828** / 5.400 |
| or1200 | 0.156 / 14.257 | -6.037 / 14.257 | 0.240 / 14.257 | 0.209 / 14.257 | **0.682** / 14.793 |
| sha3 | 0.425 / 1.690 | -4.741 / 1.690 | 0.195 / 14.257 | 0.284 / 1.690 | **0.785** / 1.725 |
| **average** | **0.396** / 4.982 | **-3.407** / 4.982 | **0.414** / 4.982 | **0.575** / 4.982 | **0.810** / 5.154 |

Our implementation is based on DGL [13] and PyTorch [14]. Training and evaluation are conducted on a Linux system with a 2.3GHz Intel Xeon CPU and a single NVIDIA GeForce RTX 3090 GPU. The hidden dimension is set to 256 for the GNN. As for the CNN, the input size is $3\times512\times512$. Besides, the dimension of endpoint-wise netlist and layout embedding is set to 128. The weights for the node-based contrastive loss $\gamma_1$ and the design-based discrepancy loss $\gamma_2$ are set to 10 and 100, respectively. Our model is trained with a learning rate of 0.0001 and batch size of 2048 for 200 epochs.

> **中文**：我们的实现基于 DGL [13] 和 PyTorch [14]。训练与评估均在配备 2.3GHz Intel Xeon CPU 和单块 NVIDIA GeForce RTX 3090 GPU 的 Linux 系统上进行。GNN 的隐藏层维度设为 256；CNN 的输入尺寸为 $3\times512\times512$；此外，端点级网表嵌入和版图嵌入的维度均设为 128。基于节点的对比损失权重 $\gamma_1$ 和基于设计的差异损失权重 $\gamma_2$ 分别设为 10 和 100。模型以 0.0001 的学习率和 2048 的批大小（batch size）共训练 200 个 epoch。

We collect netlists from two different technology nodes, $7nm$ and $130nm$. We use four $130nm$ netlists and one $7nm$ netlist as the training set, and five $7nm$ netlists as the test set. The statistics of all the designs are shown in Table 1. Specifically, we collect open-source designs from Freecores [15] and Chipyard [16]. In the dataset generation workflow, we employ Cadence Genus with $130nm$ SkyWater [17] PDK for synthesis and Cadence Innovus for placement, timing optimization, routing and static timing analysis. We follow [4] to process the $7nm$ netlists. Timing constraints for each design in the PnR phase are derived from estimated values provided by Cadence Genus during synthesis to ensure effective timing optimization. DEF files and netlists are acquired at each phase of the flow, enabling the retrieval of pin and cell locations and other available features in accordance with PDK rules.

> **中文**：我们从两个不同的工艺节点（$7nm$ 和 $130nm$）收集了网表数据，使用 4 个 $130nm$ 网表和 1 个 $7nm$ 网表作为训练集，并使用 5 个 $7nm$ 网表作为测试集。所有电路设计的统计信息如表 1 所示。具体而言，我们从 Freecores [15] 和 Chipyard [16] 收集开源设计。在数据集生成流程中，我们使用 Cadence Genus 搭配 $130nm$ SkyWater [17] PDK 进行逻辑综合，并使用 Cadence Innovus 完成布局、时序优化、布线与静态时序分析；$7nm$ 网表的处理流程沿袭 [4]。PnR 阶段每个设计的时序约束均基于 Cadence Genus 在综合阶段给出的估计值设定，以确保有效的时序优化。在流程的各个阶段均获取 DEF 文件与网表，以便依照 PDK 规则提取引脚和单元位置以及其他可用特征。

To verify the effectiveness of our proposed learning strategy, we set the following baselines for comparison. By default, all the baseline models are the previous state-of-the-art (SOTA) model published in DAC23 [4], but trained with different strategies. (1) The first baseline is only trained with limited advanced $7nm$ node netlist data, denoted as **DAC23-AdvOnly**. (2) The second baseline is simply merging the $7nm$ and the $130nm$ netlist data as the training set, denoted as **DAC23-SimpleMerge**. (3) The third baseline is parameter sharing [7], which is a common practice in transfer learning and multi-task learning, denoted as **DAC23-ParamShare**. For the $130nm$ and $7nm$ data, they share the same feature extractor, but adopt a node-specific linear layer for the final prediction. (4) The fourth baseline is pretraining-then-finetuning [6], denoted as **DAC23-PT-FT**. As a widely used technique in transfer learning, this strategy first trains the timing prediction model with $130nm$ netlist data and then fine-tunes it with $7nm$ netlist data.

> **中文**：为验证所提学习策略的有效性，我们设置了以下基线方法进行对比。默认情况下，所有基线模型均采用此前发表于 DAC'23 的最先进（SOTA）模型 [4]，但采用不同的训练策略：(1) 第一个基线仅使用有限的先进 $7nm$ 节点网表数据进行训练，记为 **DAC23-AdvOnly**；(2) 第二个基线简单地将 $7nm$ 和 $130nm$ 网表数据合并作为训练集，记为 **DAC23-SimpleMerge**；(3) 第三个基线为参数共享（parameter sharing）[7]，这是迁移学习与多任务学习中的常用方法，记为 **DAC23-ParamShare**——对于 $130nm$ 和 $7nm$ 数据，它们共享同一个特征提取器，但在最终预测时采用各自节点专属的线性层；(4) 第四个基线为预训练-微调（pretraining-then-finetuning）[6]，记为 **DAC23-PT-FT**——作为迁移学习中广泛使用的技术，该策略先用 $130nm$ 网表数据训练时序预测模型，再使用 $7nm$ 网表数据对其进行微调。

### 4.2 Main Results / 主要实验结果

The main results are shown in Table 2. First of all, we can observe that only training with limited $7nm$ data (DAC23-AdvOnly) achieves poor performance, indicating the necessity of massive training data belonging to the same distribution as the test data.

> **中文**：主要实验结果如表 2 所示。首先可以观察到，仅使用有限的 $7nm$ 数据进行训练（DAC23-AdvOnly）表现很差，这表明与测试数据同分布的大规模训练数据对于传统方法是不可或缺的。

The rest of the baselines investigate different approaches to leveraging the data from the $130nm$ node to help the learning on the $7nm$ node. The most intuitive one is to merge the limited $7nm$ and abundant $130nm$ data directly (DAC23-SimpleMerge). However, since the arrival time on $7nm$ and $130nm$ suffer from a large distribution discrepancy, as shown in Fig. 6, this strategy is infeasible to handle them simultaneously, leading to a negative $\mathrm{R}^2$ score. The next baseline parameter sharing (DAC23-ParamShare), as a common practice in transfer learning, obtains some improvements compared with DAC23-AdvOnly, demonstrating that it somehow leverages the knowledge from the $130nm$ data to help the learning for $7nm$ data. Another common practice in transfer learning, pretraining-then-finetuning (DAC23-PT-FT), achieves superior regression performance compared with DAC23-ParamShare with a substantial margin, indicating its effective knowledge transfer capability.

> **中文**：其余基线探讨了利用 $130nm$ 节点数据辅助 $7nm$ 节点学习的不同途径。最直观的方式是将有限的 $7nm$ 数据与充足的 $130nm$ 数据直接合并（DAC23-SimpleMerge）。然而，如图 6 所示，由于 $7nm$ 与 $130nm$ 上的到达时间存在巨大的分布差异，该策略无法同时处理两类数据，导致 $\mathrm{R}^2$ 分数为负。下一个基线参数共享（DAC23-ParamShare）作为迁移学习的常用做法，相比 DAC23-AdvOnly 取得了一定提升，表明其在一定程度上利用了来自 $130nm$ 数据的知识来辅助 $7nm$ 数据的学习。另一种常见的迁移学习方法——预训练-微调（DAC23-PT-FT）——在回归性能上以显著优势超越了 DAC23-ParamShare，显示出其有效的知识迁移能力。

Our method outperforms all the baselines with a significant margin (about $40\%$ improvements on $\mathrm{R}^2$ score compared with its best counterpart DAC23-PT-FT). This validates that our method is effective in handling the distribution shifts in the $130nm$ and $7nm$ data and is capable of transferring the knowledge to different technology nodes. Meanwhile, our method only takes around an extra $4\%$ runtime to achieve this remarkable improvement due to the added parameters. Note that all the baseline models share the same runtime since they only differ in training strategy, and they are the same during inference.

> **中文**：我们的方法以显著优势超越了所有基线（与表现最好的对比方法 DAC23-PT-FT 相比，平均 $\mathrm{R}^2$ 分数提升约 $40\%$）。这验证了我们的方法能够有效处理 $130nm$ 与 $7nm$ 数据之间的分布偏移，并具备跨不同工艺节点迁移知识的能力。同时，由于新增参数较少，我们的方法仅需约 $4\%$ 的额外运行时间即可获得如此显著的性能提升。需要注意的是，所有基线模型在推理阶段具有相同的运行时间，因为它们仅在训练策略上有所不同，而在推理阶段结构完全一致。

### 4.3 Ablation Study / 消融实验

To further validate the effectiveness of our method, we conduct two ablation studies to show (1) the effectiveness of each module in our method and (2) the effect of the number of $130nm$ netlist data.

> **中文**：为进一步验证所提方法的有效性，我们开展了两组消融实验，分别考察：(1) 方法中各个模块的有效性；(2) $130nm$ 网表数据数量对性能的影响。

**Figure 8:** Ablation study on the effectiveness of each module.

> **中文**：**图 8**：各模块有效性的消融实验结果。

**Effectiveness of each module.** To verify the effectiveness of the feature disentanglement and alignment (DA) and the Bayesian-based timing prediction module, we conduct experiments with only one of them, as shown in Fig. 8. We can observe that, without any of them, the performance drops by a substantial margin, demonstrating the effectiveness of both of them. In addition, these two modules lead to different improvements on different designs. For instance, the model with DA only outperforms the model with Bayesian only on or1200 and sha3, but on arm9 and chacha model with Bayesian only owns substantial advantages.

> **中文**：**各模块的有效性。** 为验证特征解耦与对齐（DA）模块以及基于贝叶斯的时序预测模块的有效性，我们分别进行了仅保留其中一个模块的实验，结果如图 8 所示。可以观察到，移除任一模块都会导致性能大幅下降，这证明了两个模块均不可或缺。此外，这两个模块在不同电路设计上带来的提升各有侧重：例如，仅含 DA 的模型在 or1200 和 sha3 上优于仅含贝叶斯模块的模型，而在 arm9 和 chacha 上，仅含贝叶斯模块的模型则具有明显优势。

**The number of $130nm$ netlist data.** We also investigate how the number of $130nm$ data used in transfer learning affects the performance of the timing predictor. As shown in Table 3, when we increase the number of $130nm$ data, the timing prediction performance improves consistently. This indicates that, on the one hand, our method is effective in transferring the knowledge in different nodes to enhance the performance on the target node; on the other hand, the involvement of more $130nm$ data can improve the timing predictor's generalization ability on various $7nm$ designs.

> **中文**：**$130nm$ 网表数据的数量。** 我们还研究了迁移学习中所使用的 $130nm$ 数据数量如何影响时序预测器的性能。如表 3 所示，随着 $130nm$ 数据数量的增加，时序预测性能持续提升。这表明：一方面，我们的方法能够有效迁移不同工艺节点间的知识以提升目标节点的性能；另一方面，引入更多 $130nm$ 数据有助于增强时序预测器在多种 $7nm$ 设计上的泛化能力。

**Table 3:** Ablation study on the number of $130nm$ designs. J, L, S, and U denote jpeg, linkruncca, spiMaster, and usbf\_device, respectively. We report the $\mathrm{R}^2$ score.

> **中文**：**表 3**：关于 $130nm$ 设计数量的消融实验。J、L、S 和 U 分别代表 jpeg、linkruncca、spiMaster 和 usbf\_device。表中汇报的指标为 $\mathrm{R}^2$ 分数。

| J | L | S | U | arm9 | chacha | hwacha | or1200 | sha3 | average |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ✓ | | | | 0.496 | 0.394 | 0.649 | 0.363 | 0.631 | 0.507 |
| ✓ | ✓ | | | 0.312 | 0.773 | 0.470 | 0.616 | 0.599 | 0.554 |
| ✓ | ✓ | ✓ | | 0.564 | 0.821 | 0.804 | 0.531 | 0.673 | 0.679 |
| ✓ | ✓ | ✓ | ✓ | **0.864** | **0.890** | **0.828** | **0.682** | **0.785** | **0.810** |

---

## 5. Conclusion / 结论

ML-based methods [4, 3] have achieved remarkable success in pre-routing timing prediction. To ensure precise prediction, they demand extensive data from the designated technology node. However, the data collection process is time-consuming, posing a challenge in acquiring adequate data for advanced technology nodes. To mitigate this issue, we propose a novel transfer learning framework that leverages abundant data from preceding technology nodes to enhance learning on the target technology node. Specifically, our method first disentangles the timing path features into node- and design-dependent parts and aligns them separately. Then, we use a Bayesian machine learning-based model to predict the arrival time of each timing path, which can handle its high variability and generalize to new designs in the test set. Experimental results on transfer learning from $130nm$ node to $7nm$ node validate the effectiveness of our method.

> **中文**：基于机器学习的方法 [4, 3] 在布线前时序预测中取得了显著成功。为保证预测精度，这类方法需要来自指定工艺节点的大量数据。然而，数据收集过程极为耗时，给先进工艺节点获取充足数据带来了严峻挑战。为缓解这一问题，本文提出了一种新颖的迁移学习框架，利用先前工艺节点的充足数据来增强目标工艺节点上的学习。具体而言，该方法首先将时序路径特征解耦为节点相关部分和设计相关部分，并对它们分别进行对齐；随后采用基于贝叶斯机器学习的模型预测每条时序路径的到达时间，该模型能够应对到达时间的高度变化并泛化至测试集中的新设计。在从 $130nm$ 工艺节点迁移至 $7nm$ 工艺节点的实验结果验证了所提方法的有效性。
