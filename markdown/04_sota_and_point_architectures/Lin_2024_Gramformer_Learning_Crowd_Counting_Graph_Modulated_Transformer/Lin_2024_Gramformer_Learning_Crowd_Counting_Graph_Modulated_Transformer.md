# **Gramformer: Learning Crowd Counting via Graph-Modulated Transformer**<sup>*</sup> 

**Hui LIN**<sup>1</sup> **, Zhiheng MA**<sup>2</sup> **, Xiaopeng HONG**<sup>3</sup><sup>_,_4†</sup> **, Qinnan SHANGGUAN**<sup>3</sup> **, Deyu MENG**<sup>1</sup> **,** 1 **School of Mathematics and Statistics, Xi’an Jiaotong University** 2 **Shenzhen Institute of Advanced Technology, Chinese Academy of Science** 3 **Harbin Institute of Technology** 4 **Peng Cheng Laboratory** 

linhuixjtu@gmail.com; zh.ma@siat.ac.cn; hongxiaopeng@ieee.org; sg12qt@gmail.com; dymeng@mail.xjtu.edu.cn 

#### **Abstract** 

_Transformer_ has been popular in recent crowd counting work since it breaks the limited receptive field of traditional CNNs. However, since crowd images always contain a large number of similar patches, the self-attention mechanism in Transformer tends to find a homogenized solution where the attention maps of almost all patches are identical. In this paper, we address this problem by proposing Gramformer: a graph-modulated transformer to enhance the network by adjusting the attention and input node features respectively on the basis of two different types of graphs. Firstly, an attention graph is proposed to diverse attention maps to attend to complementary information. The graph is building upon the dissimilarities between patches, modulating the attention in an anti-similarity fashion. Secondly, a feature-based centrality encoding is proposed to discover the centrality positions or importance of nodes. We encode them with a proposed centrality indices scheme to modulate the node features and similarity relationships. Extensive experiments on four challenging crowd counting datasets have validated the competitiveness of the proposed method. Code is available at https://github.com/LoraLinH/Gramformer. 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0001-06.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0001-07.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0001-08.png)


Vanilla Attention 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0001-10.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0001-11.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0001-12.png)


Graph-guided Attention 

Figure 1: Visualization comparison of attention maps in different patches between vanilla attention and the proposed graph-guided attention. Each white cross mark indicates the location of a patch which the attention map is corresponding to. The vanilla attention finds a homogenized solution where the attention maps of most patches are similar (to the final density map), regardless of whether they are background (the first column) or foreground (the last two columns). 

## **Introduction** 

Crowd counting, which aims to estimate the number of people in crowded scenes, is a core and challenging task in computer vision. It has a wide range of real-world applications, including congestion estimation, traffic monitoring, and other crowd management scenarios, especially after the outbreak of COVID-19. The increasing demand drives the prosperous development of counting methods. 

> *This is the accepted version of (LIN et al. 2024), the Proceedings of the 38th AAAI Conference on Artificial Intelligence (AAAI24), February 20-27, 2023, Vancouver, CA. Please cite the final published version. 

†Xiaopeng HONG is the corresponding author. 

Over the last few decades, Convolution Neural Network (CNN) has been utilized as the mainstream structure to regress the density map and predict the total crowd count (Zhang et al. 2016; Li, Zhang, and Chen 2018; Ma et al. 2019). However, the accuracy of these methods will sometimes be constrained by the fixed-size convolution kernel, where each patch only receives information from its spatial neighbours. This makes traditional CNNs to be difficult to deal with different variations in crowd images. Recently, with the blossom of transformers, some approaches (Liang et al. 2022; Lin et al. 2022b,a) have leveraged on the selfattention mechanisms to further boost the accuracy. The transformer treats the image as a sequence of patches and each patch receives information from all other ones. With a dot-product operation, the intensity of information received 

|Model|Dataset|ANVar|
|---|---|---|
|Vanilla Transformer|ImageNet val|5028.2|
|Vanilla Transformer|QNRF test|368.6|
|Our model|QNRF test|4777.6|



Table 1: The comparison of the average normalized variance (ANVar) of attention maps generated by an Imagenet pretrained transformer on natural images and crowded images (resized to a uniform size of 384 _×_ 384). The ANVar of the attention maps learned by the transformer on crowd images (QNRF) is significantly lower ( _<_ 10%) than those on natural images (ImageNet). Our Gramformer reduces homogenization and diversifies the attention maps. 

is based on the feature similarity of different nodes. 

While the transformer architecture is effective at computing crowd density in an image, it may produce homogenized attention maps as there are numerous regions that appear similar in a crowdy image. In our experiments, we are surprised to find that the attention maps of most patches produced by the vanilla transformer are almost identical<sup>1</sup> , irrespective of whether they are foreground or background. As depicted in Figure 1, these attention maps are predominantly focused on head positions and _similar_ to the crowd density map ( _homogenized attention_ ). It can be also seen that in Table 1, the variance of the attention maps learned by the vanilla transformer on crowd images (QNRF) is below one-tenth of those on natural images (ImageNet). The congruence observed between the homogenized attention maps and the density maps accelerates the production of the target density map by the counting model. However, it comes at the cost of overlooking other details that may be relevant. As a result, this scheme only focuses on the current attention region, ignoring its relationships with other patches, potentially leading to performance loss. 

In this paper, we address this problem by proposing a novel solution called _graph-modulated transformer_ ( _Gramformer_ for crowd counting). We introduce two types of graphs, the attention graph and the feature-based centrality encoding graph, to modulate the attention and input node features of the transformer blocks, respectively. Building upon these two representations, we enhance the transformer network for crowd counting from two primary perspectives. 

First, we propose a graph-guided attention modulation method to diversify the generated attention maps. We suppose that the key to diverse attention maps lies in attending to complementary information. Based on this understanding, we design an Edge Weight Regression (EWR) network to encode the _dissimilarity between patches_ into edge weights. Considering the perspective geomery in crowd images, we further introduce an edge regularization term to limit the dissimilarity encoded by EWR within the same horizontal line to be as little as possible. The graph edges form an attention mask, which is incorporated into the transformer block to modulate the attention maps in an anti-similarity fashion. 

> 1The recent study (Wang, Mei, and Yuille 2023) also reveals that the transformer in CLIP (Radford et al. 2021) tends to produce highly similar attention maps across various source points in 

Secondly, we propose a graph-guided node feature modulation method that encodes the centrality positions or importance of nodes in the graph. To achieve this, we devise a _Centrality Indices_ scheme, which constructs a feature-based neighboring graph and explores the overall similarity of all nodes. Then we encode the graph structural information by the centrality embedding vectors to modulate input node features and thus further enhances the self-attention relations. 

We propose a graph-modulated transformer architecture for crowd counting to modulate the attention and input node features of the transformer blocks, respectively. The contributions in detail can be summarized as follows: 

- We propose a graph-guided attention modulation method to diversify the generated attention maps in an antisimilarity manner. 

- We propose an edge weight regression network with an edge regularization training term, to determine and regularize the edge weights for the _attention graph_ . 

- We propose a graph-guided node feature modulation method to capture centrality information and modulate the input feature node. 

- Our approach consistently achieves promising counting performance on popular benchmarks. 

## **Related Works** 

### **Graph Transformer** 

Recently, with the blossom of Transformer (Vaswani et al. 2017), researchers gradually focus on the generalization and combination between Transformers and GNNs (Han et al. 2022). GraphTransformer (Dwivedi and Bresson 2020) introduces a generalization of transformer networks to homogeneous graphs. It incorporates the attention mechanism into graph structure and proposes to use Laplacian eigenvector as positional encoding. GraphTrans (Wu et al. 2021) applies a permutation-invariant Transformer module after a standard GNN module. SAN (Kreuzer et al. 2021) learns positional encodings by proposing the Laplace spectrum of a given graph. LSPE (Dwivedi et al. 2021) presents a randomwalk diffusion-based positional encoding scheme to initialize the positional representations of the nodes. It enables GNNs to learn both structural and positional representations. Graphi (Mialon et al. 2021) encodes structural and positional information by positive definite kernels and local sub-structures such as paths of short length. GPS (Ramp´aˇsek et al. 2022) focuses and categorizes three main ingredients in unified transformer and graph neural networks: positional/structural encoding, local message-passing mechanism, and global attention mechanism. Graphormer (Ying et al. 2021) proposes several structural encodings to incorporate structural information reflected on nodes and the relation between node pairs. The proposed graph-guided transformer differs from existing approaches by modulating both the attention mechanism and node features respectively based on different types of constructed graph structures. 

natural images. 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0003-00.png)


<!-- Start of picture text -->
Linear<br>+<br>Edge Weight<br>based on<br>Semantic Content U1 Attention Concat<br>U3 U2 Modulation Matmul<br>U3<br>U2<br>U4<br>U4<br>U5 U5 Softmax<br>Attention Graph U1U2U3U4U5<br>Scale<br>Weight Mask<br>Matmul<br>Ec Feature<br>④U1 U3 Modulation Q-Linear K-Linear V-Linear<br>U2 Centrality Embedding<br>0[[2345<br>自 [22<br>5 U4 Centrality EncodingBank 田<br>Modulated Feature<br>Neighboring Graph<br>NodeFeature<br><!-- End of picture text -->

Figure 2: The framework of Gramformer, which contains two main parts: an attention graph to modulate the attention mechanism by its edge weight, and a feature-based centrality encoding graph to encode the centrality or importance of each node. In the attention graph, different colors represent different semantic values predicted by EWR, and the color difference corresponds to the strength of connecting edges. In centrality encoding, each node is assigned a centrality index, which is linked to its in-degree. The centrality index is used to find the corresponding embedding from a learnable bank to modulate node features. 

### **Crowd Counting** 

Early crowd counting methods adopt state-of-the-art detectors to perform the task, i.e., Faster R-CNN (Ren et al. 2015), YOLO (Redmon et al. 2016), RetinaNet (Lin et al. 2017), etc. However, the detection-based methods (Wu and Nevatia 2005; Idrees et al. 2013) appear to perform poorly in images with heavy occlusion. To improve this, density-based methods are introduced and gain promising counting accuracy. CNN is popularly used to generate predicted density maps since it possesses translation equivariance and is effective in extracting local details (Liu et al. 2022), which has driven rapid developments in crowd countings (Zhang et al. 2016; Li, Zhang, and Chen 2018; Ma et al. 2019). Further improvements such as multi-scale mechanisms (Zeng et al. 2017; Ma et al. 2020; Sindagi and Patel 2017; Cao et al. 2018; Liu et al. 2019), perspective estimation (Yang et al. 2020b; Yan et al. 2019; Yang et al. 2020a), auxiliary task (Liu et al. 2020; Zhao et al. 2019; Yang et al. 2020c), density refinement (Liu et al. 2018), optimal transport (Ma et al. 2021; Lin et al. 2021; Wang et al. 2020a; Wan, Liu, and Chan 2021) also show their effectiveness based on CNN. 

The Vision Transformer (ViT) (Dosovitskiy et al. 2020) has demonstrated its outstanding performances in a variety of vision tasks (Carion et al. 2020; Zheng et al. 2021; Chen et al. 2021). Lately, some works adopt transformer to boost the counting performance. TransCrowd (Liang et al. 2022) uses transformer to reformulate the weaklysupervised crowd counting problem from the perspective of sequence-to-count. MAN (Lin et al. 2022b)incorporates global attention, learnable local attention, and instance attention into a counting model. CLTR (Liang, Xu, and Bai 2022) introduces an end-to-end transformer framework targeting on the crowd localization task. DACount (Lin et al. 2022a) 

proposes an agency-guided semi-supervised approach and uses a foreground transformer to refine crowd information. 

Recently, HyGnn (Luo et al. 2020) uses a Hybrid GNN to formulate information from different scales and domains. RRP (Chen et al. 2020) employs a vanilla GCN to propagate information between different regions. STGN (Wu et al. 2022) and CoCo-GCN (Zhai et al. 2022) target on video crowd counting and multi-view crowd counting respectively from graph perspective. Our method is distinct from them in two ways. First, we construct two different types of graphs based on the dissimilarity between each two patches and the overall similarity of all nodes. Second, these graphs will be leveraged to modulate the attention mechanisms with an anti-similarity fashion, and node features with a centrality indices scheme, respectively. 

## **The Proposed Method** 

Given a crowd image _I_ , we denote the feature map extracted by the backbone as _F ∈_ R<sup>_C×W ×H_</sup> , where _C_ , _W_ , and _H_ are the channel, width, and height, respectively. These features can be represented as a set of nodes, denoted as _V_ = _{v_ 1 _, v_ 2 _, ..., vN }_ , where<sup>2</sup> _N_ = _W × H_ . We then build two graphs with two different ways of edge construction, i.e., an attention graph with edges _Ea_ and a feature-based centrality encoding graph with edges _Ec_ . Guided by these two graphs, we improve the transformer by modulating the attention mechanism using the edge weights produced by the attention graph and biasing the input node features based on the in-degree of the node in the neighboring graph, which is termed by the graph-modulated transformer (Gramformer). 

> 2Without being ambiguous, the symbol _v_ is also used to denote node features for simplicity. 

### **Structure of Graph-Modulated Transformer** 

The structure of Gramformer is shown in Figure 2. Gramformer’s main features include an attention modulation scheme and a node feature modulation scheme. In details, given a single attention head _s ∈{_ 0 _,_ 1 _, ..., S}_ and corresponding learnable matrices _WQ_<sup>_s, W_</sup> _K_<sup>_s∈_</sup><sup>**R**</sup><sup>_C×_</sup><sup>_<u>C</u>_</sup> _S_ , we define the graph-modulated multi-head attention as: 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0004-02.png)


<!-- Start of picture text -->
(ˆ vi lW s Q )(ˆ v j l W s K )T<br>R s ( vi l, v j l ) =  E ij s · S ( ) . (1)<br>√ C<br><!-- End of picture text -->

_S_ is the softmax function and _l_ is the transformer layer. ˆ _vi_<sup>_l_is</sup> the modulated node features, which is defined by 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0004-04.png)


<!-- Start of picture text -->
v ˆ i l =  v i l +  P ( v i l ) . (2)<br><!-- End of picture text -->

_E_<sup>_s_</sup> is a matrix of modulation factors, which is produced by the attention graph. _P_ ( _vi_<sup>_l_)isabiasedvector,whichis</sup> from a learnable embedding bank corresponding to the centrality index produced by the neighboring graph. Note that _E_<sup>_s_</sup> is set in the first layer of the transformer and kept constant for the remaining layers, while _P_ ( _vi_<sup>_l_) is re-computed in</sup> every layer of the transformer. In the following subsections, we will elaborate on how to calculate _E_<sup>_s_</sup> and _P_ ( _vi_<sup>_l_)using</sup> two tailored graphs. 

### **Attention Graph** 

The key to diverse attention maps lies in attending to complementary information. Based on this understanding, we propose an Edge Weight Regression (EWR) network to construct edges of the attention graph while encoding the dissimilarity between patches into edge weights. 

Specifically, EWR estimates the semantic content value contained in each node and then determines the edges based on the degree of difference between the semantic values. For example, if the semantic content of nodes _vA_ and _vB_ have a large gap, a strong edge will be formed between _vA_ and _vB_ to encourage the model to explore the relationship between distinctive elements. On the other hand, if the node _vC_ has a similar information content to the node _vD_ , the model will create a weaker or no connection between _vC_ and _vD_ to reduce excessive attention in the subsequent attention module. We also extend the EWR to multiple heads to construct heterogeneous graphs with different edge connections to encoder different kinds of semantics, which is consistent with multi-head attention. For head _s_ , the weight and intensity of edge _Eij_<sup>_s∈Ea_between nodes</sup><sup>_vi_and</sup><sup>_vj_can be obtained by</sup> 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0004-09.png)


<!-- Start of picture text -->
Eij s =  |F E s ( v i 0)  −F E s ( v j 0) |. (3)<br><!-- End of picture text -->

_FE_<sup>_s_denotesahead-specificEWRmodule,consistingofa</sup> feed-forward network (FFN) followed by an activating layer. We use a sigmoid function to normalize the output within a range of values from 0 to 1. In particular, 0 prohibits an edge construction. We directly apply the edges to modulate the attention mechanism based on their weights and intensities, i.e., _E_ = _Ea_ . EWR is in an anti-similarity fashion, diversifying the attention by appropriately reducing the intensity between weakly connected nodes. In this way, the attention is guided to be diversified, which can effectively discover the 

missing context and residual details. In our model, the attention graph will be generated by EWR after the backbone and remain constant throughout subsequent transformer layers. 

We further introduce an Edge Regularization term to encourage the dissimilarity encoded by EWR within the same horizontal line to be as little as possible. The idea is motivated by the existence of the perspective geometry of pinhole cameras in crowd images, which usually generates perspective or scale variations only along the vertical axis (Shi et al. 2019). And within the same horizontal axis, these semantics remain consistent. Based on this observation, we propose a regularization to minimize the variance of the estimated semantic content value among nodes within the same horizontal axis. The regularization can be written as 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0004-13.png)


<!-- Start of picture text -->
Q  = � � ( FE ( vi 0)  − F h ) , (4)<br>h i<br>s.t. yi = h<br><!-- End of picture text -->

where _yi_ is the horizontal coordinate of each node and _F h_ is the mean semantic value of the _hth_ row. **The Rationality of the Edge Regularization.** 

Due to the imaging process of perspective geometry, crowd images often exhibit similar scales along the horizontal axis, resulting in similar density values in the predicted density map. As the vanilla transformer tends to produce attention maps highly similar to the predicted density map, as observed in the introduction, the attention map will also exhibit similar values along the horizontal axis, leading to excessive focus between different locations on the same horizontal axis. Overly homogeneous attention maps are detrimental to counting performance. Therefore, to diversify the attention maps generated, the proposed edge regularization penalty suppresses cases where similar attention values are produced along the same horizontal axis and breaks the downside of excessive attention. 

### **Feature-based Centrality Encoding** 

We then go on to modulate the node features by looking at the overall structure and discovering the role or importance of each node. To achieve this, we devise a Centrality Indices scheme and a feature-based neighboring graph, which explores the overall similarity of all nodes and modulate the node features by encoding the centrality representation _P_ into the node features. 

For each node _vi_ , we select its similarity-based top _q_ -NN, denoted as _N_ ( _vi_ ) where _q_ is the percentage. We then construct directed graph edges _Eij_<sup>_′∈Ec_as follows:</sup> 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0004-19.png)


<!-- Start of picture text -->
if  vj ∈N ( vi )<br>Eij ′ = �01 ,, otherwise . (5)<br><!-- End of picture text -->

Here we adopt the L2 norm Euclidean distance to calculate the similarity. Then, we gather all the neighbour sets of the entire graph as _N_ = _{N_ ( _v_ 1) _, N_ ( _v_ 2) _, ..., N_ ( _vN_ ) _}_ . To identify the centrality, we count the number of occurrences of each node in _N_ . Nodes with high occurrences (in-degree in the graph) represent central positions in the feature space and we consider the occurrence as the centrality index. Suppose that _{_ 0 _,_ 1 _, ..., m}_ are the set of centrality indices, where 

_m_ is the upper bound. All occurrences will be normalized to ensure that the maximum value does not exceed the bound. 

We then introduce a learnable bank consisting of a series of centrality embedding vectors, denoted as _{p_ 1 _, p_ 2 _, ..., pm}_ , _p ∈_ R<sup>_C_</sup> . Each node is encoded using the corresponding representation obtained through embedding matching. Specifically, we match the node _vj_<sup>_l_with its centrality index</sup><sup>_i_from</sup> the bank, denoted as _P_ ( _vj_<sup>_l_) =</sup><sup>_pi_, where</sup><sup>_i_corresponds to the</sup> occurrences of node _vj_<sup>_l_within</sup><sup>_N_. In this way, we modulate</sup> features by encoding with distinctive vectors to incorporate the feature structural information into representations. 

### **Further Processing** 

Based on the attention map, the features will be further processed by: 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0005-04.png)


<!-- Start of picture text -->
N<br>v ˜ i l =  LN ( v i l + Concat s � R s (ˆ vi l,  ˆ v j l )  ·  ( v j l W s v ) <br> j =1  Wo ) ,<br>(6)<br><!-- End of picture text -->

where _Wv_<sup>_s∈_</sup><sup>**R**</sup><sup>_C×_</sup><sup>_<u>C</u>_</sup> _S_ is the projection weight matrix and _R_<sup>_s_</sup> is the graph-modulated attention map obtained by Equation 1. The layer normalization (LN) function is used to balance the scales of the values. All information from _S_ graphs will be concatenated and finally integrated by the weight matrix _W_<sup>_o_</sup> _∈_ **R**<sup>_C×C_</sup> to update the node features. With an additional FFN (feedforward network) _K_ to fuse the features, the updated nodes can be obtained by: 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0005-06.png)


<!-- Start of picture text -->
V l +1 =  LN ( V ˜ l +  K ( V ˜ l )) . (7)<br><!-- End of picture text -->

To be general, we denote the initial nodes extracted by the backbone as _V_<sup>0</sup> , and each transformer layer updates the node features to _V_<sup>1</sup> _, ..., V_<sup>_L_</sup> , where _L_ is the number of layers. 

It is important to note that while the attention graph _Ea_ remains constant throughout the _L_ layers, the neighboring and similarity relationships will change in each layer after the update of features. This means that the feature-based neighboring graph is dynamic and the centrality indices in each layer will adjust to represent these changes. It allows the model more effectively and timely to capture the dynamic centrality feature positions of nodes. 

Finally, we transmit graph nodes _V_<sup>_L_</sup> into the density regression head to obtain the predicted density map. For counting supervision, we utilize the Instance Attention Loss (IAL) to mitigate the negative impact of annotation noise (Lin et al. 2022b). IAL dynamically focuses on the most important annotations and ignores supervisions with high uncertainty. Thus the final loss is expressed by 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0005-10.png)


<!-- Start of picture text -->
L  =  LIA  +  λQ, (8)<br><!-- End of picture text -->

where _λ_ is the weight of the regularization. 

## **Experimental Results** 

### **Datasets** 

We evaluate our crowd counting method and compare it with other state-of-the-art methods on four largest crowd counting benchmarks. They are widely used in recent papers and are described as follows. 

- ShanghaiTech A (Zhang et al. 2016) includes 482 images with 244,167 annotated points. 300 images are divided for the training set and the remaining 182 images are for the test set. The numbers of people vary from 33 to 3,139. 

- UCF-QNRF (Idrees et al. 2018) contains 1,535 crowded images with about 1.25 million annotated points. It has a wide range of people count and images with an average resolution of 2,013 _×_ 2,902. The training and test sets include 1,201 and 334 images, respectively. 

- NWPU-CROWD (Wang et al. 2020b) contains 5,109 images and 2.13 million annotated instances with point and box labels. 3,109 images are used in the training set; 500 images are in the validation set; and the remaining 1,500 images are in the test set. Images in NWPU-CROWD are in largely various density and illumination scenes. It is the largest dataset in which test labels are not released. 

- JHU-CROWD++ (Sindagi, Yasarla, and Patel 2020) has a more complex context with 4,372 images and 1.51 million annotated points. 2,272 images are chosen for the training set; 500 images are for the validation set; and the rest 1,600 images for the test set. The dataset contains diverse scenarios and is collected under different environmental conditions of weather and illumination. 

### **Implement Details** 

**Network Structure:** VGG-19 (Pretrained on ImageNet) (Simonyan and Zisserman 2014) is adopted as the backbone network to extract features which will be formulated into graphs. The Edge Weight Regression (EWR) adopts two 3 _×_ 3 convolution layers with a ReLU activation function in the middle and a sigmoid function at the end. The density regression head consists of an upsampling layer and three convolution layers with two ReLUs in middle. The kernel sizes of the first two layers are 3 _×_ 3 and that of the last is 1 _×_ 1. 

**Training Details:** We set the training batch size as 1 and crop images with a size of 512 _×_ 512. As some images in ShanghaiTech A contain smaller resolution, the crop size for this dataset changes to 256 _×_ 256. Random scaling of [0 _._ 75 _,_ 1 _._ 25] and horizontal flipping are also adopted to augment each training image. We use Adam algorithm (Kingma and Ba 2014) with a learning rate 10<sup>_−_5</sup> to optimize the parameters. We set the percentage of nearest neighbors _q_ as 30%, and the maximum in-degree bound _m_ as 18. The number of transformer layers _L_ is 2 and the loss weight _λ_ is 0 _._ 1. 

### **Comparison with state-of-the-art methods** 

We evaluate our model on the above four datasets and list recent state-of-the-arts methods for comparison. The quantitative results, measured by MAE (Mean Absolute Error), MSE (Mean Square Error) and NAE (Normalized Absolute Error), are listed in Tables 2 and 3. 

Our method achieves great counting accuracy on all four benchmark datasets. Generally, by comparing Gramformer against other state-of-the-art methods, Gramformer outperforms or at least is on par with these competitors on all 

|Dataset|Shangha|iTech A|UCF-|QNRF|JH|U++|
|---|---|---|---|---|---|---|
|Method|MAE|MSE|MAE|MSE|MAE|MSE|
|MCNN (Zhang et al. 2016) (CVPR 16)|110.2|173.2|277|426|188.9|483.4|
|CP-CNN (Sindagi and Patel 2017) (ICCV 17)|73.6|106.4|-|-|-|-|
|CSRNet (Li, Zhang, and Chen 2018) (CVPR 18)|68.2|115.0|-|-|85.9|309.2|
|SANet (Cao et al. 2018) (ECCV 18)|67.0|104.5|-|-|91.1|320.4|
|CA-Net (Liu, Salzmann, and Fua 2019) (CVPR 19)|61.3|100.0|107.0|183.0|100.1|314.0|
|CG-DRCN-CC (Sindagi, Yasarla, and Patel 2020) (PAMI 20)|60.2|94.0|95.5|164.3|71.0|278.6|
|DPN-IPSM (Ma et al. 2020) (ACMMM 20)|58.1|91.7|84.7|147.2|-|-|
|BL (Ma et al. 2019) (ICCV 19)|62.8|101.8|88.7|154.8|75.0|299.9|
|DM-Count (Wang et al. 2020a) (NIPS 20)|59.7|95.7|85.6|148.3|-|-|
|UOT (Ma et al. 2021) (AAAI 21)|58.1|95.9|83.3|142.3|60.5|252.7|
|GL (Wan, Liu, and Chan 2021) (CVPR 21)|61.3|95.4|84.3|147.5|59.9|259.5|
|S3 (Lin et al. 2021) (IJCAI 21)|57.0|96.0|80.6|139.8|59.4|244.0|
|P2PNet (Song et al. 2021) (ICCV 21)|**52.7**|**85.1**|85.3|154.5|-|-|
|ChfL (Shu et al. 2022) (CVPR 22)|57.5|94.3|80.3|137.6|57.0|235.7|
|STEERER (Han et al. 2023)|55.6|87.3|**76.7**|135.1|55.4|221.4|
|MAN (Lin et al. 2021) (CVPR 22)|56.8|90.3|77.3|131.5|53.4|**209.9**|
|CLTR (Liang, Xu, and Bai 2022) (ECCV 22)|56.9|95.2|85.8|141.3|59.5|240.6|
|Gramformer|54.7|87.1|**76.7**|**129.5**|**53.1**|228.1|



Table 2: Comparisons with the state of the arts on ShanghaiTech A, UCF-QNRF and JHU-Crowd++. The best performance is shown in **bold** and the second best is shown in underlined. Note that the results of STEERER are based on the VGG19, which shares the same backbone as our method. 

|Dataset<br>Method|MAE|Overall<br>MSE|NAE|Avg.|Scene Level (MAE)<br>_S_0 ∽_S_4|
|---|---|---|---|---|---|
|MCNN (Zhang et al. 2016)|232.5|714.6|1.063|1171.9|356.0 / 72.1 / 103.5 / 509.5 / 4818.2|
|SANet (Cao et al. 2018)|190.6|491.4|0.991|716.3|432.0 / 65.0 / 104.2 / 385.1 / 2595.4|
|CSRNet (Li, Zhang, and Chen 2018)|121.3|387.8|0.604|522.7|176.0 / 35.8 / 59.8 / 285.8 /2055.8|
|CAN (Liu, Salzmann, and Fua 2019)|106.3|386.5|0.295|612.2|82.6 / 14.7 / 46.6 / 269.7 / 2647.0|
|BL (Ma et al. 2019)|105.4|454.2|0.203|750.5|66.5 / 8.7 / 41.2 / 249.9 / 3386.4|
|SFCN+ (Wang et al. 2020b)|105.7|424.1|0.254|712.7|54.2 / 14.8 / 44.4 / 249.6 / 3200.5|
|UOT (Ma et al. 2021)|87.8|387.5|0.185|566.5|80.7 / 7.9 / 36.3 / 212.0 / 2495.4|
|DMCount (Wang et al. 2020a)|88.4|388.6|0.169|498.0|146.7 /7.6<br>/**31.2**/ 228.7 / 2075.8|
|GL (Wan, Liu, and Chan 2021)|79.3|346.1|0.180|508.5|92.4 / 8.2 / 35.4 /**179.2**/ 2228.3|
|S3 (Lin et al. 2021)|81.7|349.8|0.222|466.5|78.2 / 10.5 / 35.3 / 206.2 /2002.4|
|ChfL (Shu et al. 2022)|76.8|343.0|0.170|470.1|56.7 / 8.4 /32.1<br>/ 195.1 / 2058.0|
|MAN (Lin et al. 2022b)|76.5|323.0|0.170|464.6|43.3<br>/ 8.5 / 35.3 / 190.9 / 2044.9|
|Gramformer|**72.5**|**316.4**|**0.160**|**441.9**|**26.9**/**7.4**/ 33.4 /186.8<br>/**1955.2**|



Table 3: Comparisons on NWPU-CROWD, which is further divided into five refined subsets _S_ 0 ∽ _S_ 4 according to crowd size. 

datasets. Specifically, on dense datasets NWPU and UCFQNRF, our method achieves the best MAE and MSE. On JHU++, Gramformer performs best on one of the evaluation metrics. And on the sparse dataset, ShanghaiTech A, Gramformer ranks second and shows a competitive performance. 

Furthermore, we observe that Gramformer outperforms other approaches by large margins and is on par with the recent methods MAN and CLTR, which are built based on transformer network. We believe the characteristic of the attention module in the transformer works effectively on crowd counting task. And especially, it will help gain great accuracy improvements on dense datasets, i.e., UCF-QNRF, JHU++ and NWPU. Therefore, our graph-guided improvement in the application of attention to the counting task is an inspiring direction. We also present a visualization compar- 

ison in the appendix. 

### **Key Issues and Discussion** 

**Ablation Studies** We perform the ablation experiments on UCF-QNRF to study the effect of each proposed term in Gramformer and provide quantitative results in Table 4. 

We start with the baseline of VGG+IAL, which details can be referred to MAN (Lin et al. 2022b). We first test the contribution of graph-modulated attention by EWR. The performance from baseline is improved by 5.4 and 15.5, for MAE and MSE, respectively. Then, we incorporate the central indices scheme into our model, the counting accuracy in terms of MAE is further improved by 3.9 without EWR and 1.4 with EWR. And finally, we adopt Edge Regularization to insert the prior knowledge of perspective geometry 

|Components|MAE|MSE|
|---|---|---|
|Baseline (VGG+IAL)|84.7|150.9|
|B+EWR|79.3|135.4|
|B+Centrality Indices|79.8|138.1|
|B+EWR+CI|77.9|130.2|
|B+EWR+Edge Regularization|78.1|132.8|
|B+EWR+CI+ER|76.7|129.5|



Table 4: Ablation study on UCF-QNRF. After combining all proposed components, the model achieves its best accuracy. 

|_m_<br>MAE|MSE|
|---|---|
|36<br>80.2|140.1|
|24<br>78.4|136.9|
|18<br>**76.7**|**129.5**|
|12<br>80.2|138.7|



Table 5: The influence of the number of centrality embedding vectors. Experiments are conducted on UCF-QNRF. 

in crowd images. The model then achieves its best with 76 _._ 7 and 129 _._ 5 for MAE and MSE. 

**Graph-guided Attention and Graph Transformer** We study the effectiveness of the proposed graph-guided attention. We choose Graphormer (Ying et al. 2021), one of the most popular models among graph transformers, as our comparison model. We extract its attention module to replace our proposed graph-guided attention. Specifically, its edge connections are constructed according to the nearest neighbor similarities. The feature of each edge is obtained by concatenating the features of two endpoint nodes and smoothing with an MLP (Multilayer Perceptron). The feature of its edge is then encoded into a single value and added to the attention map, which is _R_ in Equation 1. More detailed information about the model can be found in the appendix. The results of this baseline on UCF-QNRF is 80.9 for MAE and 142.5 for MSE, with a worse of 4.2 for MAE and 13.0 for MSE respectively. The comparison shows the efficacy of building edges by diversifying the attention maps for more abundant information. 

**The Influence of Centrality Indices:** We hold experiments on UCF-QNRF to study the influence of the number of centrality embedding vectors. _m_ is the upper bound of in-degree ranking values, determining the number of distinguished embedding vectors. The results are shown in Table 5. When _m_ = 76 _._ 7, our model performs best. When _m_ is reduced or elevated, the accuracy drops accordingly. We posit that an ill-suited value of _m_ , resulting in either a limited number of encodings or an excessive set of embedding choices, has the potential to undermine the performance. 

**The Influence of The Percentage of Nearest Neighbors** _q_ **:** _q_ determines how many nodes are selected as neighbors of a node when calculating its in-degree value. A lower _q_ allows each node to select only the most similar ones, which reduces the number of nodes with high occurrences and corresponding centrality indices. And when _q_ grows larger, the neighbor selection process becomes more relaxed. At this 

|_q_|MAE|MSE|
|---|---|---|
|0.06|81.6|140.1|
|0.08|78.3|136.0|
|0.1|78.8|135.4|
|0.2|77.9|132.3|
|0.3|**76.7**|**129.5**|
|0.4|78.2|133.1|



Table 6: The influence of the nearest neighbor selection. When calculating the in-degree value, the decision of each node to connect to too many or too few ( _q_ ) neighbors will reduce the counting accuracy. 

point, nodes with high in-degree values will increase, influencing the learning ability of graph structure via embedding vectors. We hold experiments to study these influences. The results on UCF-QNRF are shown in Table 6. Gramformer achieves its best when _q_ = 0 _._ 3. And the accuracy drops when _q_ gradually increases or decreases. It justifies the importance of the nearest neighbor selection process in the updating of graph structure and subsequent count predictions. An appropriate number of selected neighbors will aid in improving the counting accuracy. 

We also study the combined influence of _m_ and _q_ . Nine models are trained with different settings: a cross-product of _m ∈{_ 12 _,_ 18 _,_ 24 _}_ and _q ∈{_ 0 _._ 2 _,_ 0 _._ 3 _,_ 0 _._ 4 _}_ , to show a clear comparison. Table 7 reports MAE of counting results on UCF-QNRF. The counting accuracy of the model is affected by different settings. And Gramformer performs best under the setting in the center with _m_ = 18 and _q_ = 0 _._ 3. 

|Centrality|Ne|arest Neighb|ors|
|---|---|---|---|
|Bank Size|0.2|0.3|0.4|
|12|78.8|80.2|81.5|
|18|77.9|**76.7**|78.2|
|24|81.4|78.4|80.6|



Table 7: Performances of Gramformer under different settings of centrality embedding and nearest neighbors on UCF-QNRF (measured as MAE). 

|Model|Model Size (M)|GFLOPs|Inference time|
|---|---|---|---|
|ViT-B|86.0|55.4|21.3|
|Bayesian|21.5|56.9|10.3|
|VGG19+Trans|29.9|58.0|10.8|
|MAN|30.9|58.2|11.3|
|**Gramformer**|29.0|60.9|12.6|



Table 8: Running Cost Evaluation. 

**Running Cost Evaluation:** In Table 8, we compare the model size, the floating point operations (FLOPs) computed on one 384 _×_ 384 input and the inference time for 100 images between Gramformer and other models including of ViT-B (Dosovitskiy et al. 2020), Bayesian (Ma et al. 2019), 

the combination of VGG19 and Transformer (Vaswani et al. 2017) and MAN (Lin et al. 2022b). All experiments are conducted with a single RTX 3080 GPU. Gramformer has a slight increase in FLOPs and inference time, for the computation of nearest neighbours in forward predictions. However, our model is smaller than VGG19+Trans and MAN, and significantly smaller than ViT-B. This means that the proposed components are lightweight. 

## **Conclusion** 

This paper aims to enhance the ability of transformers to modulate the attention mechanism and input node features respectively on the basis of two different types of graphs. We contribute to diversifying the attention map to attend to more complementary information by proposing a graph-guided attention modulation. We also encode the centrality or importance of nodes by designing a centrality indices scheme to adjust the input node features. The proposed Gramformer achieves high counting accuracy on popular crowd counting datasets. Improving the transformer network by graph modulation is an inspiring direction, and we will apply it to a wider range of vision tasks. 

## **Acknowledgements** 

This work is funded by the National Natural Science Foundation of China (62076195, 62206271, 62376070, 12226004 and 61721002), the Fundamental Research Funds for the Central Universities (AUGA5710011522), the Guangdong Basic and Applied Basic Research Foundation (2020B1515130004), and the Shenzhen Key Technical Projects under Grant (JSGG20220831105801004, CJGJZD2022051714160501, and JCYJ20220818101406014). 

## **References** 

Cao, X.; Wang, Z.; Zhao, Y.; and Su, F. 2018. Scale aggregation network for accurate and efficient crowd counting. In _ECCV_ . Carion, N.; Massa, F.; Synnaeve, G.; Usunier, N.; Kirillov, A.; and Zagoruyko, S. 2020. End-to-end object detection with transformers. In _ECCV_ . 

Chen, X.; Bin, Y.; Gao, C.; Sang, N.; and Tang, H. 2020. Relevant region prediction for crowd counting. _Neurocomputing_ . 

Chen, X.; Yan, B.; Zhu, J.; Wang, D.; Yang, X.; and Lu, H. 2021. Transformer tracking. In _CVPR_ . 

Dosovitskiy, A.; Beyer, L.; Kolesnikov, A.; Weissenborn, D.; Zhai, X.; Unterthiner, T.; Dehghani, M.; Minderer, M.; Heigold, G.; Gelly, S.; et al. 2020. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. In _ICLR_ . 

Dwivedi, V. P.; and Bresson, X. 2020. A generalization of transformer networks to graphs. _arXiv preprint_ . 

Dwivedi, V. P.; Luu, A. T.; Laurent, T.; Bengio, Y.; and Bresson, X. 2021. Graph Neural Networks with Learnable Structural and Positional Representations. In _ICLR_ . 

Han, K.; Wang, Y.; Guo, J.; Tang, Y.; and Wu, E. 2022. Vision GNN: An Image is Worth Graph of Nodes. In _NIPS_ . 

Han, T.; Bai, L.; Liu, L.; and Ouyang, W. 2023. Steerer: Resolving scale variations for counting and localization via selective inheritance learning. In _ICCV_ , 21848–21859. 

Idrees, H.; Saleemi, I.; Seibert, C.; and Shah, M. 2013. Multisource multi-scale counting in extremely dense crowd images. In _ICCV_ . 

Idrees, H.; Tayyab, M.; Athrey, K.; Zhang, D.; Al-Maadeed, S.; Rajpoot, N.; and Shah, M. 2018. Composition loss for counting, density map estimation and localization in dense crowds. In _ECCV_ . Kingma, D. P.; and Ba, J. L. 2014. ADAM: AMETHOD FOR STOCHASTIC OPTIMIZATION. _arXiv preprint_ . 

Kreuzer, D.; Beaini, D.; Hamilton, W.; L´etourneau, V.; and Tossou, P. 2021. Rethinking graph transformers with spectral attention. _NIPS_ . 

Li, Y.; Zhang, X.; and Chen, D. 2018. Csrnet: Dilated convolutional neural networks for understanding the highly congested scenes. In _CVPR_ . 

Liang, D.; Chen, X.; Xu, W.; Zhou, Y.; and Bai, X. 2022. Transcrowd: weakly-supervised crowd counting with transformers. _Science China Information Sciences_ . 

Liang, D.; Xu, W.; and Bai, X. 2022. An end-to-end transformer model for crowd localization. In _ECCV_ . 

Lin, H.; Hong, X.; Ma, Z.; Wei, X.; Qiu, Y.; Wang, Y.; and Gong, Y. 2021. Direct Measure Matching for Crowd Counting. In _IJCAI_ . LIN, H.; MA, Z.; HONG, X.; SHANGGUAN, Q.; and Deyu, M. 2024. Gramformer: Learning Crowd Counting via GraphModulated Transformer. In _AAAI_ . 

Lin, H.; Ma, Z.; Hong, X.; Wang, Y.; and Su, Z. 2022a. Semisupervised Crowd Counting via Density Agency. In _ACM MM_ . 

Lin, H.; Ma, Z.; Ji, R.; Wang, Y.; and Hong, X. 2022b. Boosting Crowd Counting via Multifaceted Attention. In _CVPR_ . 

Lin, T.-Y.; Goyal, P.; Girshick, R.; He, K.; and Doll´ar, P. 2017. Focal loss for dense object detection. In _ICCV_ . 

Liu, L.; Qiu, Z.; Li, G.; Liu, S.; Ouyang, W.; and Lin, L. 2019. Crowd counting with deep structured scale integration network. In _ICCV_ , 1774–1783. 

Liu, L.; Wang, H.; Li, G.; Ouyang, W.; and Lin, L. 2018. Crowd Counting using Deep Recurrent Spatial-Aware Network. In _IJCAI_ . Liu, W.; Salzmann, M.; and Fua, P. 2019. Context-aware crowd counting. In _CVPR_ . 

Liu, Y.; Liu, L.; Wang, P.; Zhang, P.; and Lei, Y. 2020. Semisupervised crowd counting via self-training on surrogate tasks. In _ECCV_ . 

Liu, Z.; Mao, H.; Wu, C.-Y.; Feichtenhofer, C.; Darrell, T.; and Xie, S. 2022. A convnet for the 2020s. In _CVPR_ . 

Luo, A.; Yang, F.; Li, X.; Nie, D.; Jiao, Z.; Zhou, S.; and Cheng, H. 2020. Hybrid graph neural networks for crowd counting. In _AAAI_ . Ma, Z.; Wei, X.; Hong, X.; and Gong, Y. 2019. Bayesian loss for crowd count estimation with point supervision. In _ICCV_ . 

Ma, Z.; Wei, X.; Hong, X.; and Gong, Y. 2020. Learning scales from points: A scale-aware probabilistic model for crowd counting. In _ACMMM_ . 

Ma, Z.; Wei, X.; Hong, X.; Lin, H.; Qiu, Y.; and Gong, Y. 2021. Learning to count via unbalanced optimal transport. In _AAAI_ . Mialon, G.; Chen, D.; Selosse, M.; and Mairal, J. 2021. Graphit: Encoding graph structure in transformers. _arXiv preprint_ . 

Radford, A.; Kim, J. W.; Hallacy, C.; Ramesh, A.; Goh, G.; Agarwal, S.; Sastry, G.; Askell, A.; Mishkin, P.; Clark, J.; et al. 2021. Learning transferable visual models from natural language supervision. In _ICML_ . PMLR. 

Ramp´aˇsek, L.; Galkin, M.; Dwivedi, V. P.; Luu, A. T.; Wolf, G.; and Beaini, D. 2022. Recipe for a general, powerful, scalable graph transformer. _arXiv preprint_ . 

Redmon, J.; Divvala, S.; Girshick, R.; and Farhadi, A. 2016. You only look once: Unified, real-time object detection. In _CVPR_ . Ren, S.; He, K.; Girshick, R.; and Sun, J. 2015. Faster r-cnn: Towards real-time object detection with region proposal networks. _NIPS_ . 

Shi, M.; Yang, Z.; Xu, C.; and Chen, Q. 2019. Revisiting perspective information for efficient crowd counting. In _CVPR_ . Shu, W.; Wan, J.; Tan, K. C.; Kwong, S.; and Chan, A. B. 2022. Crowd counting in the frequency domain. In _CVPR_ . 

Simonyan, K.; and Zisserman, A. 2014. Very deep convolutional networks for large-scale image recognition. _arXiv preprint_ . Sindagi, V.; Yasarla, R.; and Patel, V. M. 2020. Jhu-crowd++: Large-scale crowd counting dataset and a benchmark method. _PAMI_ . 

Zhai, Q.; Yang, F.; Li, X.; Xie, G.-S.; Cheng, H.; and Liu, Z. 2022. Co-Communication Graph Convolutional Network for Multi-View Crowd Counting. _IEEE Transactions on Multimedia_ . 

Zhang, Y.; Zhou, D.; Chen, S.; Gao, S.; and Ma, Y. 2016. Singleimage crowd counting via multi-column convolutional neural network. In _CVPR_ . 

Zhao, M.; Zhang, J.; Zhang, C.; and Zhang, W. 2019. Leveraging heterogeneous auxiliary tasks to assist crowd counting. In _CVPR_ . Zheng, S.; Lu, J.; Zhao, H.; Zhu, X.; Luo, Z.; Wang, Y.; Fu, Y.; Feng, J.; Xiang, T.; Torr, P. H.; et al. 2021. Rethinking semantic segmentation from a sequence-to-sequence perspective with transformers. In _CVPR_ . 

Sindagi, V. A.; and Patel, V. M. 2017. Generating high-quality crowd density maps using contextual pyramid cnns. In _ICCV_ . 

Song, Q.; Wang, C.; Jiang, Z.; Wang, Y.; Tai, Y.; Wang, C.; Li, J.; Huang, F.; and Wu, Y. 2021. Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework. In _ICCV_ . 

Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A. N.; Kaiser, Ł.; and Polosukhin, I. 2017. Attention is all you need. In _Advances in neural information processing systems_ . 

Wan, J.; Liu, Z.; and Chan, A. B. 2021. A Generalized Loss Function for Crowd Counting and Localization. In _CVPR_ . 

Wang, B.; Liu, H.; Samaras, D.; and Nguyen, M. H. 2020a. Distribution Matching for Crowd Counting. _NIPS_ . 

Wang, F.; Mei, J.; and Yuille, A. 2023. SCLIP: Rethinking SelfAttention for Dense Vision-Language Inference. _arXiv preprint_ . Wang, Q.; Gao, J.; Lin, W.; and Li, X. 2020b. NWPU-crowd: A large-scale benchmark for crowd counting and localization. _PAMI_ . Wu, B.; and Nevatia, R. 2005. Detection of multiple, partially occluded humans in a single image by bayesian combination of edgelet part detectors. In _ICCV_ . 

Wu, Z.; Jain, P.; Wright, M.; Mirhoseini, A.; Gonzalez, J. E.; and Stoica, I. 2021. Representing long-range context for graph neural networks with global attention. _NIPS_ . 

Wu, Z.; Zhang, X.; Tian, G.; Wang, Y.; and Huang, Q. 2022. Spatial-Temporal Graph Network for Video Crowd Counting. _IEEE Transactions on Circuits and Systems for Video Technology_ . 

Yan, Z.; Yuan, Y.; Zuo, W.; Tan, X.; Wang, Y.; Wen, S.; and Ding, E. 2019. Perspective-guided convolution networks for crowd counting. In _ICCV_ . 

Yang, Y.; Li, G.; Du, D.; Huang, Q.; and Sebe, N. 2020a. Embedding perspective analysis into multi-column convolutional neural network for crowd counting. _IEEE Transactions on Image Processing_ . 

Yang, Y.; Li, G.; Wu, Z.; Su, L.; Huang, Q.; and Sebe, N. 2020b. Reverse perspective network for perspective-aware object counting. In _CVPR_ . 

Yang, Y.; Li, G.; Wu, Z.; Su, L.; Huang, Q.; and Sebe, N. 2020c. Weakly-supervised crowd counting learns from sorting rather than locations. In _ECCV_ . 

Ying, C.; Cai, T.; Luo, S.; Zheng, S.; Ke, G.; He, D.; Shen, Y.; and Liu, T.-Y. 2021. Do transformers really perform badly for graph representation? _NIPS_ . 

Zeng, L.; Xu, X.; Cai, B.; Qiu, S.; and Zhang, T. 2017. Multi-scale convolutional neural networks for crowd counting. In _ICIP_ . 

## **Appendix** 

### **Detailed Structure of Graph Transformer Baseline** 

To demonstrate the importance of the proposed graphmodulated attention, we compare our Gramformer with the baseline structure constructed on the graph transformer (Graphormer (Ying et al. 2021)). Here we introduce the detailed structure of Graphormer for clearer analysis. A depiction is shown in Figure 3. Specifically, each node denotes a patch in the crowd image, and the edge connections are constructed according to the nearest neighbor similarities. For each node, it selects a certain number of nearest neighbors to connect a directed edge based on the feature similarities. Then the feature of each edge is obtained by concatenating the features of two endpoint nodes and smoothing with an MLP. In the graph transformer baseline, the edges will be encoded into weight values and added to the attention map. In particular, Given the top nearest neighbor set of each node as _N_ ( _vi_ ), the weight of each edge can be expressed by: 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0010-03.png)


<!-- Start of picture text -->
Y ([ vi, vj ]) , if  vj ∈N ( vi )<br>e ˜ ij = (9)<br>0 , otherwise ,<br><!-- End of picture text -->

where _Y_ is an MLP module to predict the weight for each edge and [ _·, ·_ ] denotes a concatenation of features. 

Then the attention is obtained by adding the weight onto the dot-product matrix before the softmax operation. The attention of the graph transformer baseline is defined as 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0010-06.png)


<!-- Start of picture text -->
i WQ )(ˆ v j l WK )T<br>R ˜( vi l, v j l ) =  S ((ˆ vl + ˜ eij ) . (10)<br>√ C<br><!-- End of picture text -->

For a fair comparison, we still use the centrality encoding to obtain the modulated input node feature _v_<sup>_l_</sup> . Overall, our model has two significant differences from the baseline model. First, our edges are not constructed by relying on the nearest neighbour relationship, but are learned and generated by a regression network based on the perspective of diversifying attention among similar nodes. Second, our edge relations are applied in the attention as 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0010-08.png)


<!-- Start of picture text -->
i WQ )(ˆ v j l WK )T<br>R ( vi l, v j l ) =  eij · S ((ˆ vl . (11)<br>√ C<br><!-- End of picture text -->

Compared to Equation 10, the edge weights are directly applied after the softmax, and clearly reduce attention between nodes with similar characteristics, which have explicit implications. 

The results of this baseline on UCF-QNRF is 80.9 for MAE and 142.5 for MSE, with a worse of 4.2 for MAE and 13.0 for MSE respectively. The comparison result shows the effectiveness of building edges based on diversifying the attention maps to complementary information. 

### **The Visualizations of the Selected Nearest Neighbors in Neighboring Graph** 

In Figure 4, we present a visualization of the selected nearest neighbors for nodes in the neighboring graph. We sample five nearest neighbors for clarity. The red box represents the target node, while the other yellow boxes represent the nodes whose features are most similar to the target feature. The 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0010-13.png)


<!-- Start of picture text -->
Neighboring Relations<br>U1<br>U3<br>U2 Linear<br>04 Concat<br>Matmul<br>Softmax<br>Edge<br>MLP<br>Scale<br>02U3U4U5<br>Matmul<br>Q-Linear K-Linear V-Linear<br>Centrality Embedding<br>42121<br>ModulatedFeature<br>Node Feature<br><!-- End of picture text -->

Figure 3: Th overall structure of graph transformer baseline. The edge is constructed according to the nearest neighbor similarities and the weight, which is obtained by encoding the features of two endpoint nodes, will be added to the attention before softmax. 

first row represents the neighboring relations of the features in the initial state before the transformer, while the second row represents the neighboring relations of the features after the transformer update. 

As can be seen, in the initial state, the neighboring nodes of the target are concentrated in its vicinity and belong to the same head. After the transformer update, the similarity of other heads with similar profiles is improved and the neighbors start to scatter to other nodes with similar profiles. It proves that our model can effectively increase the feature similarity between nodes with similar profile and semantics. 

### **The influence of regularization weight** _λ_ 

We hold experiments to study the influence of the regularization weight _λ_ , which controls the supervision intensity that encourages the dissimilarity encoded by EWR within the same horizontal line to be as little as possible. The results are shown in Table 9. All experiments are held on UCF-QNRF. It is noted that an inappropriate _λ_ , i.e. 1, had a significant detrimental effect on the model’s performance, even worse than not applying the regularization. 

|_λ_|0|0.001|0.01|0.1|
|---|---|---|---|---|
|MAE|77.9|77.2|76.8|76.7|



Table 9: The influence of the regularization weight. An appropriate _λ_ during [0 _._ 001 _,_ 0 _._ 1] leads to error reduction. 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0011-00.png)


<!-- Start of picture text -->
(a)<br>b<br>(b)<br>(c)<br><!-- End of picture text -->

||S+D(Ours)|S+S|D+D|D+S|
|---|---|---|---|---|
|MAE|76.7|78.1|78.9|80.1|
|MSE|129.5|131.7|136.2|140.5|



Table 10: The influence of static attention graph and dynamic centrality encoding. Unreasonable alternatives will result in a decrease in model’s accuracy. 

tice distinct differences. In the first example (column), the vanilla transformer predicts blurred densities in crowd with smaller scales. In contrast, our model excels in predicting smaller crowd, resulting in remarkably clearer density location for each individual. In the subsequent two examples, our model also demonstrates its ability to accurately predict foreground densities, effectively avoiding false alarms that were evident in the background predictions generated by the vanilla transformer. 

Figure 4: Visualizations of the selected nearest neighbors for nodes in the neighboring graph. The red box represents the target node, while the other yellow boxes represent the nodes whose features are most similar to the target feature. The first row represents the neighboring relations in the initial state, while the second row represents the neighboring relations after the transformer update. 

### **The influence of static attention graph and dynamic centrality encoding** 

We hold experiments to study the influence of the static attention graph _E_<sup>_s_</sup> and dynamic centrality encoding _P_ ( _vi_<sup>_l_).</sup> The setup is rooted in the module characteristics. We diversify the attention maps by encouraging them to monitor dissimilar features/regions for each transformer layer. A dynamic attention graph can lead to extra differences in regions that were originally similar after updating, and their attention weights are untimely increased after regenerating the graph. This is a conflict with our intent and reduces the efficiency of diversity. On the other hand, the feature-based neighboring graph aims to encode the centrality information of each feature, which changes as the features are updated. Re-encoding the information at every layer enables the model to gain a deeper understanding of the similaritybased positional knowledge for these features. We hold the experiments and the results are shown in Table 10, where ‘S’ and ‘D’ denote static _E_<sup>_s_</sup> and dynamic _P_ ( _vi_<sup>_l_) respectively.</sup> 

### **The Visualizations of Predicted Crowd Density** 

We visualize the predicted density maps of proposed Gramformer in Figure 5 and make comparisons with those predicted by the vanilla transformer. Upon observation, we no- 


![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-00.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-01.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-02.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-03.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-04.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-05.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-06.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-07.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-08.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-09.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-10.png)



![](markdown/04_sota_and_point_architectures/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer/images/Lin_2024_Gramformer_Learning_Crowd_Counting_Graph_Modulated_Transformer.pdf-0012-11.png)


Figure 5: Visualizations on UCF-QNRF. The second row contains density maps predicted by the vanilla transformer while the third row contains density maps predicted by our proposed Gramformer. The vanilla transformer predicts blurred densities (the first example) in the crowd with smaller scales, while our method still generates clear density points. For the last two examples, our model avoids false alarms in the background predictions. 

