# CLIP-EBC: CLIP Can Count Accurately through Enhanced Blockwise Classification 

Yiming Ma Victor Sanchez Tanaya Guha Department of Computer Science Department of Computer Science School of Computing Science University of Warwick University of Warwick University of Glasgow Coventry, United Kingdom Coventry, United Kingdom Glasgow, United Kingdom yiming.ma.1@warwick.ac.uk V.F.Sanchez-Silva@warwick.ac.uk Tanaya.Guha@glasgow.ac.uk 

**_Abstract_ —We propose CLIP-EBC, the** **_first fully CLIP-based model designed for accurate crowd density estimation_ . Existing classification-based crowd counting frameworks face challenges when directly applied with CLIP. For instance, these methods quantize count values into bordering real-valued bins, which are inconsistent with CLIP’s pretraining corpus. Besides, this quantization strategy also introduces label ambiguity near shared bin borders. To address these issues, we propose the Enhanced Blockwise Classification (EBC) framework, which utilizes integervalued bins and additionally incorporates a density-map-based loss to further improve count accuracy. Building on this backbone-agnostic framework, CLIP-EBC fully leverages CLIP’s recognition capabilities for crowd counting. Experiments show that EBC improves classification-based methods by up to 44.5% in mean absolute error (MAE) on the UCF-QNRF dataset. Furthermore, CLIP-EBC achieves state-of-the-art performance on the NWPU-Crowd test set, with an MAE of 58.2, surpassing the previous best method by 8.6%. Our code is available at https://github.com/Yiming-M/CLIP-EBC.** 

**_Index Terms_ —crowd counting, crowd density estimation, CLIP** 

## I. INTRODUCTION 

The vision-language model CLIP [1] is pre-trained on millions of image-text pairs using contrastive learning, enabling it to align visual and textual modalities effectively. This capability has allowed CLIP to excel in pattern recognition, setting new benchmarks in downstream tasks such as zero-shot image classification [1], and semantic segmentation [2]. Despite its strong performance in these recognition-based tasks, its potential for regression tasks, which require predicting continuous values, remains largely unexplored. This limitation arises primarily from its contrastive learning objective, which is inherently designed for discrete decision-making tasks, such as classification or retrieval, where the goal is to match or rank embeddings. However, regression tasks require predicting continuous values, which is not the focus of contrastive learning. 

In this work, we aim to address this gap by investigating whether CLIP can effectively perform regression tasks, with a specific focus on crowd counting. Crowd counting is a particularly demanding task due to the inherent challenges, such as high-density crowds, occlusions, and scale variations. Thus, it provides a robust testbed to evaluate CLIP’s applicability to regression problems. Crowd counting is typically formulated as a blockwise density map regression task [5]–[7]. Therefore, 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0001-08.png)


<!-- Start of picture text -->
CrowdCLIP CLIP<br>Image<br>Image Encoder<br>>Count<br>Text<br>"[prompt] People" Encoder<br>{20, 55, 90, ...}<br>CLIP-Count CLIP Interaction Decoder<br>Image<br>Image Encoder Other<br>Text Modules →Density<br>"People" Encoder<br>CLIP-EBC CLIP<br>(Ours) Image<br>Image Encoder<br>→Density<br>Text<br>"[prompt] People" Encoder<br>{0, 1, 2,...}<br><!-- End of picture text -->

Fig. 1: Comparison of our model CLIP-EBC and other CLIPbased crowd counting methods. **Top:** CrowdCLIP [3] predicts total counts from global image features. Due to the incapability to capture spatial details, it suffers from reduced accuracy. **Middle:** CLIP-Count [4] employs extra modules to generate density maps, improving accuracy at the cost of increased complexity. **Bottom:** CLIP-EBC is the first fully CLIP-based density-map approach, achieving high accuracy without additional modules. 

an intuitive approach to adapt CLIP for crowd counting is through classification frameworks, where blockwise count values are quantized into discrete bins. However, directly applying CLIP in existing classification frameworks [8], [9] presents significant challenges. 

For instance, existing classification methods employ Gaussian smoothing to reduce the sparsity of the ground-truth density maps, transforming the initially discrete count value spaces N into a continuous space R+. This requires dividing the space into consecutive real-valued intervals to construct classification bins. While such bins can cover R+, they are poorly suited for constructing CLIP-compatible text prompts, since CLIP’s text encoder is pre-trained on natural language corpora, where descriptions are typically human-readable and discrete (e.g., “there are 3 people”). Prompts involving real values (e.g., “there are 3.14 people”) lack semantic clarity and may result in noisy text embeddings and degraded per- 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0002-00.png)


<!-- Start of picture text -->
→EBC→CLIP-EBC ImageFeature Map TextFeatures CLIP-EBC<br>Loss CLIP CLIP E1: Integer-<br>Dot Product EncoderImage EncoderText TemplatePrompt {0}H{1}.[m,00) Valued BinsE2: Noise<br>Softmax Reduction<br>Fimg : d × h × w Ftxt:dxn<br>Input Image Instance Probability Map DensityMap<br>AbstractModel<br>(CLIP-EBC,CSRNet,VGG19,ResNet101,..)<br>nx<br>X:3×H×W Supervision<br>E3: LDACE<br><!-- End of picture text -->

Fig. 2: Overview of the EBC framework and the CLIP-EBC model. The EBC framework introduces an integer-based quantization strategy and noise reduction to partition count values into _n_ predefined bins (e.g., _{_ 0 _}, {_ 1 _}, · · · ,_ [ _m, ∞_ )). Given an input image, the crowd counting model implemented under EBC generates a blockwise probability map. The density map is obtained by averaging the bin midpoints weighted by the probability map. Finally, the predicted probability map and the density map are fed into the proposed _L_ DACE loss (Eq. (6)), which is used to fine-tune the model. CLIP-EBC, an instance of EBC, leverages the predefined bins and the prompt template to construct _n_ text prompts (e.g., “There is 0 person”). The frozen CLIP [1] text encoder extracts text embeddings, while the fine-tuned CLIP image encoder generates image feature maps. For the image feature vector at each spatial location, we calculate its cosine similarity with the text embedding for each bin and then apply softmax to obtain the probability map. Subsequent steps align with the EBC framework to generate the final outputs. 

formance. Besides, the use of adjacent bins introduces label ambiguity, particularly for samples near shared boundaries. For example, the bins [0, 0.05) and [0.05, 0.1) in [8] create uncertainty for a block with a count of 0.05, as it is unclear which bin it should belong to. Such ambiguity weakens the reliability of predictions. Another limitation of current classification-based methods is their sole focus on optimizing the classification accuracy. This can lead to suboptimal performance on regression metrics, such as Mean Absolute Error (MAE) or Root Mean Squared Error (RMSE), which are critical for counting tasks. 

To address these challenges, we propose the **E** nhanced **B** lockwise **C** lassification ( **EBC** ) framework, specifically designed to overcome the limitations of current classificationbased methods. Our EBC framework is model-agnostic: existing regression-based methods can be implemented using EBC with minimal modifications to achieve substantial performance improvements. Building on this framework, we introduce CLIP-EBC, which fully leverages the original structure of CLIP for crowd counting. Unlike other CLIP-based methods [3], [4] (see Fig. 1), CLIP-EBC is the first model to fully utilize CLIP for density-map-based crowd counting. While CrowdCLIP [3] also relies solely on CLIP, it predicts total counts instead of density maps, limiting its ability to capture fine-grained spatial details for accurate predictions. 

Experiments across four benchmark datasets demonstrate the significant advantages of our EBC framework. For instance, EBC reduces Mean Absolute Error (MAE) by up to 44.5% on the UCF-QNRF dataset [10] compared to the standard blockwise classification method [8]. Furthermore, CLIP-EBC surpasses state-of-the-art crowd counting methods, achieving an MAE of 58.2 and a Root Mean Square Error 

(RMSE) of 268.5 on the NWPU-Crowd test split [11]. These results demonstrate that CLIP, with the support of the EBC framework, can accurately estimate crowd density distributions. To summarize, our contributions are as follows: 

- We propose the novel **E** nhanced **B** lockwise **C** lassification ( **EBC** ) framework that substantially improves over the classification-based methods by addressing issues related to Gaussian smoothing and loss functions. 

- Building upon EBC, we present _the first fully CLIPbased crowd counting model_ **CLIP-EBC** that is capable of accurately estimating crowd densities. 

- We conduct extensive experiments across multiple datasets to showcase the effectiveness of EBC in enhancing existing methods and the competence of CLIP-EBC as a state-of-the-art crowd-counting method. 

## II. RELATED WORK 

**Classification-Based Crowd Counting Methods.** These models aim to address the long-tail distribution of count values, where large counts are underrepresented, hindering the performance of regression-based models. These methods partition the range [0 _, ∞_ ) into consecutive non-overlapping intervals to increase the sample size per class. For instance, Xiong _et al._ [9] proposed DCNet, which predicts counts at multiple levels using a shared set of bins. However, this approach fails to account for the lower likelihood of large counts at lower levels, exacerbating class imbalance. Liu _et al._ [8] addressed this by introducing blockwise classification, where models output probability maps. However, these methods rely on Gaussian smoothing, which introduces label noise and boundary ambiguities, leading to reduced accuracy. Also, 

2 

optimizing for classification accuracy alone cannot guarantee optimal performance under regression metrics such as MAE. **CLIP in Crowd Counting.** CLIP [1] has demonstrated exceptional performance in recognition-related tasks, such as zero-shot image classification [1], and semantic segmentation [2], but there are only few studies in regression-related tasks, particularly crowd counting. Liang _et al._ [3] proposed CrowdCLIP, an unsupervised (or weakly-supervised) fully CLIP-based model, which operates on global image features extracted by CLIP’s image encoder. This global representation lacks spatial granularity and cannot capture the fine details or density variations across different parts of the image. Jiang _et al._ [4] extended CLIP for text-guided zero-shot object counting, incorporating additional modules such as multimodal interaction layers and decoders to generate density maps. In contrast, we propose CLIP-EBC, the first crowd counting framework fully based on CLIP, designed to estimate crowd density maps without relying on external modules. Fig. 1 presents the comparison with these methods . 

## III. METHODS 

Our **E** nhanced **B** lockwise **C** lassification ( **EBC** ) framework improves the Standard Blockwise Classification (SBC) [8] from three key aspects: the quantization strategy, noise control, and loss formulation. In this section, we first briefly recapitulate SBC, and then provide a detailed explanation of our enhancements. Finally, we demonstrate how to leverage our model-agnostic EBC framework with CLIP for density map estimation, introducing our model **CLIP-EBC** . Fig. 2 illustrates the overview of EBC and CLIP-EBC. 

## _A. Enhanced Blockwise Classification_ 

_1) Recap: Standard Blockwise Classification (SBC):_ Similar to many regression-based methods [5]–[8], SBC also employs blockwise prediction. Formally, given an input image **_X_** _∈_ R+<sup>3</sup><sup>_×H×W_</sup> , with 3 channels, height _H_ and width _W_ , SBC outputs a probability map 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0003-05.png)


<!-- Start of picture text -->
P ∗ ∈ R ( + n, H//r, W//r ) , (1)<br><!-- End of picture text -->

where _//_ represents the floor division operator and the integer _r_ is a model-related reduction factor. At each spatial location ( _i, j_ ), the _n_ -dimensional vector **_P_**<sup>_∗_</sup> : _, i, j_<sup>represents the predicted</sup> probability distribution of the count value in the block ( _r_ ( _i −_ 1) : _ri, r_ ( _j −_ 1) : _rj_ ) of the image over the _n_ predefined bins _{Bi | i_ = 1 _, · · · , n}_ . These bins satisfy 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0003-07.png)


<!-- Start of picture text -->
∀p̸  =  q, Bp ∩Bq =  ∅ and S ⊆∪ n i =1 Bi,<br><!-- End of picture text -->

where _S_ denotes the set of all possible count values. The predicted density map **_Y_**<sup>_∗_</sup> can be generated by taking the expectation or the mode over the bins. In the former case, **_Y_**<sup>_∗_</sup> is calculated by 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0003-09.png)


<!-- Start of picture text -->
n<br>Y ∗ i,j = M P ∗ k,i,j · bk, (2)<br>k =1<br><!-- End of picture text -->

where _bk_ is the average count value in the bin _Bk_ . 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0003-11.png)



![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0003-12.png)


(a) Region with noisy labels (b) Zoomed-in view of the region 

Fig. 3: An example from ShanghaiTech A dataset [12] illustrating an extremely dense area with erroneous annotations. The 8 _×_ 8 magenta box in Fig. 3a highlights a congested region with an labeled count of 9 individuals. However, the zoomedin view in Fig. 3b reveals that no discernible human figures can be identified within the marked box, evidencing label noise in highly dense regions. 

In SBC, Gaussian smoothing is used for preprocessing the ground truth density maps to reduce sparsity, transforming _S_ from an initially discrete space N into a continuous space R+. Consequently, a sequence of bordering real-valued intervals is employed as bins to cover _S ⊆_ R+. This quantization strategy leads to inconsistency with CLIP’s pre-training corpus and makes samples with count values near the interval borders difficult to classify. For instance, it is challenging for models to determine whether to classify a block with a count value of 0.05 into _B_ 1 = [0 _,_ 0 _._ 05) or _B_ 2 = [0 _._ 05 _,_ 0 _._ 1). Moreover, because the spatial size of each person is not provided, Gaussian smoothing introduces noise into the ground-truth density maps, negatively impacting the model’s generalizability [6]. 

_2) Enhancement 1: Integer-Valued Bins:_ To avoid the issues caused by Gaussian smoothing, we propose to bypass this technique in preprocessing and preserve the discreteness of the original count space _S ⊆_ N. Correspondingly, we introduce three integer-valued binning strategies: _fine_ , _dynamic_ , and _coarse_ . At the fine level, each bin _Bk_ contains only one integer, which also serves as the average count value _bk_ . Thus, this policy provides bins with unbiased average count values. For coarse-level bins, each bin comprises two integers to increase the sample size, excluding 0, which forms a bin by itself. This approach mitigates the long-tail distribution problem but also introduces biases in the average count values. Let us take the bin _{_ 1 _,_ 2 _}_ and its average count value 1.5 as an example: when the ground-truth count value is 1 and the predicted probability score over this bin is 1 _._ 0, the predicted count value is thus 1 _._ 5 _×_ 1 _._ 0 = 1 _._ 5, a bias of 0.5 from the ground truth. The dynamic binning policy is a middle ground between the fine and coarse policies. It assigns small count values to individual bins, while every two large count values are merged into a single bin. This strategy balances between lowering the biases and increasing the sample sizes. 

_3) Enhancement 2: Noise Reduction:_ Another challenge often overlooked by existing approaches is the presence of 

3 

|**Integer-Valued Bins**<br>**(E1)**|**Noise Reduction**<br>**(E2)**|**Combined Loss**<br>**(E3)**|**MAE** _↓_|
|---|---|---|---|
|✗|✗|✗|140.6|
|✓|✗|✗|88.3|
|✓|✓|✗|85.8|
|✓|✓|✓(_λ_= 0_._01)|83.9|
|✓|✓|✓(_λ_= 0_._10)|83.4|
|✓|✓|✓(_λ_= 1_._00)|**77.9**|
|✓|✓|✓(_λ_= 2_._00)|82.3|



TABLE I: Influence of each enhancement in our **EBC** framework evaluated on UCF-QNRF [10]. When no enhancement is utilized, the model deteriorates into SBC [8]. The reduced mean absolute errors demonstrate the effectiveness of our enhancement strategies and the superiority of EBC. 

erroneous and noisy annotations within highly dense crowd areas, as illustrated in Fig. 3. This issue can stem from two primary factors: 1) low-resolution images, where annotators struggle to precisely determine the head counts in congested areas; and 2) datasets with images resized to significantly smaller resolutions after labeling to optimize storage and training time. For instance, consider an HD image annotated with 1000 people, but subsequently resized to 64 _×_ 64 pixels. In such a scenario, each individual occupies an average of only 4 pixels––insufficient to distinctly represent a human figure. To address this problem, we propose a noise reduction strategy by merging all count values equal to or greater than a preset threshold _m_ into a single large bin. This approach is integrated into our three binning strategies as follows: 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0004-03.png)


<!-- Start of picture text -->
Fine:  { 0 }, { 1 }, · · · ,  [ m, ∞ ) (3)<br><!-- End of picture text -->


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0004-04.png)


<!-- Start of picture text -->
Coarse:  { 0 }, { 1 ,  2 }, · · · ,  [ m, ∞ ) (4)<br><!-- End of picture text -->


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0004-05.png)


<!-- Start of picture text -->
Dynamic:  { 0 }, · · · , {n}, {n  + 1 , n  + 2 }, · · · ,  [ m, ∞ ) (5)<br><!-- End of picture text -->

An additional advantage of this strategy is that it increases the sample size of large count values by merging them into one bin, thereby alleviating the long-tail distribution issue. 

_4) Enhancement 3: Combined Loss.:_ Previous blockwise classification methods [8], [9] primarily focus on minimizing the cross-entropy loss between the predicted probability map **_P_**<sup>_∗_</sup> and the ground truth **_P_** but often overlook the mismatch in count values. Since two different probability distributions can yield the same classification error while having different expectations (or modes) for the predicted count values, models trained with such loss functions may not guarantee accurate count estimates. To address this limitation, we propose the **D** istance- **A** ware- **C** ross- **E** ntropy ( **DACE** ) loss: 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0004-08.png)


<!-- Start of picture text -->
L DACE = L class( P ∗ , P  ) +  λL count( Y ∗ , Y  )<br>H//r W//r n<br>=  − � � � 1 ( P  k,i,j = 1) log  P ∗ k,i,j<br>i =1 j =1 k =1<br>+  λL count( Y ∗ , Y  ) , (6)<br><!-- End of picture text -->

where **1** is the indicator function, **_P_** is the one-hot encoded ground-truth probability map, **_P_**<sup>_∗_</sup> is the predicted probability map, **_Y_** is the ground-truth density map, **_Y_**<sup>_∗_</sup> is the predicted 

|**Backbone**|**Type**|**MAE**<br>**(Orig.)**|**MAE**<br>**(EBC)**|**Improvement**|
|---|---|---|---|---|
|VGG16|C|140.6|77.9|**44.5%**|
|ResNet101|C|127.3|79.7|37.3%|
|MobileNetV2|C|135.9|83.2|38.7%|
|DenseNet201|C|118.1|82.9|29.8%|
|CSRNet|R|119.2|79.3|33.4%|
|DMCount|R|**85.6**|**77.2**|9.8%|



TABLE II: Our EBC framework can improve both classification-based and regression-based methods. We reimplement both SBC models [8] and two regression-based methods (CSRNet [5] and DMCount [6]) using our EBC framework on the UCF-QNRF dataset. Regardless of the choice of the backbone, our EBC always improves the performance. 

density map, and _λ_ is a weighting factor balancing _L_ class and _L_ count. Since the ground-truth density maps are not smoothed, we use the DMCount [6] based on the discrete Wasserstein distance as the count loss _L_ count. 

## _B. The Structure of CLIP-EBC_ 

As CLIP-EBC is implemented under our proposed EBC framework, here we focus on how to generate the predicted probability map **_P_**<sup>_∗_</sup> . Additional essential details, such as the loss function used in training, are provided in Section III-A. 

The image encoder of CLIP-EBC comprises a feature extractor _F_ , an interpolation layer _U_ , and a projection layer _P_ . We utilize CLIP’s image encoder without the final pooling and projection operations to extract the feature map 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0004-16.png)


<!-- Start of picture text -->
H =  F ( X )  ∈ R c× ( H//p ) ×W//p , (7)<br><!-- End of picture text -->

where _c_ represents the number of output channels (for the ResNet backbone) or the embedding dimension (for the ViT backbone), and _p_ represents the model reduction factor (ResNet) or the patch size (ViT). Subsequently, **_H_** is passed to _U_ to adjust the spatial size 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0004-18.png)


<!-- Start of picture text -->
H ˜ =  U ( H )  ∈ R c× ( H//r ) ×W//r . (8)<br><!-- End of picture text -->

Finally, we employ one 1 _×_ 1 convolutional layer _P_ to project **_H_** ˜ into the CLIP embedding space, yielding 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0004-20.png)


<!-- Start of picture text -->
F img =  P (  H ˜ )  ∈ R d× ( H//r ) ×W//r , (9)<br><!-- End of picture text -->

where _d_ is the dimension of the CLIP embedding space. For text feature extraction, we start by generating the input text prompts. Given a set of bins _{Bi | i_ = 1 _, · · · , n}_ , we create a text prompt for each bin _Bi_ according to the following rules: 

- If _Bi_ = _{bi}_ , the text prompt is “There is/are _bi_ person/people”, with the choice between “is/are” and “person/people” determined by whether _bi >_ 1. 

- If _Bi_ is finite and contains more than one element, then the text prompt becomes “There is/are between min( _Bi_ ) and max( _Bi_ ) person/people”. The decision between “is/are” and “person/people” is again made to ensure grammatical correctness. 

4 

|**Methods**|**Type**|**Shangh**<br>**MAE**|**aiTech A**<br>**RMSE**|**Shangh**<br>**MAE**|**aiTech B**<br>**RMSE**|**UCF-**<br>**MAE**|**QNRF**<br>**RMSE**|**NWP**<br>**MAE**|**U (Val)**<br>**RMSE**|
|---|---|---|---|---|---|---|---|---|---|
|CrowdCLIP [3]|U|146.1|236.3|69.3|85.8|283.3|488.7|-|-|
|CLIP-Count<sup>† </sup>[4]|R|192.6|308.4|45.7|77.4|-|-|-|-|
|DMCount [6]|R|59.7|95.7|7.4|11.8|85.6|148.3|70.5|357.6|
|P2PNet [13]|R|52.7|85.0|6.3|9.9|85.3|154.5|77.4|362.0|
|CLTR [14]|R|56.9|95.2|6.5|10.2|85.8|141.3|61.9|246.3|
|STEERER [15]|R|54.5|86.9|**5.8**|**8.5**|**74.3**|**128.3**|-|-|
|S-DCNet [9]|C|58.3|95.0|6.7|10.7|104.4|176.1|-|-|
|UEPNet [16]|C|54.6|91.2|6.4|10.9|81.1|131.6|-|-|
|**CLIP-EBC (ResNet50, ours)**|C|54.0|**83.2**|6.0|10.1|80.5|136.6|38.6|90.3|
|**CLIP-EBC (ViT/B-16, ours)**|C|**52.5**|85.9|6.6|10.5|80.3|139.3|**36.6**|**81.7**|



TABLE III: Comparison of our model **CLIP-EBC** with recent crowd counting approaches on ShanghaiTech A & B [12], UCF-QNRF [10] and NWPU-Crowd (Val) [11]. The “Type” column groups all methods into unsupervised (“U”), regressionbased (“R”), or classification-based (“C”). The best results are highlighted in **bold** , and the second best results are <u>underlined.</u> Our model CLIP-EBC demonstrates competitive performance across all datasets, with particularly significant superiority on the NWPU validation split, where it outperforms all existing methods.<sup>†</sup> : Results of cross-dataset evaluation. 

- If _Bi_ = [ _m, ∞_ ), then the text prompt is “There are more than _m_ people”. 

Next, the resulting _n_ text prompts are tokenized using CLIP’s tokenizer. We then input the tokenized text into the original CLIP text encoder, with its parameters frozen during training. This process yields text features **_F_**<sup>txt</sup> with dimensions _d × n_ . The probability map **_P_**<sup>_∗_</sup> can be computed from the image feature map **_F_**<sup>img</sup> and the text features **_F_**<sup>txt</sup> . First, we calculate the cosine similarity between the image feature vector **_F_**<sup>img</sup> : _, i, j_ and the _n_ extracted text embeddings. We then normalize these similarities using softmax to obtain **_P_**<sup>_∗_</sup> : _, i, j_<sup>,whichdenotesthe</sup> probability scores across the _n_ bins for block ( _i, j_ ). To obtain the predicted density map **_Y_**<sup>_∗_</sup> , we use Eq. (2). We train CLIPEBC with our loss function in Eq. (6). 

## IV. EXPERIMENTS 

**Implementation Details.** We set the block size _r_ = 8 (unless explicitly specified), which is commonly used in many works [5], [6], [8]. For this block size, we set _m_ = 4. We use the Adam optimizer [17] to train all our models with an initial learning rate of 1 _e −_ 4, which is adjusted through a cosine annealing schedule. The batch size is fixed at 8 for all datasets. For our ViT-based CLIP-EBC model, we apply visual prompt tuning [18] by prepending 32 learnable tokens to each layer, rather than fine-tuning the entire backbone. Following existing methods, we use the mean absolute error (MAE) and root mean square error (RMSE) to evaluate our models. 

## _A. Effectiveness of EBC_ 

We first demonstrate the effectiveness of our EBC framework using VGG16 [19] as the backbone, trained and evaluated on the UCF-QNRF dataset. The results are shown in Table I. The SBC framework (i.e., the scenario where no enhancement is used) achieves a mean absolute error (MAE) of 140.6. By utilizing integer-valued bins ( **E1** ), the MAE is remarkably reduced from 140.6 to 88.3–a significant 37.1% improvement. This outcome underscores the effectiveness of our approach in reducing ambiguity near the borders. By 

|**Methods**|**MAE**|**RMSE**|
|---|---|---|
|P2PNet [13]|72.6|331.6|
|CLTR [14]|74.4|333.8|
|STEERER [15]|63.7|309.8|
|CrowdHat [23]|68.7|296.9|
|PET [24]|74.4|328.5|
|**CLIP-EBC (ViT-B/16, ours)**|61.3|278.4|
|**CLIP-EBC (ViT-L/14, ours)**|**58.2**|**268.5**|



TABLE IV: Comparison of our model CLIP-EBC with stateof-the-art methods on NWPU-Crowd (Test) [11]. CLIP-EBC achieves both the lowest MAE and RMSE on this large-scale benchmark database, surpassing all strong baselines. 

additionally adopting noise reduction ( **E2** ), the MAE further decreases to 85.8. Performance improves even more when the combined loss ( **E3** ) is also used. Specifically, increasing the value of _λ_ from 0.00 to 1.00 results in improved performance, with the optimal result (77.9) achieved with _λ_ = 1 _._ 00. 

We also verify that the performance improvement of EBC is agnostic to the choice of backbones. We re-implement three other backbones (ResNet101 [20], MobileNetV2 [21] and DenseNet201 [22]) used by the SBC paper [8], as well as two classic regression-based methods (CSRNet [5] and DMCount [6]) within our EBC framework. The results in Table II show that our EBC framework consistently yields improved performance (up to 44.5%) across different backbones. 

## _B. CLIP-EBC Compared with State-of-the-Art_ 

We compare CLIP-EBC with the latest crowd-counting methods. Table III presents the results on the ShanghaiTech A & B, UCF-QNRF, and NWPU-Crowd (Val) datasets, while Table IV illustrates the results on the test split of the NWPUCrowd database. Our CLIP-EBC models achieve comparable results with state-of-the-art approaches on the ShanghaiTech A & B and UCF-QNRF datasets. On the much larger benchmark database NWPU-Crowd, our CLIP-EBC model with the ViT-B/16 backbone achieves significant performance gains, surpassing all existing models with breakthrough results: an MAE of 36.6 and an RMSE of 81.7 on the validation split. On 

5 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0006-00.png)


Fig. 4: Visualization of density maps predicted by CLIP-EBC. 

the test set, the ViT-B/16 backbone achieves an MAE of 61.3 and an RMSE of 278.4, outperforming all strong baselines. Moreover, the ViT-L/14 variant further reduces the errors, achieving an MAE of 58.2 and an RMSE of 268.5, setting new state-of-the-art performance. Fig. 4 provides visualized results on the validation split using CLIP-EBC with the ViTL/14 backbone. 

## V. CONCLUSION 

In this paper, we bridged the gap between CLIP and crowd counting by reformulating the counting task as a blockwise classification problem. To this end, we proposed Enhanced Blockwise Classification (EBC), a novel, backbone-agnostic framework that improves upon standard blockwise classification through three key advancements: quantization, noise reduction, and loss formulation. Within our EBC framework, we further proposed CLIP-EBC, the first fully CLIP-based crowd counting method, which successfully leverages CLIP for accurate crowd density estimation. CLIP-EBC classifies local count values into predefined integer-valued bins by comparing the similarity between local image features and text prompt features. Extensive experiments validated the effectiveness of our EBC framework, and the comparison with existing methods on four benchmark datasets demonstrated the superior performance of our CLIP-EBC model. 

## REFERENCES 

- [1] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al., “Learning transferable visual models from natural language supervision,” in _International conference on machine learning_ . PMLR, 2021, pp. 8748–8763. 

- [2] Timo L¨uddecke and Alexander Ecker, “Image segmentation using text and image prompts,” in _Proceedings of the IEEE/CVF conference on computer vision and pattern recognition_ , 2022, pp. 7086–7096. 

- [3] Dingkang Liang, Jiahao Xie, Zhikang Zou, Xiaoqing Ye, Wei Xu, and Xiang Bai, “Crowdclip: Unsupervised crowd counting via visionlanguage model,” in _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , 2023, pp. 2893–2903. 

- [4] Ruixiang Jiang, Lingbo Liu, and Changwen Chen, “Clip-count: Towards text-guided zero-shot object counting,” _arXiv preprint arXiv:2305.07304_ , 2023. 

- [5] Yuhong Li, Xiaofan Zhang, and Deming Chen, “Csrnet: Dilated convolutional neural networks for understanding the highly congested scenes,” in _Proceedings of the IEEE conference on computer vision and pattern recognition_ , 2018, pp. 1091–1100. 

- [6] Boyu Wang, Huidong Liu, Dimitris Samaras, and Minh Hoai Nguyen, “Distribution matching for crowd counting,” _Advances in neural information processing systems_ , vol. 33, pp. 1595–1607, 2020. 

- [7] Yiming Ma, Victor Sanchez, and Tanaya Guha, “Fusioncount: efficient crowd counting via multiscale feature fusion,” in _2022 IEEE International Conference on Image Processing (ICIP)_ . IEEE, 2022, pp. 3256– 3260. 

- [8] Liang Liu, Hao Lu, Haipeng Xiong, Ke Xian, Zhiguo Cao, and Chunhua Shen, “Counting objects by blockwise classification,” _IEEE Transactions on Circuits and Systems for Video Technology_ , vol. 30, no. 10, pp. 3513– 3527, 2019. 

- [9] Haipeng Xiong, Hao Lu, Chengxin Liu, Liang Liu, Zhiguo Cao, and Chunhua Shen, “From open set to closed set: Counting objects by spatial divide-and-conquer,” in _Proceedings of the IEEE/CVF international conference on computer vision_ , 2019, pp. 8362–8371. 

- [10] Haroon Idrees, Muhmmad Tayyab, Kishan Athrey, Dong Zhang, Somaya Al-Maadeed, Nasir Rajpoot, and Mubarak Shah, “Composition loss for counting, density map estimation and localization in dense crowds,” in _Proceedings of the European conference on computer vision (ECCV)_ , 2018, pp. 532–546. 

- [11] Qi Wang, Junyu Gao, Wei Lin, and Xuelong Li, “Nwpu-crowd: A large-scale benchmark for crowd counting and localization,” _IEEE transactions on pattern analysis and machine intelligence_ , vol. 43, no. 6, pp. 2141–2149, 2020. 

- [12] Yingying Zhang, Desen Zhou, Siqin Chen, Shenghua Gao, and Yi Ma, “Single-image crowd counting via multi-column convolutional neural network,” in _Proceedings of the IEEE conference on computer vision and pattern recognition_ , 2016, pp. 589–597. 

- [13] Qingyu Song, Changan Wang, Zhengkai Jiang, Yabiao Wang, Ying Tai, Chengjie Wang, Jilin Li, Feiyue Huang, and Yang Wu, “Rethinking counting and localization in crowds: A purely point-based framework,” in _Proceedings of the IEEE/CVF International Conference on Computer Vision_ , 2021, pp. 3365–3374. 

- [14] Dingkang Liang, Wei Xu, and Xiang Bai, “An end-to-end transformer model for crowd localization,” in _European Conference on Computer Vision_ . Springer, 2022, pp. 38–54. 

- [15] Tao Han, Lei Bai, Lingbo Liu, and Wanli Ouyang, “Steerer: Resolving scale variations for counting and localization via selective inheritance learning,” in _Proceedings of the IEEE/CVF International Conference on Computer Vision_ , 2023, pp. 21848–21859. 

- [16] Changan Wang, Qingyu Song, Boshen Zhang, Yabiao Wang, Ying Tai, Xuyi Hu, Chengjie Wang, Jilin Li, Jiayi Ma, and Yang Wu, “Uniformity in heterogeneity: Diving deep into count interval partition for crowd counting,” in _Proceedings of the IEEE/CVF International Conference on Computer Vision_ , 2021, pp. 3234–3242. 

- [17] Diederik P Kingma and Jimmy Ba, “Adam: A method for stochastic optimization,” in _3rd International Conference on Learning Representations, ICLR 2015, San Diego, CA, USA, May 7-9, 2015, Conference Track Proceedings_ , 2015. 

- [18] Menglin Jia, Luming Tang, Bor-Chun Chen, Claire Cardie, Serge Belongie, Bharath Hariharan, and Ser-Nam Lim, “Visual prompt tuning,” in _European Conference on Computer Vision_ . Springer, 2022, pp. 709– 727. 

- [19] K Simonyan and A Zisserman, “Very deep convolutional networks for large-scale image recognition,” in _3rd International Conference on Learning Representations (ICLR 2015)_ . Computational and Biological Learning Society, 2015. 

- [20] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, “Deep residual learning for image recognition,” in _Proceedings of the IEEE conference on computer vision and pattern recognition_ , 2016, pp. 770– 778. 

- [21] Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, and Liang-Chieh Chen, “Mobilenetv2: Inverted residuals and linear bottlenecks,” in _Proceedings of the IEEE conference on computer vision and pattern recognition_ , 2018, pp. 4510–4520. 

- [22] Gao Huang, Zhuang Liu, Laurens Van Der Maaten, and Kilian Q Weinberger, “Densely connected convolutional networks,” in _Proceedings of the IEEE conference on computer vision and pattern recognition_ , 2017, pp. 4700–4708. 

- [23] Shaokai Wu and Fengyu Yang, “Boosting detection in crowd analysis via underutilized output features,” in _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , 2023, pp. 15609–15618. 

- [24] Chengxin Liu, Hao Lu, Zhiguo Cao, and Tongliang Liu, “Point-query quadtree for crowd counting, localization, and more,” in _Proceedings of the IEEE/CVF International Conference on Computer Vision_ , 2023, pp. 1676–1685. 

6 

APPENDIX 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0007-01.png)


<!-- Start of picture text -->
56.0 MAE 93.0<br>55.5 RMSE 92.0<br>55.0 91.0<br>54.5 90.0<br>MA54.0 89.0<br>53.5 88.0<br>53.0 87.0<br>52.5 86.0<br>12 1720 28 32 36 40<br>Number of LearnableTokens<br><!-- End of picture text -->

Fig. 5: Influence of the number of learnable tokens in our CLIP-EBC model with the ViT-B/16 backbone. The Experiments are conducted on the ShanghaiTech A dataset. The results show that setting the number of learnable tokens to 32 yields optimal performance, achieving the lowest values for both MAE and RMSE. 

|**BlkSi**|**F**|**ine**|**Dyn**|**amic**|**Co**|**arse**|
|---|---|---|---|---|---|---|
|**oc ze**|**MAE**|**RMSE**|**MAE**|**RMSE**|**MAE**|**RMSE**|
|_r_ = 16|76.31|131.74|75.90|130.48|77.41|130.48|
|_r_ = 32|76.94|130.87|76.06|127.72|79.39|132.51|



TABLE V: Effect of block sizes and bin granularity. Experiments are conducted on UCF-QNRF [10]. Results indicate that the dynamic bin strategy outperforms the other due, benefited from its balance between reducing biases in representation count values and increasing class sample sizes. 

probability of 0.5, followed by random color jittering with brightness=0.1, saturation=0.1, and hue=0.0. The hue factor is set to 0 to avoid NaN gradient issues during training, which were observed when positive values were used. Additionally, Gaussian blurring with a kernel size of 5 is applied to further enhance the robustness of the model Finally, we normalize the cropped region using the ImageNet mean and standard deviation. 

## VISUALIZATION 

## IMPACT OF THE NUMBER OF LEARNABLE TOKENS 

We analyze the effect of varying the number of learnable tokens in our CLIP-EBC model with the ViT-B/16 backbone. The number of tokens is varied from 8 to 40, in increments of 4. The experimental results on the ShanghaiTech A dataset are shown in Fig. 5. As observed, increasing the number of learnable tokens from 8 to 32 results in a general improvement in performance, measured by both MAE and RMSE. The optimal performance is achieved at 32 tokens. However, beyond 32 tokens, the model’s performance begins to degrade, likely due to overfitting caused by the increased learnability. 

## INFLUENCE OF BIN GRANULARITY 

Given that larger blocks can accommodate a wider range of possible count values, we investigate the effect of bin granularity on the performance of the EBC framework for block sizes _r_ = 16 and _r_ = 32. Table V shows the results on the ShanghaiTech A dataset using our CLIP-EBC (ViT-B/16) model. For both block sizes, the dynamic bin policy yields the best performance, benefiting from its ability to balance between reducing biases in average count values and increasing the sample sizes for undersampled bins. Additionally, in terms of MAE, the smaller block size _r_ = 16 produces better results, likely because it allows for better utilization of the spatial information present in the labels. 

We use our trained CLIP-EBC models to generate predicted density maps for four datasets: ShanghaiTech A & B, UCF-QNRF, and NWPU-Crowd. Specifically, CLIP-EBC (ResNet50) is applied to ShanghaiTech, CLIP-EBC (ViTB/16) to UCF-QNRF, and CLIP-EBC (ViT-L/14) to NWPUCrowd. A curated set of 19 representative images–six from ShanghaiTech, six from UCF-QNRF, and seven from NWPUCrowd–are selected for visualization alongside their corresponding ground-truth and predicted density maps in Fig. 6. 

- Fig. 6a displays the results on ShanghaiTech, showing density maps predicted by CLIP-EBC (ResNet50). 

- Fig. 6b illustrates the results on UCF-QNRF using CLIPEBC (ViT-B/16). 

- Fig. 6c presents the results on NWPU-Crowd with CLIPEBC (ViT-L/14). 

In each figure, the images progress from the sparsest to the most congested scenarios from left to right. These visualizations highlight the robustness of our models across a wide spectrum of crowd densities. 

## DATA AUGMENTATION 

We provide details of the data augmentation applied during the training in all our experiments. For each input image, we crop a region of size _su × su_ , where _s_ = 224 for ViT-based models, _s_ = 448 for all other models, and _u ∼_ Uniform[1 _,_ 2]. We then resize the cropped region to _s × s_ . This augmentation technique is designed to construct dense regions and incease the sample sizes of large bins, thereby alleviating undersampling issue caused by the long-tailed distribution of count values. Next, we apply a random horizontal flip with a 

7 


![](markdown/04_sota_and_point_architectures/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting/images/Ma_2024_CLIP_EBC_Enhanced_Blockwise_Classification_Crowd_Counting.pdf-0008-00.png)


<!-- Start of picture text -->
GT:15 GT:46 GT:52 GT:198 GT:384-. GT:1111<br>Pred:15.2 Pred:46.1 Pred:51.5 Pred:196.3 Pred:384,8 Pred:1110.2<br>(a) Visualization on the ShanghaiTech [12] dataset with our CLIP-EBC (ResNet-50) model.<br>GT:113 GT:283 GT:704 GT:964 GT:2870 GT:3970<br>Pred:115.1 Pred:285.2 Pred:709.5 Pred:961.1 Pred:2870.3 Pred:4129.0<br>(b) Visualization on the UCF-QNRF [10] dataset with our CLIP-EBC (ViT-B/16) model.<br>GT:62 GT:240 GT:815 GT: 1748 GT:3588 GT:9728 GT:12924<br>Pred:61.5 Pred:240.5 Pred:816.1 Pred:1743.5411 Pred:3536.7 Pred:9668.3 Pred:12852.3<br>(c) Visualization on the NWPU-Crowd [11] dataset with our CLIP-EBC (ViT-L/14) model.<br><!-- End of picture text -->

Fig. 6: Visualization on the validation splits of different datasets using different CLIP-EBC models. Top to bottom rows: original images, the Gaussian-smoothed ground-truth density maps, and the density maps predicted by CLIP-EBC. Columns from the left to right represent scenarios of increasing density. 

8 

