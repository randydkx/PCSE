# This is the official repository for the paper "Estimating Per-Class Statistics for Label Noise Learning, IEEE T-PAMI 2024".
This repository contains the minimul runnable code to reproduce the results in the paper. If you have any questions or issues, please feel free to contact Wenshui Luo (randylo@njust.edu.cn).

# TL;DR
We propose a method to estimate per-class first-order and second-order statistics in Label Noise Learning (LNL) scenarios. Our method is model-agnostic and can be easily integrated into existing LNL methods to enhance their performance. 
We demonstrate the effectiveness of our approach through extensive experiments on various datasets and noise types, achieving state-of-the-art results.

# Running the code
1. Clone the repository
```
git clone git@github.com:randydkx/PCSE.git
```
2. Install the required packages
```
pip install -r requirements.txt
```
3. Training a base model with any method (e.g., CrossEntroppy, Co-teaching, JoCoR, etc.), here we take CrossEntropy as an example. The dataset adopted is CIFAR-10. First, one need to specify the root_for_dataset in config/cifar10/crossEntropy.cfg. Then, run the following command to train a base model:
```
bash shell/pretrain.sh
```

4. Runing PCSE. You need to specify the root_for_dataset in config/cifar10/PCSE.cfg and model_dir, corruption_type, etc. in shell/PCSE.sh. Then, run the following command to polish a base model with PCSE:
```
bash shell/PCSE.sh
```
The results will be saved to Results/PCSE.

# Experimental results
We provide the experimental results here, where the base model for PCSE is the best validation model. The results are obtained by running the provided code with the default settings. Since the training process involves randomness, the results may vary slightly with each run.
|Method|sym.20%|sym.40%|sym.60%|asym.20%|asym.40%|
|---|---|---|---|---|---|
|CrossEntropy(last)| 83.88 | 67.73 | 44.22 | 81.58 | 58.67 |
|CrossEntropy(validation best)| 88.17 | 84.15 | 75.20 | 89.45 | 82.72 |
|CrossEntropy(validation best)+PCSE| **88.65** | **84.94** | **76.02** | **90.38** | **84.86**| 

# Acknowledgement
We thank the authors of the following repositories for their open-source code, which we built upon in our work:
- [RoGNoisyLabel](https://github.com/pokaxpoka/RoGNoisyLabel)
- [JoCoR](https://github.com/hongxin001/JoCoR)

# Citation
If you find this code useful for your research, please consider citing the following paper:
```
@ARTICLE{PCSE_TPAMI_WenshuiLUO,
  author={Luo, Wenshui and Chen, Shuo and Liu, Tongliang and Han, Bo and Niu, Gang and Sugiyama, Masashi and Tao, Dacheng and Gong, Chen},
  journal={{IEEE} Transactions on Pattern Analysis and Machine Intelligence}, 
  title={Estimating Per-Class Statistics for Label Noise Learning}, 
  year={2025},
  volume={47},
  number={1},
  pages={305-322},
}
```