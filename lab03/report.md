# Lab 3: Architectures and their costs

## 1. Goal
The goal of this lab is to implement, profile, and train three distinct neural network architectures (MLP, CNN, and Attention) on the Fashion-MNIST dataset. We aim to compare their computational costs (parameters, FLOPs, and inference latency) against their predictive accuracy to determine the most cost-effective architecture based on system-level access patterns.

## 2. Method
- **Dataset**: Fashion-MNIST was loaded via `torchvision`, normalized (mean=0.2860, std=0.3530), and split into 55k training, 5k validation, and 10k test sets with a batch size of 128.
- **Architectures**: Three models were defined in PyTorch: a 2-layer MLP (784→256→128→10), a 2-layer CNN (two 3x3 Conv2d layers with MaxPool2d), and a Patch Attention model (16 patches of 7x7, 2 Transformer encoder layers with $d_{model}=64$).
- **Profiling**: Parameters were counted using `torchinfo.summary`. FLOPs were hand-calculated for one representative layer of each type using Chapter 4 formulas and compared against `thop.profile` measurements. Inference latency (batch size 1) was measured as the median of 100 runs after 1 warm-up run.
- **Training**: All models were trained for 5 epochs using the Adam optimizer ($lr=1e-3$) and Cross-Entropy Loss.

## 3. Results

**FLOPs Comparison (Hand-calculated vs. Measured)**:
| Model | Hand-Calc FLOPs (1 Layer) | `thop` Total FLOPs | Total Parameters |
| :--- | :--- | :--- | :--- |
| MLP | 401,408 | 234,752 | 235,146 |
| CNN | 225,792 | 1,031,744 | 20,490 |
| Attention | 983,040 | 50,816 | 70,794 |

*Gap Explanation*:
1. The hand calculations only account for a *single* representative layer, whereas `thop.profile` attempts to aggregate FLOPs across the *entire* network.
2. For the CNN, `thop` correctly captures the cumulative FLOPs of all convolutional and linear layers, resulting in a higher total than the single-layer hand calculation.
3. For the Attention model, `thop` significantly undercounts FLOPs and parameters (reporting 3,850 params instead of 70,794). This is a known limitation of `thop`, which struggles to parse the internal dynamic control flow and nested `ModuleList` structures of PyTorch's native `TransformerEncoder` layers. `torchinfo` is more reliable here.

**Training Accuracies**:
| Model | Final Test Accuracy (%) |
| :--- | :--- |
| MLP | 88.18% |
| CNN | 88.61% |
| Attention | 83.68% |

**Trade-off Plots**:
![Accuracy vs Parameters](results/acc_vs_params.png)
![Accuracy vs Latency](results/acc_vs_latency.png)

## 4. Conclusions
1. **CNNs are the most cost-effective for image data**: The CNN achieved the highest accuracy (88.61%) with the lowest parameter count (20,490) and highly competitive latency. As described in Ch. 4.6–4.7, Conv2d layers exploit **spatial locality** and **weight sharing**. This results in highly regular, compute-bound memory access patterns that are perfectly optimized for modern hardware caches, unlike the dense, memory-bandwidth-bound access patterns of the MLP.
2. **Attention overhead at small scales**: While the Attention model is powerful, its $O(N^2)$ sequence complexity and multiple matrix projections (Q, K, V) introduce significant computational overhead. For a small 28x28 image (only 16 patches), this overhead is not justified by the accuracy gains (83.68%), making it less latency-efficient than the CNN for this specific task.
3. **The Parameter-Accuracy Trade-off is non-linear**: The MLP required over 10x more parameters (235,146) than the CNN to achieve comparable (but slightly lower) accuracy. This demonstrates that simply adding more parameters to a dense network is an inefficient way to improve performance compared to using architectures with inductive biases (like translation invariance in CNNs) that inherently match the data structure.