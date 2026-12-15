# SRCNN
The goal of this project is to upscale and improve the quality of low resolution images.

Resources used: 
- ["Image Super-Resolution Using Deep Convolutional Networks"](https://arxiv.org/abs/1501.00092) (Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang)
- [ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks](https://arxiv.org/pdf/1809.00219v2.pdf)
- [Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](https://arxiv.org/abs/2107.10833)
- [SRCNN Video Explanation](https://www.youtube.com/watch?v=fxHWoDSSvSc)
- [Papers With Code: ESRGAN Review](https://paperswithcode.com/paper/esrgan-enhanced-super-resolution-generative/review/)

<center><img src="./thumbnails/fig1.png"></center>

---

## How It Works: Theory & Intuition

### 1. The Super-Resolution Problem

Single Image Super-Resolution (SISR) aims to estimate a High-Resolution (HR) image $I_{HR}$ from a single Low-Resolution (LR) observation $I_{LR}$. This problem is fundamentally **ill-posed** because a single downsampled image can correspond to infinitely many plausible high-resolution originals—high-frequency details such as fine textures, sharp edges, and subtle gradients are irreversibly discarded during downsampling:

$$I_{LR} = (I_{HR} \otimes \mathbf{k}) \downarrow_s + \mathbf{n}$$

where $\mathbf{k}$ is a blur kernel, $\downarrow_s$ represents downsampling by scale factor $s$, and $\mathbf{n}$ is additive noise.

### 2. Pre-Upsampling Framework

Unlike newer architectures that perform upsampling at the end of the network (e.g., using transposed convolutions or sub-pixel convolution / PixelShuffle), **SRCNN adopts a pre-upsampling design**:

1. The low-resolution image $I_{LR}$ is first upscaled to the target HR spatial dimensions ($H \times W$) using standard **bicubic interpolation**, producing an intermediate blurry image $Y$.
2. The neural network then acts purely as an **end-to-end mapping function** $F(Y)$ that restores sharp high-frequency details directly in the high-resolution space.

Because the input and output share identical spatial dimensions ($H \times W$), the network uses padded convolutions ($p_1 = 4, p_2 = 2, p_3 = 2$) to eliminate boundary cropping and keep dimensions constant throughout.

---

### 3. YCbCr Color Space & Luminance Processing

Super-resolution is applied strictly to the **luminance ($Y$) channel**, while chrominance channels ($C_b, C_r$) are upsampled with standard bicubic interpolation.

**Intuition:** The human visual system (HVS) possesses high spatial sensitivity to variations in brightness (luminance) but significantly lower sensitivity to rapid color transitions (chrominance). Processing only the $Y$ channel speeds up computation by $3\times$ and avoids chromatic artifacts without degrading perceived sharpness.

The conversion uses ITU-R BT.601 standard studio-swing coefficients (`utils.py`):

$$\begin{aligned}
Y &= 16.0 + \frac{64.738 \cdot R + 129.057 \cdot G + 25.064 \cdot B}{256.0} \\
C_b &= 128.0 + \frac{-37.945 \cdot R - 74.494 \cdot G + 112.439 \cdot B}{256.0} \\
C_r &= 128.0 + \frac{112.439 \cdot R - 94.154 \cdot G - 18.285 \cdot B}{256.0}
\end{aligned}$$

During inference (`test.py`), the model enhances $Y$, and the output is recombined with bicubic $C_b, C_r$ via inverse conversion:

$$\begin{aligned}
R &= \frac{298.082}{256.0} \cdot Y + \frac{408.583}{256.0} \cdot C_r - 222.921 \\
G &= \frac{298.082}{256.0} \cdot Y - \frac{100.291}{256.0} \cdot C_b - \frac{208.120}{256.0} \cdot C_r + 135.576 \\
B &= \frac{298.082}{256.0} \cdot Y + \frac{516.412}{256.0} \cdot C_b - 276.836
\end{aligned}$$

---

### 4. SRCNN Architecture & Sparse Coding Analogy

The SRCNN model (`models.py`) consists of three sequential convolutional layers ($f_1\text{-}f_2\text{-}f_3 = 9\text{-}5\text{-}5$). Dong et al. showed that this architecture corresponds directly to classical **sparse-coding-based super-resolution**:

```
Bicubic Y (H x W)
      │
┌─────▼──────────────────────────────┐
│  Conv1: 9x9, 64 filters + ReLU     │  ──> Patch Extraction & Representation
└─────┬──────────────────────────────┘
      │ (64 feature maps)
┌─────▼──────────────────────────────┐
│  Conv2: 5x5, 32 filters + ReLU     │  ──> Non-linear Mapping (LR -> HR)
└─────┬──────────────────────────────┘
      │ (32 feature maps)
┌─────▼──────────────────────────────┐
│  Conv3: 5x5, 1 filter (Linear)     │  ──> Reconstruction
└─────┬──────────────────────────────┘
      │
Super-Resolved Y (H x W)
```

#### Layer 1: Patch Extraction and Representation ($F_1$)
- **Operation:** `conv1` ($9 \times 9$ kernel, 64 channels, padding 4, ReLU)
- **Formula:**
  $$F_1(Y) = \max\left(0, W_1 * Y + B_1\right)$$
  where $W_1 \in \mathbb{R}^{64 \times 1 \times 9 \times 9}$ and $B_1 \in \mathbb{R}^{64}$.
- **Intuition:** Extracts overlapping patches of size $9 \times 9$ and projects each patch onto an overcomplete 64-dimensional feature basis (analogous to projecting patches onto a learned low-resolution dictionary in sparse coding).

#### Layer 2: Non-linear Mapping ($F_2$)
- **Operation:** `conv2` ($5 \times 5$ kernel, 32 channels, padding 2, ReLU)
- **Formula:**
  $$F_2(F_1) = \max\left(0, W_2 * F_1(Y) + B_2\right)$$
  where $W_2 \in \mathbb{R}^{32 \times 64 \times 5 \times 5}$ and $B_2 \in \mathbb{R}^{32}$.
- **Intuition:** Maps each 64-dimensional feature vector non-linearly to a 32-dimensional high-resolution patch representation (analogous to mapping LR sparse coefficients to HR dictionary coefficients in sparse coding, but learned end-to-end).

#### Layer 3: Reconstruction ($F_3$)
- **Operation:** `conv3` ($5 \times 5$ kernel, 1 channel, padding 2, linear)
- **Formula:**
  $$\hat{Y} = F_3(F_2) = W_3 * F_2(F_1(Y)) + B_3$$
  where $W_3 \in \mathbb{R}^{1 \times 32 \times 5 \times 5}$ and $B_3 \in \mathbb{R}^{1}$.
- **Intuition:** Aggregates overlapping HR patch representations and generates the final restored luminance map. No non-linear activation is used here so the network can output true continuous pixel intensities. Predictions are clamped to $[0.0, 1.0]$.

---

### 5. Loss Function: Mean Squared Error (MSE)

The model is trained using **MSE Loss** (`nn.MSELoss`) over normalized luminance patches $[0, 1]$:

$$\mathcal{L}(\Theta) = \frac{1}{N \cdot H \cdot W} \sum_{n=1}^{N} \sum_{i=1}^{H} \sum_{j=1}^{W} \left( \hat{Y}_{n, i, j}(\Theta) - Y_{n, i, j}^{GT} \right)^2$$

where $\Theta = \{W_1, W_2, W_3, B_1, B_2, B_3\}$. 

**Why MSE?** Minimizing MSE directly maximizes the **Peak Signal-to-Noise Ratio (PSNR)**, the canonical evaluation metric for super-resolution.

---

### 6. Evaluation Metric: Peak Signal-to-Noise Ratio (PSNR)

PSNR evaluates reconstructed image fidelity on a logarithmic scale (`utils.py`):

$$\text{MSE} = \frac{1}{M} \sum_{k=1}^M (\hat{Y}_k - Y_k^{GT})^2$$

$$\text{PSNR} = 10 \cdot \log_{10} \left( \frac{\text{MAX}_I^2}{\text{MSE}} \right) = 10 \cdot \log_{10} \left( \frac{1.0}{\text{MSE}} \right) = -10 \cdot \log_{10}(\text{MSE})$$

Since images are normalized to $[0.0, 1.0]$, $\text{MAX}_I = 1.0$. Higher PSNR values indicate lower reconstruction error relative to ground truth.

---

### 7. Training Pipeline & Techniques

- **Dataset Preparation (`prepare.py`):**
  - **Patch Extraction:** Extracts $33 \times 33$ patches from the 91-image training set with a sliding stride of $14$, generating thousands of overlapping training pairs.
  - **HDF5 Storage:** Saves training (`'lr'`, `'hr'`) and evaluation data into fast, memory-mapped `.h5` files.
- **Optimization Strategy (`train.py`):**
  - **Optimizer:** Adam optimizer with base learning rate $\eta = 1 \times 10^{-4}$.
  - **Layer-wise Learning Rate:**
    ```python
    optimizer = optim.Adam([
        {'params': model.conv1.parameters()},
        {'params': model.conv2.parameters()},
        {'params': model.conv3.parameters(), 'lr': args.lr * 0.1}
    ], lr=args.lr)
    ```
    `conv1` and `conv2` train at $1 \times 10^{-4}$, while the final reconstruction layer `conv3` is set to $1 \times 10^{-5}$ ($0.1 \times \text{lr}$). Setting a smaller learning rate on the reconstruction layer provides smooth convergence and prevents gradient instability during patch aggregation.
  - **Batch Size & Epochs:** Batch size of 16 trained over 400 epochs with checkpointing on the best evaluation PSNR.

---

### 8. End-to-End Inference Pipeline (`test.py`)

```
Input RGB Image
      │
      ├──> [Resize] Modulo crop to ensure dimensions divisible by scale
      ├──> [Downsample & Bicubic Upsample] Generate baseline bicubic image
      ├──> [RGB to YCbCr] Split into Y, Cb, Cr channels
      │
      ├──> [Y channel] ────> SRCNN Forward Pass ────> Clamp [0.0, 1.0] ──┐
      │                                                                  │
      └──> [Cb, Cr channels] ───────────────────────────────────────────┴──> [Recombine & YCbCr to RGB] ──> Output SR Image
```

---

## Train

The 91-image, Set5 dataset converted to HDF5 can be downloaded from the links below.

| Dataset | Scale | Type | Link |
|---------|-------|------|------|
| 91-image | 2 | Train | [Download](https://www.dropbox.com/s/2hsah93sxgegsry/91-image_x2.h5?dl=0) |
| 91-image | 3 | Train | [Download](https://www.dropbox.com/s/curldmdf11iqakd/91-image_x3.h5?dl=0) |
| 91-image | 4 | Train | [Download](https://www.dropbox.com/s/22afykv4amfxeio/91-image_x4.h5?dl=0) |
| Set5 | 2 | Eval | [Download](https://www.dropbox.com/s/r8qs6tp395hgh8g/Set5_x2.h5?dl=0) |
| Set5 | 3 | Eval | [Download](https://www.dropbox.com/s/58ywjac4te3kbqq/Set5_x3.h5?dl=0) |
| Set5 | 4 | Eval | [Download](https://www.dropbox.com/s/0rz86yn3nnrodlb/Set5_x4.h5?dl=0) |

Otherwise, you can use `prepare.py` to create custom dataset.

## Test

Pre-trained weights can be downloaded from the links below.

| Model | Scale | Link |
|-------|-------|------|
| 9-5-5 | 2 | [Download](https://www.dropbox.com/s/rxluu1y8ptjm4rn/srcnn_x2.pth?dl=0) |
| 9-5-5 | 3 | [Download](https://www.dropbox.com/s/zn4fdobm2kw0c58/srcnn_x3.pth?dl=0) |
| 9-5-5 | 4 | [Download](https://www.dropbox.com/s/pd5b2ketm0oamhj/srcnn_x4.pth?dl=0) |

The results are stored in the same path as the query image.

## Results

We used the network settings for experiments, i.e., <a href="https://www.codecogs.com/eqnedit.php?latex={&space;f&space;}_{&space;1&space;}=9,{&space;f&space;}_{&space;2&space;}=5,{&space;f&space;}_{&space;3&space;}=5,{&space;n&space;}_{&space;1&space;}=64,{&space;n&space;}_{&space;2&space;}=32,{&space;n&space;}_{&space;3&space;}=1" target="_blank"><img src="https://latex.codecogs.com/gif.latex?{&space;f&space;}_{&space;1&space;}=9,{&space;f&space;}_{&space;2&space;}=5,{&space;f&space;}_{&space;3&space;}=5,{&space;n&space;}_{&space;1&space;}=64,{&space;n&space;}_{&space;2&space;}=32,{&space;n&space;}_{&space;3&space;}=1" title="{ f }_{ 1 }=9,{ f }_{ 2 }=5,{ f }_{ 3 }=5,{ n }_{ 1 }=64,{ n }_{ 2 }=32,{ n }_{ 3 }=1" /></a>.

PSNR was calculated on the Y channel.

### Set5

| Eval. Mat | Scale | SRCNN | SRCNN (Ours) |
|-----------|-------|-------|--------------|
| PSNR | 2 | 36.66 | 36.65 |
| PSNR | 3 | 32.75 | 33.29 |
| PSNR | 4 | 30.49 | 30.25 |

<table>
    <tr>
        <td><center>Original</center></td>
        <td><center>BICUBIC x3</center></td>
        <td><center>SRCNN x3 (27.53 dB)</center></td>
    </tr>
    <tr>
    	<td>
    		<center><img src="./data/butterfly_GT.bmp""></center>
    	</td>
    	<td>
    		<center><img src="./data/butterfly_GT_bicubic_x3.bmp"></center>
    	</td>
    	<td>
    		<center><img src="./data/butterfly_GT_srcnn_x3.bmp"></center>
    	</td>
    </tr>
 
</table>


## Requirements

- PyTorch 1.0.0
- Numpy 1.15.4
- Pillow 5.4.1
- h5py 2.8.0
- tqdm 4.30.0
