# Algorithms and Theory

In this document I describe the algorithms that are implemented in this repository, the theory behind each of them, and the peer-reviewed work each one comes from. I only describe what the code does today. Where my implementation differs from the paper it is based on, I say so explicitly.

Every path in this document is relative to the repository root.

## Table of Contents

1. [Scope and verification status](#1-scope-and-verification-status)
2. [Camera model](#2-camera-model)
3. [Ray directions](#3-ray-directions)
4. [Data pipeline](#4-data-pipeline)
5. [Camera conditioning modules](#5-camera-conditioning-modules)
6. [Network architectures](#6-network-architectures)
7. [Loss functions](#7-loss-functions)
8. [Optimisation](#8-optimisation)
9. [Evaluation metrics](#9-evaluation-metrics)
10. [Camera-awareness diagnostics](#10-camera-awareness-diagnostics)
11. [References](#11-references)

---

## 1. Scope and verification status

The problem I study is metric monocular depth estimation when the camera changes. A network that only sees pixels cannot tell a close scene photographed with a short focal length from a far scene photographed with a long one. I therefore give the network the camera intrinsics in three different ways and compare them against a plain U-Net.

| Component | File | How I verified it |
|---|---|---|
| Pinhole back-projection and ray directions | `src/preprocessing/ray_direction_computer.cpp`, `src/training/bench_main.cpp` | Unit norm by construction; same convention in both places |
| SUN RGB-D loading, depth decoding, split | `src/data/sunrgbd_loader.cpp` | Decoded depth statistics per sensor (Section 4.2); split counts match the official 5,285 / 5,050 |
| FiLM, CBAM, perspective correction layer | `src/layers/` | `tests/test_models.cpp` (shape, identity initialisation, finite outputs) |
| Baseline, intrinsics-conditioned and geometry-aware networks | `src/models/` | `tests/test_models.cpp` (forward and backward pass) and end-to-end training with `bench` |
| Losses | `src/loss/depth_loss.h` | `tests/test_models.cpp`; components logged during training |
| Metrics and diagnostics | `src/training/bench_main.cpp` | Evaluation of an untrained model gives the expected ground-truth statistics; checkpoint save and reload reproduces identical metrics |

All 12 tests in `tests/test_models.cpp` pass.

---

## 2. Camera model

### 2.1 Pinhole projection

I use the pinhole model with the intrinsic parameterisation of Zhang [1], without skew and without lens distortion:

$$
K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
$$

A point $(X, Y, Z)$ in the camera frame (X right, Y down, Z forward) projects to the pixel

$$
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y .
$$

The depth $d$ that every network in this repository predicts is the Z coordinate, not the distance along the ray.

### 2.2 Back-projection

Given a pixel $(u, v)$ and its depth $d$, the 3D point is

$$
X = \frac{(u - c_x)\, d}{f_x}, \qquad Y = \frac{(v - c_y)\, d}{f_y}, \qquad Z = d .
$$

I use this in the point loss of Section 7.4.

### 2.3 Why the camera matters

If I keep the image content fixed and multiply the focal length by a factor $z$, every object that explains the image must be $z$ times farther away. Image appearance alone does not determine metric depth; the focal length is needed as well. This is the motivation for giving the network the camera, and it is the argument made by CAM-Convs [2] and by the canonical camera transformation of Metric3D [3]. The diagnostics in Section 10 test exactly this relation.

### 2.4 How image operations change the intrinsics

Every geometric operation in the loader updates $K$ so that image and camera stay consistent (`SunRGBDLoader::resizeSample`, `applyCrop`, `applyHorizontalFlip`):

| Operation | Update |
|---|---|
| Resize by $(s_x, s_y)$ | $f_x \leftarrow s_x f_x$, $c_x \leftarrow s_x c_x$, $f_y \leftarrow s_y f_y$, $c_y \leftarrow s_y c_y$ |
| Crop with offset $(x_0, y_0)$ | $c_x \leftarrow c_x - x_0$, $c_y \leftarrow c_y - y_0$ |
| Horizontal flip, width $W$ | $c_x \leftarrow W - c_x - 1$ |

A crop followed by a resize back to the input size therefore increases the effective focal length. Random-crop augmentation is the only source of focal-length variation beyond the four sensors of the dataset.

---

## 3. Ray directions

For each pixel I compute the unit viewing ray

$$
\mathbf{r}_{uv} = \frac{1}{\sqrt{x^2 + y^2 + 1}} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix},
\qquad x = \frac{u - c_x}{f_x}, \quad y = \frac{v - c_y}{f_y},
$$

with integer pixel indices $u \in [0, W)$ and $v \in [0, H)$. The ray map has three channels, depends only on $K$, and is a dense per-pixel encoding of the camera. Dense per-pixel camera encodings were introduced for depth by CAM-Convs [2] and are also what UniDepth [4] conditions its depth decoder on.

There are two implementations with the same convention:

- `RayDirectionComputer::computeRayDirections` (Eigen) with the `preprocess_rays` tool, for writing ray maps to disk.
- `raysFromK` in `src/training/bench_main.cpp`, which computes the ray map on the device from the augmented $K$ of each batch. This is what I use for training, because it is guaranteed to match the crop, flip and resize that were applied to the image.

---

## 4. Data pipeline

### 4.1 Dataset

I train on SUN RGB-D [5], which contains 10,335 RGB-D images from four sensors. The counts below are from `data/manifests/sunrgbd_split.json`, which carries the official split.

| Sensor | Train | Test | Image size | $f_x / W$ |
|---|---|---|---|---|
| Kinect v1 (`kv1`) | 1,073 | 930 | 561 x 427 | 0.925 |
| Kinect v2 (`kv2`) | 1,924 | 1,860 | 730 x 530 | 0.725 |
| RealSense (`realsense`) | 587 | 572 | 681 x 531 | 1.017 |
| Xtion (`xtion`) | 1,701 | 1,688 | 591 x 441 | 0.965 |
| Total | 5,285 | 5,050 | | |

The normalised focal length differs by about 40% between the widest and the narrowest sensor. For cross-dataset evaluation I use the ScanNet [6] validation frames converted to the same on-disk layout with `scripts/prepare_eval_datasets.py`.

### 4.2 Depth decoding

SUN RGB-D stores depth as 16-bit PNGs in which the millimetre value is rotated by three bits. I decode it as

$$
d = \frac{(v \gg 3) \;|\; (v \ll 13)}{1000} \quad \text{metres},
$$

with 16-bit arithmetic. Reading the raw value as millimetres gives depths about eight times too large. On 40 images per sensor I measured a mean decoded depth between 2.10 m and 2.89 m, and between 8% (Kinect v1) and 33% (RealSense) of the pixels are sensor holes with value zero.

### 4.3 Validity mask

A pixel takes part in the losses and the metrics only if

$$
d_{min} < d < d_{max}, \qquad d_{min} = 0.1\ \text{m}, \quad d_{max} = 10\ \text{m}.
$$

### 4.4 Loading and augmentation

```mermaid
flowchart TD
    A[RGB JPEG + depth PNG + intrinsics.txt] --> B[Decode depth to metres]
    B --> C[Resize to 240 x 320<br/>bilinear RGB, nearest depth, update K]
    C --> D{Training?}
    D -- no --> H[Sample: RGB, depth, K]
    D -- yes --> E[Random crop, scale 0.7 to 1.0<br/>shift principal point]
    E --> F[Horizontal flip, p = 0.5<br/>mirror principal point]
    F --> G[Brightness and contrast jitter, 0.8 to 1.2]
    G --> G2[Resize back to 240 x 320, update K]
    G2 --> H
    H --> I[Batch on device]
    I --> J[Ray map and 4-vector fx, fy, cx, cy from K]
```

RGB values are scaled to $[0, 1]$. Depth is resized with nearest-neighbour interpolation so that holes are not blended into valid depth.

---

## 5. Camera conditioning modules

### 5.1 Normalised intrinsics

All conditioning modules receive the intrinsics as a 4-vector that does not depend on the image resolution:

$$
\mathbf{k} = \left[ \frac{f_x}{W},\ \frac{f_y}{H},\ \frac{2 c_x}{W} - 1,\ \frac{2 c_y}{H} - 1 \right].
$$

### 5.2 Feature-wise Linear Modulation (FiLM)

FiLM [7] modulates each feature channel with a scale and a shift predicted from a conditioning input. I condition on $\mathbf{k}$:

$$
\text{FiLM}(\mathbf{F}; \mathbf{k})_c = \gamma_c(\mathbf{k})\, \mathbf{F}_c + \beta_c(\mathbf{k}).
$$

The generator in `src/layers/film_layer.h` is

$$
\mathbf{h}_1 = \text{ReLU}(\text{BN}(W_1 \mathbf{k})), \quad
\mathbf{h}_2 = \text{ReLU}(\text{BN}(W_2 \mathbf{h}_1)), \quad
\gamma = W_\gamma \mathbf{h}_2 + \mathbf{1}, \quad
\beta = W_\beta \mathbf{h}_2,
$$

with hidden sizes 128 and 256 and batch normalisation [8]. $W_\gamma$ and $W_\beta$ are initialised from $\mathcal{N}(0, 0.01^2)$, so the layer starts close to the identity.

```mermaid
flowchart LR
    K[k = fx/W, fy/H, cx, cy] --> M1[Linear 4 to 128<br/>BN, ReLU]
    M1 --> M2[Linear 128 to 256<br/>BN, ReLU]
    M2 --> G[Linear to C: gamma]
    M2 --> B[Linear to C: beta]
    F[Features B x C x H x W] --> X((x))
    G --> X
    X --> P((+))
    B --> P
    P --> O[Modulated features]
```

Two properties of my implementation are worth knowing:

- FiLM applies the same scale and shift at every spatial position, so it can express a global change such as "everything is farther" but not a position-dependent one. The ray map of Section 3 is the dense counterpart.
- The batch-normalisation layers of the generator are skipped when the batch contains a single sample. I therefore always evaluate with a batch size larger than one, and the diagnostics in Section 10 include a batch-size-one run to measure the effect.

### 5.3 Convolutional Block Attention Module (CBAM)

CBAM [9] refines a feature map with a channel attention followed by a spatial attention (`src/layers/spatial_attention.h`):

$$
\mathbf{M}_c = \sigma\big(\text{MLP}(\text{AvgPool}(\mathbf{F})) + \text{MLP}(\text{MaxPool}(\mathbf{F}))\big), \qquad \mathbf{F}' = \mathbf{M}_c \odot \mathbf{F},
$$

$$
\mathbf{M}_s = \sigma\big(\text{Conv}_{7 \times 7}([\text{mean}_c(\mathbf{F}');\ \text{max}_c(\mathbf{F}')])\big), \qquad \mathbf{F}'' = \mathbf{M}_s \odot \mathbf{F}'.
$$

The shared MLP reduces the channels by a factor of 16. CBAM does not receive the camera; it is a generic refinement module.

### 5.4 Perspective Correction Layer (PCL)

The PCL in `src/layers/pcl_layer.h` is a spatial transformer [10] whose localisation network also sees the camera. It predicts one affine warp per image and resamples the feature map with it:

1. Global average pooling of the features gives a vector $\mathbf{g} \in \mathbb{R}^C$.
2. An MLP with two hidden layers of 128 units maps $[\mathbf{g};\ \mathbf{k}]$ to six parameters $(s_x, s_y, t_x, t_y, \theta, \kappa)$.
3. The sampling matrix is
$$
\Theta = \begin{bmatrix} s_x \cos\theta & -\sin\theta + \kappa & t_x \\ \sin\theta & s_y \cos\theta & t_y \end{bmatrix}.
$$
4. The output is the bilinear resampling of the input on the grid $\Theta\,[x, y, 1]^\top$ in normalised coordinates, with zero padding.

The last linear layer has zero weights and the bias $(1, 1, 0, 0, 0, 0)$, so the layer is the identity at initialisation.

I want to be precise about what this layer is. It is a learned global affine warp conditioned on the camera. It is not an analytic rectification derived from $K$, and the ray-direction argument of its `forward` function is currently unused.

---

## 6. Network architectures

All networks are encoder-decoder networks with skip connections in the style of U-Net [11]. A block is two 3 x 3 convolutions, each followed by batch normalisation [8] and ReLU. Downsampling is 2 x 2 max pooling, upsampling is a 2 x 2 transposed convolution. The output is

$$
\hat{d} = d_{max} \cdot \sigma(\text{Conv}_{1 \times 1}(\mathbf{F})), \qquad d_{max} = 10\ \text{m},
$$

so predictions are bounded to $(0, d_{max})$.

| Model (`bench --model`) | Camera input | Levels | Parameters, 32 features | Parameters, 64 features |
|---|---|---|---|---|
| `baseline` | none | 4 + bottleneck | 7.76 M | 31.04 M |
| `intrinsics` | FiLM in every block | 4 + bottleneck | 8.83 M | 32.86 M |
| `intrinsics_att` | FiLM in every block, CBAM in the decoder | 4 + bottleneck | 8.84 M | 32.91 M |
| `geometry_light` | rays + FiLM + PCL + CBAM | 4 + bottleneck | 9.02 M | 33.28 M |
| `geometry` | rays + FiLM + PCL + CBAM | 5 + bottleneck | 33.47 M | 129.07 M |

The parameter counts are the ones reported by `bench` at start-up.

### 6.1 Baseline U-Net

`src/models/baseline_unet.h`. The network sees only the RGB image. It is the reference that every camera-aware variant has to beat.

### 6.2 Intrinsics-conditioned U-Net

`src/models/intrinsics_unet.h`. Every block of the baseline is replaced by

$$
\text{Conv} \rightarrow \text{BN} \rightarrow \text{ReLU} \rightarrow \text{FiLM}(\cdot\,; \mathbf{k}) \rightarrow \text{Conv} \rightarrow \text{BN} \rightarrow \text{ReLU},
$$

in the encoder, the bottleneck and the decoder. `IntrinsicsAttentionUNet` adds a CBAM after each decoder block.

### 6.3 Geometry-aware network

`src/models/geometry_aware_network.h`. This network combines all three mechanisms.

```mermaid
flowchart TD
    RGB[RGB 3 x H x W] --> CAT[Concatenate: 6 channels]
    RAY[Ray map 3 x H x W] --> CAT
    CAT --> E1[Encoder block 1<br/>Conv, FiLM, Conv]
    E1 --> E2[Encoder blocks 2..N<br/>MaxPool, Conv, FiLM, Conv, CBAM]
    E2 --> BN[Bottleneck<br/>MaxPool, Conv, FiLM, Conv, CBAM]
    BN --> U[Transposed convolution x2]
    U --> P[PCL: affine warp from pooled features and k]
    P --> C2[Concatenate with skip]
    E2 -. skip .-> C2
    E1 -. skip .-> C2
    C2 --> D[Conv, FiLM, Conv, CBAM]
    D -->|repeat per level| U
    D --> OUT[1 x 1 Conv, sigmoid x d_max]
    KV[k = normalised intrinsics] --> E1
    KV --> E2
    KV --> BN
    KV --> P
    KV --> D
```

Details that matter when reading results:

- The ray map enters only at the first block. Deeper blocks receive the camera through FiLM.
- The PCL warps the upsampled decoder features before they are concatenated with the skip connection. The skip features are not warped.
- `geometry` has one more resolution level than the other networks and therefore about four times as many parameters at the same width. For a comparison at equal capacity I use `geometry_light`, which has the same depth as the baseline.

---

## 7. Loss functions

With $g_i = \log \hat{d}_i - \log d_i$ over the $N$ valid pixels of a batch, the total loss in `CombinedDepthLoss` is

$$
L = 1.0 \cdot L_{si} + 0.1 \cdot L_{grad} + 0.001 \cdot L_{smooth} + 0.01 \cdot L_{point}.
$$

### 7.1 Scale-invariant logarithmic loss

From Eigen et al. [12]:

$$
L_{si} = \frac{1}{N} \sum_i g_i^2 - \frac{\lambda}{N^2} \Big( \sum_i g_i \Big)^2, \qquad \lambda = 0.5 .
$$

With $\lambda = 1$ the loss ignores a global scale error completely; with $\lambda = 0$ it is a plain log-space L2 loss. I use $\lambda = 0.5$ as in [12], which keeps half of the penalty on global scale. This matters here because metric scale is the quantity a camera-aware model is supposed to get right.

### 7.2 Multi-scale gradient matching loss

From Ranftl et al. [13]. On $K = 4$ scales, each one half the resolution of the previous, I compare the spatial gradients of the log-depth difference $R^k = \log \hat{d}^k - \log d^k$:

$$
L_{grad} = \frac{1}{K} \sum_{k=1}^{K} \frac{1}{M_k} \sum_i \big( |\nabla_x R_i^k| + |\nabla_y R_i^k| \big).
$$

Two details of my implementation:

- A gradient is only counted when both pixels of the finite difference are valid.
- Coarser scales are built with a masked average, so sensor holes do not leak into valid depth. A coarse pixel is valid when more than half of its source pixels are valid.

I work in log depth, whereas [13] defines the loss on disparity after scale and shift alignment.

### 7.3 Edge-aware smoothness loss

From Godard et al. [14]. Depth gradients are penalised unless they coincide with image gradients:

$$
L_{smooth} = \frac{1}{N} \sum_i |\partial_x \tilde{d}_i|\, e^{-|\partial_x I_i|} + |\partial_y \tilde{d}_i|\, e^{-|\partial_y I_i|}, \qquad \tilde{d} = \hat{d} / \text{mean}(\hat{d}).
$$

I use first-order depth gradients and normalise the depth by its image mean so that the term does not favour small depths. This term is computed on all pixels, because it only needs the prediction and the image.

### 7.4 Back-projected point loss

This term is called `ReprojectionLoss` in the code. It back-projects prediction and ground truth with the same intrinsics (Section 2.2) and penalises the Euclidean distance between the two points:

$$
L_{point} = \frac{1}{N} \sum_i \big\| \mathbf{P}(u_i, v_i, \hat{d}_i) - \mathbf{P}(u_i, v_i, d_i) \big\|_2
= \frac{1}{N} \sum_i |\hat{d}_i - d_i| \sqrt{x_i^2 + y_i^2 + 1}.
$$

The second form follows directly from the back-projection equations. It shows what the term really is: an L1 loss on depth that weights each pixel by the length of its un-normalised ray, so errors towards the image border count more, and the weight depends on the field of view. Supervising depth in 3D space rather than in the image plane follows the idea of Yin et al. [15], who build their loss on the reconstructed point cloud. My term is simpler than theirs: it compares corresponding points and does not use surface normals. It does not involve a second view, so it is not a photometric reprojection error.

---

## 8. Optimisation

The `bench` trainer applies the following recipe, with the values from `configs/train_config_m4pro.yaml`.

| Setting | Value | Source |
|---|---|---|
| Optimiser | AdamW, $\beta = (0.9, 0.999)$, weight decay $10^{-5}$ | Kingma and Ba [16], Loshchilov and Hutter [17] |
| Learning rate | $2 \times 10^{-4}$ | |
| Warm-up | linear over the first 2 epochs, per step | |
| Decay | multiply by 0.5 every 10 epochs | |
| Gradient clipping | global norm 1.0 | Pascanu et al. [18] |
| Batch size | 16, shuffled every epoch, last incomplete batch dropped | |
| Input size | 240 x 320 | |

```mermaid
flowchart TD
    S[Start of epoch] --> SH[Shuffle indices, build batches]
    SH --> L[Loader threads decode and augment<br/>bounded prefetch queue]
    L --> F[Forward: model of RGB, rays, k]
    F --> M[Validity mask from ground truth]
    M --> LO[Combined loss]
    LO --> CK{Loss finite?}
    CK -- no --> SK[Skip batch, count it]
    CK -- yes --> BW[Backward, clip gradient norm to 1.0]
    BW --> ST[AdamW step with scheduled learning rate]
    ST --> MORE{More batches?}
    SK --> MORE
    MORE -- yes --> L
    MORE -- no --> V[Every 5 epochs: metrics on 500 test images]
    V --> E{More epochs?}
    E -- yes --> S
    E -- no --> FIN[Save checkpoint, full evaluation, diagnostics]
```

The older `train` executable uses Adam with a constant learning rate, builds only the baseline model and does not shuffle. I keep it for the TensorBoard integration; all model comparisons use `bench`.

---

## 9. Evaluation metrics

I use the standard metrics introduced by Eigen et al. [12]. For the valid pixels of one image, with prediction $\hat{d}_i$ clamped to $[d_{min}, d_{max}]$:

| Metric | Definition | Better |
|---|---|---|
| AbsRel | $\frac{1}{N} \sum_i \lvert \hat{d}_i - d_i \rvert / d_i$ | lower |
| RMSE | $\sqrt{\frac{1}{N} \sum_i (\hat{d}_i - d_i)^2}$ | lower |
| log10 | $\frac{1}{N} \sum_i \lvert \log_{10} \hat{d}_i - \log_{10} d_i \rvert$ | lower |
| $\delta_j$ | fraction of pixels with $\max(\hat{d}_i / d_i,\ d_i / \hat{d}_i) < 1.25^j$, $j = 1, 2, 3$ | higher |
| SILog | $100 \sqrt{\frac{1}{N} \sum_i g_i^2 - (\frac{1}{N} \sum_i g_i)^2}$ | lower |

Each metric is computed per image and then averaged over the images of the evaluation set. Images with fewer than 100 valid pixels are skipped. Results are reported for the whole set and per sensor.

To separate a wrong global scale from wrong scene structure I report three more numbers per image:

- **Scale error**: $\lvert \log(\text{median}(\hat{d}) / \text{median}(d)) \rvert$.
- **AbsRel and $\delta_1$ after median scaling**: the prediction is multiplied by $\text{median}(d) / \text{median}(\hat{d})$ before the metric is computed. Median scaling is the alignment introduced by Zhou et al. [19] for evaluating depth that is only defined up to scale.

A camera-aware model should mainly improve the scale error; the median-scaled metrics show whether the structure changed as well.

---

## 10. Camera-awareness diagnostics

Average accuracy on a test set that shares its cameras with the training set says little about whether a network uses the camera. `bench` therefore runs three controlled experiments on 1,000 evenly spaced test images.

```mermaid
flowchart LR
    T[Test image, depth, K] --> Z[Zoom test<br/>centre crop by z, resize back<br/>K updated: f times z]
    T --> P[Intrinsics perturbation<br/>image unchanged<br/>network receives f times s]
    T --> B[Batch size 1<br/>same images, one per batch]
    Z --> M[Metrics, scale error, mean prediction]
    P --> M
    B --> M
```

**Zoom test.** A centre crop by a factor $z \in \{1.25, 1.5, 2\}$ followed by a resize to the input size multiplies the focal length by $z$ (Section 2.4) and leaves the metric depth of every remaining pixel unchanged. A network that understands the camera keeps its accuracy; a network that relies on apparent object size predicts depths that are too small by up to a factor $z$. I also run $z = 1.5$ while telling the network the original focal length, which isolates the contribution of the camera input.

**Intrinsics perturbation.** The image is unchanged and the focal length given to the network is multiplied by $s \in \{0.5, 0.75, 1.5, 2\}$. By the argument of Section 2.3 the ideal response is a mean prediction that scales with $s$. No response at all means the network ignores its camera input. For the baseline the response is zero by construction, which serves as a check of the experiment.

**Batch size 1.** The same images are evaluated one at a time. Any difference from the batched result exposes code paths that depend on the batch size (Section 5.2).

---

## 11. References

Only peer-reviewed publications are listed.

1. Z. Zhang. A flexible new technique for camera calibration. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22(11):1330-1334, 2000.
2. J. M. Fácil, B. Ummenhofer, H. Zhou, L. Montesano, T. Brox, J. Civera. CAM-Convs: Camera-aware multi-scale convolutions for single-view depth. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.
3. W. Yin, C. Zhang, H. Chen, Z. Cai, G. Yu, K. Wang, X. Chen, C. Shen. Metric3D: Towards zero-shot metric 3D prediction from a single image. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023.
4. L. Piccinelli, Y.-H. Yang, C. Sakaridis, M. Segu, S. Li, L. Van Gool, F. Yu. UniDepth: Universal monocular metric depth estimation. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024.
5. S. Song, S. P. Lichtenberg, J. Xiao. SUN RGB-D: A RGB-D scene understanding benchmark suite. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015.
6. A. Dai, A. X. Chang, M. Savva, M. Halber, T. Funkhouser, M. Nießner. ScanNet: Richly-annotated 3D reconstructions of indoor scenes. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017.
7. E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville. FiLM: Visual reasoning with a general conditioning layer. *AAAI Conference on Artificial Intelligence*, 2018.
8. S. Ioffe, C. Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. *International Conference on Machine Learning (ICML)*, 2015.
9. S. Woo, J. Park, J.-Y. Lee, I. S. Kweon. CBAM: Convolutional block attention module. *European Conference on Computer Vision (ECCV)*, 2018.
10. M. Jaderberg, K. Simonyan, A. Zisserman, K. Kavukcuoglu. Spatial transformer networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.
11. O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional networks for biomedical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2015.
12. D. Eigen, C. Puhrsch, R. Fergus. Depth map prediction from a single image using a multi-scale deep network. *Advances in Neural Information Processing Systems (NeurIPS)*, 2014.
13. R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun. Towards robust monocular depth estimation: Mixing datasets for zero-shot cross-dataset transfer. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 44(3):1623-1637, 2022.
14. C. Godard, O. Mac Aodha, G. J. Brostow. Unsupervised monocular depth estimation with left-right consistency. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017.
15. W. Yin, Y. Liu, C. Shen, Y. Yan. Enforcing geometric constraints of virtual normal for depth prediction. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019.
16. D. P. Kingma, J. Ba. Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*, 2015.
17. I. Loshchilov, F. Hutter. Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*, 2019.
18. R. Pascanu, T. Mikolov, Y. Bengio. On the difficulty of training recurrent neural networks. *International Conference on Machine Learning (ICML)*, 2013.
19. T. Zhou, M. Brown, N. Snavely, D. G. Lowe. Unsupervised learning of depth and ego-motion from video. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017.
