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
| Pinhole back-projection and ray directions | `src/layers/camera_utils.h`, `src/preprocessing/ray_direction_computer.cpp` | `tests/test_dataloader.cpp`: rays equal $K^{-1}[u, v, 1]^\top$ for the final intrinsics and have unit norm; `tests/test_models.cpp`: downsampled rays match the rays of the block centres |
| SUN RGB-D loading, depth decoding, split | `src/data/sunrgbd_loader.cpp` | `tests/test_dataloader.cpp` (split sizes 5,285 / 5,050, no overlap, plausible depth); audit of all 10,335 images (Section 4.2) |
| Resize, crop and flip with matching intrinsics | `src/data/sunrgbd_loader.cpp` | `tests/test_dataloader.cpp`; comparison of loader outputs with the raw files (Section 4.5) |
| FiLM, CBAM, perspective correction layer | `src/layers/` | `tests/test_models.cpp` (shape, identity initialisation, finite outputs, batch-size independence) |
| Baseline, intrinsics-conditioned and geometry-aware networks | `src/models/` | `tests/test_models.cpp` (forward and backward pass, initial depth prior) and end-to-end training with `bench` |
| Losses | `src/loss/depth_loss.h` | `tests/test_models.cpp` (masking, point loss against an explicit back-projection); components logged during training |
| Training loop, metrics and diagnostics | `src/training/depth_engine.h` | Shared by `train`, `bench` and `evaluate`, so all three measure in the same way; the batch-size-one diagnostic reproduces the batched result |

All 18 tests in `tests/test_models.cpp` and all checks in `tests/test_dataloader.cpp` pass.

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
| Resize by $(s_x, s_y)$ | $f_x \leftarrow s_x f_x$, $c_x \leftarrow s_x (c_x + \tfrac12) - \tfrac12$, $f_y \leftarrow s_y f_y$, $c_y \leftarrow s_y (c_y + \tfrac12) - \tfrac12$ |
| Crop with offset $(x_0, y_0)$ | $c_x \leftarrow c_x - x_0$, $c_y \leftarrow c_y - y_0$ |
| Horizontal flip, width $W$ | $c_x \leftarrow W - c_x - 1$ |

Pixel centres have integer coordinates, so pixel $u$ covers the interval $[u - \tfrac12, u + \tfrac12]$. A resize maps the centre $u$ to $s_x (u + \tfrac12) - \tfrac12$, and the principal point moves in the same way. The images of the four sensors do not have the 4:3 aspect ratio of the network input, so $s_x \neq s_y$ and the two focal lengths are scaled separately.

A crop followed by a resize to the input size increases the effective focal length. Random-crop augmentation is the only source of focal-length variation beyond the cameras of the dataset (Section 4.1).

---

## 3. Ray directions

For each pixel I compute the unit viewing ray

$$
\mathbf{r}_{uv} = \frac{1}{\sqrt{x^2 + y^2 + 1}} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix},
\qquad x = \frac{u - c_x}{f_x}, \quad y = \frac{v - c_y}{f_y},
$$

with integer pixel indices $u \in [0, W)$ and $v \in [0, H)$. The ray map has three channels, depends only on $K$, and is a dense per-pixel encoding of the camera. Dense per-pixel camera encodings were introduced for depth by CAM-Convs [2] and are also what UniDepth [4] conditions its depth decoder on.

There are two implementations with the same convention:

- `raysFromIntrinsics` in `src/layers/camera_utils.h` computes the ray map from the final $K$ of each sample, after crop, flip and resize. The loader and the training engine both use it, so the rays always match the image the network sees.
- `RayDirectionComputer::computeRayDirections` (Eigen) with the `preprocess_rays` tool writes ray maps to disk. Training does not read these files.

**Rays at lower resolutions.** The perspective correction layer (Section 5.4) needs the rays of a feature map that is $k$ times smaller than the image. The normalised coordinates $(x, y) = (r_x / r_z,\ r_y / r_z)$ are linear in the pixel coordinates, so their average over a $k \times k$ block is exactly the coordinate of the block centre. `downsampleRays` averages $(x, y)$ and normalises again, which gives the unit ray through the centre of every feature cell. Averaging the unit vectors directly would not give unit vectors.

---

## 4. Data pipeline

### 4.1 Dataset

I train on SUN RGB-D [5], which contains 10,335 RGB-D images from four sensors. The counts below are from `data/manifests/sunrgbd_split.json`, which carries the official split.

| Sensor | Train | Test | Image size | $f_x / W$ (median) | Distinct $K$ |
|---|---|---|---|---|---|
| Kinect v1 (`kv1`) | 1,073 | 930 | 561 x 427 | 0.925 | 2 |
| Kinect v2 (`kv2`) | 1,924 | 1,860 | 730 x 530 | 0.725 | 1 |
| RealSense (`realsense`) | 587 | 572 | 681 x 531 | 1.019 | 2 |
| Xtion (`xtion`) | 1,701 | 1,688 | 591 x 441 | 0.965 | 3 |
| Total | 5,285 | 5,050 | | | 8 |

The normalised focal length differs by about 40% between the widest and the narrowest sensor, but the whole dataset contains only eight different intrinsic matrices. The intrinsics therefore identify the sensor, and a network could use them to learn one depth bias per sensor instead of the relation of Section 2.3. The random crop of Section 4.4 turns the eight focal lengths into a continuous range, which is why I keep it enabled for every model that receives the camera.

For cross-dataset evaluation I use the ScanNet [6] validation frames converted to the same on-disk layout with `scripts/prepare_eval_datasets.py`.

### 4.2 Depth decoding

SUN RGB-D stores depth as 16-bit PNGs in which the millimetre value is rotated by three bits. I decode it as

$$
d = \frac{(v \gg 3) \;|\; (v \ll 13)}{1000} \quad \text{metres},
$$

with 16-bit arithmetic. Reading the raw value as millimetres gives depths about eight times too large.

I checked the decoded depth of all 10,335 images:

| Sensor | Median depth of an image (median over images) | Sensor holes (median share of pixels) |
|---|---|---|
| Kinect v1 | 2.31 m | 6% |
| Kinect v2 | 2.06 m | 21% |
| RealSense | 1.86 m | 31% |
| Xtion | 2.16 m | 2% |

Every image has one RGB file and one depth file of the same size and a well-formed intrinsics matrix without skew. Fewer than 0.01% of the valid pixels reach the 10 m limit of Section 4.3, and no image has fewer than 100 valid pixels. I load the raw depth (`depth/`), not the inpainted version (`depth_bfx/`), so that the network is never supervised with filled-in values; holes have the value zero and are masked.

### 4.3 Validity mask

A pixel takes part in the losses and the metrics only if

$$
d_{min} < d < d_{max}, \qquad d_{min} = 0.1\ \text{m}, \quad d_{max} = 10\ \text{m}.
$$

### 4.4 Loading and augmentation

```mermaid
flowchart TD
    A[RGB JPEG + depth PNG + intrinsics.txt] --> B[Decode depth to metres]
    B --> D{Training split and<br/>augmentation enabled?}
    D -- yes --> E[Random crop at native resolution<br/>scale 0.7 to 1.0, shift principal point]
    E --> F[Horizontal flip, p = 0.5<br/>mirror principal point]
    F --> G[Brightness and contrast jitter, 0.8 to 1.2]
    G --> C
    D -- no --> C[Resize once to 240 x 320<br/>anti-aliased bilinear RGB<br/>nearest depth through pixel centres<br/>update K]
    C --> H[Sample: RGB, depth, K]
    H --> I[Batch on device]
    I --> J[Ray map and 4-vector fx, fy, cx, cy from K]
```

RGB values are scaled to $[0, 1]$. I augment at the native resolution and resize once, so a crop does not throw away resolution that is then interpolated back. A crop that keeps a share $s \in [0.7, 1]$ of each side multiplies the focal length of the resized image by $1 / s$, between 1.0 and 1.43.

Two details of the resize matter for the registration between image, depth and camera:

- The images are reduced by a factor of about two. Plain bilinear sampling reads only the four nearest source pixels and aliases fine texture, so I apply the bilinear filter with anti-aliasing.
- Depth is resized with nearest-neighbour sampling, so that no depth is invented across object boundaries or sensor holes. Target pixel $i$ takes the source pixel under its centre, $\lfloor (i + \tfrac12) / s \rfloor$, which is the convention of the image resize and of the intrinsics update in Section 2.4 (`resizeNearestCentre` in `src/layers/camera_utils.h`). Taking the top-left source pixel $\lfloor i / s \rfloor$ instead shifts the depth map by up to one source pixel against the image.

### 4.5 Verification against the raw files

To check the loader independently of its own code I wrote 40 plain and 80 augmented samples to disk and reconstructed each one from the raw files, using only the intrinsics that the loader returned. For an output pixel $(u', v')$ the returned $K'$ gives normalised coordinates $(x, y)$, and the original $K$ maps these back to a pixel of the raw image ($x$ is negated for a flipped sample).

| Check | Result |
|---|---|
| Loader depth equals the raw depth at the pixel predicted by $K'$ (within 2 cm) | 100.00% of the valid pixels for plain samples, 99.99% for augmented samples |
| Pattern of sensor holes | identical |
| Rays against $K'^{-1}[u, v, 1]^\top$ | maximum error $1.2 \times 10^{-7}$ |
| Flipped samples | 41 of 80, all consistent with the mirrored principal point |
| Focal-length factor of the crop | 1.00 to 1.43, as configured |

With the top-left sampling described above the first number was 92%, which is how I found that error.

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
\mathbf{h}_1 = \text{ReLU}(W_1 \mathbf{k} + \mathbf{b}_1), \quad
\mathbf{h}_2 = \text{ReLU}(W_2 \mathbf{h}_1 + \mathbf{b}_2), \quad
\gamma = W_\gamma \mathbf{h}_2 + \mathbf{1}, \quad
\beta = W_\beta \mathbf{h}_2,
$$

with hidden sizes 128 and 256. $W_\gamma$ and $W_\beta$ are initialised from $\mathcal{N}(0, 0.01^2)$, so the layer starts close to the identity.

```mermaid
flowchart LR
    K[k = fx/W, fy/H, cx, cy] --> M1[Linear 4 to 128<br/>ReLU]
    M1 --> M2[Linear 128 to 256<br/>ReLU]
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
- The generator has no batch normalisation. The modulation of one image must depend only on the camera of that image. With batch statistics in the generator it would also depend on which other cameras are in the batch, and the prediction would change with the batch size. `tests/test_models.cpp` checks that the prediction of an image is the same alone and inside a batch, and the diagnostics in Section 10 repeat the check on real data.

### 5.3 Convolutional Block Attention Module (CBAM)

CBAM [9] refines a feature map with a channel attention followed by a spatial attention (`src/layers/spatial_attention.h`):

$$
\mathbf{M}_c = \sigma\big(\text{MLP}(\text{AvgPool}(\mathbf{F})) + \text{MLP}(\text{MaxPool}(\mathbf{F}))\big), \qquad \mathbf{F}' = \mathbf{M}_c \odot \mathbf{F},
$$

$$
\mathbf{M}_s = \sigma\big(\text{Conv}_{7 \times 7}([\text{mean}_c(\mathbf{F}');\ \text{max}_c(\mathbf{F}')])\big), \qquad \mathbf{F}'' = \mathbf{M}_s \odot \mathbf{F}'.
$$

The shared MLP reduces the channels by a factor of 16. CBAM does not receive the camera; it is a generic refinement module, and I can switch it off to measure the camera components alone (Section 6.3).

### 5.4 Perspective Correction Layer (PCL)

The PCL in `src/layers/pcl_layer.h` is a residual block [10] that corrects a feature map with the viewing ray of every feature cell:

$$
\mathbf{F}' = \mathbf{F} + W_2\, \text{ReLU}\big(\text{BN}(W_1 [\mathbf{F};\ \mathbf{R}])\big).
$$

$\mathbf{R}$ is the ray map at the resolution of $\mathbf{F}$ (Section 3), $W_1$ is a 3 x 3 convolution over the concatenation of features and rays, and $W_2$ is a 1 x 1 convolution. $W_2$ is initialised to zero, so the layer is the identity at initialisation and learns its correction during training.

```mermaid
flowchart LR
    F[Features B x C x h x w] --> CAT[Concatenate]
    R[Ray map B x 3 x H x W] --> DS[Rays of the cell centres<br/>B x 3 x h x w]
    DS --> CAT
    CAT --> C1[Conv 3 x 3, BN, ReLU]
    C1 --> C2[Conv 1 x 1<br/>zero initialised]
    F --> ADD((+))
    C2 --> ADD
    ADD --> O[Corrected features]
```

Feeding per-pixel camera maps to the decoder at every scale follows CAM-Convs [2]. Concatenating coordinate channels to the input of a convolution follows CoordConv [20].

I want to be precise about what this layer is. It is a learned, position-dependent correction that sees the camera through the rays. It is not an analytic rectification derived from $K$. It never resamples the feature map, so the features stay aligned with the skip connections and with the output pixels. It also adds parameters: 0.9 M of the 9.8 M parameters of the full model at 32 features.

---

## 6. Network architectures

All networks are encoder-decoder networks with skip connections in the style of U-Net [11]. A block is two 3 x 3 convolutions, each followed by batch normalisation [8] and ReLU. Downsampling is 2 x 2 max pooling, upsampling is a 2 x 2 transposed convolution. The output is

$$
\hat{d} = d_{max} \cdot \sigma(\text{Conv}_{1 \times 1}(\mathbf{F})), \qquad d_{max} = 10\ \text{m},
$$

so predictions are bounded to $(0, d_{max})$.

**Initial depth.** With a zero bias in the last convolution an untrained network predicts $d_{max} / 2 = 5$ m everywhere, about twice the typical indoor depth of Section 4.2. The first few hundred steps are then spent on moving one global scale. I initialise the bias to $\log(p / (1 - p))$ with $p = 0.25$, so that training starts at $d_{max} / 4 = 2.5$ m (`initDepthOutputBias` in `src/layers/depth_head.h`). This is the prior-probability initialisation that Lin et al. [21] use for the output of a detector.

All networks have four resolution levels and a bottleneck, with the same channel widths, so that a comparison isolates the camera components.

| Model (`bench --model`) | `train` config (`model.architecture`) | Camera input | Parameters, 32 features | Parameters, 64 features |
|---|---|---|---|---|
| `baseline` | `baseline_unet` | none | 7.76 M | 31.04 M |
| `intrinsics` | `intrinsics_unet` | FiLM in every block | 8.82 M | 32.85 M |
| `intrinsics_att` | `intrinsics_unet`, `use_attention: true` | FiLM in every block, CBAM in the decoder | 8.83 M | 32.90 M |
| `geometry_rays` | `geometry_aware`, `use_pcl: false`, `use_attention: false` | rays at the input + FiLM | 8.82 M | 32.86 M |
| `geometry_nopcl` | `geometry_aware`, `use_pcl: false` | rays + FiLM + CBAM | 8.88 M | 33.08 M |
| `geometry_noatt` | `geometry_aware`, `use_attention: false` | rays + FiLM + PCL | 9.71 M | 36.37 M |
| `geometry` | `geometry_aware` | rays + FiLM + PCL + CBAM | 9.77 M | 36.59 M |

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

`src/models/geometry_aware_network.h`. This network combines the three camera mechanisms: rays at the input, FiLM in every block and a PCL at every decoder scale. CBAM is an optional fourth component.

```mermaid
flowchart TD
    RGB[RGB 3 x H x W] --> CAT[Concatenate: 6 channels]
    RAY[Ray map 3 x H x W] --> CAT
    CAT --> E1[Encoder block 1<br/>Conv, FiLM, Conv]
    E1 --> E2[Encoder blocks 2 to 4<br/>MaxPool, Conv, FiLM, Conv, CBAM]
    E2 --> BN[Bottleneck<br/>MaxPool, Conv, FiLM, Conv, CBAM]
    BN --> U[Transposed convolution x2]
    U --> P[PCL: residual correction<br/>from features and rays at this scale]
    RAY --> P
    P --> C2[Concatenate with skip]
    E2 -. skip .-> C2
    E1 -. skip .-> C2
    C2 --> D[Conv, FiLM, Conv, CBAM]
    D -->|repeat for 4 scales| U
    D --> OUT[1 x 1 Conv, sigmoid x d_max]
    KV[k = normalised intrinsics] --> E1
    KV --> E2
    KV --> BN
    KV --> D
```

Details that matter when reading results:

- The ray map enters the encoder only at the first block. In the decoder the PCL adds the rays again at every scale. All blocks receive the camera through FiLM.
- The PCL corrects the upsampled decoder features before they are concatenated with the skip connection. It does not move features, so both inputs of the concatenation refer to the same pixels.
- `use_pcl` and `use_attention` switch the PCL and CBAM off. The four combinations are the models `geometry`, `geometry_noatt`, `geometry_nopcl` and `geometry_rays` of the table above. `geometry_rays` differs from `intrinsics` only by the three ray channels at the input.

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

`BackProjectionLoss` back-projects prediction and ground truth with the same intrinsics (Section 2.2) and penalises the Euclidean distance between the two points:

$$
L_{point} = \frac{1}{N} \sum_i \big\| \mathbf{P}(u_i, v_i, \hat{d}_i) - \mathbf{P}(u_i, v_i, d_i) \big\|_2
= \frac{1}{N} \sum_i |\hat{d}_i - d_i| \sqrt{x_i^2 + y_i^2 + 1}.
$$

The second form follows directly from the back-projection equations, because both points lie on the same viewing ray. It shows what the term really is: an L1 loss on depth in metres that weights each pixel by the length of its un-normalised ray, so errors towards the image border count more, and the weight depends on the field of view. `tests/test_models.cpp` checks the implementation against an explicit back-projection of both depth maps. Supervising depth in 3D space rather than in the image plane follows the idea of Yin et al. [15], who build their loss on the reconstructed point cloud. My term is simpler than theirs: it compares corresponding points and does not use surface normals. It does not involve a second view, so it is not a photometric reprojection error.

---

## 8. Optimisation

`train`, `bench` and `evaluate` share one training and evaluation engine (`src/training/depth_engine.h`). `train` reads a YAML configuration (`src/training/train_config.h`), `bench` takes the same settings from the command line. The values below are those of `configs/train_config_m4pro.yaml`.

| Setting | Value | Source |
|---|---|---|
| Optimiser | AdamW, $\beta = (0.9, 0.999)$, weight decay $10^{-5}$ (Adam and SGD with momentum are available) | Kingma and Ba [16], Loshchilov and Hutter [17] |
| Learning rate | $2 \times 10^{-4}$ | |
| Warm-up | linear from zero over the first 2 epochs, per step | |
| Decay | `step`: multiply by 0.5 every 10 epochs; `cosine`: half a cosine from the learning rate to `lr_min` over all epochs, without restarts; `none` | Loshchilov and Hutter [22] for the cosine schedule |
| Gradient clipping | global norm 1.0 | Pascanu et al. [18] |
| Batch size | 16, shuffled every epoch, last incomplete batch dropped | |
| Input size | 240 x 320 | |
| Early stopping | stop when the monitored validation metric (AbsRel) has not improved by $10^{-4}$ for 20 epochs | |

```mermaid
flowchart TD
    S[Start of epoch] --> SH[Shuffle indices, build batches]
    SH --> L[Loader threads decode and augment<br/>bounded prefetch queue]
    L --> F[Forward: model of RGB, rays, k]
    F --> M[Validity mask from ground truth]
    M --> LO[Combined loss]
    LO --> CK{Loss and gradient finite?}
    CK -- no --> SK[Skip batch, count it]
    CK -- yes --> BW[Backward, clip gradient norm to 1.0]
    BW --> ST[Optimiser step with scheduled learning rate]
    ST --> MORE{More batches?}
    SK --> MORE
    MORE -- yes --> L
    MORE -- no --> V{Validation epoch?}
    V -- yes --> VM[Metrics on the validation split<br/>save best.pt if the monitored metric improved]
    V -- no --> CP
    VM --> CP[Save last.pt with optimiser state<br/>append metrics to the CSV log]
    CP --> E{More epochs and<br/>no early stop?}
    E -- yes --> S
    E -- no --> FIN[Final evaluation and diagnostics]
```

Each loader thread has its own augmentation random stream derived from the seed. `last.pt` is written together with the optimiser state and the epoch counter, so `train --resume` continues the schedule where it stopped.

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

Average accuracy on a test set that shares its cameras with the training set says little about whether a network uses the camera. `bench` and `evaluate` therefore run three controlled experiments on 1,000 evenly spaced test images (`runDiagnostics` in `src/training/depth_engine.h`).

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

**Batch size 1.** The same images are evaluated one at a time. In evaluation mode the prediction of an image must not depend on the other images of the batch, so this run has to reproduce the batched result exactly. Any difference exposes a code path that depends on the batch size (Section 5.2).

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
10. K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016.
11. O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional networks for biomedical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2015.
12. D. Eigen, C. Puhrsch, R. Fergus. Depth map prediction from a single image using a multi-scale deep network. *Advances in Neural Information Processing Systems (NeurIPS)*, 2014.
13. R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun. Towards robust monocular depth estimation: Mixing datasets for zero-shot cross-dataset transfer. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 44(3):1623-1637, 2022.
14. C. Godard, O. Mac Aodha, G. J. Brostow. Unsupervised monocular depth estimation with left-right consistency. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017.
15. W. Yin, Y. Liu, C. Shen, Y. Yan. Enforcing geometric constraints of virtual normal for depth prediction. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019.
16. D. P. Kingma, J. Ba. Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*, 2015.
17. I. Loshchilov, F. Hutter. Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*, 2019.
18. R. Pascanu, T. Mikolov, Y. Bengio. On the difficulty of training recurrent neural networks. *International Conference on Machine Learning (ICML)*, 2013.
19. T. Zhou, M. Brown, N. Snavely, D. G. Lowe. Unsupervised learning of depth and ego-motion from video. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017.
20. R. Liu, J. Lehman, P. Molino, F. Petroski Such, E. Frank, A. Sergeev, J. Yosinski. An intriguing failing of convolutional neural networks and the CoordConv solution. *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.
21. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. Focal loss for dense object detection. *IEEE International Conference on Computer Vision (ICCV)*, 2017.
22. I. Loshchilov, F. Hutter. SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations (ICLR)*, 2017.
