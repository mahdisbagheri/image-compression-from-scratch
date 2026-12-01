# Image Compression with a Neural Network from Scratch

Block-based grayscale image reconstruction using a shallow autoencoder with explicitly implemented forward propagation, backpropagation and SGD. PyTorch is used for CUDA tensor operations, without autograd or built-in optimizers.

## Dataset and preprocessing

- 91 source images: 77 training and 14 validation; 5 independent test images.
- Grayscale images resized to 256 × 256 and normalized to [0, 1].
- Non-overlapping image blocks are flattened, reconstructed and reassembled.
- Image-level splitting is performed before block extraction.

## Architecture and training

`Input block → Sigmoid encoder → Latent representation → Sigmoid decoder`

| Parameter | Value |
|---|---|
| Loss | MSE |
| Learning rate | 0.35 |
| Batch size | 512 |
| Maximum epochs | 100 |
| Momentum | 0 or 0.9 |
| Early-stopping patience | 12 |

## Experimental results

### Hidden width — 8 × 8 blocks

| Hidden units | Dimensionality ratio | Test PSNR (dB) |
|---|---:|---:|
| 4 | 16:1 | 21.018 |
| 16 | 4:1 | 21.760 |
| 32 | 2:1 | 21.819 |

### Block size — 16 hidden units

| Block size | Dimensionality ratio | Test PSNR (dB) |
|---|---:|---:|
| 4 × 4 | 1:1 | 29.122 |
| 8 × 8 | 4:1 | 21.760 |
| 16 × 16 | 16:1 | 15.087 |

### Effect of momentum — 8 × 8 blocks

| Optimizer | Validation MSE | Test PSNR (dB) |
|---|---:|---:|
| SGD | 0.012638 | 21.760 |
| SGD + momentum | 0.005628 | 27.403 |

Momentum improves mean test PSNR by 5.643 dB at the same epoch budget.

## Getting started

Install CUDA-enabled PyTorch, NumPy, Matplotlib, Pillow and Jupyter. Place the original JPG images in `data/TrainSet/` and `data/TestSet/`, then run [image_compression.ipynb](image_compression.ipynb). Source images and weights are not included.

## Limitations

The dimensionality ratio is not a measured file compression ratio. Only five test images were evaluated, and all recorded runs reached the epoch limit. Results are from the original experiment.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Dataset configuration and validation checks

Set `PROJECT_DATA_DIR` to the directory containing the input data; `data/` is the standard location (legacy paths remain supported where applicable). Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests validate notebook syntax and selected numerical/model behavior without full dataset training.
