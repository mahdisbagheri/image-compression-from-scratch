# Image Compression from Scratch

Block-based grayscale image reconstruction using a three-layer neural network with explicitly implemented forward propagation and backpropagation.

## Experiments
- Hidden widths: 4, 16 and 32.
- Block sizes: 4×4, 8×8 and 16×16.
- Standard SGD versus momentum SGD.

## Recorded results
For the 8×8, 16-hidden-unit comparison, momentum increased mean PSNR from 21.76 to 27.40 dB. The highest PSNR of 29.12 dB used a 1:1 dimensional ratio, not compression.

## Run
Install the notebook dependencies and supply the original training and test grayscale images in the directories specified in `image_compression.ipynb`. Run all cells to reproduce the experiments. Source images are not included.
