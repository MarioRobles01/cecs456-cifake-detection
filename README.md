# CECS 456 Final Project - AI-Generated Image Detection

Mario Robles - CECS 456, Fall 2026

This project trains two models to tell if an image is real or AI-generated using the CIFAKE dataset.
I compared a custom CNN trained from scratch with a fine-tuned ResNet18, then tested how they do
when the test images are JPEG compressed, blurred, or have noise added.

## Dataset
CIFAKE from Kaggle: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

60,000 real images (from CIFAR-10) and 60,000 fake images (made with Stable Diffusion), all 32x32.
The notebook downloads it automatically with kagglehub.

## How to run
**Colab:** open `cifake_detection.ipynb`, set the runtime to T4 GPU, and click Run all.

**Locally:** run `pip install -r requirements.txt`, then open the notebook in Jupyter or VS Code and run all cells.

It takes about 25-40 minutes with a GPU. Without a GPU it can take a few hours. I personally ran it on both to see which was better and running it local was more reliable.

If you're on a Mac and get an SSL certificate error when the ResNet18 weights download,
run the cell right before the ResNet18 cell first.

## Results (test accuracy)

| Test set | Custom CNN | ResNet18 |
|---|---|---|
| Clean | 95.89% | 96.74% |
| JPEG (q=50) | 92.65% | 93.88% |
| Blur (sigma=1) | 57.32% | 63.68% |
| Noise (std=0.05) | 89.50% | 84.21% |

Both models do well on clean images, but a small blur drops them to around 57-64%.
F1 and ROC-AUC are in the notebook and the report.
Results may be slightly different each run.
