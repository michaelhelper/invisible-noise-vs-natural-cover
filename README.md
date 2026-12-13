# Invisible Noise vs. Natural Cover

Code for my CSCI 6960 (Security and Privacy in Machine Learning, RPI, Fall 2026) final project, "Invisible Noise vs. Natural Cover: Comparing Adversarial Attacks on Aerial Tree Detection".

The project attacks the pretrained DeepForest tree detector with pixel attacks (PGD, FGSM) and with optimized clouds and shadows, and compares them on recall, count error and visible change (1 - SSIM).

## Notebooks

| Notebook | What it runs | GPU used |
|---|---|---|
| `notebooks/experiments_1_to_3.ipynb` | Clean baseline, Experiment 1 (PGD, FGSM, random noise), Experiment 2 (clouds and shadows), Experiment 3 (JPEG compression), the covered tree check and the figures | A100 |
| `notebooks/experiment_4_keep_trees.ipynb` | Experiment 4 (clouds optimized to keep trees visible) | L4 |

The notebooks keep their outputs from the runs used in the report.

## Running

Both notebooks are written for Google Colab with a GPU runtime.

1. Open a notebook in Colab and pick a GPU runtime.
2. Run all cells. The notebook mounts Google Drive and saves data and results to `MyDrive/tree_attack`.
3. The first run downloads the datasets from Zenodo:
   - NeonTreeEvaluation: https://zenodo.org/records/5914554
   - ReforesTree: https://zenodo.org/records/6813783
4. Results are saved as CSVs and PNGs in `MyDrive/tree_attack/full_run`.

Experiment 4 reads `exp2.csv` from Experiment 2 for its comparison table, so run `experiments_1_to_3.ipynb` first.

The full run of Experiments 1 to 3 took about 7 hours on an A100.

## Main settings

- Model: `weecology/deepforest-tree` through `deepforest==2.1.0`
- Data: 150 NEON images and 100 ReforesTree tiles (ReforesTree downsampled 5x to about 10 cm per pixel)
- Loss: sum of tree scores above 0.05 before non-max suppression
- PGD: 40 steps, step size eps/4, eps from 1/255 to 8/255. FGSM: one step of size eps
- Clouds and shadows: 3 Gaussian blobs (size 10-30% of the image width, opacity 0.3-0.9), Adam with lr 0.1 for 60 steps, 2 random starts, coverage from 5% to 30%
- A tree is found if a box with score above 0.1 overlaps it with IoU of at least 0.4

## License

MIT, see `LICENSE`.
