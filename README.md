# Scanner-Independent Medical Image Intelligence Using Adaptive Domain Generalization

A DIP (Digital Image Processing) project. A brain-MRI tumour classifier is trained on
images from some scanners and still works on a scanner it has **never seen**.

## The problem

A deep-learning model trained at one hospital often fails at another one. Every MRI
scanner has its own contrast, noise, resolution, coil bias field and artefacts
(the *domain shift*). The anatomy is the same, but the pixels are not:

![scanner gallery](figures/fig1_scanner_gallery.png)

**Domain generalisation (DG)**: train on scanners A, B and C and test on scanner D
without any images or labels from D during training. Every scanner takes a turn
as the unseen one (*leave-one-scanner-out*).

## Proposed method: Adaptive Domain Generalization (ADG)

```
           ┌──────────────── TRAINING (source scanners only) ────────────────┐
 raw MRI → │ 1. DIP harmonisation → 2. adaptive scanner augmentation          │
           │    (mask, NLM denoise,    (random scanner physics, RandConv,     │
           │     bias correction,       Fourier amplitude mixing)            │
           │     Nyul standardisation)                                       │
           │ 3. CNN + MixStyle + domain-adversarial head (gradient reversal) │
           └─────────────────────────────────────────────────────────────────┘
           ┌──────────────── TESTING (new, unseen scanner) ──────────────────┐
 new MRI → │ DIP harmonisation → CNN → 4. test-time adaptation (AdaBN+TENT)   │
           │                          → prediction + Grad-CAM explanation    │
           └─────────────────────────────────────────────────────────────────┘
```

| Stage | Technique | What it removes |
|---|---|---|
| 1. DIP harmonisation | Otsu foreground mask, Immerkær noise estimate + non-local-means denoising, homomorphic bias-field correction, Nyúl–Udupa histogram standardisation | noise, coil inhomogeneity, monotone intensity/gamma differences |
| 2. Adaptive augmentation | random scanner simulation (gamma, non-monotone contrast remapping, bias, blur, Rician noise), random convolutions, Fourier amplitude mixing between source scanners | teaches invariance to contrast, texture and low-frequency "style" |
| 3. Feature-level DG | MixStyle (mixes feature statistics) + DANN (scanner classifier behind gradient reversal) | features that reveal which scanner the image came from |
| 4. Test-time adaptation | AdaBN (re-estimate BatchNorm statistics) + TENT (entropy minimisation of BN parameters), with no labels | residual shift of the specific new scanner |

![DIP pipeline](figures/fig2_dip_pipeline.png)
![augmentations](figures/fig3_augmentations.png)

## Dataset

There are no public datasets in the box and nothing is downloaded. `scannerdg/phantom.py`
creates anatomical brain-slice phantoms (scalp, skull, CSF, gray/white matter, ventricles
and, for the tumour class, an irregular tumour with edema and sometimes a necrotic core).
`scannerdg/scanners.py` acquires each phantom through a **physics-inspired scanner model**:
tissue contrast weighting, gamma/sigmoid transfer curve, PSF blur, acquisition matrix with
Gibbs ringing, bias field, Rician noise, RF stripes and 8-bit quantisation.

| Scanner | Simulated characteristics |
|---|---|
| A | 3T, modern coil, high SNR (reference) |
| B | 1.5T, low SNR, strong coil bias, flat contrast |
| C | legacy 1.5T, low-resolution matrix, Gibbs ringing, sigmoid windowing |
| D | 3T other vendor, **inverted gray/white-matter contrast**, RF stripes, strong bias |

The dataset has 800 images per scanner (400 normal and 400 tumour), 3,200 in total, at 64×64.

### Using real data

Put images in `data/real/<scanner_or_hospital>/<class>/*.png`, for example
a multi-site brain-tumour MRI collection organised by acquisition site. Then run:

```powershell
python run_experiments.py --data data/real
```

Any number of sites and classes works. The pipeline is unchanged.

## Results (leave-one-scanner-out, accuracy on the unseen scanner)

| Method | Unseen A | Unseen B | Unseen C | Unseen D | **Mean** | Worst scanner |
|---|---|---|---|---|---|---|
| Baseline CNN (ERM) | 100.0% | 55.8% | 92.5% | 51.0% | **74.8%** | 51.0% |
| + DIP harmonisation | 99.2% | 95.2% | 90.4% | 60.8% | **86.4%** | 60.8% |
| + scanner augmentation | 99.4% | 91.0% | 99.5% | 81.5% | **92.8%** | 81.5% |
| + MixStyle + DANN | 98.9% | 93.1% | 99.9% | 83.9% | **93.9%** | 83.9% |
| + test-time adaptation (full ADG) | 98.9% | 95.6% | 100.0% | 92.6% | **96.8%** | 92.6% |

Every model reaches 97–99% on held-out images from the scanners it was trained on
(source validation). The table measures how much of that survives on a **new** scanner.

* The full method raises mean unseen-scanner accuracy from **74.8% to 96.8%**. The
  worst case rises from **51.0% to 92.6%**, and that worst case is what matters
  when a model is deployed at a new hospital.
* Scanner **D** (different vendor, inverted gray/white-matter contrast) breaks the
  baseline completely: 51.0%, which is chance. Each ADG stage adds accuracy:
  60.8% → 81.5% → 83.9% → **92.6%**.
* On scanner **B** (1.5T, noisy, strong bias), DIP harmonisation alone lifts the
  baseline from 55.8% to 95.2%. The full method reaches 95.6%.
* Scanners A and C are mild shifts, and the baseline already does well on them.
  ADG keeps them at 98.9–100%. On A it is 1.1 points below the baseline's 100%,
  which is the small cost of training for invariance.
* The baseline's AUC stays high (about 0.97) on unseen scanners while its accuracy collapses.
  It still ranks tumours above normals, but the scanner shift moves its decision
  threshold. Test-time adaptation (AdaBN + TENT) repairs exactly this.

Per-run numbers: [`results/results.csv`](results/results.csv).

![results](figures/fig4_results.png)

The t-SNE plot shows that the baseline's features cluster by scanner. With ADG,
the scanners mix and the classes separate:

![tsne](figures/fig5_tsne_features.png)

Grad-CAM on the unseen scanner shows where each model looks:

![gradcam](figures/fig6_gradcam.png)

## How to run

```powershell
pip install -r requirements.txt
python run_experiments.py          # creates the data (~1 min), trains every method on every fold (~45 min on CPU)
python make_figures.py             # writes all figures to figures/
python app.py                      # desktop demo (Tkinter)
python predict.py samples/scannerD_tumor.png
```

Quick test (about 5 minutes):

```powershell
python run_experiments.py --epochs 4 --targets D --methods erm adg
```

## Project structure

```
scannerdg/
  phantom.py         anatomical brain phantoms (tissue label maps)
  scanners.py        MRI scanner forward models (domain shift simulator)
  preprocessing.py   DIP harmonisation: mask, NLM, homomorphic bias correction, Nyul
  augment.py         random scanner, RandConv, Fourier amplitude mixing
  model.py           CNN + MixStyle + gradient-reversal domain head
  adapt.py           test-time adaptation: AdaBN + TENT
  train.py           leave-one-scanner-out training/evaluation
  explain.py         Grad-CAM
  inference.py       single-image inference
  data.py            synthetic dataset + loader for real folders
run_experiments.py   full benchmark -> results/results.csv, results/summary.md
make_figures.py      report figures -> figures/
app.py               desktop GUI demo
predict.py           command-line prediction
samples/             example images from each scanner
```

## References

1. Nyúl, Udupa, Zhang. *New variants of a method of MRI scale standardization.* IEEE TMI, 2000.
2. Buades, Coll, Morel. *A non-local algorithm for image denoising.* CVPR, 2005.
3. Ganin et al. *Domain-adversarial training of neural networks.* JMLR, 2016.
4. Zhou et al. *Domain generalization with MixStyle.* ICLR, 2021.
5. Xu et al. *Robust and generalizable visual representation learning via random convolutions.* ICLR, 2021.
6. Xu et al. *A Fourier-based framework for domain generalization (FACT).* CVPR, 2021.
7. Li et al. *Revisiting batch normalization for practical domain adaptation (AdaBN).* ICLR-W, 2017.
8. Wang et al. *Tent: fully test-time adaptation by entropy minimization.* ICLR, 2021.
9. Selvaraju et al. *Grad-CAM.* ICCV, 2017.
