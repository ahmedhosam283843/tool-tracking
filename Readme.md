# Explainable AI for Tool-Activity Recognition

Which deep time-series model recognises what a handheld electric screwdriver is doing, and **can we
trust its explanations?** This project benchmarks seven classifiers on the
[tool-tracking dataset](https://cmutschler.de/datasets/tool-tracking-dataset). It then scores seven
attribution methods on five measurable properties, instead of judging heatmaps by eye.

> This repository is a fork of the dataset's supplement code. **My work is in [`xai/`](xai)**, and the
> original README is kept [below](#tool-tracking-dataset---supplement-code).

<p align="center"><img src="xai/figures/xai_radar.png" width="90%" alt="Radar charts of the top attribution methods for TCN and InceptionTime"></p>

## Highlights

- **7 architectures** (FCN, TCN, LSTM, Transformer, CNN-Transformer, InceptionTime, Informer) are
  trained on synchronised accelerometer, gyroscope and magnetometer data. The test split is grouped
  by recording to prevent leakage between overlapping windows.
- **7 attribution methods** (Gradient, Integrated Gradients, SmoothGrad, Guided Backprop, LIME,
  Kernel SHAP, Grad-CAM) are scored on **faithfulness, robustness, randomisation, stability and
  contrastivity**, using [Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus)
  plus three metrics implemented here.
- **The explanations account for the model's mistakes.** Its two largest confusions are between
  activities that share a rotation direction. The clockwise pair relies on the same sensor, the
  magnetometer.
- **Adding sound helps.** MFCC features from the tool's microphone raise macro-F1 for 6 of 7 models,
  up to **0.84**.

## Pipeline

<p align="center"><img src="xai/figures/preprocessing_window.png" width="75%" alt="Synchronised IMU signals with one input window"></p>

1. **Synchronise.** ACC and GYR (~102 Hz) are upsampled onto the magnetometer timeline (~155 Hz).
   Labels are carried over by nearest neighbour.
2. **Window.** Signals are cut into 0.2 s windows (31 samples) with 50 % overlap and one label per
   window, and the `trash` label is removed.
3. **Split.** The test set is one whole recording. Validation is a stratified 10 % of the rest, and
   the scaler is fitted on the training set only.
4. **Train.** Adam, early stopping on validation loss, with the same seed and settings for every model.
5. **Explain and evaluate.** Captum attributions on a class-balanced batch of test windows are scored
   by five metrics.

## Results

### Classification (test recording, 8 classes)

| Model | Accuracy | Macro-F1 | Params |
|---|---:|---:|---:|
| TCN | 92.4 % | **0.731** | 21 k |
| CNN-Transformer | 93.2 % | 0.727 | 75 k |
| InceptionTime | **94.2 %** | 0.722 | 90 k |
| LSTM | 93.0 % | 0.710 | 53 k |
| Transformer | 93.5 % | 0.706 | 102 k |
| Informer | 93.7 % | 0.705 | 97 k |
| FCN | 92.4 % | 0.627 | 9 k |

About 70 % of test windows are `undefined`, so accuracy mostly reflects that one class and macro-F1 is
the main metric. Apart from the FCN, all models are within 0.03 of each other. With a single seed and
one test recording, read that as a tie.

### Which explanation method can be trusted?

All scores are oriented so that higher is better:

| Property | Question | Implementation |
|---|---|---|
| Faithfulness | Does removing highly attributed inputs hurt the prediction most? | Quantus `FaithfulnessCorrelation` |
| Robustness | Does the explanation stay similar under small input noise? | −Quantus `MaxSensitivity` |
| Randomisation | Does the explanation change when the weights are randomised? | 1 − \|Spearman ρ\| ([Adebayo et al., 2018](https://arxiv.org/abs/1810.03292)) |
| Stability | Do windows of the same class get similar explanations over time? | −mean DTW distance |
| Contrastivity | Is the explanation specific to the predicted class? | 1 − cosine similarity to the least-likely class |

Mean normalised score across the five properties (1 = best on every property):

| Method | TCN | InceptionTime | Mean |
|---|---:|---:|---:|
| LIME | 0.83 | 0.80 | **0.81** |
| Grad-CAM | 0.65 | 0.56 | 0.60 |
| SmoothGrad | 0.58 | 0.62 | 0.60 |
| Kernel SHAP | 0.61 | 0.56 | 0.58 |
| Guided Backprop | 0.41 | 0.59 | 0.50 |
| Integrated Gradients | 0.50 | 0.38 | 0.44 |
| Gradient | 0.38 | 0.44 | 0.41 |

<p align="center"><img src="xai/figures/xai_heatmap_tcn.png" width="60%" alt="Normalised XAI metric scores for the TCN"></p>

No method wins on every property, and the trade-offs are informative:
- **Integrated Gradients** is among the most faithful methods but fails the randomisation check worst.
  Its attributions stay correlated with the input even when the model's weights are random.
- **Guided Backprop** is the least contrastive: it explains every class almost the same way.
- **Grad-CAM** is the most robust and contrastive but the least faithful, because it resolves time
  but not channels.

Both failures are known from image models: Integrated Gradients' dependence on the input
([Adebayo et al., 2018](https://arxiv.org/abs/1810.03292)) and Guided Backprop's class insensitivity
([Nie et al., 2018](https://arxiv.org/abs/1805.07039)).

### What the model looks at

<p align="center"><img src="xai/figures/channel_importance_by_class.png" width="75%" alt="Share of attribution per sensor channel for each class"></p>

Integrated Gradients, averaged over all correctly classified test windows, shows which sensor axes the
TCN uses for each activity.
- `tightening` and `motor_activity_cw` are both dominated by the **magnetometer**, which picks up the
  motor's magnetic field. They are also the model's most confused pair: 31 % of `tightening` windows
  are predicted as `motor_activity_cw`.
- `untightening` relies on ACC_z and the gyroscope instead. Its counter-clockwise counterpart
  `motor_activity_ccw` is misclassified as `untightening` 29 % of the time.

| `tightening` (correctly classified window) | `untightening` (correctly classified window) |
|---|---|
| ![](xai/figures/local_tightening_top3.png) | ![](xai/figures/local_untightening_top3.png) |

### Ablations

| Model | IMU (9 ch) | IMU + audio (22 ch) | IMU, no `undefined` (7 classes) |
|---|---:|---:|---:|
| TCN | 0.731 | 0.786 | 0.781 |
| CNN-Transformer | 0.727 | **0.840** | 0.755 |
| InceptionTime | 0.722 | 0.681 | **0.831** |
| LSTM | 0.710 | 0.801 | 0.726 |
| Transformer | 0.706 | 0.769 | 0.737 |
| Informer | 0.705 | 0.773 | 0.711 |
| FCN | 0.627 | 0.749 | 0.618 |

Values are test macro-F1.
- **Audio:** 13 MFCCs from the 8 kHz microphone, with the hop length matched to the IMU rate. Audio
  helps every model except InceptionTime. The audio TCN puts most of its attribution on the MFCC
  channels, except for `shaking`, where the motion sensors dominate.
- **No `undefined`:** 7 classes, covering only the activities themselves.

## Repository layout

```
xai/
├── tool_tracking_xai.ipynb   # main notebook: the full study with outputs
├── xai_tool_tracking/        # code used by the notebook
│   ├── data.py               #   loading, sensor sync, MFCC features, windowing, grouped split
│   ├── models.py             #   the seven classifiers
│   ├── training.py           #   seeding, training with early stopping, benchmarking
│   ├── explain.py            #   Captum attribution methods behind one interface
│   ├── metrics.py            #   the five XAI evaluation metrics
│   └── plots.py              #   figures
├── figures/                  # all figures, generated by the notebook
├── results/                  # result tables as CSV, generated by the notebook
└── requirements.txt
```

Everything outside `xai/` is the original supplement code (`data-tools`, `fhg-utils`) and its tutorial
notebooks.

## Reproduce

```bash
git clone https://github.com/ahmedhosam283843/tool-tracking.git
cd tool-tracking
# dataset (~1 GB), see the original instructions below
wget https://christofferloeffler.com/tooltracking/tool-tracking-data.zip -O tool-tracking-data.zip
unzip tool-tracking-data.zip && rm tool-tracking-data.zip

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r xai/requirements.txt
cd xai && jupyter lab tool_tracking_xai.ipynb
```

A full run takes about 45 minutes on a consumer GPU. Most of that time goes to training 21 models and
to the LIME / Kernel SHAP evaluations.

## Limitations

- The screwdriver data has only **4 recordings**, so the test set is a single recording and every
  number comes from one training seed. Differences of a few points are within noise.
- XAI metrics are computed on 64 windows (up to 8 per class). Method rankings depend on metric settings
  such as the perturbation baseline and the noise level.
- LIME and Kernel SHAP work on 4-step segments, and Grad-CAM gives every channel the same score. These
  design choices influence their scores.

## References

- Löffler et al. (2022). *Don't Get Me Wrong: How to Apply Deep Visual Interpretations to Time Series.* [arXiv:2203.07861](https://arxiv.org/abs/2203.07861). Prior XAI work on this dataset.
- Adebayo et al. (2018). *Sanity Checks for Saliency Maps.* NeurIPS.
- Nie, Zhang & Patel (2018). *A Theoretical Explanation for Perplexing Behaviors of Backpropagation-based Visualizations.* ICML.
- Hedström et al. (2023). *Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural Network Explanations.* JMLR.
- Kokhlikyan et al. (2020). *Captum: A unified and generic model interpretability library for PyTorch.*
- Bai et al. (2018) TCN · Ismail Fawaz et al. (2020) InceptionTime · Zhou et al. (2021) Informer.

The dataset and the original supplement code are by Löffler, Mutschler et al. (Fraunhofer IIS) and are
licensed [CC BY-NC-SA 4.0](LICENSE), which also applies to this fork.

---

## Tool Tracking Dataset - Supplement Code

Dataset description: https://cmutschler.de/datasets/tool-tracking-dataset 

### In order to get things running:

1. Clone the repository

```
git clone https://github.com/crispchris/tool-tracking.git
# forked from mutschcr/tool-tracking.git
cd tool-tracking
```

2. Then you need to download the measurement data from an external host:
```
# updated link to mirror (Feb. 12, 2025)
wget https://christofferloeffler.com/tooltracking/tool-tracking-data.zip -O tool-tracking-data.zip
unzip tool-tracking-data.zip && rm tool-tracking-data.zip

# deprecated link: wget https://owncloud.fraunhofer.de/index.php/s/MQUpf2vhIghAtke/download -O tool-tracking-data.zip
```

3. Setup a virtual python environment (e.g. with [conda](https://www.anaconda.com/))
```
conda create --name tool-tracking_env python=3.12
conda activate tool-tracking_env
pip install -r requirements.txt
```

4. Get introduced on how to load and work with the data

Start [Jupyter](https://jupyter.org/) and run the both notebook `How-to-load-the-data.ipynb` and `plot_window_sizes.ipynb` with:
```
jupyter lab
```

Changelog:
- 2025-02-12: Fix deprecated functions (pd.append, np.object, np.array non-homogeneity); Update dataset link (mirror)
- 2020-08-31: Add <a href="https://htmlpreview.github.io/?https://github.com/mutschcr/tool-tracking/blob/master/html/index.html">HTML API-docs</a> and user guide
- 2020-08-14: Update dataset with enhanced rivetter labels
- 2020-08-12: Update dataset with twice the amount of labeled data; enhanced labels.
- 2020-07-29: Update data loader and notebooks

Known issues:
- 2020-08-12: Enforcing window lenghts when segmenting rivetter data lets two very short windows (label -1) slip through. These cause problems and need to be filtered out: 'filter_labels(..)'

License:
<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License</a>.

## Use in Publications 

- Löffler et al. (2022) "Don't Get Me Wrong: How to Apply Deep Visual Interpretations to Time Series" https://arxiv.org/abs/2203.07861
- Redzepagic et al. (2020) "A Sense of Quality for Augmented Reality Assisted Process Guidance" https://doi.org/10.1109/ISMAR-Adjunct51615.2020.00046
- Mishra et al. (2020) "Recipes for Post-training Quantization
of Deep Neural Networks" https://www.emc2-ai.org/assets/docs/virtual-20/emc2-virtual20-paper-8.pdf
- Löffler et al. (2020) "Automated Quality Assurance for Hand-Held Tools via Embedded Classification and AutoML" https://doi.org/10.1007/978-3-030-67670-4_33 

### Cite as
```
@InProceedings{10.1007/978-3-030-67670-4_33,
author="L{\"o}ffler, Christoffer
and Nickel, Christian
and Sobel, Christopher
and Dzibela, Daniel
and Braat, Jonathan
and Gruhler, Benjamin
and Woller, Philipp
and Witt, Nicolas
and Mutschler, Christopher",
editor="Dong, Yuxiao
and Ifrim, Georgiana
and Mladeni{\'{c}}, Dunja
and Saunders, Craig
and Van Hoecke, Sofie",
title="Automated Quality Assurance for Hand-Held Tools via Embedded Classification and AutoML",
booktitle="Machine Learning and Knowledge Discovery in Databases. Applied Data Science and Demo Track",
year="2021",
publisher="Springer International Publishing",
address="Cham",
pages="532--535",
isbn="978-3-030-67670-4"
}


```
