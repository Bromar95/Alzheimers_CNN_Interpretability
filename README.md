# 🧠 Testing CNN Heatmaps for Alzheimer's Disease MRI

## 📌 Project Overview

Heatmaps are often used to show which brain regions a deep learning model relies on when it flags Alzheimer's disease on MRI. But a heatmap that looks convincing is not proof that it explains the model. This project puts heatmap methods to the test in three stages:

1. **Cohort audit:** checks the ADNI data tables for duplicate scans, label drift and patient leakage before any model is trained.
2. **Method testing on photos:** compares six heatmap methods on a pretrained VGG16 and scores them with faithfulness, randomization and shortcut tests.
3. **3D MRI heatmaps against a known answer:** trains a 3D CNN on synthetic brains with planted hippocampal atrophy and a decoy, then checks which of seven methods find the planted region.

The code is a Python 3 / PyTorch 2 port of a BSD-licensed 3D CNN implementation (see `LICENSE`), with rewritten training, new heatmap methods, a corrected atlas placement and new evaluation tests.

> No real patient scans were used. ADNI scans require an approved data use agreement, so the MRI results come from synthetic volumes built on the real scan grid and brain atlas. Switching to ADNI scans is one setting in `03_mri_heatmaps.ipynb`.

---

## 📂 Repository Files

| File / Folder | Description |
|---|---|
| `01_cohort_audit.ipynb` | Audit of the ADNI 1.5T table: scans per patient, duplicates, label changes, leakage simulation, reproduced patient split |
| `02_interpretability_photos.ipynb` | Six heatmap methods on 8 photos, with deletion curves, sanity check, watermark check and method agreement |
| `03_mri_heatmaps.ipynb` | 3D CNN trained on synthetic brains; seven heatmap methods scored against the planted region |
| `interpretation.py` | Heatmap methods (sensitivity, guided backprop, SmoothGrad, Integrated Gradients, occlusion, area occlusion, Grad-CAM) and evaluation tools |
| `models.py` | 3D CNN, plain PyTorch training loop, evaluation with probability-based AUC |
| `datasets.py` | ADNI table loading, patient-wise splits, MRI dataset |
| `atlas.py` | AAL atlas (116 regions) placed on the scan grid, with region names |
| `synthetic.py` | Synthetic brain volumes with known atrophy and a decoy |
| `utils.py` | NIfTI loading, slice plotting, resizing |
| `data/` | Brain mask, AAL atlas, gray/white matter mask, test photos |
| `figures/` | All figures produced by the notebooks |
| `output/` | Method scorecards from notebooks 02 and 03 |

---

## 🧹 Data Preparation

- **ADNI tables:** 1,590 scans from the 1.5T table, filtered to 969 scans from 344 patients (475 Alzheimer's, 494 control) after removing failed preprocessing and MCI scans. The tables are not included here because ADNI data cannot be redistributed.
- **Patient-wise split:** 30 patients per class held out with a fixed seed, so all of a patient's scans stay on one side.
- **Photos:** 4 dogs and 4 fungi, resized to 224 x 224 and normalized with ImageNet statistics.
- **Synthetic brains:** 100 training and 40 test volumes on the 193 x 229 x 193 grid. "Alzheimer's" volumes have 35 to 55% lower intensity in the hippocampus and parahippocampal gyrus. Half of all volumes, regardless of label, contain a bright decoy blob.
- **Atlas placement:** the AAL atlas is placed using its NIfTI header offset instead of being stretched to the scan size.

---

## 🛠️ Skills and Tools

- **Deep learning:** PyTorch 2 (Apple Silicon GPU), 3D CNNs, group normalization, pretrained VGG16
- **Explainable AI:** gradient, perturbation and class activation methods; deletion curves; model randomization tests
- **Medical imaging:** NIfTI volumes with nibabel, brain atlases, skull masking
- **Study design:** patient-level splits, leakage simulation, stratified cross-validation, synthetic ground truth
- **Analysis:** pandas, NumPy, SciPy, scikit-learn, Matplotlib

---

## 📈 Questions Answered

1. Would a random image-level split leak patients into the test set?
2. Can the original patient-wise split be reproduced exactly?
3. Do heatmaps change when the model's learned weights are destroyed?
4. Does a faithfulness score depend on how the test is set up?
5. Which methods find a brain region we know is the answer, and which are fooled by a decoy?
6. Why did Grad-CAM fail on this 3D model?

---

## 💡 Key Insights

### 1. A random split leaks almost every test patient

83% of patients contribute more than one scan, and 102 of the 969 scans (10.5%) are a second processed copy of the same visit.

<img src="figures/01_scans_per_patient.png" width="600">

<img src="figures/01_split_leakage.png" width="650">

| Across 1,000 random image-level splits | Mean | Lowest |
|---|---|---|
| Test scans from a patient also in training | 90.7% | 82.9% |
| Test scans with an exact same-visit copy in training | 17.4% | 10.3% |

The patient-wise split reproduced the published counts exactly: 794 training scans from 284 patients and 175 test scans from 60 patients, with zero patients shared.

### 2. Labels describe the visit, not the person

95 patients progressed from MCI to Alzheimer's, and 144 of the 475 Alzheimer's scans (30%) come from patients who were MCI at screening. Alzheimer's scans rise from 129 at screening to 193 at month 24 while control scans fall from 186 to 148, so visit timing is partly tied to the label.

### 3. Stratifying folds keeps the class balance stable

<img src="figures/01_fold_balance.png" width="600">

| Fold method (100 test folds) | Alzheimer's share, range | SD |
|---|---|---|
| Plain KFold (original) | 36.6% to 63.0% | 5.8 |
| Stratified patient KFold | 42.7% to 52.6% | 2.0 |

50 of the 61 patients in the 3T table also appear in the 1.5T table, 9 of them in the 1.5T test set.

### 4. The most "faithful" method on photos failed the sanity check

The test set: 4 dogs and 4 fungi. Only photo 4 keeps a watermark after cropping.

<img src="figures/02_photo_set.png" width="700">

All six methods produced convincing maps on the 8 photos, and the pretrained model placed every photo's top-1 class in the correct group.

<img src="figures/02_heatmaps_all_methods.png" width="850">

The randomization test shows which maps depend on what the model learned:

<img src="figures/02_sanity_check.png" width="800">

| Method | Deletion, gray fill | Deletion, blurred fill | Sanity (classifier randomized) | Watermark enrichment |
|---|---|---|---|---|
| Sensitivity | 0.67 | 0.91 | 0.31 | 0.41 |
| Guided backprop | **0.48** | **0.45** | **0.99** | 0.52 |
| SmoothGrad | 0.70 | 0.66 | 0.79 | 0.36 |
| Integrated Gradients | 0.69 | 0.99 | 0.45 | 0.69 |
| Occlusion | 1.46 | 1.35 | 0.01 | 1.56 |
| Grad-CAM | 0.80 | 0.88 | 0.28 | 0.00 |

Deletion: median AUC relative to random removal, lower is better. Sanity: rank correlation with the trained model's map, near 0 passes.

- Guided backprop scored best on deletion but its maps were almost unchanged after the classifier was randomized (rho 0.99). It mostly draws image edges.
<img src="figures/02_deletion_curves.png" width="650">

- Changing the fill from gray to a blurred photo moved Sensitivity from 0.67 to 0.91 and Integrated Gradients from 0.69 to 0.99, so a single deletion score should not be used to pick a method.
- No method showed a watermark shortcut beyond what its size explains, except occlusion, whose same-size control patch scored about the same (1.01).

<img src="figures/02_watermark_check.png" width="850">
- The six methods mostly disagreed: the average rank correlation between pairs was 0.26. The closest pair was SmoothGrad and Grad-CAM (0.60); occlusion matched no other method above 0.20.

<img src="figures/02_method_agreement.png" width="600">

### 5. Only one method found the planted atrophy on synthetic brains

The "Alzheimer's" volumes carry simulated atrophy (darker tissue) in the medial temporal lobe, outlined in cyan; the bright spot in the control volume is the label-independent decoy.

<img src="figures/03_example_volumes.png" width="700">

The 3D CNN reached a test AUC of 0.858 (balanced accuracy 0.725) after 10 epochs, though training loss stayed near 0.70, so it learned the signal only weakly.

<img src="figures/03_learning_curve.png" width="600">

<img src="figures/03_heatmaps_ad_vs_control.png" width="850">

Average heatmaps over 10 Alzheimer's test scans in three views, with the Alzheimer's minus control difference in the last column. Ranked by brain region:

<img src="figures/03_top_regions.png" width="850">

| Method | Target enrichment | Target regions in top 10 (of 4) | Decoy enrichment | Sanity (classifier randomized) |
|---|---|---|---|---|
| Sensitivity | 1.27 | 2.7 | 1.48 | 0.10 |
| Guided backprop | 1.15 | 0.8 | 3.81 | 0.42 |
| SmoothGrad | 1.20 | 3.4 | 1.33 | 0.19 |
| Integrated Gradients | 1.51 | 2.6 | 7.67 | 0.51 |
| Grad-CAM (last conv) | 0.00 | 0.0 | 0.00 | undefined |
| Grad-CAM (conv 3) | 0.00 | 0.2 | 0.00 | 0.01 |
| Area occlusion | **12.06** | **4.0** | 0.91 | not tested |

Enrichment: share of relevance in a region divided by its share of the brain; 1 = chance.

- **Area occlusion** put 12 times more relevance in the planted region than chance, ranked all 4 target regions as its top 4 and ignored the decoy.
- **Integrated Gradients and guided backprop were drawn to the decoy** (7.67 and 3.81), a warning for bright artifacts in real scans.
- **Grad-CAM failed at both layers.** At the last convolution layer, every map was zero everywhere, for all scans and for both randomized models.

### 6. Atlas placement changes the hippocampus

<img src="figures/03_atlas_alignment.png" width="450">

Placing the atlas by its header instead of stretching it moved the hippocampus by 3.4 mm and the parahippocampal gyrus by 3.9 mm; the two placements overlap with Dice scores of only 0.56 and 0.51.

---

## 🚀 Learning Outcomes

- A heatmap has to pass a randomization test before it is interpreted. A sharp, plausible map can be independent of what the model learned.
- Faithfulness scores depend on test design choices such as the fill value and the random baseline.
- A synthetic ground truth turns "the heatmap looks right" into a measurable result.
- In medical imaging, the data split decides whether accuracy means anything. Patient-level splitting is not optional.
- Porting older research code means fixing silent bugs too: guided backprop that hooked no layers, AUC computed from hard labels, and a stretched atlas.

---

## 🔮 Next Steps

- Run the full pipeline on real ADNI scans with an approved data use agreement.
- Train longer or with a larger synthetic set to test whether a stronger model changes the method rankings.
- Add the sanity check for area occlusion and test Grad-CAM at more layers.
- Report region results only where several methods that pass the sanity check agree.

---

## 🙌 Acknowledgment

- **Data:** the cohort tables come from the Alzheimer's Disease Neuroimaging Initiative (ADNI), [adni.loni.usc.edu](https://adni.loni.usc.edu/). No ADNI images or participant-level tables are included in this repository.
- **Atlas:** Tzourio-Mazoyer N, et al. Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain. *NeuroImage*. 2002.
- **Methods:** Simonyan et al. 2014 (sensitivity), Springenberg et al. 2015 (guided backprop), Zeiler and Fergus 2014 (occlusion), Selvaraju et al. 2017 (Grad-CAM), Smilkov et al. 2017 (SmoothGrad), Sundararajan et al. 2017 (Integrated Gradients), Petsiuk et al. 2018 (deletion test), Adebayo et al. 2018 (sanity checks).

---

## 👨‍💻 Author

**Omar Shazley**
- LinkedIn: [linkedin.com/in/omar-shazley-914a16b1](https://www.linkedin.com/in/omar-shazley-914a16b1/)
- GitHub: [github.com/Bromar95](https://github.com/Bromar95)
- Email: omarshazley@gmail.com
