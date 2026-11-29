# WQF7009 Explainable AI – Assignment 2: XAI on Brain MRI

Explaining a VGG16 brain-tumour classifier (glioma, meningioma, pituitary tumour, no tumour) with
**Layer-wise Relevance Propagation (LRP)** and **Grad-CAM**, based on `05_lrp.py` from
[deepfindr/xai-series](https://github.com/deepfindr/xai-series).

| | |
|---|---|
| **Dataset** | [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet): 2,870 training / 394 testing images |
| **Model** | VGG16 (ImageNet weights), last layer → 4 classes, all layers trained (Adam, lr 1e-5, batch 32, as in `05_lrp.py`); stopped after 4 epochs on a CPU |
| **XAI methods** | LRP (from `05_lrp.py`: LRP-γ / LRP-ε / LRP-0 rules) and Grad-CAM (last convolutional layer, own implementation) |
| **Notebook** | [`assignment2.ipynb`](assignment2.ipynb) – executed, all outputs shown |
| **Starter code** | [`05_lrp.py`](05_lrp.py) (unchanged, for reference) |

## Results on the complete test set (394 images)

| Measure | Result |
|---|---|
| Accuracy | 73.1% (288/394) |
| Macro F1 | 0.694 |
| Recall: glioma / meningioma / no tumour / pituitary | 0.24 / 0.95 / 0.98 / 0.70 |
| Tumour images predicted as no tumour | 56 of 289 |
| Accuracy without test images duplicated in training | 66.0% (n = 306) |

An MD5 check found that 88 of the 105 no-tumour test images are byte-identical to training images.

<img src="outputs/confusion_matrix.png" width="450">

## Explanation figures

**A** input, **B** LRP (red = evidence for the predicted class, blue = against), **C** Grad-CAM (red = high).

**Case A – glioma, predicted correctly.** LRP marks the lesion rim but also the skull outline; Grad-CAM peaks next to the lesion and at the back of the skull.

![Case A](outputs/figure4_case_A.png)

**Case B – glioma predicted as no tumour.** Both methods place the evidence on the skull, image edges and a text label rather than the lesion.

![Case B](outputs/figure4_case_B.png)

## Bonus: comparing LRP and Grad-CAM (40 test images)

| Measure | LRP | Grad-CAM |
|---|---|---|
| Evidence inside the head (head = 59.8% of image) | 97.8% | 69.3% |
| Spearman correlation between the two maps | 0.37 | – |
| Deletion AUC, lower = more faithful (random = 0.497) | 0.443 | 0.420 |

![Deletion test](outputs/deletion_curves.png)

## Repository contents

```
assignment2.ipynb   notebook: data check, training, evaluation, LRP, Grad-CAM, figures, bonus metrics
05_lrp.py           starter script from deepfindr/xai-series
outputs/            figures and result tables produced by the notebook
```

## How to run

1. Install: `pip install torch torchvision scikit-learn scipy pandas matplotlib`
2. Download the dataset and place the class folders as
   `data/brain_mri/training/<class>/` and `data/brain_mri/testing/<class>/` (lowercase split folders).
3. Open `assignment2.ipynb` and run the cells in order.
   Training takes about 25 min per epoch on a CPU. The trained model (`vgg16_brain_mri.pt`, about 530 MB)
   is not included because of GitHub's 100 MB file limit. If you have it, skip the training cell and run the load cell.

Environment used: Python 3.14.6, PyTorch 2.15.0 (CPU), torchvision 0.29.2, scikit-learn 1.9.0, seed 42.

## References

- Bach et al. (2015). On pixel-wise explanations for non-linear classifier decisions by layer-wise relevance propagation. *PLoS ONE* 10(7).
- Montavon et al. (2019). Layer-wise relevance propagation: an overview. In *Explainable AI*, LNCS 11700, Springer.
- Selvaraju et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Samek et al. (2017). Evaluating the visualization of what a deep neural network has learned. *IEEE TNNLS* 28(11).
