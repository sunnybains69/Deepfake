# Deepfake Detection System Using Convolutional Neural Networks

## MSc Cyber Security and Digital Forensics

University of Westminster

### Project Title

Design and Evaluation of a Machine Learning-Based Deepfake
Detection System Using Convolutional Neural Networks.

## 1. Project Overview

This repository contains a machine learning-based deepfake
detection prototype developed as part of an MSc research project.

The system uses EfficientNet-B0 transfer learning to classify
genuine and manipulated facial imagery. A Streamlit application
provides video-based detection through frame sampling, face
extraction, probability aggregation and calibrated classification.

The research investigates detection performance, generalisation,
dataset leakage, statistical reliability and practical limitations.

## 2. System Architecture

The detection pipeline comprises:

1. Video input and frame sampling.
2. Facial detection and extraction.
3. Image preprocessing and normalisation.
4. EfficientNet-B0 inference.
5. Frame-level probability estimation.
6. Top-k video score aggregation.
7. Validation-derived threshold classification.
8. Presentation of REAL, FAKE or UNCERTAIN outcomes.

## 3. Repository Structure

```text
Deepfake/
|-- src/
|-- models/
|   |-- best_model.pth
|   |-- best_model_faces.pth
|   |-- threshold.json
|-- results/
|-- app.py
|-- download_face2face_test.py
|-- download_independent_benchmark.py
|-- requirements.txt
|-- requirements-experimental.txt
|-- .gitignore
|-- README.md
```

The src directory contains 26 Python modules supporting dataset
preparation, training, inference, evaluation, calibration,
benchmarking and statistical analysis.

## 4. Development Environment

The primary experimental environment comprised:

- Windows 11
- Python 3.13.14
- PyTorch 2.13.0
- Torchvision 0.28.0
- OpenCV 4.10.0.84
- Streamlit 1.60.0
- CPU-based model execution
- Visual Studio Code

Recorded experimental package versions are provided in
requirements-experimental.txt.

The deployment requirements are maintained separately in
requirements.txt, including headless OpenCV for cloud deployment.

## 5. Installation

Clone the repository and navigate to the project directory.

```powershell
git clone https://github.com/sunnybains69/Deepfake.git
cd Deepfake
git switch dissertation-final

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The recorded experimental environment may require additional
platform-specific dependency configuration.

## 6. Running the Application

From the project root:

```powershell
python -m streamlit run app.py
```

The application supports video-based deepfake assessment using
the trained EfficientNet-B0 checkpoint.

## 7. Dataset Preparation

FaceForensics++ provides the principal benchmark dataset.
Additional locally prepared video samples were incorporated
during the research.

Dataset preparation includes video-level partitioning, source
overlap auditing, frame extraction and facial preprocessing.

Dataset files and personal research videos are not distributed
through this repository.

Selected research scripts support a configurable dataset root:

```powershell
$env:DEEPFAKE_DATA_ROOT = "C:\deepfake_data"
```

Researchers must obtain the relevant datasets independently and
comply with their applicable terms of use.

## 8. Model Training

The training implementation uses EfficientNet-B0 transfer
learning with PyTorch.

The training workflow includes validation-based model selection,
data augmentation and learning-rate management.

Example training command:

```powershell
python -m src.train --data-dir data_by_video --model-output models/best_model_faces.pth
```

The prepared dataset must be available before training.

## 9. Video Classification and Calibration

The final video classification configuration uses:

| Parameter | Value |
|-----------|-------|
| Aggregation | Top-k |
| Top fraction | 0.25 |
| Frame sampling interval | 15 |
| Maximum sampled frames | 60 |
| Calibrated threshold | 0.6477694128240857 |

The threshold configuration is associated with the SHA-256
fingerprint of the trained model.

The threshold loader checks model integrity and aggregation
compatibility before applying the calibrated threshold.

## 10. Experimental Evaluation

The evaluation framework includes:

- Image-level classification evaluation.
- Video-level classification evaluation.
- ROC-AUC analysis.
- Confusion matrix analysis.
- Cross-manipulation Face2Face evaluation.
- Independent benchmark evaluation.
- Source-group overlap auditing.
- Xception baseline comparison.
- Clustered bootstrap confidence intervals.
- Paired comparative statistical analysis.

Selected experimental graphs and statistical summaries are
provided in the results directory.

## 11. Selected Experimental Results

### Combined Dataset Image-Level Evaluation

| Metric | Result |
|--------|--------|
| Accuracy | 89.15% |
| ROC-AUC | 0.9631 |

### Independent Benchmark Frame-Level Evaluation

| Metric | Result |
|--------|--------|
| Accuracy | 79.20% |
| Fake-class precision | 87.63% |
| Fake-class recall | 67.70% |
| Fake-class F1-score | 76.38% |
| ROC-AUC | 0.8641 |
| Specificity | 90.56% |

The independent benchmark comprised 40 videos organised into
10 source groups, producing 779 evaluated facial images.

These results relate to different experimental protocols and
should not be interpreted as directly interchangeable.

## 12. Xception Baseline

Xception was incorporated as an external comparative baseline
to contextualise the performance of the proposed detector.

The evaluation requires separately acquired FaceForensics++
architecture files, official dataset partitions and pretrained
checkpoint resources.

Expected external resource locations include:

```text
baselines/xception/source/
baselines/xception/weights/
baselines/xception/converted/
```

Third-party source code and pretrained Xception checkpoints are
not redistributed in this repository.

The project includes evaluation and checkpoint conversion
scripts. Legacy checkpoint conversion requires an appropriately
controlled environment and verified source files.

### Independent Benchmark Comparative Results

| Metric | EfficientNet-B0 | Xception |
|--------|-----------------|----------|
| Accuracy | 79.20% | 96.15% |
| Fake-class precision | 87.63% | 97.86% |
| Fake-class recall | 67.70% | 94.32% |
| Fake-class F1-score | 76.38% | 96.05% |
| ROC-AUC | 0.8641 | 0.9905 |
| Specificity | 90.56% | 97.96% |

Paired source-group bootstrap analysis used 10,000 iterations.
The reported difference confidence intervals excluded zero
for accuracy, precision, recall, F1-score, ROC-AUC and
false negative rate, but not for specificity or false
positive rate.

These findings are specific to the independent benchmark
and do not establish universal superiority across all
deepfake manipulation techniques.

## 13. Statistical Validation

The research incorporates source-group clustered bootstrap
analysis to account for dependencies between facial images
derived from related videos.

Confidence interval summaries, comparative performance graphs
and source-group statistics are included in the results directory.

## 14. Model Integrity Verification

Final EfficientNet-B0 checkpoint:

models/best_model_faces.pth

SHA-256:

40483bc68af3ae223d903a096a2d9bbf2c33804dd7c733413dc5c365e9007a6d

Verification using PowerShell:

```powershell
Get-FileHash .\models\best_model_faces.pth -Algorithm SHA256
```

## 15. Limitations and Reproducibility

The prototype is intended for academic research and experimental
evaluation rather than definitive forensic authentication.

Performance may vary according to manipulation technique,
compression, image quality, facial visibility and dataset
distribution.

An UNCERTAIN outcome reflects ambiguity in the detector's
classification and should not be interpreted as definitive
evidence of manipulation.

Full experimental reproduction requires access to the original
datasets, external baseline resources and compatible software
dependencies.

Some research scripts retain experiment-specific assumptions.

## 16. References and Acknowledgements

- University of Westminster.
- FaceForensics++:
  https://github.com/ondyari/FaceForensics
- PyTorch:
  https://pytorch.org/
- Torchvision:
  https://pytorch.org/vision/
- Streamlit:
  https://streamlit.io/
- OpenCV:
  https://opencv.org/

Third-party datasets, software and pretrained models remain
subject to their respective licences and terms of use.

This repository accompanies the MSc research project and its
associated dissertation.
