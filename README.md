# ECG Classification under Noisy Conditions

**Deep-learning classification of ECG signals under varying noise conditions**

This repository provides research code and Jupyter notebooks for ECG signal preprocessing, deep-learning model training, and performance evaluation under different noise settings. It includes experiments with VGG16, LeNet-5, Inception, LSTM, and ResNet-based architectures, along with confusion matrices and other visualization artifacts.

> 
> **Research code only.** This repository is not a medical device and is not intended for clinical diagnosis, treatment decisions, or patient-care applications.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Repository Contents](#repository-contents)
- [Models and Classification Task](#models-and-classification-task)
- [Data](#data)
- [Environment Setup](#environment-setup)
- [Workflow](#workflow)
- [Results and Reproducibility](#results-and-reproducibility)
- [Citation and Data Attribution](#citation-and-data-attribution)
- [License](#license)
- [Disclaimer](#disclaimer)

---

## 🧭 Overview

The repository supports an experimental workflow for ECG classification, including:

- ECG data preparation and inspection
- Signal cleaning and class-based data organization
- Training and test dataset generation
- Model training and prediction
- Evaluation using confusion matrices and related visualizations
- Experiments involving noisy and denoised ECG signals

The code is intended for research and educational use. Reproducibility depends on the selected dataset, preprocessing pipeline, noise-generation procedure, data split, random seed, model checkpoint, and evaluation script.

---

## 📁 Repository Contents

The original project archive contains:

- **Jupyter notebooks** for data preparation, model training, prediction, and evaluation
- **Utility modules** for signal processing, MATLAB-file handling, model definitions, and prediction
- **Visualization artifacts**, including confusion matrices and other experiment figures
- **An environment specification** from the original development environment
- **`BuildForTest.zip`**, containing an earlier or related experiment workflow

### Model Weights

Model-weight files are **not included** in this repository snapshot. The `models/README.md` file in the original archive refers to downloadable weights, but it does not provide a usable download URL.

---

## 🧠 Models and Classification Task

The notebooks define or use several neural-network architectures:

- VGG16
- LeNet-5
- Inception
- LSTM
- ResNet50

The training workflow uses ECG input tensors with the shape:

```
(12, 5000)
```

One evaluation notebook defines the following nine diagnostic categories:

| Label | Description |
| --- | --- |
| `AF` | Atrial fibrillation |
| `I-AVB` | First-degree atrioventricular block |
| `LBBB` | Left bundle branch block |
| `Normal` | Normal rhythm |
| `PAC` | Premature atrial contraction |
| `PVC` | Premature ventricular contraction |
| `RBBB` | Right bundle branch block |
| `STD` | ST-segment depression |
| `STE` | ST-segment elevation |

Before reproducing an experiment, verify the exact sampling rate, segmentation strategy, normalization method, channel selection, and label mapping in the corresponding notebook.

### Noise Experiments

The repository includes experiments involving noisy and denoised signals. Folder names may encode signal-to-noise ratio conditions, such as dB values.

These names describe experiment configurations and should not be interpreted as independently verified benchmark results.

---

## 📊 Data

ECG datasets are **not distributed** with this repository. Users must obtain data from the original providers and comply with all access terms, licenses, citation requirements, and data-use restrictions.

### Recommended Sources

- **China Physiological Signal Challenge 2018 (CPSC2018)**
- **PhysioNet / Computing in Cardiology Challenge 2020**

The PhysioNet Challenge 2020 training collection includes the public CPSC2018 training data and data from other sources. Consult the dataset documentation for the exact contents, labels, sampling rates, and usage terms.

### Data Handling Requirements

- Do not upload patient-level ECG recordings.
- Do not upload restricted datasets, hidden test sets, or data obtained under a non-redistribution agreement.
- Do not assume that a dataset being downloadable means it may be redistributed.
- Confirm that all combined datasets are permitted for the intended research use.
- Ensure that training, validation, and test partitions are separated appropriately.

### Expected Local Data

The original notebooks refer to machine-specific local directories and intermediate files. These paths are not available in this repository. Before running the notebooks:

1. Obtain the required datasets from authorized sources.
2. Create the directory structure expected by the selected notebook, or update the paths.
3. Verify the training, validation, and test splits.
4. Confirm the permitted use of every dataset in the combined experiment.
5. Check whether intermediate files must be regenerated.

---

## ⚙️ Environment Setup

The original `environment.yaml` records an older Windows/Anaconda environment based on:

- Python 3.7
- TensorFlow 2.8

This file is provided as a historical reference. It does not guarantee that the complete workflow will install or run unchanged on current systems.

### Main Dependencies

The notebooks import packages including:

- Python
- TensorFlow / Keras
- NumPy
- SciPy
- pandas
- scikit-learn
- Matplotlib
- seaborn
- PyWavelets (`pywt`)
- h5py
- WFDB

GPU support may require platform-specific installation and driver configuration. Validate package versions, CUDA compatibility, and hardware requirements before running a full experiment.

---

## 🚀 Workflow

The original workflow is organized around the following stages:

1. **Prepare and inspect the input ECG data**  
`Process-Data_For_Testing.ipynb`
2. **Clean or organize data into class-specific folders**  
`ClearErrorData_Multiple_Folder_0704.ipynb`
3. **Generate training libraries and data**  
`Generate_Libs_for_Train.ipynb`  
`Generate_Train_Test_Data.ipynb`
4. **Generate test data and test libraries**  
`Generate_Test_Data_0704.ipynb`  
`Generate_Test_Data_from_clean_0704.ipynb`  
`Generate_Test_Lib_from_Train_Libs.ipynb`
5. **Train classification models**  
`MultipleModels.ipynb`
6. **Run prediction and evaluation**  
`MultipleModelPredict_0704.ipynb` and related prediction notebooks

The exact execution order may depend on the selected experiment variant and available intermediate data. Review the paths, prerequisites, and notebook outputs before execution.

---

## 📈 Results and Reproducibility

The repository includes confusion matrices and other figures generated by the original experiments. These are provided as visual research artifacts.

A reported result should not be treated as a fully reproducible benchmark unless the following are available:

- Complete experiment configuration
- Dataset composition and split details
- Random seed
- Model checkpoint or weights
- Preprocessing and noise-generation settings
- Evaluation script
- Hardware and software environment

Users should rerun the workflow on authorized data before making quantitative comparisons.

---

## 📌 Reproducibility Notes

- The original notebooks contain machine-specific absolute paths and must be updated before use.
- Some notebooks may contain saved cell outputs from previous runs; clear or regenerate outputs when preparing a clean release.
- Model checkpoints are not included in this snapshot.
- The original utility code may be stored in an archive and should be extracted and organized before running the notebooks.
- The environment specification is dated and may require updates.
- Results may depend on preprocessing choices, noise-generation settings, dataset composition, and data partitioning.
- These details should be documented for every reported experiment.

---

## 📚 Citation and Data Attribution

If this repository contributes to a research publication, please cite it once the project metadata is finalized. A repository-specific citation should include:

- Authors
- Title
- Year
- Version
- DOI, if available

When using datasets, cite the original publication and follow the provider’s citation instructions. In particular:

- Users of CPSC2018 should cite the original CPSC2018 challenge or data publication.
- Users of PhysioNet data should follow the citation and license requirements of the specific PhysioNet release.

---

## 📜 License

No license has been specified in this README. Before selecting a license:

1. Verify that all source files are original or that third-party licenses permit redistribution.
2. Check whether datasets and model weights have separate terms.
3. Confirm that dataset and model-weight licenses are not automatically covered by the software license.

---

## ⚠️ Disclaimer

This code is provided for research and educational purposes only. It is supplied **“as is”**, without warranties of any kind.

It is not intended for clinical use, and its outputs should not be used as the sole basis for medical decisions.

---

## 🔗 Quick Start

```
# 1. Clone the repository
git clone <repository-url>
cd <repository-name>

# 2. Create an environment using the historical specification
conda env create -f environment.yaml

# 3. Activate the environment
conda activate <environment-name>

# 4. Prepare the authorized ECG dataset and update notebook paths

# 5. Run the data-preparation notebooks, followed by training and evaluation
```

> 
> Replace `<repository-url>`, `<repository-name>`, and `<environment-name>` with the actual values for your project.

> Google Scholar:
> https://scholar.google.com/citations?user=d3mvChQAAAAJ&hl=en
