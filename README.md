# Cetacean Acoustic Detection with TinyML

Portfolio-oriented implementation of a Bachelor thesis project on embedded machine learning for detecting cetacean vocalizations from underwater acoustic signals.

The project explores an end-to-end lightweight audio classification pipeline:

```text
WAV audio recordings
→ preprocessing
→ MFCC / Mel feature extraction
→ CNN training and evaluation
→ TensorFlow Lite conversion
→ Arduino Nano 33 BLE compatibility test
```

## Project context

This repository is based on the thesis:

**Embedded Machine Learning Models for the Detection of Cetaceans via Acoustic Signals**  
Bachelor Degree in Information Engineering, University of Padua, 2024/2025.

The work focuses on binary underwater audio classification:

- **Cetaceans**
- **No Cetaceans**

The original recordings were sampled at **192 kHz**, then preprocessed and downsampled to **16 kHz** for embedded compatibility.

## Main contributions

- Audio preprocessing: normalization, resampling, chunking into 1-second windows.
- Data augmentation using pitch shifting.
- MFCC and Mel spectrogram feature extraction.
- Comparison of 1D-CNN and 2D-CNN models.
- Hyperparameter tuning over 256 pipeline configurations with 5-fold cross-validation.
- Final lightweight 2D-CNN model using MFCC features.
- TensorFlow Lite conversion and Float32 vs Int8 size/performance comparison.
- Arduino Nano 33 BLE compatibility testing using dummy input inference.

## Results

| Item | Result |
|---|---:|
| Best feature type | MFCC |
| Best model type | 2D-CNN |
| Buffer size | 16 ms |
| Overlap | 50% |
| Filters | 16 |
| Dropout | 0.4 |
| Dense units | 32 |
| Learning rate | 0.001 |
| Test accuracy | 83% |
| Float32 TFLite size | ~104.73 KB |
| Int8 TFLite size | ~30.60 KB |

### Test classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cetaceans | 0.79 | 0.91 | 0.84 | 75 |
| No Cetaceans | 0.88 | 0.74 | 0.81 | 70 |
| Accuracy |  |  | 0.83 | 145 |

## Important limitation

The Arduino test verified that the TensorFlow Lite model could run on the device and produce class probabilities. Full real-time microphone/audio acquisition and live underwater deployment were not completed in this version.

## Repository structure

```text
cetacean-acoustic-detection-tinyml/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── README.md
│
├── src/
│   ├── preprocessing.py
│   ├── features.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── convert_tflite.py
│
├── models/
│   ├── best_model.h5
│   └── best_model.tflite
│
├── arduino/
│   ├── arduino_dummy_inference_test.ino
│   └── README.md
│
├── results/
│   ├── figures/
│   └── metrics/
│
└── docs/
    └── thesis_summary.md
```

## Dataset

The original underwater acoustic dataset is not included because of ownership/licensing restrictions.

Expected local dataset structure:

```text
data/
├── train/
│   ├── cetaceans/
│   └── no_cetaceans/
└── test/
    ├── cetaceans/
    └── no_cetaceans/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Example usage

Preprocess raw audio:

```bash
python src/preprocessing.py --input_dir raw_data --output_dir data/processed
```

Train a model:

```bash
python src/train.py --data_dir data --model_out models/best_model.h5
```

Evaluate:

```bash
python src/evaluate.py --model_path models/best_model.h5 --data_dir data/test
```

Convert to TensorFlow Lite:

```bash
python src/convert_tflite.py --model_path models/best_model.h5 --output_path models/best_model_float32.tflite
```

## Technologies

Python, TensorFlow/Keras, TensorFlow Lite, Librosa, NumPy, Scikit-learn, Matplotlib, Arduino Nano 33 BLE, TinyML.

## License

This repository is provided for educational and portfolio purposes.
