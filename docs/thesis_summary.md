# Thesis Summary

**Title:** Embedded Machine Learning Models for the Detection of Cetaceans via Acoustic Signals

This Bachelor thesis investigated a lightweight machine learning approach for detecting cetacean sounds from underwater acoustic recordings.

## Pipeline

1. Raw WAV recordings at 192 kHz.
2. Volume normalization with a fixed gain factor.
3. Downsampling to 16 kHz.
4. Segmentation into 1-second chunks.
5. Pitch-shift data augmentation.
6. MFCC and Mel spectrogram feature extraction.
7. 1D-CNN and 2D-CNN model comparison.
8. Hyperparameter tuning over 256 configurations using 5-fold cross-validation.
9. Final 2D-CNN model evaluation.
10. TensorFlow Lite conversion and Arduino Nano 33 BLE compatibility test.

## Final model

- Feature type: MFCC
- Model type: 2D-CNN
- Buffer size: 16 ms
- Overlap: 50%
- Filters: 16
- Dropout: 0.4
- Dense units: 32
- Learning rate: 0.001

## Result

The final model achieved 83% accuracy on the test set.

## Embedded deployment note

The model was converted to TensorFlow Lite. Float32 and Int8 versions were compared. The Int8 version reduced model size but showed a significant performance drop. Arduino compatibility was verified using dummy inputs, not full real-time audio acquisition.
