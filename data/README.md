# Data

The original underwater acoustic dataset is not included in this repository because of ownership/licensing restrictions.

The expected local dataset structure is:

```text
data/
├── train/
│   ├── cetaceans/
│   └── no_cetaceans/
└── test/
    ├── cetaceans/
    └── no_cetaceans/
```

Original project dataset summary:

- Raw recordings: WAV files sampled at 192 kHz.
- Classes: Cetaceans and No Cetaceans.
- Preprocessing: normalization, downsampling to 16 kHz, segmentation into 1-second chunks, pitch-shift augmentation.
- Final processed dataset: 371 cetacean segments and 350 no-cetacean segments.
