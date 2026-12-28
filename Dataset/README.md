# Dataset Preparation

Download the preprocessed `.mat` datasets provided by the official [ConvBoost repository](https://github.com/sshao2013/ConvBoost):

- **Google Drive**: https://drive.google.com/drive/folders/1X0PHkBXWP3Td08kxwAxNBOlFjeBZkjlv?usp=sharing

Place the downloaded files into the following paths:

```text
Dataset/
├── OPP/
│   └── Opp79.mat       # 79 channels, 18 classes, 30 Hz
└── PAMAP2/
    └── PAMAP2.mat      # 52 channels, 12 classes, 33.3 Hz
```

`frame_wise/data/data_loader.py` automatically detects `Dataset/` in the repository root (as well as `../../Dataset/` for compatibility with the upstream layout).
