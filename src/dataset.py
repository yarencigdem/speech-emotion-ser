import torch
from torch.utils.data import Dataset
import pandas as pd
import librosa
import numpy as np


class CremaDDataset(Dataset):
    def __init__(
        self,
        metadata_csv: str,
        sr: int = 16000,
        n_mfcc: int = 40,
        max_len: int = 200,
    ):
        self.df = pd.read_csv(metadata_csv)
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def _load_audio(self, path: str):
        # Sadece librosa ile oku (Kaggle CREMA-D WAV dosyalarına uygun)
        y, sr = librosa.load(path, sr=self.sr)
        y = y.astype("float32")
        return y, sr

    def _extract_features(self, y, sr):
        # MFCC çıkar
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=self.n_mfcc
        )
        mfcc = mfcc.T  # (time, mfcc)

        # pad veya kes
        if mfcc.shape[0] < self.max_len:
            pad_width = self.max_len - mfcc.shape[0]
            mfcc = np.pad(
                mfcc,
                ((0, pad_width), (0, 0)),
                mode="constant"
            )
        else:
            mfcc = mfcc[:self.max_len, :]

        return mfcc

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["path"]
        label = int(row["label"])

        try:
            y, sr = self._load_audio(path)
            mfcc = self._extract_features(y, sr)

        except Exception as e:
            # Hata varsa uyarı ver ama yine de tensor döndür
            print(f"Uyarı: örnek {idx} ({path}) yüklenemedi: {e}  -> boş örnek kullanılacak.")
            y = np.zeros(int(self.sr * 1.0), dtype="float32")  # 1 sn sessiz
            sr = self.sr
            mfcc = self._extract_features(y, sr)

        x_tensor = torch.tensor(mfcc, dtype=torch.float32)          # (T, F)
        y_tensor = torch.tensor(label, dtype=torch.long)

        return x_tensor, y_tensor
