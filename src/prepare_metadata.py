import os
import pandas as pd

# CREMA-D audio klasörünün yolu
CREMAD_AUDIO_DIR = os.path.join("data", "CREMA-D", "AudioWAV")
OUT_CSV = os.path.join("metadata", "cremad_metadata.csv")

EMOTION_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

LABEL_TO_ID = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5,
}

def build_metadata():
    print("CREMA-D metadata oluşturuluyor...")
    print("Klasör:", os.path.abspath(CREMAD_AUDIO_DIR))

    if not os.path.isdir(CREMAD_AUDIO_DIR):
        print("❌ AudioWAV klasörü bulunamadı!")
        return

    rows = []
    for fname in os.listdir(CREMAD_AUDIO_DIR):
        if fname.lower().endswith(".wav"):
            parts = fname.split("_")
            if len(parts) < 3:
                continue
            emo_code = parts[2]  # Örneğin ANG, HAP, SAD
            emo_name = EMOTION_MAP.get(emo_code)
            if emo_name is None:
                continue

            rows.append({
                "path": os.path.join(CREMAD_AUDIO_DIR, fname),
                "emotion": emo_name,
                "label": LABEL_TO_ID[emo_name]
            })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"✅ Metadata kaydedildi → {OUT_CSV}")
    print(f"Toplam {len(df)} satır oluşturuldu.")

if __name__ == "__main__":
    build_metadata()
