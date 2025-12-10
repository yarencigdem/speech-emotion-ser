import os
import torch
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report

from model import LSTMEmotionClassifier, GRUEmotionClassifier
from dataset import CremaDDataset

METADATA_CSV = os.path.join("metadata", "cremad_metadata.csv")
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def train_one_model(model, train_loader, val_loader, name: str):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0
    best_path = None

    for epoch in range(EPOCHS):
        # ---- TRAIN ----
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        avg_train_loss = total_loss / len(train_loader.dataset)

        # ---- VALID ----
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                y = y.to(DEVICE)
                logits = model(x)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds, average="macro")

        print(f"[{name}] Epoch {epoch+1}/{EPOCHS} "
              f"TrainLoss: {avg_train_loss:.4f}  "
              f"ValAcc: {val_acc:.4f}  ValF1: {val_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(MODELS_DIR, f"{name.lower()}_cremad.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ En iyi {name} modeli kaydedildi: {best_path}")

    return best_path

def eval_model(model_class, checkpoint_path: str, test_loader):
    model = model_class(input_dim=40, num_classes=6).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    print(f"\n=== TEST SONUÇLARI ({os.path.basename(checkpoint_path)}) ===")
    print(f"Test Acc : {acc:.4f}")
    print(f"Test F1  : {f1:.4f}")
    print(classification_report(all_labels, all_preds, digits=4))
    return acc, f1

def main():
    dataset = CremaDDataset(METADATA_CSV)

    total_len = len(dataset)
    train_len = int(total_len * 0.8)
    val_len = int(total_len * 0.1)
    test_len = total_len - train_len - val_len

    train_set, val_set, test_set = random_split(
        dataset,
        [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False)

    print("=== LSTM EĞİTİMİ ===")
    lstm_model = LSTMEmotionClassifier(input_dim=40, num_classes=6)
    lstm_ckpt  = train_one_model(lstm_model, train_loader, val_loader, "LSTM")

    print("\n=== GRU EĞİTİMİ ===")
    gru_model = GRUEmotionClassifier(input_dim=40, num_classes=6)
    gru_ckpt  = train_one_model(gru_model, train_loader, val_loader, "GRU")

    # Test karşılaştırma
    if lstm_ckpt:
        eval_model(LSTMEmotionClassifier, lstm_ckpt, test_loader)
    if gru_ckpt:
        eval_model(GRUEmotionClassifier, gru_ckpt, test_loader)

if __name__ == "__main__":
    main()
