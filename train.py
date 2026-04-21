# train.py
#
# Φορτώνει το dataset, εκπαιδεύει το PokerNet, αποθηκεύει το model.

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from neural_net import PokerNet

# --- Παράμετροι training ---
DATASET_FILE = "poker_dataset.npz"
MODEL_FILE   = "poker_model.pt"
EPOCHS       = 20       # πόσες φορές θα δει ΟΛΟ το dataset
BATCH_SIZE   = 512      # πόσα samples ανά βήμα (μεγαλύτερο batch = πιο σταθερό, πιο αργό)
LEARNING_RATE = 0.001   # πόσο "επιθετικά" αλλάζουν τα weights (πολύ μεγάλο → δεν συγκλίνει)
TRAIN_SPLIT  = 0.9      # 90% training, 10% validation


def load_dataset(filepath: str):
    """Φορτώνει το .npz αρχείο και επιστρέφει PyTorch tensors."""
    data = np.load(filepath)
    X = torch.tensor(data['X'], dtype=torch.float32)   # (N, 52)
    y = torch.tensor(data['y'], dtype=torch.float32)   # (N,)
    print(f"Loaded dataset: {X.shape[0]:,} samples")
    return X, y


def split_data(X, y, train_ratio: float):
    """Χωρίζει σε train/validation sets."""
    n = len(X)
    split = int(n * train_ratio)

    # Τυχαία ανακατανομή πρώτα
    idx = torch.randperm(n)
    X, y = X[idx], y[idx]

    return X[:split], y[:split], X[split:], y[split:]


def train():
    # 1. Φόρτωσε δεδομένα
    X, y = load_dataset(DATASET_FILE)
    X_train, y_train, X_val, y_val = split_data(X, y, TRAIN_SPLIT)
    print(f"Train: {len(X_train):,} | Val: {len(X_val):,}\n")

    # 2. DataLoader: χωρίζει αυτόματα σε batches και κάνει shuffle κάθε epoch
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True    # ανακάτεψε τα data κάθε epoch για καλύτερο training
    )

    # 3. Model, loss function, optimizer
    model     = PokerNet()
    criterion = nn.MSELoss()                              # Mean Squared Error: μετράει πόσο "μακριά" είναι η πρόβλεψη
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Adam: έξυπνος αλγόριθμος που προσαρμόζει το learning rate

    print(f"Training PokerNet for {EPOCHS} epochs...\n")
    print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>10} | {'Val MAE':>8}")
    print("-" * 42)

    best_val_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        # --- Training phase ---
        model.train()   # mode που ενεργοποιεί dropout, batchnorm κλπ (δεν έχουμε εδώ αλλά καλή πρακτική)
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()           # μηδένισε τα gradients από το προηγούμενο batch
            predictions = model(X_batch)    # forward pass
            loss = criterion(predictions, y_batch)  # υπολόγισε το λάθος
            loss.backward()                 # backpropagation: υπολόγισε τα gradients
            optimizer.step()                # ενημέρωσε τα weights
            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        # --- Validation phase ---
        model.eval()    # evaluation mode (χωρίς gradient tracking — πιο γρήγορο)
        with torch.no_grad():
            val_preds = model(X_val)
            val_loss  = criterion(val_preds, y_val).item()
            val_mae   = torch.mean(torch.abs(val_preds - y_val)).item()  # Mean Absolute Error (πιο διαισθητικό)

        print(f"{epoch:>5} | {train_loss:>10.5f} | {val_loss:>10.5f} | {val_mae:>7.4f}")

        # Αποθήκευε το καλύτερο model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_FILE)

    print(f"\nBest val loss: {best_val_loss:.5f}")
    print(f"Model saved to '{MODEL_FILE}'")


if __name__ == "__main__":
    train()
