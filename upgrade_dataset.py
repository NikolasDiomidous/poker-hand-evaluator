# upgrade_dataset.py
#
# Αναβαθμίζει το dataset προσθέτοντας engineered features:
#   52 one-hot bits  +  4 suit counts  +  13 rank counts  =  69 features
#
# Τρέχει σε λίγα δευτερόλεπτα — δεν χρειάζεται επανεκτέλεση Monte Carlo.

import numpy as np

INPUT_FILE  = "poker_dataset.npz"
OUTPUT_FILE = "poker_dataset.npz"

data  = np.load(INPUT_FILE)
X_old = data['X']   # (N, 52) ή (N, 56) ανάλογα με τι έχει τρέξει πριν
y     = data['y']

print(f"Loaded: X={X_old.shape}, y={y.shape}")

# Δούλεψε πάντα από τα πρώτα 52 bits (one-hot) που είναι σταθερά σε κάθε έκδοση
X52 = X_old[:, :52]

# --- Suit counts (4 features) ---
# Κάθε suit έχει bits στις θέσεις suit_idx, suit_idx+4, suit_idx+8, ..., suit_idx+48
# X52[:, 0::4] → στήλες 0,4,8,...,48 = όλες οι clubs για κάθε sample
suit_counts = np.stack([
    X52[:, 0::4].sum(axis=1),   # clubs    → θέσεις 0,4,8,...,48
    X52[:, 1::4].sum(axis=1),   # diamonds → θέσεις 1,5,9,...,49
    X52[:, 2::4].sum(axis=1),   # hearts   → θέσεις 2,6,10,...,50
    X52[:, 3::4].sum(axis=1),   # spades   → θέσεις 3,7,11,...,51
], axis=1).astype(np.float32) / 7.0   # normalize /7: max 7 κάρτες ανά suit

# --- Rank counts (13 features) ---
# Rank i (0=2, 1=3, ..., 12=A) έχει 4 κάρτες στις θέσεις i*4, i*4+1, i*4+2, i*4+3
# π.χ. rank "2" → θέσεις 0,1,2,3 | rank "A" → θέσεις 48,49,50,51
rank_counts = np.stack([
    X52[:, i*4 : i*4+4].sum(axis=1)   # 4 suits για rank i
    for i in range(13)
], axis=1).astype(np.float32) / 4.0   # normalize /4: max quads

# --- Συνένωσε: 52 + 4 + 13 = 69 features ---
X_new = np.concatenate([X52, suit_counts, rank_counts], axis=1)

np.savez_compressed(OUTPUT_FILE, X=X_new, y=y)
print(f"Upgraded: {X_old.shape} → {X_new.shape}")
print(f"Saved to '{OUTPUT_FILE}'")

# Sanity check
s = X_new[0]
print(f"\nSample #0:")
print(f"  cards in hand : {int(X52[0].sum())}")
print(f"  suit counts×7 : {(s[52:56] * 7).astype(int)}  (clubs,diamonds,hearts,spades)")
print(f"  rank counts×4 : {(s[56:69] * 4).astype(int)}  (2,3,...,K,A)")
