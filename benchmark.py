# benchmark.py
#
# Συγκρίνει ταχύτητα Neural Network vs Monte Carlo.
# Στόχος: αποδείξουμε ότι το NN είναι πολλαπλάσια φορές πιο γρήγορο.

import time
import numpy as np
import torch
from cards import Deck
from monte_carlo import simulate_win_probability
from neural_net import PokerNet
from generate_dataset import encode_cards

MODEL_FILE   = "poker_model.pt"
NUM_HANDS    = 1_000   # χέρια για benchmark
MC_SIMS      = 1_000   # simulations ανά χέρι για Monte Carlo


def random_river_hand():
    """Επιστρέφει (hole, board) με πλήρες board 5 καρτών (river)."""
    deck = Deck()
    deck.shuffle()
    hole  = deck.deal(2)
    board = deck.deal(5)
    return hole, board


def benchmark_nn(hands, model):
    """
    Κάνει inference για ΟΛΕΣ τις χέρια μαζί (batch).
    Έτσι εκμεταλλευόμαστε τη διανυσματοποίηση του PyTorch.
    """
    # Κωδικοποίησε όλα τα χέρια σε ένα 2D array: (NUM_HANDS, 52)
    inputs = np.array([encode_cards(h + b) for h, b in hands], dtype=np.float32)
    X = torch.tensor(inputs)

    start = time.perf_counter()
    with torch.no_grad():               # χωρίς gradient — πιο γρήγορο inference
        predictions = model(X)
    elapsed = time.perf_counter() - start

    return predictions.numpy(), elapsed


def benchmark_mc(hands, num_sims):
    """
    Τρέχει Monte Carlo για κάθε χέρι ξεχωριστά (sequential).
    Αυτό είναι το slow path που θέλουμε να αντικαταστήσουμε.
    """
    results = []
    start = time.perf_counter()
    for hole, board in hands:
        r = simulate_win_probability(hole, board, num_simulations=num_sims)
        results.append(r['win'])
    elapsed = time.perf_counter() - start

    return np.array(results), elapsed


if __name__ == "__main__":
    # --- 1. Φόρτωσε το εκπαιδευμένο model ---
    print("Loading model...")
    model = PokerNet()
    model.load_state_dict(torch.load(MODEL_FILE, weights_only=True))
    model.eval()

    # --- 2. Φτιάξε τυχαία χέρια ---
    print(f"Generating {NUM_HANDS:,} random river hands...")
    hands = [random_river_hand() for _ in range(NUM_HANDS)]

    # --- 3. Benchmark NN ---
    print(f"\nBenchmarking Neural Network ({NUM_HANDS:,} hands, batch)...")
    nn_preds, nn_time = benchmark_nn(hands, model)

    # --- 4. Benchmark Monte Carlo ---
    print(f"Benchmarking Monte Carlo ({MC_SIMS} sims/hand × {NUM_HANDS:,} hands)...")
    mc_preds, mc_time = benchmark_mc(hands, MC_SIMS)

    # --- 5. Υπολόγισε στατιστικά ---
    nn_per_hand_ms = nn_time / NUM_HANDS * 1_000
    mc_per_hand_ms = mc_time / NUM_HANDS * 1_000
    speedup        = mc_time / nn_time
    mae            = float(np.mean(np.abs(nn_preds - mc_preds)))

    # --- 6. Εκτύπωσε αποτελέσματα ---
    print(f"\n{'='*52}")
    print(f"  BENCHMARK RESULTS  ({NUM_HANDS:,} hands)")
    print(f"{'='*52}")
    print(f"  Neural Network : {nn_time:7.3f}s total | {nn_per_hand_ms:.4f} ms/hand")
    print(f"  Monte Carlo    : {mc_time:7.3f}s total | {mc_per_hand_ms:.2f} ms/hand")
    print(f"  Speedup        : {speedup:.0f}x faster")
    print(f"  Mean Abs Error : {mae:.4f}  ({mae*100:.2f}% off)")
    print(f"{'='*52}")
