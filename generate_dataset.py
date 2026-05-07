# generate_dataset.py
#
# Στόχος: Τρέχουμε Monte Carlo πολλές φορές με τυχαία χέρια,
# και αποθηκεύουμε ζεύγη (encoded_input, win_probability) για training.

import numpy as np
import random
from cards import Card, Deck, RANKS, SUITS
from monte_carlo import simulate_win_probability

# --- Παράμετροι ---
NUM_SAMPLES = 150_000    # πόσα training examples θα φτιάξουμε
SIMS_PER_SAMPLE = 1_000  # Monte Carlo simulations ανά example (λιγότερα = πιο γρήγορο, λίγο θόρυβος)
OUTPUT_FILE = "poker_dataset.npz"


def card_to_index(card: Card) -> int:
    """
    Μετατρέπει μια κάρτα σε αριθμό 0-51.
    Λογική: (rank_index * 4) + suit_index
    π.χ. 2♣ = 0, 2♦ = 1, ..., A♠ = 51
    """
    rank_idx = RANKS.index(card.rank)   # 0..12
    suit_idx = SUITS.index(card.suit)   # 0..3
    return rank_idx * 4 + suit_idx      # 0..51


def encode_cards(cards: list) -> np.ndarray:
    """
    Επιστρέφει 69-dim vector:
      [0:52]  one-hot bits       — ποιες κάρτες υπάρχουν
      [52:56] suit counts /7     — πόσες κάρτες ανά suit  (flush detection)
      [56:69] rank counts /4     — πόσες κάρτες ανά rank  (pair/trip/quad detection)
    """
    vec         = np.zeros(69, dtype=np.float32)
    suit_counts = np.zeros(4,  dtype=np.float32)
    rank_counts = np.zeros(13, dtype=np.float32)
    for card in cards:
        vec[card_to_index(card)]             = 1.0
        suit_counts[SUITS.index(card.suit)] += 1
        rank_counts[RANKS.index(card.rank)] += 1
    vec[52:56] = suit_counts / 7.0
    vec[56:69] = rank_counts / 4.0
    return vec


def random_hand():
    """
    Επιλέγει τυχαία: 2 hole cards + 0, 3, 4, ή 5 board cards.
    Επιστρέφει (hole_cards, board_cards).
    """
    deck = Deck()
    deck.shuffle()

    hole = deck.deal(2)

    # Τυχαία επιλογή: preflop / flop / turn / river
    board_size = random.choice([0, 3, 4, 5])
    board = deck.deal(board_size) if board_size > 0 else []

    return hole, board


def generate(num_samples: int, sims_per_sample: int):
    """
    Κύρια συνάρτηση: φτιάχνει το dataset.
    Επιστρέφει X (inputs) και y (labels).
    """
    # X: κάθε γραμμή είναι ένα 69-dim vector (τα χαρτιά)
    X = np.zeros((num_samples, 69), dtype=np.float32)
    # y: κάθε τιμή είναι η πιθανότητα νίκης (0.0 - 1.0)
    y = np.zeros(num_samples, dtype=np.float32)

    print(f"Generating {num_samples:,} samples ({sims_per_sample} MC sims each)...")
    print("This will take a few HOURS. Progress every 10%:\n")

    for i in range(num_samples):
        hole, board = random_hand()

        # Τρέξε Monte Carlo για να πάρεις την "αληθινή" πιθανότητα
        result = simulate_win_probability(hole, board, min_sims=sims_per_sample, max_sims=sims_per_sample)

        # Encode: hole + board μαζί σε ένα 52-bit vector
        X[i] = encode_cards(hole + board)

        # Label: win probability (αγνοούμε ties για απλότητα)
        y[i] = result['win']

        # Progress report κάθε 10%
        if (i + 1) % (num_samples // 10) == 0:
            pct = (i + 1) / num_samples * 100
            print(f"  {pct:.0f}% — sample {i+1:,}/{num_samples:,}, last win_prob={y[i]:.3f}")

    return X, y


if __name__ == "__main__":
    X, y = generate(NUM_SAMPLES, SIMS_PER_SAMPLE)

    # Αποθήκευση σε .npz (compressed NumPy format)
    np.savez_compressed(OUTPUT_FILE, X=X, y=y)

    print(f"\nDataset saved to '{OUTPUT_FILE}'")
    print(f"Shape: X={X.shape}, y={y.shape}")
    print(f"Win prob range: min={y.min():.3f}, max={y.max():.3f}, mean={y.mean():.3f}")
