# visualize.py
#
# Δείχνει πώς αλλάζει η win probability από preflop → flop → turn → river.
# Χρησιμοποιεί και Monte Carlo (αλήθεια) και Neural Network (πρόβλεψη).

import numpy as np
import torch
import matplotlib.pyplot as plt
from cards import Card
from monte_carlo import simulate_win_probability
from neural_net import PokerNet
from generate_dataset import encode_cards

MODEL_FILE = "poker_model.pt"
MC_SIMS    = 3_000   # αρκετά sims για αξιόπιστες εκτιμήσεις στο γράφημα


def load_model():
    model = PokerNet()
    model.load_state_dict(torch.load(MODEL_FILE, weights_only=True))
    model.eval()
    return model


def get_mc_prob(hole, board):
    r = simulate_win_probability(hole, board, num_simulations=MC_SIMS)
    return r['win']


def get_nn_prob(hole, board, model):
    vec = encode_cards(hole + board)
    x   = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)  # shape [1, 52]
    with torch.no_grad():
        return model(x).item()


def plot_progression(hole, board_5, label=""):
    """
    Σχεδιάζει τη μεταβολή win probability ανά street.

    hole   : [Card, Card]          — τα 2 δικά σου χαρτιά
    board_5: [Card × 5]            — full board (flop + turn + river)
    label  : string                — τίτλος γραφήματος
    """
    model  = load_model()
    stages = ['Preflop', 'Flop', 'Turn', 'River']
    boards = [[], board_5[:3], board_5[:4], board_5[:5]]

    mc_probs = []
    nn_probs = []

    print(f"\n  Hand : {hole[0]} {hole[1]}")
    print(f"  Board: {board_5}\n")
    print(f"  {'Stage':<10} {'Monte Carlo':>12} {'Neural Net':>12}")
    print(f"  {'-'*36}")

    for stage, board in zip(stages, boards):
        mc = get_mc_prob(hole, board)
        nn = get_nn_prob(hole, board, model)
        mc_probs.append(mc)
        nn_probs.append(nn)
        print(f"  {stage:<10} {mc:>11.1%} {nn:>11.1%}")

    # --- Γράφημα ---
    x   = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(x, mc_probs, 'o-',  color='steelblue',  linewidth=2.5,
            markersize=9, label=f'Monte Carlo ({MC_SIMS} sims)')
    ax.plot(x, nn_probs, 's--', color='darkorange', linewidth=2.5,
            markersize=9, label='Neural Network')

    ax.axhline(0.5, color='gray', linestyle=':', linewidth=1.2, alpha=0.6,
               label='50% (even odds)')

    ax.fill_between(x, mc_probs, 0.5,
                    where=[p >= 0.5 for p in mc_probs],
                    alpha=0.08, color='green')
    ax.fill_between(x, mc_probs, 0.5,
                    where=[p < 0.5 for p in mc_probs],
                    alpha=0.08, color='red')

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=12)
    ax.set_ylabel('Win Probability', fontsize=12)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.set_title(label or f'{hole[0]} {hole[1]} — Win Probability by Street', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = 'win_probability.png'
    plt.savefig(out, dpi=150)
    plt.show()
    print(f"\n  Saved → {out}")


if __name__ == "__main__":
    # --- Παράδειγμα 1: Pocket Aces ---
    hole  = [Card(14, 's'), Card(14, 'h')]           # A♠ A♥
    board = [
        Card(13, 'c'), Card(7,  'd'), Card(2, 'h'),  # flop:  K♣ 7♦ 2♥
        Card(9,  's'),                                # turn:  9♠
        Card(5,  'c'),                                # river: 5♣
    ]
    plot_progression(hole, board, label="A♠A♥ (Pocket Aces) — Win Probability by Street")
