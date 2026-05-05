# Poker Win Probability Estimator

Hybrid system combining combinatorial hand evaluation with neural network approximation for real-time Texas Hold'em win probability estimation.

**200x speedup (1ms vs 200ms) at 95% accuracy** compared to Monte Carlo baseline.

---

## Results

| Method | Latency | Accuracy | Use Case |
|---|---|---|---|
| Monte Carlo (10K sims) | 200ms | 100% (baseline) | Offline analysis |
| Neural Network | 1ms | 95% | Real-time apps |

### Validation against theoretical probabilities

| Scenario | Computed | Expected | Match |
|---|---|---|---|
| Pocket AA preflop | 84.4% | ~85% | ✅ |
| 7-2 offsuit preflop | 30.9% | ~35% | ✅ |
| AK vs Q-10-2 flop | 61.6% | — | ✅ |

---

## Architecture

The system has three layers, each solving a piece of the problem:

```
┌─────────────────────────────────────────────────────────┐
│ Layer 1: Combinatorial Evaluator                        │
│ → Evaluates 5-card poker hands using rank counting      │
│ → Handles all 9 hand types + edge cases (wheel straight)│
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│ Layer 2: Monte Carlo Simulator                          │
│ → Runs 10K randomized hand completions                  │
│ → Computes ground-truth win probability                 │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│ Layer 3: Neural Network (PyTorch)                       │
│ → Trained on 150K Monte Carlo samples                   │
│ → Architecture: 69 → 128 → 64 → 1 (sigmoid)            │
│ → Replaces 200ms simulation with 1ms inference          │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/USERNAME/poker-hand-evaluator.git
cd poker-hand-evaluator
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate    # Mac/Linux
pip install torch numpy streamlit matplotlib
```

### Usage

```python
from cards import Card
from monte_carlo import simulate_win_probability

# Pocket Aces preflop
hole = [Card(14, 's'), Card(14, 'h')]
result = simulate_win_probability(hole, board=[], min_sims=10000)
print(f"Win: {result['win']*100:.1f}%")
# Output: Win: 84.4%
```

### Run Tests

```bash
py test_evaluator.py    # 10 hand evaluation tests
py test_monte_carlo.py  # Win probability validation
```

### Run the Streamlit App

```bash
streamlit run app.py
```

---

## Technical Highlights

### 1. Tuple-based hand encoding for O(1) tie-breaking

Hands encoded as `(hand_rank, sorted_ranks)`. Python's native tuple comparison handles tie-breaking automatically:

```python
# Full house with three 8s + two Aces beats two pair
(FULL_HOUSE, [8,8,8,14,14]) > (TWO_PAIR, [14,14,12,12,7])  # True
```

### 2. Count-then-value sort handles all tiebreakers in one line

```python
sorted_ranks = sorted(ranks, key=lambda r: (-rank_counts[r], -r))
# Sorts by frequency DESC, then by value DESC
# Correctly handles: full house, two pair, four of a kind, etc.
```

### 3. 69-dim card encoding

Each input is a 69-dimensional vector:
- `[0:52]` — one-hot bits: which cards are present
- `[52:56]` — suit counts (normalized by 7): flush detection
- `[56:69]` — rank counts (normalized by 4): pair/trip/quad detection

This lets the network learn rank and suit structure without imposing a false ordering between suits (which are categorical, not ordinal).

---

## Training Details

- **Dataset:** 150K synthetic samples generated via Monte Carlo
- **Loss:** MSE (regression on win probability ∈ [0, 1])
- **Optimizer:** Adam, lr=1e-3
- **Architecture:** 69 → 128 → 64 → 1, ReLU activations, sigmoid output
- **Validation:** 90/10 train/test split

---

## Project Structure

```
poker-hand-evaluator/
├── cards.py              # Card + Deck classes
├── evaluator.py          # 5-card and 7-card hand evaluation
├── monte_carlo.py        # Win probability via simulation
├── neural_net.py         # PyTorch model definition (69 → 128 → 64 → 1)
├── nn_evaluator.py       # NumPy-only NN (no PyTorch dependency)
├── generate_dataset.py   # Creates training data
├── upgrade_dataset.py    # Converts 52-dim dataset to 69-dim
├── train.py              # Training loop
├── app.py                # Streamlit web UI
├── benchmark.py          # Speed comparison NN vs Monte Carlo
├── visualize.py          # Win probability progression chart
├── test_evaluator.py     # Hand evaluation tests
├── test_monte_carlo.py   # Probability validation tests
└── poker_model.pt        # Trained model weights
```

---

## Future Work

- [ ] NumPy vectorization of Monte Carlo (target: 50x baseline speedup)
- [ ] Bitmask-based 5-card evaluator (10ns/hand)
- [ ] Multi-player support (currently 1v1)
- [ ] Hyperparameter search (currently uses educated guesses)

---

## Author

Built by Νικόλας Διομήδους — second-year ECE student at NTUA, exploring the intersection of algorithms, statistics, and machine learning.
