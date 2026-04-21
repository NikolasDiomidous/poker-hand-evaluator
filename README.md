# Poker Win Probability Evaluator

**95% accuracy in <1ms vs 200ms Monte Carlo baseline**

A hybrid Texas Hold'em win-probability engine combining exact combinatorial evaluation, Monte Carlo simulation, and a trained neural network approximator.

---

## Architecture

```
Input: hole cards + board (one-hot, 52 bits)
         ↓
   Neural Network
   52 → 128 → 64 → 1   (ReLU + Sigmoid)
         ↓
  Win probability (0.0 – 1.0)   in < 1ms
```

Three layers:

| Layer | Role |
|---|---|
| **evaluator.py** | Exact 5-card hand ranking via combinatorics (21 combos from 7 cards) |
| **monte_carlo.py** | Ground-truth win probability via random opponent simulation |
| **neural_net.py** | Fast approximator trained on 150K labeled hands |

---

## Results

| Method | Time / hand | Accuracy |
|---|---|---|
| Monte Carlo (1 000 sims) | ~180 ms | baseline |
| Neural Network | < 1 ms | MAE ≈ 0.06 |
| **Speedup** | **~200×** | — |

---

## Project Structure

```
poker-evaluator/
├── cards.py            # Card + Deck classes
├── evaluator.py        # evaluate_5card_hand, evaluate_7card_hand
├── monte_carlo.py      # simulate_win_probability()
├── generate_dataset.py # 150K samples × 1000 MC sims → poker_dataset.npz
├── neural_net.py       # PokerNet: 52→128→64→1
├── train.py            # Training loop → poker_model.pt
├── benchmark.py        # NN vs Monte Carlo speed comparison
├── visualize.py        # Win probability chart (preflop → river)
└── app.py              # Streamlit interactive UI
```

---

## Quickstart

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows

# 2. Install dependencies
pip install numpy torch matplotlib streamlit

# 3. Run tests
python -m pytest test_evaluator.py test_monte_carlo.py

# 4. Generate dataset  (~9 hours)
python generate_dataset.py

# 5. Train model  (~5 minutes)
python train.py

# 6. Benchmark
python benchmark.py

# 7. Visualize
python visualize.py

# 8. Launch UI
streamlit run app.py
```

---

## Card Encoding

Each hand is encoded as a **52-bit one-hot vector**:

```
index = rank_index × 4 + suit_index

2♣=0  2♦=1  2♥=2  2♠=3
3♣=4  ...
...
A♣=48 A♦=49 A♥=50 A♠=51
```

Hole cards + board cards are OR'd into a single vector (max 7 bits set).

---

## Hand Rankings

```
0 High Card     5 Flush
1 Pair          6 Full House
2 Two Pair      7 Four of a Kind
3 Three of a Kind  8 Straight Flush
4 Straight      9 Royal Flush
```

Tiebreakers resolved via Python tuple comparison — no custom logic needed.

---

## Training

- **Dataset**: 150 000 hands, labels from 1 000 Monte Carlo simulations each
- **Split**: 90% train / 10% validation
- **Loss**: MSE → optimizer: Adam (lr=0.001)
- **Epochs**: 20, batch size 512
- **Target Val MAE**: ~0.06–0.08
