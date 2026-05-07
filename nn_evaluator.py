# nn_evaluator.py
import numpy as np
from cards import RANKS, SUITS, Deck
from monte_carlo import simulate_win_probability

_SUIT_IDX = {s: i for i, s in enumerate(SUITS)}  # c=0,d=1,h=2,s=3


def card_to_index(card) -> int:
    return (card.rank - 2) * 4 + _SUIT_IDX[card.suit]  # 0-51


def encode_hand(hole_cards: list, board: list) -> np.ndarray:
    """104-dim binary vector: first 52 = hole cards, next 52 = board."""
    vec = np.zeros(104, dtype=np.float32)
    for c in hole_cards:
        vec[card_to_index(c)] = 1.0
    for c in board:
        vec[52 + card_to_index(c)] = 1.0
    return vec


def _relu(x):
    return np.maximum(0.0, x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


class PokerNN:
    """
    Feedforward NN: 104 → 128 → 64 → 1
    Προβλέπει win probability από hole cards + board.
    Χρησιμοποιεί numpy (χωρίς PyTorch), MAE target ≤ 5%.
    """

    def __init__(self):
        self.W1 = np.random.randn(104, 128).astype(np.float32) * np.sqrt(2.0 / 104)
        self.b1 = np.zeros(128, dtype=np.float32)
        self.W2 = np.random.randn(128, 64).astype(np.float32) * np.sqrt(2.0 / 128)
        self.b2 = np.zeros(64, dtype=np.float32)
        self.W3 = np.random.randn(64, 1).astype(np.float32) * np.sqrt(2.0 / 64)
        self.b3 = np.zeros(1, dtype=np.float32)

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._X = X
        self._z1 = X @ self.W1 + self.b1
        self._a1 = _relu(self._z1)
        self._z2 = self._a1 @ self.W2 + self.b2
        self._a2 = _relu(self._z2)
        self._z3 = self._a2 @ self.W3 + self.b3
        self._out = _sigmoid(self._z3)
        return self._out

    def _backward(self, y: np.ndarray, lr: float):
        n = self._X.shape[0]
        # MSE gradient at output (shape n,1)
        d = (self._out - y.reshape(-1, 1)) * (2.0 / n)
        # sigmoid layer
        d_z3 = d * self._out * (1.0 - self._out)
        dW3 = self._a2.T @ d_z3
        db3 = d_z3.sum(axis=0)
        # relu layer 2
        d_a2 = d_z3 @ self.W3.T
        d_z2 = d_a2 * (self._z2 > 0)
        dW2 = self._a1.T @ d_z2
        db2 = d_z2.sum(axis=0)
        # relu layer 1
        d_a1 = d_z2 @ self.W2.T
        d_z1 = d_a1 * (self._z1 > 0)
        dW1 = self._X.T @ d_z1
        db1 = d_z1.sum(axis=0)

        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 200, lr: float = 0.005, batch_size: int = 64,
              verbose: bool = True):
        for epoch in range(epochs):
            idx = np.random.permutation(len(X))
            X, y = X[idx], y[idx]
            for i in range(0, len(X), batch_size):
                xb = X[i:i + batch_size]
                yb = y[i:i + batch_size]
                self.forward(xb)
                self._backward(yb, lr)
            if verbose and epoch % 20 == 0:
                pred = self.forward(X).flatten()
                mae = float(np.mean(np.abs(pred - y)))
                print(f"Epoch {epoch:>3}: MAE = {mae:.4f} ({mae*100:.2f}%)")

    def predict(self, hole_cards: list, board: list) -> float:
        x = encode_hand(hole_cards, board).reshape(1, -1)
        return float(self.forward(x)[0, 0])

    def save(self, path: str = 'poker_nn.npz'):
        np.savez(path, W1=self.W1, b1=self.b1,
                 W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3)
        print(f"Model saved to {path}")

    def load(self, path: str = 'poker_nn.npz'):
        data = np.load(path)
        self.W1, self.b1 = data['W1'], data['b1']
        self.W2, self.b2 = data['W2'], data['b2']
        self.W3, self.b3 = data['W3'], data['b3']
        print(f"Model loaded from {path}")


def generate_training_data(n_samples: int = 3000,
                           mc_target_margin: float = 0.03) -> tuple:
    """
    Παράγει training data χρησιμοποιώντας Monte Carlo ως ground truth.
    mc_target_margin=0.03 → ±3% MC accuracy (γρηγορότερο από ±1%).
    """
    X, y = [], []
    for i in range(n_samples):
        deck = Deck()
        deck.shuffle()
        hole_cards = deck.deal(2)
        board_size = int(np.random.choice([0, 3, 4, 5]))
        board = deck.deal(board_size)

        result = simulate_win_probability(
            hole_cards, board,
            target_margin=mc_target_margin,
            min_sims=1000,
            max_sims=20_000,
        )
        X.append(encode_hand(hole_cards, board))
        y.append(result['win'])

        if (i + 1) % 200 == 0:
            print(f"Generated {i + 1}/{n_samples} samples...")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


if __name__ == '__main__':
    print("Generating training data (3000 hands)...")
    X, y = generate_training_data(n_samples=3000)

    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    print(f"\nTraining NN on {len(X_train)} samples, validating on {len(X_val)}...")
    nn = PokerNN()
    nn.train(X_train, y_train, epochs=200, lr=0.005, batch_size=64)

    val_pred = nn.forward(X_val).flatten()
    val_mae = float(np.mean(np.abs(val_pred - y_val)))
    print(f"\nValidation MAE: {val_mae:.4f} ({val_mae*100:.2f}%)")

    if val_mae <= 0.05:
        print("Target ±5% accuracy achieved!")
    else:
        print("Target not yet reached — try more epochs or data.")

    nn.save('poker_nn.npz')
