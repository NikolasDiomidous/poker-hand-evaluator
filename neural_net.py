# neural_net.py
#
# Ορίζουμε την αρχιτεκτονική του neural network με PyTorch.

import torch
import torch.nn as nn   # nn = neural network modules


class PokerNet(nn.Module):
    """
    Feedforward neural network για πρόβλεψη win probability.

    Input:  52 floats (one-hot encoded cards)
    Output: 1 float  (win probability, 0.0 - 1.0)

    Αρχιτεκτονική: 52 → 128 → 64 → 1
    """

    def __init__(self):
        super().__init__()   # υποχρεωτικό για κάθε PyTorch model

        # nn.Sequential: "τρέξε αυτά τα layers με τη σειρά"
        self.network = nn.Sequential(
            # Layer 1: 69 inputs → 128 neurons  (52 one-hot + 4 suit counts + 13 rank counts)
            nn.Linear(69, 128),   # Linear = fully connected layer (κάθε neuron συνδέεται με όλα τα inputs)
            nn.ReLU(),            # ReLU: activation function — "αν αρνητικό → 0, αν θετικό → ίδιο"
                                  # χωρίς αυτό, το network δεν μπορεί να μάθει μη-γραμμικές σχέσεις

            # Layer 2: 128 → 64 neurons
            nn.Linear(128, 64),
            nn.ReLU(),

            # Output layer: 64 → 1 neuron
            nn.Linear(64, 1),
            nn.Sigmoid(),         # Sigmoid: squashes output σε (0, 1) — τέλειο για probability
        )

    def forward(self, x):
        """
        Forward pass: παίρνει input tensor x, επιστρέφει prediction.
        Το PyTorch καλεί αυτό αυτόματα όταν γράφεις model(x).
        """
        return self.network(x).squeeze(-1)   # squeeze: αφαιρεί την τελευταία διάσταση [batch,1] → [batch]


if __name__ == "__main__":
    # Quick sanity check
    model = PokerNet()
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test με fake input
    fake_input = torch.zeros(5, 52)   # batch of 5 samples, 52 features each
    fake_input[0, 51] = 1.0           # βάλε A♠
    fake_input[0, 38] = 1.0           # βάλε K♥
    output = model(fake_input)
    print(f"Output shape: {output.shape}")   # → torch.Size([5])
    print(f"Sample predictions: {output.detach().numpy().round(3)}")
