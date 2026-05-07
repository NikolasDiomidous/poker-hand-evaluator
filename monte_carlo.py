# monte_carlo.py
import math
from cards import Card, Deck
from evaluator import evaluate_7card_hand

_Z95 = 1.96  # z-score for 95% confidence interval


def simulate_win_probability(
    hole_cards: list,
    board: list,
    target_margin: float = 0.01,
    min_sims: int = 10_000,
    max_sims: int = 100_000,
) -> dict:
    """
    Υπολογίζει την πιθανότητα νίκης σε Texas Hold'em με Monte Carlo.
    Τρέχει προσομοιώσεις μέχρι το 95% confidence interval να είναι ±target_margin.

    Args:
        hole_cards: Τα 2 δικά σου χαρτιά, π.χ. [Card(14,'s'), Card(13,'h')]
        board: Οι κάρτες στο τραπέζι (0, 3, 4, ή 5 κάρτες)
        target_margin: Στόχος ακρίβειας (default 0.01 = ±1%)
        min_sims: Ελάχιστες προσομοιώσεις πριν ελέγξουμε σύγκλιση
        max_sims: Μέγιστες προσομοιώσεις (ασφαλιστική δικλείδα)

    Returns:
        Dictionary με 'win', 'tie', 'loss', 'num_simulations', 'margin_of_error'
    """
    assert len(hole_cards) == 2, "Need exactly 2 hole cards"
    assert len(board) in [0, 3, 4, 5], "Board must have 0, 3, 4, or 5 cards"

    known_cards = hole_cards + board
    wins = ties = losses = 0
    n = 0

    for _ in range(max_sims):
        deck = Deck()
        deck.remove(known_cards)
        deck.shuffle()

        opponent_hole = deck.deal(2)

        cards_needed = 5 - len(board)
        additional_board = deck.deal(cards_needed) if cards_needed > 0 else []
        full_board = board + additional_board

        my_score = evaluate_7card_hand(hole_cards + full_board)
        opponent_score = evaluate_7card_hand(opponent_hole + full_board)

        if my_score > opponent_score:
            wins += 1
        elif my_score < opponent_score:
            losses += 1
        else:
            ties += 1

        n += 1

        if n >= min_sims:
            # Effective win probability (ties count as half a win)
            p = (wins + 0.5 * ties) / n
            margin = _Z95 * math.sqrt(p * (1.0 - p) / n)
            if margin <= target_margin:
                break

    p_final = (wins + 0.5 * ties) / n
    margin_of_error = _Z95 * math.sqrt(p_final * (1.0 - p_final) / n)

    return {
        'win': wins / n,
        'tie': ties / n,
        'loss': losses / n,
        'num_simulations': n,
        'margin_of_error': margin_of_error,
    }