# monte_carlo.py
from cards import Card, Deck
from evaluator import evaluate_7card_hand


def simulate_win_probability(hole_cards: list, board: list, num_simulations: int = 10000) -> dict:
    """
    Υπολογίζει την πιθανότητα νίκης σε Texas Hold'em με Monte Carlo.
    
    Args:
        hole_cards: Τα 2 δικά σου χαρτιά, π.χ. [Card(14,'s'), Card(13,'h')]
        board: Οι κάρτες στο τραπέζι (0, 3, 4, ή 5 κάρτες)
        num_simulations: Πόσες προσομοιώσεις θα τρέξουμε
    
    Returns:
        Dictionary με 'win', 'tie', 'loss' probabilities
    """
    assert len(hole_cards) == 2, "Need exactly 2 hole cards"
    assert len(board) in [0, 3, 4, 5], "Board must have 0, 3, 4, or 5 cards"
    
    known_cards = hole_cards + board
    wins = 0
    ties = 0
    losses = 0
    
    for _ in range(num_simulations):
        # Φτιάξε φρέσκια τράπουλα και αφαίρεσε τις γνωστές κάρτες
        deck = Deck()
        deck.remove(known_cards)
        deck.shuffle()
        
        # Δώσε 2 κάρτες στον αντίπαλο
        opponent_hole = deck.deal(2)
        
        # Συμπλήρωσε το board ώσπου να έχει 5 κάρτες
        cards_needed = 5 - len(board)
        additional_board = deck.deal(cards_needed) if cards_needed > 0 else []
        full_board = board + additional_board
        
        # Evaluate: 2 hole + 5 board = 7 κάρτες για κάθε παίκτη
        my_score = evaluate_7card_hand(hole_cards + full_board)
        opponent_score = evaluate_7card_hand(opponent_hole + full_board)
        
        if my_score > opponent_score:
            wins += 1
        elif my_score < opponent_score:
            losses += 1
        else:
            ties += 1
    
    return {
        'win': wins / num_simulations,
        'tie': ties / num_simulations,
        'loss': losses / num_simulations,
        'num_simulations': num_simulations
    }