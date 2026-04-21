# evaluator.py
from collections import Counter
from cards import Card

# Hand rankings: όσο μεγαλύτερος αριθμός, τόσο καλύτερο χέρι
HAND_NAMES = [
    'high_card', 'pair', 'two_pair', 'three_of_a_kind',
    'straight', 'flush', 'full_house', 'four_of_a_kind',
    'straight_flush', 'royal_flush'
]
HIGH_CARD, PAIR, TWO_PAIR, THREE_KIND, STRAIGHT, \
FLUSH, FULL_HOUSE, FOUR_KIND, STRAIGHT_FLUSH, ROYAL_FLUSH = range(10)


def evaluate_5card_hand(cards: list) -> tuple:
    """
    Δέχεται ακριβώς 5 κάρτες και επιστρέφει (hand_rank, tiebreakers).
    Το tiebreakers είναι λίστα ranks ταξινομημένη για συγκρίσεις.
    """
    assert len(cards) == 5, "Need exactly 5 cards"
    
    ranks = [c.rank for c in cards]
    suits = [c.suit for c in cards]
    
    # Counter({14: 2, 10: 2, 5: 1}) για δύο ζευγάρια π.χ.
    rank_counts = Counter(ranks)
    
    # Ταξινόμησε τα ranks: πρώτα κατά πλήθος (τριάδα πριν ζευγάρι), μετά κατά αξία
    # Αυτό είναι κρίσιμο για σωστά tiebreakers!
    # π.χ. full house με τρεις 8 και δύο Α → [8,8,8,14,14] σωστά
    sorted_ranks = sorted(ranks, key=lambda r: (-rank_counts[r], -r))
    
    counts_pattern = sorted(rank_counts.values(), reverse=True)
    # π.χ. [4,1] = quads, [3,2] = full house, [2,2,1] = two pair
    
    is_flush = len(set(suits)) == 1
    
    # Straight: 5 διαφορετικά ranks, διαφορά max-min = 4
    unique_ranks = set(ranks)
    is_straight = len(unique_ranks) == 5 and max(ranks) - min(ranks) == 4
    
    # Special case: A-2-3-4-5 (wheel straight) — το A μετράει ως 1
    if unique_ranks == {14, 2, 3, 4, 5}:
        is_straight = True
        sorted_ranks = [5, 4, 3, 2, 1]  # το A γίνεται low
    
    # Τώρα η ιεραρχία — από καλύτερο προς χειρότερο
    if is_straight and is_flush:
        if max(ranks) == 14 and min(ranks) == 10:
            return (ROYAL_FLUSH, sorted_ranks)
        return (STRAIGHT_FLUSH, sorted_ranks)
    if counts_pattern == [4, 1]:
        return (FOUR_KIND, sorted_ranks)
    if counts_pattern == [3, 2]:
        return (FULL_HOUSE, sorted_ranks)
    if is_flush:
        return (FLUSH, sorted(ranks, reverse=True))
    if is_straight:
        return (STRAIGHT, sorted_ranks)
    if counts_pattern == [3, 1, 1]:
        return (THREE_KIND, sorted_ranks)
    if counts_pattern == [2, 2, 1]:
        return (TWO_PAIR, sorted_ranks)
    if counts_pattern == [2, 1, 1, 1]:
        return (PAIR, sorted_ranks)
    return (HIGH_CARD, sorted(ranks, reverse=True))
from itertools import combinations

def evaluate_7card_hand(cards: list) -> tuple:
    """Από 7 κάρτες, βρες το καλύτερο 5-card hand."""
    assert len(cards) == 7
    best = (HIGH_CARD, [0])
    for combo in combinations(cards, 5):
        score = evaluate_5card_hand(list(combo))
        if score > best:
            best = score
    return best