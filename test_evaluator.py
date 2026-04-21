# test_evaluator.py
from cards import Card
from evaluator import evaluate_5card_hand, HAND_NAMES

def test(name, cards, expected_hand):
    rank, tiebreakers = evaluate_5card_hand(cards)
    actual = HAND_NAMES[rank]
    status = "✓" if actual == expected_hand else "✗"
    print(f"{status} {name}: got {actual}, expected {expected_hand}")

# Royal flush
test("Royal flush", [
    Card(10, 's'), Card(11, 's'), Card(12, 's'), Card(13, 's'), Card(14, 's')
], 'royal_flush')

# Straight flush
test("Straight flush", [
    Card(5, 'h'), Card(6, 'h'), Card(7, 'h'), Card(8, 'h'), Card(9, 'h')
], 'straight_flush')

# Four of a kind
test("Quads", [
    Card(7, 'c'), Card(7, 'd'), Card(7, 'h'), Card(7, 's'), Card(2, 'c')
], 'four_of_a_kind')

# Full house
test("Full house", [
    Card(10, 'c'), Card(10, 'd'), Card(10, 'h'), Card(4, 's'), Card(4, 'c')
], 'full_house')

# Flush
test("Flush", [
    Card(2, 's'), Card(5, 's'), Card(9, 's'), Card(11, 's'), Card(13, 's')
], 'flush')

# Straight
test("Straight", [
    Card(4, 'c'), Card(5, 'd'), Card(6, 'h'), Card(7, 's'), Card(8, 'c')
], 'straight')

# Wheel straight (A-2-3-4-5)
test("Wheel straight", [
    Card(14, 'c'), Card(2, 'd'), Card(3, 'h'), Card(4, 's'), Card(5, 'c')
], 'straight')

# Two pair
test("Two pair", [
    Card(10, 'c'), Card(10, 'd'), Card(5, 'h'), Card(5, 's'), Card(2, 'c')
], 'two_pair')

# Pair
test("Pair", [
    Card(14, 'c'), Card(14, 'd'), Card(7, 'h'), Card(5, 's'), Card(2, 'c')
], 'pair')

# High card
test("High card", [
    Card(14, 'c'), Card(10, 'd'), Card(7, 'h'), Card(5, 's'), Card(2, 'c')
], 'high_card')