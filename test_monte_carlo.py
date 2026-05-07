# test_monte_carlo.py
from cards import Card
from monte_carlo import simulate_win_probability
import time

# Test 1: Pocket Aces preflop (ΑΑ — το καλύτερο starting hand)
print("Test 1: Pocket Aces preflop")
hole = [Card(14, 's'), Card(14, 'h')]
board = []

start = time.time()
result = simulate_win_probability(hole, board)
elapsed = time.time() - start

print(f"  Win:  {result['win']*100:.1f}%")
print(f"  Tie:  {result['tie']*100:.1f}%")
print(f"  Loss: {result['loss']*100:.1f}%")
print(f"  Sims: {result['num_simulations']}  ±{result['margin_of_error']*100:.2f}%")
print(f"  Time: {elapsed:.2f}s")
print(f"  Expected: ~85% win (pocket AA vs random)")
print()

# Test 2: 7-2 offsuit (το χειρότερο starting hand)
print("Test 2: 7-2 offsuit preflop")
hole = [Card(7, 'c'), Card(2, 'd')]
board = []
result = simulate_win_probability(hole, board)
print(f"  Win: {result['win']*100:.1f}%  ±{result['margin_of_error']*100:.2f}%")
print(f"  Expected: ~35% win (weakest hand)")
print()

# Test 3: AS KH με flop QC 10D 2S
print("Test 3: AK vs flop Q-10-2")
hole = [Card(14, 's'), Card(13, 'h')]
board = [Card(12, 'c'), Card(10, 'd'), Card(2, 's')]
result = simulate_win_probability(hole, board)
print(f"  Win: {result['win']*100:.1f}%  ±{result['margin_of_error']*100:.2f}%")
print(f"  Tie: {result['tie']*100:.1f}%")