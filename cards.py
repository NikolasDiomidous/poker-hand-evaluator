# cards.py

# Σταθερές για ranks. Τα J/Q/K/A είναι 11/12/13/14.
# Γιατί όχι 1-13; Γιατί θέλουμε το A να είναι "μεγαλύτερο" από το K σε συγκρίσεις.
RANKS = list(range(2, 15))   # [2, 3, 4, ..., 14]
SUITS = ['c', 'd', 'h', 's']  # clubs, diamonds, hearts, spades

RANK_SYMBOLS = {11: 'J', 12: 'Q', 13: 'K', 14: 'A'}
import random

class Card:
    """Αναπαριστά μια κάρτα poker."""
    
    def __init__(self, rank: int, suit: str):
        # Τα validations είναι important — αν κάποιος βάλει rank=20, να σκάσει αμέσως
        if rank not in RANKS:
            raise ValueError(f"Invalid rank: {rank}")
        if suit not in SUITS:
            raise ValueError(f"Invalid suit: {suit}")
        
        self.rank = rank
        self.suit = suit
    
    def __repr__(self):
        """Πώς εμφανίζεται η κάρτα όταν την κάνεις print. π.χ. 'AS', '10H'"""
        rank_str = RANK_SYMBOLS.get(self.rank, str(self.rank))
        return f"{rank_str}{self.suit.upper()}"
    
    def __eq__(self, other):
        """Επιτρέπει Card(14,'s') == Card(14,'s') → True"""
        return self.rank == other.rank and self.suit == other.suit
    
    def __hash__(self):
        """Χρειάζεται για να μπαίνουν κάρτες σε sets"""
        return hash((self.rank, self.suit))
    


class Deck:
    """Μια τράπουλα 52 καρτών."""
    def __init__(self):
        self.cards = [Card(r, s) for r in RANKS for s in SUITS]
        # ↑ αυτό είναι list comprehension: φτιάχνει 13 × 4 = 52 κάρτες
    
    def shuffle(self):
        import random
        random.shuffle(self.cards)  # shuffle in-place
    
    def deal(self, n: int) -> list:
        """Τραβάει n κάρτες από την κορυφή."""
        if n > len(self.cards):
            raise ValueError("Not enough cards left")
        dealt = self.cards[:n]       # πάρε τις πρώτες n
        self.cards = self.cards[n:]  # κράτα τις υπόλοιπες
        return dealt
    
    def remove(self, cards_to_remove: list):
        """Αφαιρεί συγκεκριμένες κάρτες (χρήσιμο για Monte Carlo αργότερα)."""
        self.cards = [c for c in self.cards if c not in cards_to_remove]