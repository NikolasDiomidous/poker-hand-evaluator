# app.py
#
# Streamlit UI — διαλέγεις χαρτιά, βλέπεις win probability NN vs Monte Carlo.
# Εκτέλεση: streamlit run app.py

import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt
from cards import Card, RANKS, SUITS
from monte_carlo import simulate_win_probability
from neural_net import PokerNet
from generate_dataset import encode_cards

MODEL_FILE = "poker_model.pt"

RANK_LABELS = {2:'2',3:'3',4:'4',5:'5',6:'6',7:'7',8:'8',
               9:'9',10:'10',11:'J',12:'Q',13:'K',14:'A'}
SUIT_LABELS = {'c':'♣ Clubs','d':'♦ Diamonds','h':'♥ Hearts','s':'♠ Spades'}
SUIT_SYMBOLS = {'c':'♣','d':'♦','h':'♥','s':'♠'}


@st.cache_resource
def load_model():
    """Φορτώνει το model μια φορά και το κρατάει cached."""
    model = PokerNet()
    model.load_state_dict(torch.load(MODEL_FILE, weights_only=True))
    model.eval()
    return model


def card_selector(key_prefix, label):
    """Επιστρέφει Card ή None αν ο χρήστης δεν έχει επιλέξει."""
    col1, col2 = st.columns(2)
    rank = col1.selectbox(f"{label} — Rank",
                          options=[None] + RANKS,
                          format_func=lambda r: "—" if r is None else RANK_LABELS[r],
                          key=f"{key_prefix}_rank")
    suit = col2.selectbox(f"{label} — Suit",
                          options=[None] + SUITS,
                          format_func=lambda s: "—" if s is None else SUIT_LABELS[s],
                          key=f"{key_prefix}_suit")
    if rank is not None and suit is not None:
        return Card(rank, suit)
    return None


def get_nn_prob(hole, board, model):
    vec = encode_cards(hole + board)
    x   = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        return model(x).item()


def draw_gauge(prob, title):
    """Semicircle gauge για win probability."""
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw={'projection': 'polar'})

    theta = np.linspace(0, np.pi, 200)
    ax.plot(theta, np.ones(200), color='lightgray', linewidth=8)

    filled = np.linspace(0, np.pi * prob, 200)
    color  = '#2ecc71' if prob >= 0.5 else '#e74c3c'
    ax.plot(filled, np.ones(200), color=color, linewidth=8)

    ax.set_ylim(0, 1.5)
    ax.set_theta_zero_location('W')
    ax.set_theta_direction(-1)
    ax.axis('off')
    ax.text(np.pi / 2, 0.3, f"{prob:.1%}", ha='center', va='center',
            fontsize=18, fontweight='bold', color=color)
    ax.set_title(title, fontsize=11, pad=2)
    return fig


# ─── UI Layout ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="Poker Win Probability", layout="wide")
st.title("Poker Win Probability Estimator")
st.caption("Neural Network vs Monte Carlo — Texas Hold'em (heads-up)")

model = load_model()

st.subheader("Your Hole Cards")
col1, col2 = st.columns(2)
with col1:
    hole1 = card_selector("h1", "Hole Card 1")
with col2:
    hole2 = card_selector("h2", "Hole Card 2")

st.subheader("Board Cards (optional)")
board_cols = st.columns(5)
board_cards_raw = []
for i, bc in enumerate(board_cols):
    with bc:
        c = card_selector(f"b{i}", f"Board {i+1}")
        board_cards_raw.append(c)

board = [c for c in board_cards_raw if c is not None]

# Φιλτράρισμα άκυρων board sizes (μόνο 0, 3, 4, 5 επιτρέπονται)
valid_board_sizes = {0, 3, 4, 5}

mc_sims = st.slider("Monte Carlo simulations", 500, 5000, 1000, step=500)

run = st.button("Calculate Win Probability", type="primary",
                disabled=(hole1 is None or hole2 is None))

if run:
    hole = [hole1, hole2]

    if len(board) not in valid_board_sizes:
        st.warning(f"Board must have 0, 3, 4, or 5 cards — you have {len(board)}. Add or remove cards.")
    else:
        all_cards = hole + board
        if len(all_cards) != len(set((c.rank, c.suit) for c in all_cards)):
            st.error("Duplicate card detected! Each card can only appear once.")
        else:
            with st.spinner("Running Monte Carlo..."):
                mc_result = simulate_win_probability(hole, board, min_sims=mc_sims, max_sims=mc_sims)
                mc_win    = mc_result['win']

            nn_win = get_nn_prob(hole, board, model)

            st.subheader("Results")
            g1, g2 = st.columns(2)
            with g1:
                st.pyplot(draw_gauge(nn_win,  "Neural Network"))
            with g2:
                st.pyplot(draw_gauge(mc_win,  f"Monte Carlo ({mc_sims} sims)"))

            st.metric("Neural Network",  f"{nn_win:.1%}")
            st.metric("Monte Carlo",     f"{mc_win:.1%}")
            st.metric("Difference",      f"{abs(nn_win - mc_win):.1%}")

            # Street breakdown (μόνο αν έχουμε full board)
            if len(board) == 5:
                st.subheader("Win Probability by Street")
                stages = ['Preflop', 'Flop', 'Turn', 'River']
                boards_stages = [[], board[:3], board[:4], board[:5]]

                nn_probs = [get_nn_prob(hole, b, model) for b in boards_stages]
                mc_probs = []
                with st.spinner("Computing per-street Monte Carlo..."):
                    for b in boards_stages:
                        r = simulate_win_probability(hole, b, min_sims=mc_sims, max_sims=mc_sims)
                        mc_probs.append(r['win'])

                fig, ax = plt.subplots(figsize=(7, 4))
                x = np.arange(len(stages))
                ax.plot(x, mc_probs, 'o-',  color='steelblue',  lw=2.5, ms=8,
                        label=f'Monte Carlo ({mc_sims} sims)')
                ax.plot(x, nn_probs, 's--', color='darkorange', lw=2.5, ms=8,
                        label='Neural Network')
                ax.axhline(0.5, color='gray', ls=':', lw=1.2, alpha=0.5)
                ax.set_xticks(x)
                ax.set_xticklabels(stages, fontsize=11)
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
                ax.set_ylabel("Win Probability")
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.25)
                st.pyplot(fig)
