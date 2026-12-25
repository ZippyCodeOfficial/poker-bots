"""Cards are two letters: rank and suit, for example "As" or "Td"."""
import random

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [rank + suit for rank in RANKS for suit in SUITS]
NAMES = ["high card", "pair", "two pair", "three of a kind", "straight", "flush", "full house", "four of a kind", "straight flush"]


def straight(ranks):
    """The highest rank of a straight, or None. The ace also counts below the two."""
    for top in range(12, 2, -1):
        if all((top - step) % 13 in ranks for step in range(5)):
            return top
    return None


def strength(cards):
    """How good the best five of these five to seven cards are. The higher one wins."""
    ranks = [RANKS.index(card[0]) for card in cards]
    suits = [card[1] for card in cards]
    for suit in SUITS:
        if suits.count(suit) >= 5:
            flush = sorted((r for r, s in zip(ranks, suits) if s == suit), reverse=True)
            top = straight(flush)
            if top is not None:
                return 8, [top]
            break
    else:
        flush = None

    groups = sorted(set(ranks), key=lambda r: (ranks.count(r), r), reverse=True)
    counts = [ranks.count(r) for r in groups]
    rest = sorted(groups[1:], reverse=True)
    if counts[0] == 4:
        return 7, [groups[0], rest[0]]
    if counts[0] == 3 and len(counts) > 1 and counts[1] >= 2:
        return 6, groups[:2]
    if flush:
        return 5, flush[:5]
    top = straight(ranks)
    if top is not None:
        return 4, [top]
    if counts[0] == 3:
        return 3, [groups[0], *rest[:2]]
    if counts[0] == 2 and counts[1] == 2:
        return 2, [groups[0], groups[1], max(groups[2:])]
    if counts[0] == 2:
        return 1, [groups[0], *rest[:3]]
    return 0, groups[:5]


def chance(mine, board, tries=1000):
    """Deals the missing cards at random, again and again, and counts how often we win. A tie counts half."""
    unseen = [card for card in DECK if card not in mine + board]
    wins = 0
    for _ in range(tries):
        cards = random.sample(unseen, 7 - len(board))
        theirs, full_board = cards[:2], board + cards[2:]
        me, them = strength(mine + full_board), strength(theirs + full_board)
        wins += 1 if me > them else 0.5 if me == them else 0
    return wins / tries
