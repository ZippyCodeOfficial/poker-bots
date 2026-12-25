"""Heads-up no-limit hold'em bot. Pure Python with the standard library only: one thread, no files, no network.

Before the flop it starts from an equilibrium strategy that was computed in advance (DATA, by counterfactual regret minimization).
After the flop it solves the rest of the hand while it has to act: it keeps the probabilities of all 1,326 possible hands of both players,
groups them into classes by strength and improves both strategies by regret matching until the time limit (LIMIT) is reached.

The opponent model (OpponentModel) starts from the average habits of a few practice bots and learns from every hand of this half, in memory
only: how often he bets, folds and raises with which strength and how much. In the solver the opponent plays partly like this model and
partly like his best answer, so we use his habits without offering him too much. learn() also adapts our play before the flop to him.
"""

"""Fast hand evaluation in pure Python: ranks all 1326 hole-card combos on a board at once.

card index = rank * 4 + suit   (rank 0..12 = 2..A, suit 0..3 = c d h s)
"""
from itertools import combinations, combinations_with_replacement, accumulate
from operator import itemgetter

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CARD = {r + s: i * 4 + j for i, r in enumerate(RANKS) for j, s in enumerate(SUITS)}
NAME = {v: k for k, v in CARD.items()}

COMBOS = [(a, b) for a in range(52) for b in range(a + 1, 52)]
CIDX = {}
for _i, (_a, _b) in enumerate(COMBOS):
    CIDX[_a, _b] = CIDX[_b, _a] = _i
# sums of these codes are unique for every multiset of up to 7 ranks (at most 4 of each)
CODE = [0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661, 262349, 636345, 1479181]
CARDCODE = [CODE[c >> 2] for c in range(52)]


def _straight_top(mask):
    for top in range(12, 3, -1):
        if (mask >> (top - 4)) & 31 == 31:
            return top
    if mask & 0x100F == 0x100F:
        return 3
    return -1


def _build():
    """strength of 7 cards without flushes, by sum of rank codes; and flush strength by rank mask."""
    from array import array
    table = array("i", bytes(4 * 7825760))
    # enumerate count vectors with sum 7, each <= 4
    def rec(rank, left, counts, key):
        if rank == 13:
            if left == 0:
                table[key] = value(counts)
            return
        m = min(4, left)
        rest = (12 - rank) * 4
        for n in range(max(0, left - rest), m + 1):
            counts[rank] = n
            rec(rank + 1, left - n, counts, key + n * CODE[rank])
        counts[rank] = 0

    def value(counts):
        quads = trips = -1
        pairs = []
        mask = 0
        trips2 = -1
        for r in range(12, -1, -1):
            n = counts[r]
            if n:
                mask |= 1 << r
                if n == 4:
                    quads = r if quads < 0 else quads
                elif n == 3:
                    if trips < 0:
                        trips = r
                    else:
                        trips2 = r
                elif n == 2:
                    pairs.append(r)
        if quads >= 0:
            kick = max(r for r in range(13) if counts[r] and r != quads)
            return 7 << 20 | quads << 4 | kick
        if trips >= 0 and (trips2 >= 0 or pairs):
            return 6 << 20 | trips << 4 | max(trips2, pairs[0] if pairs else -1)
        top = _straight_top(mask)
        if top >= 0:
            return 4 << 20 | top
        if trips >= 0:
            k = [r for r in range(12, -1, -1) if counts[r] and r != trips][:2]
            return 3 << 20 | trips << 8 | k[0] << 4 | k[1]
        if len(pairs) >= 2:
            k = max(r for r in range(13) if counts[r] and r != pairs[0] and r != pairs[1])
            return 2 << 20 | pairs[0] << 8 | pairs[1] << 4 | k
        if pairs:
            k = [r for r in range(12, -1, -1) if counts[r] and r != pairs[0]][:3]
            return 1 << 20 | pairs[0] << 12 | k[0] << 8 | k[1] << 4 | k[2]
        k = [r for r in range(12, -1, -1) if counts[r]][:5]
        return k[0] << 16 | k[1] << 12 | k[2] << 8 | k[3] << 4 | k[4]

    rec(0, 7, [0] * 13, 0)
    flush = [0] * 8192
    for mask in range(8192):
        if bin(mask).count("1") >= 5:
            top = _straight_top(mask)
            if top >= 0:
                flush[mask] = 8 << 20 | top
            else:
                k = [r for r in range(12, -1, -1) if mask >> r & 1][:5]
                flush[mask] = 5 << 20 | k[0] << 16 | k[1] << 12 | k[2] << 8 | k[3] << 4 | k[4]
    return table, flush


TABLE, FLUSH = _build()

# rank-pair classes: 91 unordered pairs of ranks
_pairs = [(a, b) for a in range(13) for b in range(a, 13)]
_pidx = {p: i for i, p in enumerate(_pairs)}
PAIRCODE = [CODE[a] + CODE[b] for a, b in _pairs]
COMBO_PAIR = [_pidx[a >> 2, b >> 2] for a, b in COMBOS]
_gather_pairs = itemgetter(*COMBO_PAIR)
# combos by suit: both cards of the suit / exactly one card of the suit, with their rank masks
SUITED = [[(i, 1 << (a >> 2) | 1 << (b >> 2)) for i, (a, b) in enumerate(COMBOS) if a & 3 == s and b & 3 == s] for s in range(4)]
ONESUIT = [[(i, 1 << ((a if a & 3 == s else b) >> 2)) for i, (a, b) in enumerate(COMBOS) if (a & 3 == s) != (b & 3 == s)] for s in range(4)]
HAS = [frozenset(i for i, (a, b) in enumerate(COMBOS) if c in (a, b)) for c in range(52)]


def strengths(board):
    """List of 1326 strengths for a 5-card board (values for combos that use board cards are meaningless)."""
    base = 0
    for c in board:
        base += CARDCODE[c]
    T = TABLE
    vals = [T[base + k] for k in PAIRCODE] if base <= 0 else _pairvals(base)
    v = list(_gather_pairs(vals))
    suits = [c & 3 for c in board]
    for s in range(4):
        n = suits.count(s)
        if n >= 3:
            m = 0
            for c in board:
                if c & 3 == s:
                    m |= 1 << (c >> 2)
            F = FLUSH
            if n == 5:
                f = F[m]
                v = [f if f > x else x for x in v]
                for i, k in ONESUIT[s]:
                    x = F[m | k]
                    if x > v[i]:
                        v[i] = x
            elif n == 4:
                for i, k in ONESUIT[s]:
                    x = F[m | k]
                    if x:
                        v[i] = x
            for i, k in SUITED[s]:
                if not k & m:
                    v[i] = F[m | k]
            break
    return v


def _pairvals(base):
    T = TABLE
    out = []
    for k in PAIRCODE:
        j = base + k
        out.append(T[j] if j < 7825760 else 0)
    return out


def live(board):
    """indices of the combos that do not use a board card"""
    dead = set()
    for c in board:
        dead |= HAS[c]
    return [i for i in range(1326) if i not in dead]


def evaluate7(cards):
    """single 7-card evaluation, same scale as strengths()"""
    base = 0
    masks = [0, 0, 0, 0]
    n = [0, 0, 0, 0]
    for c in cards:
        base += CARDCODE[c]
        masks[c & 3] |= 1 << (c >> 2)
        n[c & 3] += 1
    for s in range(4):
        if n[s] >= 5:
            return FLUSH[masks[s]]
    return TABLE[base]


"""Card abstraction shared by the trainer and the bot: texture classes and hand buckets inside each texture."""
from bisect import bisect_right

NF_M, NF_S, NF_T = 20, 5, 15      # flop: mean buckets, spread buckets, textures
NT_M, NT_S, NT_T = 24, 4, 12      # turn
NR_H, NR_T = 47, 12               # river
NB = [169, NF_M * NF_S * NF_T, NT_M * NT_S * NT_T, NR_H * NR_T]

FLOP_Q = [0.08, 0.16, 0.24, 0.32, 0.40, 0.47, 0.54, 0.60, 0.66, 0.71, 0.76, 0.805, 0.845, 0.88, 0.91, 0.935, 0.955, 0.973, 0.988]
TURN_Q = [0.07, 0.14, 0.21, 0.28, 0.35, 0.42, 0.48, 0.54, 0.59, 0.64, 0.69, 0.73, 0.77, 0.805, 0.84, 0.87, 0.895, 0.918, 0.938, 0.955, 0.97, 0.982, 0.992]
RIVER_CUTS = [i * 0.05 for i in range(1, 11)] + [0.5 + i * 0.025 for i in range(1, 13)] + [0.8 + i * 0.01 for i in range(1, 16)] + [0.95 + i * 0.005 for i in range(1, 10)]
assert len(FLOP_Q) == NF_M - 1 and len(TURN_Q) == NT_M - 1 and len(RIVER_CUTS) == NR_H - 1


def pre_bucket(a, b):
    """0..168: pairs, suited, offsuit"""
    x, y = a >> 2, b >> 2
    if x < y:
        x, y = y, x
    if x == y:
        return x
    k = x * (x - 1) // 2 + y
    return 13 + k if a & 3 == b & 3 else 91 + k


def _straighty(ranks, need=3):
    m = 0
    for r in ranks:
        m |= 2 << r
    if m >> 13 & 1:
        m |= 1
    for lo in range(10):
        if bin(m >> lo & 31).count("1") >= need:
            return 1
    return 0


def flop_tex(b):
    r = sorted((c >> 2 for c in b), reverse=True)
    s = [c & 3 for c in b]
    if r[0] == r[1] or r[1] == r[2]:
        return 0 if r[1] >= 8 else 1
    ms = max(s.count(x) for x in s)
    if ms == 3:
        return 2
    hi = 0 if r[0] >= 11 else 1 if r[0] >= 9 else 2
    return 3 + (ms == 2) * 6 + hi * 2 + _straighty(r)


def turn_tex(b):
    r = [c >> 2 for c in b]
    s = [c & 3 for c in b]
    ms = max(s.count(x) for x in s)
    f = 2 if ms >= 3 else 1 if ms == 2 else 0
    return f * 4 + (len(set(r)) < 4) * 2 + _straighty(r)


def river_tex(b):
    r = [c >> 2 for c in b]
    s = [c & 3 for c in b]
    ms = max(s.count(x) for x in s)
    f = 2 if ms >= 4 else 1 if ms == 3 else 0
    return f * 4 + (len(set(r)) < 5) * 2 + _straighty(r)


def river_bucket(hs):
    return bisect_right(RIVER_CUTS, hs)


"""The abstract betting tree. Player 0 = button (small blind), player 1 = big blind."""
import sys

STACK = 200


class TNode:
    __slots__ = ("id", "player", "street", "paid", "bets", "acts", "kids", "line", "nraise")




def tree_build(cfg):
    nodes = []

    def new(player, street, paid, bets, line, nraise):
        n = TNode()
        n.id, n.player, n.street, n.paid, n.bets, n.line, n.nraise = len(nodes), player, street, tuple(paid), tuple(bets), line, nraise
        n.acts, n.kids = [], []
        nodes.append(n)
        return n

    def street_start(paid, street, line):
        """after a closed betting round: showdown, or first node of the next street"""
        if max(paid) >= STACK or street == 3:
            return ("show", paid[0])
        return post(1, street + 1, list(paid), [0, 0], line + "/", 0, True)

    def post(player, street, paid, bets, line, nraise, first):
        n = new(player, street, paid, bets, line, nraise)
        opp = 1 - player
        to_call = bets[opp] - bets[player]
        pot = paid[0] + paid[1]
        if to_call:
            n.acts.append(("f", 0))
            n.kids.append(("fold", player, paid[player]))
        # check or call
        p2 = list(paid)
        p2[player] = paid[opp]
        n.acts.append(("c", bets[opp]))
        if to_call or not first:
            n.kids.append(street_start(p2, street, line + "c"))
        else:
            b2 = list(bets)
            n.kids.append(post(opp, street, p2, b2, line + "c", nraise, False))
        # bets and raises
        left = STACK - paid[opp]          # what the other can still pay after our call
        if left > 0 and nraise < cfg["maxraise"][street]:
            potc = pot + to_call
            fr = cfg["bet"][street] if nraise == 0 else cfg["raise"][street]
            sizes = []
            for f in fr:
                x = max(2, to_call, round(f * potc))
                if x >= cfg["merge"] * left:
                    x = left
                if x not in sizes:
                    sizes.append(x)
            if left <= cfg["allin_spr"][street] * potc and left not in sizes:
                sizes.append(left)
            if nraise == cfg["maxraise"][street] - 1 and nraise >= 2 and left not in sizes:
                sizes = [left]
            for x in sizes:
                p2, b2 = list(paid), list(bets)
                p2[player] = paid[opp] + x
                b2[player] = bets[opp] + x
                n.acts.append(("r", b2[player]))
                n.kids.append(post(opp, street, p2, b2, line + f"r{b2[player]}", nraise + 1, False))
        return n

    def pre(player, bets, line, nraise):
        n = new(player, 0, bets, bets, line, nraise)
        opp = 1 - player
        to_call = bets[opp] - bets[player]
        if to_call:
            n.acts.append(("f", 0))
            n.kids.append(("fold", player, bets[player]))
        b2 = list(bets)
        b2[player] = bets[opp]
        n.acts.append(("c", bets[opp]))
        if line == "":
            n.kids.append(pre(opp, b2, "c", 0))
        else:
            n.kids.append(street_start(b2, 0, line + "c"))
        if bets[opp] < STACK:
            if line == "":
                sizes = list(cfg["open"])
            elif line == "c":
                sizes = list(cfg["limp_raise"])
            elif nraise == 1:
                sizes = [round(cfg["3bet"] * bets[opp]), STACK]
            elif nraise == 2:
                x = round(cfg["4bet"] * bets[opp])
                sizes = [x, STACK] if x < 0.5 * STACK else [STACK]
            else:
                sizes = [STACK]
            for x in sizes:
                b2 = list(bets)
                b2[player] = x
                n.acts.append(("r", x))
                n.kids.append(pre(opp, b2, line + f"r{x}", nraise + 1))
        return n

    root = pre(0, [1, 2], "", 0)
    return root, nodes


"""Real-time solving of the turn and the river with CFR+ on hand classes, pure Python lists.

Player 0 = button, player 1 = big blind (first to act after the flop).
"""
from itertools import accumulate
from math import sumprod, dist
from operator import add, mul, itemgetter
from time import perf_counter

DEC, FOLD, SHOW, CHANCE = 0, 1, 2, 3


class Node:
    __slots__ = ("kind", "p", "kids", "acts", "R", "S", "half", "fv", "sub", "E", "mt", "size", "sizes", "st", "nz", "real", "nr", "ag", "pot", "g", "k")


def bet_sizes(cfg, pot0, stack, bets, nraise, step, extra=None):
    """raise-to amounts for the player to act. extra: the size the opponent really used; he gets no other size here,
    so that it carries a sensible range"""
    if extra is not None:
        return [extra]
    hi = max(bets)
    left = stack - hi
    if left <= 0:
        return []
    pot = pot0 + 2 * hi
    if nraise and nraise == cfg["maxraise"] - 1:
        return [stack] if left <= cfg["last_spr"] * pot else [hi + max(step, round(pot))]
    out = []
    for f in (cfg["raise"] if nraise else cfg["bet"]):
        x = max(step, 2, round(f * pot))
        if x >= cfg["merge"] * left:
            x = left
        out.append(hi + x)
    if left <= cfg["allin_spr"] * pot:
        out.append(stack)
    return sorted(set(out))


def build(pot0, stack, bets, who, nraise, step, opened, cfg, leaf, extra=None, ag=None, lr=None):
    """tree of one betting round. opened: True if a check/call of `who` closes the round.
    ag: who made the last raise before this street, lr: on this street.
    leaf(pot, stack, ag) makes the node after a closed round with chips behind."""
    n = Node()
    n.kind, n.p, n.kids, n.acts, n.E, n.mt, n.k = DEC, who, [], [], None, None, {}
    opp = 1 - who
    to_call = bets[opp] - bets[who]
    n.nr, n.ag, n.pot = nraise, ag, pot0 + bets[0] + bets[1]
    n.real = extra is not None                           # the bet or raise at this node has really been made
    n.size = to_call / (pot0 + 2 * bets[who])            # what we face, as a share of the pot before it
    if to_call > 0:
        t = Node()
        t.kind = FOLD
        lost = pot0 / 2 + bets[who]
        t.fv = (-lost, lost) if who == 0 else (lost, -lost)
        n.acts.append(("fold", bets[who]))
        n.kids.append(t)
    b2 = list(bets)
    b2[who] = bets[opp]
    n.acts.append(("call", b2[who]))
    if to_call > 0 or opened:
        n.kids.append(closed(pot0, stack, b2[who], leaf, ag if lr is None else lr))
    else:
        n.kids.append(build(pot0, stack, b2, opp, nraise, step, True, cfg, leaf, None, ag, lr))
    if bets[opp] < stack and nraise < cfg["maxraise"]:
        for x in bet_sizes(cfg, pot0, stack, bets, nraise, step, extra):
            b2 = list(bets)
            b2[who] = x
            n.acts.append(("raise", x))
            n.kids.append(build(pot0, stack, b2, opp, nraise + 1, max(step, x - max(bets)), True, cfg, leaf, None, ag, who))
    elif extra is not None and bets[opp] < stack:
        b2 = list(bets)
        b2[who] = extra
        n.acts.append(("raise", extra))
        n.kids.append(build(pot0, stack, b2, opp, nraise + 1, max(step, extra - max(bets)), True, cfg, leaf, None, ag, who))
    potc = pot0 + 2 * bets[opp]
    n.sizes = [(x - bets[opp]) / potc for k, x in n.acts if k == "raise"]
    return n


def closed(pot0, stack, bet, leaf, ag):
    if bet >= stack:
        t = Node()
        t.kind = SHOW
        t.half = pot0 / 2 + stack
        return t
    return leaf(pot0 + 2 * bet, stack - bet, ag)


def show_leaf(pot, stack, ag):
    t = Node()
    t.kind = SHOW
    t.half = pot / 2
    return t


def init(n, sizes):
    """regret and strategy tables; sizes = number of classes of player 0 and 1"""
    if n.kind == DEC:
        m = sizes[n.p]
        n.R = [[0.0] * m for _ in n.kids]
        n.S = [[0.0] * m for _ in n.kids]
        n.st = None
        for k in n.kids:
            init(k, sizes)


def _kernels():
    """list code for nodes with 1 to 8 actions: strategies from regrets, and the discounted regret update"""
    src = []
    for A in range(1, 9):
        ids = range(A)
        R = ",".join(f"r{i}" for i in ids)
        src.append(f"def strat{A}(R):\n {R},=R")
        if A == 1:
            src.append(" return [[1.0]*len(r0)]")
        else:
            src.append(f" tot=[{'+'.join(f'x{i}' for i in ids)} for {','.join(f'x{i}' for i in ids)} in zip({R})]")
            src.append(" if 0.0 in tot:")
            src.append("  inv=[1.0/t if t>0.0 else 0.0 for t in tot]")
            src.append(f"  out=[{','.join(f'list(map(mul,r{i},inv))' for i in ids)}]")
            src.append("  for i,t in enumerate(tot):")
            src.append("   if t==0.0:")
            src.append(f"    for o in out: o[i]={1 / A!r}")
            src.append("  return out")
            src.append(" inv=[1.0/t for t in tot]")
            src.append(f" return [{','.join(f'list(map(mul,r{i},inv))' for i in ids)}]")
        src.append(f"def learn{A}(R,st,V,f):\n {R},=R\n {','.join(f's{i}' for i in ids)},=st\n {','.join(f'v{i}' for i in ids)},=V")
        src.append(f" ev=[{'+'.join(f'a{i}*b{i}' for i in ids)} for {','.join(f'a{i},b{i}' for i in ids)} in zip({','.join(f's{i},v{i}' for i in ids)})]")
        src.append(f" return ev,[{','.join(f'[z if (z:=r*f+v-e)>0.0 else 0.0 for r,v,e in zip(r{i},v{i},ev)]' for i in ids)}]")
    g = {"mul": mul}
    exec("\n".join(src), g)
    return [None] + [g[f"strat{A}"] for A in range(1, 9)], [None] + [g[f"learn{A}"] for A in range(1, 9)]


STRAT, LEARN = _kernels()


def strategy(R):
    """regret matching for non-negative regrets"""
    return STRAT[len(R)](R)


class Walker:
    """CFR+ walks. show(half, p, y), chance(node, p, y) and fold(value, y) evaluate the leaves, pct(y) gives the strength
    percentile of every class inside the range y. om: opponent model that is mixed into the play of player `opp`,
    with weight q[0] where he may bet and q[1] where he answers a bet. e: fixed hand features for the model (om.hand)."""

    def __init__(self, show, chance=None, fold=None, pct=None, om=None, opp=None, street=None, q=(0.0, 0.0), e=None):
        self.show, self.chance, self.fold, self.w, self.t = show, chance, fold, 1.0, 0
        self.pct, self.om, self.opp, self.street, self.q, self.e = pct, om, opp, street, q, e

    def refresh(self, n, st, y):
        """fixed part of the opponent's strategy at this node: what the learned model expects from every hand"""
        tot = sum(y)
        if tot < 1e-12 or len(st) == 1:
            return
        w = self.w / tot
        mass = [w * sumprod(y, s) for s in st]
        n.E = mass if n.E is None else [e + m for e, m in zip(n.E, mass)]
        u = self.pct(y)
        if self.t < 9 and n.k and self.t & 7 == 0:
            n.k = {}                                    # the ranges have settled a little: new uncertainty factors
        facing = n.acts[0][0] == "fold"
        q = self.q[facing]
        n.g = 1.0 - q
        sh = self.om.split(self.street, n, n.E[1 + facing:])
        if facing:
            f, r = self.om.answers(self.street, n, u, self.e, len(sh) > 0)
            n.mt = [[q * a for a in f], [q * (1 - a - b) for a, b in zip(f, r)] if sh else [q * (1 - a) for a in f]] + [[q * s * b for b in r] for s in sh]
        else:
            b = self.om.bets(self.street, n, u, self.e)
            n.mt = [[q * (1 - a) for a in b]] + [[q * s * a for a in b] for s in sh]

    def begin(self, t):
        """weights of iteration t: discounted regrets, averages weighted by t^3"""
        self.t = t
        self.w = float(t * t * t)
        self.f = t ** 1.5 / (t ** 1.5 + 1.0)
        self.avg = t < 12 or t & 1                      # averaging every other iteration is enough
        self.full = t < 8 or t % 3 == 0                 # unused actions are looked at in every third iteration
        self.fresh = t < 4 or t & 7 == 0

    def walk(self, n, p, y):
        kind = n.kind
        if kind == SHOW:
            return self.show(n.half, p, y)
        if kind == FOLD:
            return self.fold(n.fv[p], y) if self.fold else n.fv[p] * sum(y)
        if kind == CHANCE:
            return self.chance(n, p, y)
        R = n.R
        A = len(R)
        st = n.st
        if st is None:
            st = n.st = STRAT[A](R)
            n.nz = [any(s) for s in st]
        walk = self.walk
        if n.p == p:
            if A == 1:
                return walk(n.kids[0], p, y)
            m = len(R[0])
            if self.full:
                vals = [v if type(v := walk(k, p, y)) is list else [v] * m for k in n.kids]
                ev, n.R = LEARN[A](R, st, vals, self.f)
            else:
                use = [i for i, z in enumerate(n.nz) if z]
                kids = n.kids
                vals = [v if type(v := walk(kids[i], p, y)) is list else [v] * m for i in use]
                if len(use) == 1:
                    ev = vals[0]
                    n.R = list(R)
                    f = self.f
                    n.R[use[0]] = [r * f for r in R[use[0]]]
                else:
                    ev, new = LEARN[len(use)]([R[i] for i in use], [st[i] for i in use], vals, self.f)
                    n.R = list(R)
                    for i, r in zip(use, new):
                        n.R[i] = r
            n.st = None
            return ev
        mt = None
        if n.p == self.opp:
            if self.fresh:
                self.refresh(n, st, y)
            mt = n.mt
            g = n.g if mt else 0.0
        w = self.w
        avg = self.avg
        S = n.S
        out = None
        a = -1
        for k in n.kids:
            a += 1
            if mt is None:
                if not n.nz[a]:
                    continue
                z = list(map(mul, y, st[a]))
            else:
                z = [x * (m + g * s) for x, m, s in zip(y, mt[a], st[a])]
            if avg:
                S[a] = [s + w * x for s, x in zip(S[a], z)]
            v = walk(k, p, z)
            if out is None:
                out = v
            elif type(v) is list:
                out = list(map(add, out, v)) if type(out) is list else [out + x for x in v]
            else:
                out = [x + v for x in out] if type(out) is list else out + v
        return out


def average(n):
    """average strategy at a node: list per action of list per class"""
    A = len(n.S)
    u = 1.0 / A
    tot = list(map(sum, zip(*n.S)))
    return [[x / t if t > 1e-30 else u for x, t in zip(s, tot)] for s in n.S]


# ---------------------------------------------------------------- river

def river_pct(y):
    """share of the range below each class (ties count half)"""
    acc = list(accumulate(y))
    f = 0.5 / (acc[-1] or 1.0)
    return [f * (a + b) for a, b in zip(acc, [0.0] + acc)]


def river_show(half, p, y):
    acc = list(accumulate(y))
    t = acc[-1]
    return [half * (a + b - t) for a, b in zip(acc, [0.0] + acc)]


def river_classes(v, w0, w1, idx, nmax):
    """groups combos by strength into at most nmax ordered classes with similar weight.
    v: strengths by combo, w0/w1 weights by combo, idx: combos in play. returns class by combo (dict-like list) and count"""
    tot = {}
    for i in idx:
        x = v[i]
        tot[x] = tot.get(x, 0.0) + w0[i] + w1[i]
    keys = sorted(tot)
    if len(keys) <= nmax:
        cl = {x: k for k, x in enumerate(keys)}
        return cl, len(keys)
    total = sum(tot.values())
    cl, k, acc = {}, 0, 0.0
    left = len(keys)
    goal = total / nmax
    cur = 0.0
    for x in keys:
        t = tot[x]
        if cur > 0.0 and (cur + 0.5 * t > goal):
            k += 1
            cur = 0.0
            goal = max(1e-12, (total - acc) / max(1, nmax - k))
        cl[x] = k
        cur += t
        acc += t
        if k >= nmax - 1:
            goal = 9e99
    return cl, k + 1


class Clock:
    """decides after every iteration whether there is time for another one"""

    def __init__(self, start, limit):
        self.start, self.limit = start, limit                 # start of the decision, seconds for it
        self.begin = perf_counter()

    def over(self, t):
        """t iterations are done. normally at least 8, but on a slow computer there must be time left for the work after the loop"""
        now = perf_counter()
        used, step = now - self.start, (now - self.begin) / t
        return used + 0.5 * step > self.limit and t >= 8 or used + 2.5 * step > max(0.8, self.limit + 0.1) and (t > 2 or used > 0.9)


def solve(root, x, sizes, walker, clock, maxit=100000):
    """alternating discounted CFR until the time is up. x = (weights of player 0, of player 1) by class"""
    init(root, sizes)
    t = 0
    walk = walker.walk
    while t < maxit:
        t += 1
        walker.begin(t)
        walk(root, 0, x[1])
        walk(root, 1, x[0])
        if clock.over(t):
            break
    return t


# ---------------------------------------------------------------- checks

def best_response(n, p, y, walker, pol):
    """value of a best response of p by class against the average strategies (river only, or with walker.br_chance)"""
    if n.kind == SHOW:
        return walker.show(n.half, p, y)
    if n.kind == FOLD:
        return walker.fold(n.fv[p], y) if walker.fold else n.fv[p] * sum(y)
    if n.kind == CHANCE:
        return walker.br_chance(n, p, y, pol)
    if n.p == p:
        m = len(n.S[0])
        vals = [best_response(k, p, y, walker, pol) for k in n.kids]
        vals = [v if type(v) is list else [v] * m for v in vals]
        return list(map(max, *vals)) if len(vals) > 1 else vals[0]
    st = pol(n)
    out = None
    for a, k in enumerate(n.kids):
        v = best_response(k, p, list(map(mul, y, st[a])), walker, pol)
        if out is None:
            out = v
        elif type(v) is list:
            out = list(map(add, out, v)) if type(out) is list else [out + q for q in v]
        else:
            out = [q + v for q in out] if type(out) is list else out + v
    return out


def exploitability(root, x, walker, pol=average):
    """(sum of both best-response values) / 2 for ranges x that sum to one"""
    a = best_response(root, 0, x[1], walker, pol)
    b = best_response(root, 1, x[0], walker, pol)
    return (sumprod(x[0], a if type(a) is list else [a] * len(x[0])) + sumprod(x[1], b if type(b) is list else [b] * len(x[1]))) / 2


def count(n):
    return 1 + sum(count(k) for k in n.kids) if n.kind == DEC else 0


RIVER = {"bet": [0.33, 0.7, 1.3], "raise": [0.8], "allin_spr": 2.2, "maxraise": 4, "merge": 0.65, "last_spr": 2.0}


"""Turn solving: hand classes on the turn, clusters of river cards, hand classes on the river, all built for the actual ranges."""

# share of the combined range below each class border; finer at the top
RCUT = [0.09, 0.18, 0.27, 0.35, 0.43, 0.50, 0.57, 0.63, 0.69, 0.74, 0.79, 0.83, 0.87, 0.90, 0.925, 0.947, 0.965, 0.98, 0.992]
CUTS = {}                   # the same shape for other numbers of classes


def river_cuts(n):
    if n not in CUTS:
        x = [0.0] + RCUT + [1.0]
        CUTS[n] = [x[k] + (p - k) * (x[k + 1] - x[k]) for j in range(1, n) for p in [j * (len(x) - 1) / n] for k in [int(p)]] + [9.0]
    return CUTS[n]


TCUT = [0.12, 0.24, 0.35, 0.45, 0.54, 0.62, 0.69, 0.75, 0.81, 0.86, 0.90, 0.935, 0.965, 0.987]   # 15 mean groups
NSD = 3


class TurnSetup:
    def __init__(self, board, r0, r1, live, runs=None, clusters=4, NRV=14):
        """r0, r1: weights by combo (lists of 1326), each summing to one over the live combos.
        runs: the runouts to look at (tuples of cards); all river cards by default. NRV: river classes inside a cluster"""
        n = len(live)
        self.nrv = NRV
        cut = river_cuts(NRV)
        gl = itemgetter(*live)
        w0, w1 = gl(r0), gl(r1)
        cards = runs or [(c,) for c in range(52) if c not in board]
        pidx = gl(COMBO_PAIR)
        G = itemgetter(*pidx)
        # weights by rank pair; hands by card and by suit
        P0, P1, P2 = [0.0] * 91, [0.0] * 91, [0.0] * 91                       # P2: all hands with the same weight
        for k, a, b in zip(pidx, w0, w1):
            P0[k] += a
            P1[k] += b
            P2[k] += 1.0
        having = [[] for _ in range(52)]
        both = [[] for _ in range(4)]
        single = [[] for _ in range(4)]
        for i, h in enumerate(live):
            a, b = COMBOS[h]
            having[a].append(i)
            having[b].append(i)
            if a & 3 == b & 3:
                both[a & 3].append((i, 1 << (a >> 2) | 1 << (b >> 2)))
            else:
                single[a & 3].append((i, 1 << (a >> 2)))
                single[b & 3].append((i, 1 << (b >> 2)))
        E0, E1, E2, Q0, Q1, Q2 = [[0.0] * 91 for _ in range(6)]              # sums of equities by rank pair ...
        e0, e1, e2, q0, q1, q2 = [[0.0] * n for _ in range(6)]               # ... and corrections by hand
        rv = []                                     # per runout: strength of the river classes against a random hand
        seen = [len(cards)] * n
        base0 = sum(CARDCODE[c] for c in board)
        cls = []                                    # per runout: river class of every live combo (-1 if dead)
        for run in cards:
            base = base0
            for c in run:
                base += CARDCODE[c]
            vals = _pairvals(base)
            full = board + list(run)
            suits = [c & 3 for c in full]
            fl = {}
            for s in range(4):
                k = suits.count(s)
                if k >= 3:
                    m = 0
                    for c in full:
                        if c & 3 == s:
                            m |= 1 << (c >> 2)
                    if k == 5:
                        v = strengths(full)
                        gone = set()
                        for c in run:
                            gone.update(having[c])
                        fl = {i: v[h] for i, h in enumerate(live) if i not in gone}
                    else:
                        fl = {i: FLUSH[m | x] for i, x in both[s] if not x & m}
                        if k == 4:
                            for i, x in single[s]:
                                if not x & m:
                                    fl[i] = FLUSH[m | x]
                    break
            dead = having[run[0]] if len(run) == 1 else list({*having[run[0]], *having[run[1]]})
            if fl:
                for i in dead:                      # e.g. one suited card and the runout card
                    fl.pop(i, None)
            p0, p1, p2 = P0[:], P1[:], P2[:]
            for i in dead:
                k = pidx[i]
                p0[k] -= w0[i]
                p1[k] -= w1[i]
                p2[k] -= 1.0
            t0 = dict.fromkeys(vals, 0.0)
            t1, t2 = t0.copy(), t0.copy()
            for i, x in fl.items():
                k = pidx[i]
                a, b = w0[i], w1[i]
                p0[k] -= a
                p1[k] -= b
                p2[k] -= 1.0
                if x in t0:
                    t0[x] += a
                    t1[x] += b
                    t2[x] += 1.0
                else:
                    t0[x] = a
                    t1[x] = b
                    t2[x] = 1.0
            for x, a, b, c in zip(vals, p0, p1, p2):
                t0[x] += a
                t1[x] += b
                t2[x] += c
            f0, f1, f2 = 1 / (sum(t0.values()) or 1.0), 1 / (sum(t1.values()) or 1.0), 1 / (sum(t2.values()) or 1.0)
            b0 = b1 = b2 = 0.0
            k = 0
            cl, eq0, eq1, eq2 = {}, {}, {}, {}
            s2, n2 = [0.0] * NRV, [1e-9] * NRV
            for x in sorted(t0):
                a, b, c = t0[x] * f0, t1[x] * f1, t2[x] * f2
                m = (b0 + b1 + 0.5 * (a + b)) * 0.5
                while m > cut[k]:
                    k += 1
                cl[x] = k
                eq0[x] = b1 + 0.5 * b
                eq1[x] = b0 + 0.5 * a
                eq2[x] = m = b2 + 0.5 * c
                s2[k] += c * m
                n2[k] += c
                b0 += a
                b1 += b
                b2 += c
            rv.append((s2, n2))
            row = list(G([cl[x] for x in vals]))
            v0, v1, v2 = [eq0[x] for x in vals], [eq1[x] for x in vals], [eq2[x] for x in vals]
            E0, E1, E2 = list(map(add, E0, v0)), list(map(add, E1, v1)), list(map(add, E2, v2))
            Q0, Q1, Q2 = [q + x * x for q, x in zip(Q0, v0)], [q + x * x for q, x in zip(Q1, v1)], [q + x * x for q, x in zip(Q2, v2)]
            for i in dead:
                row[i] = -1
                seen[i] -= 1
                k = pidx[i]
                x, y, z = v0[k], v1[k], v2[k]
                e0[i] -= x
                e1[i] -= y
                e2[i] -= z
                q0[i] -= x * x
                q1[i] -= y * y
                q2[i] -= z * z
            for i, z in fl.items():
                row[i] = cl[z]
                k = pidx[i]
                x, y, X, Y = v0[k], v1[k], eq0[z], eq1[z]
                e0[i] += X - x
                e1[i] += Y - y
                q0[i] += X * X - x * x
                q1[i] += Y * Y - y * y
                x, X = v2[k], eq2[z]
                e2[i] += X - x
                q2[i] += X * X - x * x
            cls.append(row)
        self.live, self.cards = live, cards
        self.tc, self.nt = [], []
        self.eq = []
        for w, E, Q, e, q in ((w0, E0, Q0, e0, q0), (w1, E1, Q1, e1, q1)):
            mean = [(E[k] + x) / (m or 1) for k, x, m in zip(pidx, e, seen)]
            sd = [max(0.0, (Q[k] + x) / (m or 1) - y * y) for k, x, m, y in zip(pidx, q, seen, mean)]
            tc, k = classes2(mean, sd, w)
            self.tc.append(tc)
            self.nt.append(k)
            self.eq.append(mean)
        self.en = [(E2[k] + x) / (m or 1) for k, x, m in zip(pidx, e2, seen)]         # equity against a random hand ...
        self.sd = [max(0.0, (Q2[k] + x) / (m or 1) - y * y) ** 0.5 for k, x, m, y in zip(pidx, q2, seen, self.en)]   # ... and its spread
        # clusters of river cards by their effect on the classes of both players
        tops = [sorted(range(n), key=w.__getitem__, reverse=True)[:90] for w in (w0, w1)]
        tops = [(itemgetter(*o), [w[i] ** 0.5 for i in o]) for o, w in zip(tops, (w0, w1))]
        feats = [[(k if k >= 0 else 0.5 * NRV) * f for g, fs in tops for k, f in zip(g(row), fs)] for row in cls]
        lab = kmeans(feats, clusters)
        K = self.K = max(lab) + 1
        self.lab = lab
        cnt = [lab.count(k) for k in range(K)]
        # transitions: weight of (turn class -> cluster, river class) per player
        size = K * NRV
        self.size = size
        s2, n2 = [0.0] * size, [0.0] * size
        for c, (a, b) in zip(lab, rv):
            for j, (x, y) in enumerate(zip(a, b), c * NRV):
                s2[j] += x
                n2[j] += y
        self.enr = [min(1.0, x / y) if y > 1e-6 else (j % NRV + 0.5) / NRV for j, (x, y) in enumerate(zip(s2, n2))]
        self.rows, self.cols, self.x = [], [], []
        for p, w in ((0, w0), (1, w1)):
            nt = self.nt[p]
            tc = self.tc[p]
            wide = size + 1                          # the extra column collects dead hands
            flat = [0.0] * (nt * wide)
            start = [t * wide for t in tc]
            for ci in range(len(cards)):
                o = lab[ci] * NRV
                for j, k, a in zip(start, cls[ci], w):
                    flat[j + o + k if k >= 0 else j + size] += a
            T = [flat[t * wide:t * wide + size] for t in range(nt)]
            x = [0.0] * nt
            for t, a in zip(tc, w):
                x[t] += a
            self.x.append(x)
            back = []
            for t in range(nt):
                s = sum(T[t])
                f = 1.0 / s if s > 0 else 0.0
                T[t] = [z * f for z in T[t]]
                back.append([z * len(cards) / cnt[j // NRV] for j, z in enumerate(T[t])])
            self.rows.append(back)
            self.cols.append(list(zip(*T)))
        ends = []
        for k in range(K):
            ends += [(k * NRV, (k + 1) * NRV)] * NRV
        self.g0, self.g1 = itemgetter(*[a for a, _ in ends]), itemgetter(*[b for _, b in ends])
        # all-in matrix: expected (win - lose) of class i of player 0 against class j of player 1
        T1 = list(zip(*self.cols[1]))
        V = [self.rshow(1.0, 0, list(r)) for r in T1]
        self.M0 = [[sumprod(r, v) for v in V] for r in self.rows[0]]
        self.M1 = [[-x for x in c] for c in zip(*self.M0)]

    def rshow(self, half, p, y):
        acc = list(accumulate(y))
        d, last, n = [], 0.0, self.nrv
        for e in acc[n - 1::n]:
            d += [last + e] * n
            last = e
        return [half * (a + b - c) for a, b, c in zip(acc, [0.0] + acc, d)]

    def rpct(self, y):
        """strength percentile inside the range of the same cluster"""
        acc = [0.0, *accumulate(y)]
        return [(0.5 * (a + b) - c) / (d - c) if d > c else 0.5 for a, b, c, d in zip(acc, acc[1:], self.g0(acc), self.g1(acc))]

    def rfold(self, fv, y):
        """a fold inside a river subtree: only opponent hands of the same cluster count"""
        out, n = [], self.nrv
        for k in range(0, self.size, n):
            out += [fv * sum(y[k:k + n])] * n
        return out

    def show(self, half, p, y):
        return [half * sumprod(y, r) for r in (self.M1 if p else self.M0)]

    def chance(self, n, p, y):
        if sum(y) < 1e-9:
            return 0.0
        yr = [sumprod(y, c) for c in self.cols[1 - p]]
        v = self.river.walk(n.sub, p, yr)
        if type(v) is not list:
            return v * 1.0
        return [sumprod(v, r) for r in self.rows[p]]

    def br_chance(self, n, p, y, pol):
        yr = [sumprod(y, c) for c in self.cols[1 - p]]
        v = best_response(n.sub, p, yr, self.river, pol)
        if type(v) is not list:
            return v
        return [sumprod(v, r) for r in self.rows[p]]


def classes2(mean, sd, w):
    """groups hands by mean equity, then by spread; quantiles weighted by the player's own range"""
    n = len(mean)
    order = sorted(range(n), key=mean.__getitem__)
    total = sum(w) or 1.0
    # a little weight for all hands so that hands outside of the range get sensible classes as well
    eps = 0.03 * total / n
    tot = total + eps * n
    acc, g = 0.0, 0
    groups = [[] for _ in range(len(TCUT) + 1)]
    for i in order:
        a = w[i] + eps
        m = (acc + 0.5 * a) / tot
        while g < len(TCUT) and m > TCUT[g]:
            g += 1
        groups[g].append(i)
        acc += a
    out, k = [0] * n, 0
    for gr in groups:
        if not gr:
            continue
        gr.sort(key=sd.__getitem__)
        s = sum(w[i] + eps for i in gr)
        acc, j, used = 0.0, 0, False
        for i in gr:
            a = w[i] + eps
            m = (acc + 0.5 * a) / s
            if m > (j + 1) / NSD and used:
                j += 1
                k += 1
                used = False
            out[i] = k
            used = True
            acc += a
        k += 1
    return out, k


def kmeans(f, K, rounds=5):
    n = len(f)
    mean = [sum(c) / n for c in zip(*f)]
    cent = [min(f, key=lambda a: dist(a, mean))]
    d = [dist(a, cent[0]) for a in f]
    while len(cent) < K:
        i = max(range(n), key=d.__getitem__)
        if d[i] < 1e-9:
            break
        cent.append(f[i])
        d = [min(x, dist(a, f[i])) for x, a in zip(d, f)]
    lab = None
    for _ in range(rounds):
        new = [min(range(len(cent)), key=lambda k: dist(a, cent[k])) for a in f]
        if new == lab:
            break
        lab = new
        cent = [[sum(c) / len(g) for c in zip(*g)] if (g := [a for a, l in zip(f, lab) if l == k]) else cent[k] for k in range(len(cent))]
    used = sorted(set(lab))
    return [used.index(l) for l in lab]


TURN = {"bet": [0.5, 1.0], "raise": [0.9], "allin_spr": 2.0, "maxraise": 4, "merge": 0.62, "last_spr": 2.0}
TRIV = {"bet": [0.8], "raise": [0.9], "allin_spr": 1.6, "maxraise": 2, "merge": 0.6, "last_spr": 2.0}     # river inside a turn solve
FLOP = {"bet": [0.33, 0.8], "raise": [0.9], "allin_spr": 1.2, "maxraise": 4, "merge": 0.6, "last_spr": 2.0}
FLAT = {"bet": [0.8, 2.5], "raise": [0.9], "allin_spr": 1.6, "maxraise": 2, "merge": 0.55, "last_spr": 2.5}  # turn and river as one street
FLAT_LOW = {**FLAT, "bet": [1.5], "allin_spr": 3.0}          # the same with little money behind


def sample_runs(board, rnd, rounds=3):
    """pairs of turn and river cards in which every card appears equally often"""
    rest = [c for c in range(52) if c not in board]
    out = []
    for _ in range(rounds):
        rnd.shuffle(rest)
        out += [tuple(rest[i:i + 2]) for i in range(0, len(rest) - 1, 2)]
    return out


def turn_tree(setup, pot, stack, bets, who, nraise, step, opened, cfg=TURN, rcfg=TRIV, extra=None, ag=None):
    size = setup.size

    def leaf(p, s, ag):
        t = Node()
        t.kind = CHANCE
        t.sub = build(p, s, [0, 0], 1, 0, 2, False, rcfg, show_leaf, None, ag)
        init(t.sub, (size, size))
        return t
    return build(pot, stack, bets, who, nraise, step, opened, cfg, leaf, extra, ag)


def turn_solve(setup, root, clock, maxit=100000, om=None, opp=None, q=(0.0, 0.0), qr=(0.0, 0.0), street="turn", e=None):
    er = None
    if om:
        me = 1 - opp                                                               # river classes against our range and against a random hand
        er = om.hand(setup.rpct([sumprod(setup.x[me], c) for c in setup.cols[me]]), setup.enr)
    w = Walker(setup.show, setup.chance, None, river_pct, om, opp, street, q, e)
    w.br_chance = setup.br_chance
    r = setup.river = Walker(setup.rshow, None, setup.rfold, setup.rpct, om, opp, "turn" if street == "flop" else "river", qr, er)
    init(root, setup.nt)
    t = 0
    x = setup.x
    while t < maxit:
        t += 1
        w.begin(t)
        r.begin(t)
        w.walk(root, 0, x[1])
        w.walk(root, 1, x[0])
        if clock.over(t):
            break
    return t, w


PRE_EQ = [0.5181,0.5502,0.5819,0.6134,0.6423,0.671,0.6994,0.7274,0.7559,0.7802,0.8046,0.8291,0.8562,0.3597,0.3678,0.3855,0.3782,0.3963,0.4134,0.3769,0.3951,0.4126,0.4304,0.3821,0.4004,0.4181,0.4362,0.4533,0.4034,0.409,0.4268,0.445,0.4622,0.4796,0.4248,0.4329,0.4385,0.4568,0.4741,0.4915,0.5091,0.4489,0.4569,0.4649,0.4716,0.4891,0.5066,0.5242,0.542,0.474,0.482,0.4899,0.4989,0.5054,0.5232,0.5408,0.5581,0.5775,0.5013,0.5094,0.5172,0.5262,0.5348,0.5424,0.5603,0.5777,0.5966,0.6057,0.531,0.539,0.5468,0.5557,0.5644,0.5741,0.5827,0.6003,0.6191,0.6282,0.6379,0.5718,0.5797,0.5874,0.596,0.596,0.6074,0.6178,0.6272,0.6463,0.6554,0.665,0.6746,0.3232,0.3317,0.3506,0.3427,0.362,0.3803,0.3411,0.3605,0.3793,0.3984,0.3465,0.3661,0.385,0.4042,0.4226,0.369,0.3751,0.3941,0.4135,0.4318,0.4504,0.3916,0.4003,0.4063,0.426,0.4443,0.4628,0.4815,0.417,0.4257,0.4343,0.4415,0.4601,0.4787,0.4975,0.5164,0.4434,0.4522,0.4607,0.4703,0.4772,0.4961,0.5149,0.5333,0.554,0.4723,0.481,0.4895,0.4991,0.5083,0.5164,0.5354,0.5538,0.5739,0.5837,0.5036,0.5122,0.5206,0.5301,0.5395,0.5497,0.5589,0.5776,0.5977,0.6073,0.6175,0.5467,0.5553,0.5635,0.5729,0.5729,0.585,0.5961,0.606,0.6264,0.6361,0.6461,0.6562]

POST_PRIOR = {"bet": ([-0.25, 0.071, -0.389, -0.818, 0.51, -0.591, 0.401, 1.852, 3.099, 1.183, 2.687, 5.843, 3.762], [1.276, 0.438, 0.562, 0.859, 0.49, 0.682, 0.476, 2.242, 3.79, 2.737, 2.82, 3.591, 4.383]), "fold": ([0.036, -0.226, -0.208, 1.457, 0.492, -0.137, 0.375, -0.583, -3.718, -1.494, 0.398, -6.487, -6.134], [1.487, 0.565, 0.877, 0.701, 0.63, 0.468, 0.705, 0.875, 1.693, 1.753, 1.63, 2.87, 2.821]), "raise": ([-2.024, -0.026, -1.171, 0.372, 0.201, 0.558, -0.316, 0.714, 0.784, 5.762, 1.732, 0.517, 5.532, 3.202], [1.334, 0.541, 0.387, 0.5, 0.661, 0.333, 0.527, 0.657, 2.319, 2.418, 1.33, 1.595, 1.862, 3.282])}
PRE_PRIOR = {"open/fold": ([-7.645, 0.157, -16.759, -0.059, 13.937], [2.702, 0.352, 8.923, 3.067, 13.777]), "open/raise": ([0.377, -0.029, 8.735, -2.89, 2.161], [3.539, 0.352, 8.947, 9.868, 12.3]), "bblimp/raise": ([-2.121, 0.118, 9.466, 10.816, 11.619], [1.125, 0.353, 3.522, 4.025, 7.57]), "bbraise/fold": ([-0.695, 9.157, -12.234, -6.727, -3.868], [0.74, 3.4, 3.159, 2.973, 4.847]), "bbraise/raise": ([-5.324, 0.481, 1.13, 29.129, 4.807], [2.769, 0.325, 1.971, 12.455, 3.975]), "sbiso/fold": ([-1.86, 5.191, -11.915, -1.841, -4.871], [1.227, 4.383, 3.173, 3.029, 2.861]), "sbiso/raise": ([-4.025, -0.043, 3.874, 15.158, 2.032], [1.17, 0.348, 2.032, 3.185, 3.1]), "3bet/fold": ([0.395, 0.266, -7.141, -14.752, -4.349], [2.163, 0.355, 3.153, 3.014, 3.314]), "3bet/raise": ([-3.155, 0.076, -0.41, 16.464, 1.938], [1.543, 0.353, 2.313, 3.655, 3.094]), "4bet/fold": ([-0.6, 1.0, -6.0, -2.0, 0.0], [1.2, 0.8, 2.5, 2.5, 1.0]), "4bet/raise": ([-1.0, 0.0, 2.0, 5.0, 0.0], [1.2, 0.5, 2.5, 3.0, 1.0]), "allin/fold": ([3.2, 2.5, -9.0, -8.0, 0.0], [1.0, 1.0, 2.5, 2.5, 1.0])}
_order = sorted(range(169), key=PRE_EQ.__getitem__)
_count = [6 if b < 13 else 4 if b < 91 else 12 for b in range(169)]
U169, _a = [0.0] * 169, 0
for _b in _order:                         # share of the starting hands that are weaker
    U169[_b] = (_a + _count[_b] / 2) / 1326
    _a += _count[_b]

"""Opponent model: how likely the opponent bets, folds and raises with every hand, as online Bayesian logistic regressions.

The starting point was fitted to a number of practice opponents; every hand of the match moves it. Hands are described by their
strength percentile u inside the opponent's own range and by their equity e against our range."""
from math import exp, log, sqrt, sumprod


class Reg:
    """P(event) = sigmoid(m . features) with a normal belief N(m, P) about the coefficients"""

    def __init__(self, mean, sd):
        self.m = list(mean)
        self.P = [[s * s if i == j else 0.0 for j in range(len(sd))] for i, s in enumerate(sd)]
        self.var = [s * s for s in sd]
        self.n = 0

    def probs(self, sit, hand):
        """sit: situation features (numbers), hand: hand features (one list per feature). one probability per hand"""
        k = len(sit)
        m = self.m
        c = sumprod(sit, m[:k])
        out = [c + sum(r) for r in zip(*[[b * x for x in h] for b, h in zip(m[k:], hand)])]
        return [1 / (1 + exp(-x)) if x > -30 else 0.0 for x in out]

    def quick(self, sit, hand, sc):
        """probabilities with known factors from scale()"""
        c = sumprod(sit, self.m[:len(sit)])
        cols = [[b * x for x in h] for b, h in zip(self.m[len(sit):], hand)]
        return [1 / (1 + exp(max(-600.0, min(600.0, -s * (c + sum(r)))))) for s, r in zip(sc, zip(*cols))]

    def scale(self, sit, hand):
        """factors that make a prediction less extreme where little is known: the average over the belief about the coefficients"""
        k = len(sit)
        P = self.P
        A = [sumprod(r[:k], sit) for r in P]
        var = [1.0 + 0.3927 * sumprod(sit, A[:k])] * len(hand[0])
        for i, h in enumerate(hand):
            c, r = 0.7854 * A[k + i], P[k + i]
            d = 0.3927 * r[k + i]
            var = [v + x * (c + d * x) for v, x in zip(var, h)]
            for j in range(i):
                d = 0.7854 * r[k + j]
                var = [v + d * x * y for v, x, y in zip(var, h, hand[j])]
        return [1 / sqrt(max(1.0, v)) for v in var]

    def soft(self, sit, hand, keep=None, key=None):
        """probabilities averaged over the belief about the coefficients. keep: dictionary that remembers the factors"""
        sc = keep.get(key) if keep is not None else None
        if sc is None:
            sc = self.scale(sit, hand)
            if keep is not None:
                keep[key] = sc
        return self.quick(sit, hand, sc)

    def observe(self, x, p, y):
        """one event with features x and predicted probability p"""
        s = max(p * (1 - p), 0.01)
        Px = [sumprod(r, x) for r in self.P]
        d = 1 + s * sumprod(x, Px)
        f = s / d
        g = (y - p) / d
        self.m = [a + g * b for a, b in zip(self.m, Px)]
        self.P = [[a - f * i * j for a, j in zip(r, Px)] for r, i in zip(self.P, Px)]
        for i, v in enumerate(self.var):
            self.P[i][i] += DRIFT * v                 # he may change his style
        self.n += 1

    def learn(self, sit, hand, w, y, known=None):
        """an event y (0 or 1). w: weights of the hands; known: index of the hand if it was shown"""
        p = self.probs(sit, hand)
        if known is not None:
            self.observe(list(sit) + [h[known] for h in hand], p[known], y)
            return
        t = sum(w)
        if t <= 0:
            return
        a = list(map(mul, w, p))
        v = [b * (1 - q) for b, q in zip(a, p)]             # derivative of the average probability
        pm = min(0.995, max(0.005, sum(a) / t))
        k = 1 / (t * pm * (1 - pm))
        sv = sum(v) * k
        self.observe([sv * z for z in sit] + [k * sumprod(v, h) for h in hand], pm, y)


class SizeReg:
    """log of the bet size as a linear function of street and strength (see hinges), with normal noise"""

    def __init__(self):
        self.m = [-0.12, 0.02, 0.14, 0.15, 1.59, 0.68, 0.0, 0.0]        # the last two: extra influence of the strength on turn and river
        self.P = [[s * s if i == j else 0.0 for j in range(8)] for i, s in enumerate((0.23, 0.12, 0.14, 0.77, 1.2, 2.6, SLOPE, SLOPE))]
        self.ss, self.n = 8 * 0.2, 8                         # squared error so far
        self.avg = {"flop": [0.0, 8], "turn": [0.0, 8], "river": [0.0, 8], "raise": [1.2, 8]}      # sum of the sizes and their number

    def by_hand(self, x, h):
        """part of the expected log size that depends on the strength; x: street, h: hinges"""
        a, b, c, t, r = self.m[3:]
        a += t * x[1] + r * x[2]
        return [a * p + b * q + c * s for p, q, s in zip(*h)]

    def likes(self, x, z, h):
        """likelihood of size z for every hand, compared with the hand that fits best"""
        c = z - sumprod(x, self.m[:3])
        f = -0.5 / max(0.03, self.ss / self.n)
        d = [(c - b) ** 2 for b in self.by_hand(x, h)]
        a = min(d)
        return [0.05 + exp(f * (x - a)) for x in d]

    def limit(self, key):
        """log size where his unusually big bets (key: street) or raises begin"""
        a, n = self.avg[key]
        return max(0.6, a / n + (0.55 if key == "raise" else CUT * sqrt(max(0.03, self.ss / self.n))))

    def learn(self, x, z, h, w=None):
        """size z was used. h: hinges of the hand that was shown, or of all classes with their weights w. a hand that was not shown
        says nothing about the influence of the strength, otherwise the model would confirm its own guesses"""
        v = max(0.03, self.ss / self.n)
        s = 0.0
        if w:
            b, t = self.by_hand(x, h), sum(w) or 1.0
            m = sumprod(w, b) / t
            s = sum(a * (y - m) ** 2 for a, y in zip(w, b)) / t
            x, z = x + [0.0] * 5, z - m
        else:
            x = x + h + [x[1] * h[0], x[2] * h[0]]
        e = z - sumprod(x, self.m)
        Px = [sumprod(r, x) for r in self.P]
        d = v + s + sumprod(x, Px)
        self.m = [a + e / d * b for a, b in zip(self.m, Px)]
        self.P = [[a - i * j / d for a, j in zip(r, Px)] for r, i in zip(self.P, Px)]
        self.ss += min(1.5, e * e + s)
        self.n += 1


def hinges(u):
    """hand features of a strength between 0 and 1"""
    return [[x - 0.5 for x in u], [x - 0.75 if x > 0.75 else 0.0 for x in u], [0.25 - x if x < 0.25 else 0.0 for x in u]]


def steep(c, u, w, goal):
    """shares 1 / (1 + exp(-a - c u)) for the strengths u, with a so that their average over the weights w is goal"""
    t = sum(w) or 1.0
    lo, hi = -60.0, 60.0
    for _ in range(26):
        a = 0.5 * (lo + hi)
        s = [1 / (1 + exp(-a - c * x)) for x in u]
        if sumprod(w, s) < goal * t:
            lo = a
        else:
            hi = a
    return s


class Tail:
    """bets and raises that are far bigger than usual: normally with strong hands only, but if he makes them often or shows weak hands
    we believe it less and less"""

    def __init__(self, tilt, var):
        self.tilt, self.var, self.n, self.k = tilt, var, 0, 0          # n: number of his bets, k: of the big ones

    def shares(self, z, u, w):
        """for every strength u: share of his bets w that are e^z times bigger than usual, divided by the average"""
        goal = (self.k + 0.15) / (self.n + 5)
        return [x / goal for x in steep(min(40.0, max(0.0, self.tilt * z)), u, w, goal)]

    def learn(self, z, u, w, known):
        """w: weights of the hands when we had seen the bet, known: the strength that he showed, or None"""
        if z > 0 and known is not None:
            t = sum(w) or 1.0
            m = sumprod(w, u) / t
            v = sum(a * (b - m) ** 2 for a, b in zip(w, u)) / t
            self.var = 1 / (1 / self.var + z * z * v)
            self.tilt += self.var * z * (known - m)
        self.n += 1
        self.k += z > 0


STREET = {"flop": [1.0, 0.0, 0.0], "turn": [1.0, 1.0, 0.0], "river": [1.0, 0.0, 1.0]}
PRE_U = hinges(U169)


class OpponentModel:
    def __init__(self):
        self.bet, self.fold, self.rais = [Reg(*POST_PRIOR[k]) for k in ("bet", "fold", "raise")]
        self.size = SizeReg()
        self.pre = {k: Reg(*v) for k, v in PRE_PRIOR.items()}
        self.presize = {}
        self.tail = {"bet": Tail(TILT, 4.0), "raise": Tail(TILT2, 4.0)}
        self.tilt, self.tiltvar = PTILT, 5.0     # how much stronger he is when he raises more than usual before the flop
        self.big = {}                            # number of his raises and of the unusually big ones by situation

    # ---------------- after the flop: n is a node of the solver tree with the opponent to act
    @staticmethod
    def hand(e, en, sd=None):
        """fixed features of the hand classes. e: equity against our range, en: against a random hand, sd: its spread over the
        cards to come (None if the hand cannot change any more)"""
        n = len(e)
        s = [x - 0.15 for x in sd] if sd else [0.0] * n
        a = [x - 0.5 for x in en]
        return {"bet": [a, [0.4 - x if x < 0.4 else 0.0 for x in en], s], "fold": [a, s],
                "raise": [[x - 0.5 for x in e], [x - 0.7 if x > 0.7 else 0.0 for x in e], s]}

    def sit_bet(self, street, n):
        return STREET[street] + [float(n.kids[0].kind == 0), float(n.ag == n.p), float(n.ag == 1 - n.p), log(n.pot / 12)]

    def sit_face(self, street, n):
        return STREET[street] + [log(max(0.1, min(4.0, n.size)) / 0.7), float(n.nr > 1), float(n.ag == n.p), float(n.ag == 1 - n.p), float(n.p == 0)]

    def bets(self, street, n, u, e):
        """probability of a bet (of the size really used, if there was one) with every hand"""
        h = hinges(u)
        b = self.bet.soft(self.sit_bet(street, n), h + e["bet"], n.k, "bet")
        if n.real:
            b = [min(1.0, x * y) for x, y in zip(b, self.size_row(street, n, h, b))]
        return b

    def size_row(self, street, n, h, p):
        """how well the size that he really used fits every hand. p: probabilities of a bet or raise of any size"""
        k = n.k.get("size")
        if k is None:
            z = log(max(0.05, n.sizes[-1]) / 0.7)
            if n.acts[0][0] == "fold":
                key, a, k = "raise", self.size.limit("raise"), [1.0] * len(p)
            else:
                key, a = "bet", self.size.limit(street)
                k = self.size.likes(STREET[street], min(z, a), h)
            if z > a:
                k = list(map(mul, k, self.tail[key].shares(z - a, h[0], list(map(mul, p, k)))))
            f = (sum(p) or 1.0) / (sumprod(p, k) or 1.0)
            k = n.k["size"] = [f * x for x in k]
        return k

    def split(self, street, n, mass):
        """shares of the bet sizes at a node: near the sizes that he likes, tilted by the equilibrium shares"""
        if len(mass) < 2:
            return [1.0] * len(mass)
        t = sum(mass) or 1.0
        c = self.size.avg[street]
        c = c[0] / c[1]
        f = -0.5 / max(0.05, self.size.ss / self.size.n)
        w = [(0.2 + m / t) * (0.02 + exp(f * (log(max(0.05, s) / 0.7) - c) ** 2)) for m, s in zip(mass, n.sizes)]
        t = sum(w)
        return [x / t for x in w]

    def answers(self, street, n, u, e, can):
        """probabilities of a fold and of a raise with every hand"""
        x, h = self.sit_face(street, n), hinges(u)
        f = self.fold.soft(x, h + e["fold"], n.k, "fold")
        if not can:
            return f, None
        r = [(1 - a) * b for a, b in zip(f, self.rais.soft(x, h + e["raise"], n.k, "raise"))]
        if n.real:
            r = [min(1 - a, x * y) for a, x, y in zip(f, r, self.size_row(street, n, h, r))]
        return f, r

    def learn(self, street, n, w, u, e, what, known):
        """an action of the opponent at node n. w: weights of the hand classes before the action, known: his class if he showed it"""
        if n.acts[0][0] != "fold":
            if len(n.acts) > 1:
                y = 1.0 if what == "raise" else 0.0
                x = self.sit_bet(street, n)
                if n.real:
                    z, h, a = log(max(0.05, n.sizes[-1]) / 0.7), hinges(u), self.size.limit(street)
                    v = list(map(mul, w, self.bets(street, n, u, e)))
                    self.tail["bet"].learn(max(0.0, z - a), h[0], v, h[0][known] if known is not None else None)
                    z = min(z, a)
                    if known is None:
                        self.size.learn(STREET[street], z, h, v)
                    else:
                        self.size.learn(STREET[street], z, [a[known] for a in h])
                    c = self.size.avg[street]
                    c[0] += z
                    c[1] += 1
                self.bet.learn(x, hinges(u) + e["bet"], w, y, known)
            return
        x, h = self.sit_face(street, n), hinges(u)
        if what == "raise" and n.real:
            z, a = log(max(0.05, n.sizes[-1]) / 0.7), self.size.limit("raise")
            v = list(map(mul, w, self.answers(street, n, u, e, True)[1]))
            self.tail["raise"].learn(max(0.0, z - a), h[0], v, h[0][known] if known is not None else None)
            c = self.size.avg["raise"]
            c[0] += min(z, a)
            c[1] += 1
        f = self.fold.probs(x, h + e["fold"])
        self.fold.learn(x, h + e["fold"], w, 1.0 if what == "fold" else 0.0, known)
        if what != "fold" and len(n.acts) > 2:
            self.rais.learn(x, h + e["raise"],
                            [a * (1 - b) for a, b in zip(w, f)], 1.0 if what == "raise" else 0.0, known)

    # ---------------- before the flop: by starting hand
    @staticmethod
    def situation(p, first, nr, hi, mine):
        """name of the spot and the size of the raise to answer"""
        if hi >= 200:
            k = "allin"
        elif p == 0 and first:
            k = "open"
        elif nr == 0:
            k = "bblimp"
        elif nr == 1:
            k = "sbiso" if p == 0 else "bbraise"
        else:
            k = "3bet" if nr == 2 else "4bet"
        return k, [1.0, log(max(0.2, (hi - mine) / (hi + mine)) / 0.5)]

    def preflop(self, spot):
        """probabilities of a fold and of a raise with every starting hand"""
        k, x = spot
        f = self.pre[k + "/fold"].soft(x, PRE_U) if k != "bblimp" else [0.0] * 169
        if k == "allin":
            return f, [0.0] * 169
        r = self.pre[k + "/raise"].soft(x, PRE_U)
        return f, [(1 - a) * b for a, b in zip(f, r)]

    def learn_preflop(self, spot, w, what, known):
        k, x = spot
        if k != "bblimp":
            f = self.pre[k + "/fold"].probs(x, PRE_U)
            self.pre[k + "/fold"].learn(x, PRE_U, w, 1.0 if what == "fold" else 0.0, known)
            w = [a * (1 - b) for a, b in zip(w, f)]
        if what != "fold" and k != "allin":
            self.pre[k + "/raise"].learn(x, PRE_U, w, 1.0 if what == "raise" else 0.0, known)

    def big_raise(self, key, z, w):
        """share of his raises that are e^z times bigger than usual, by starting hand: more with strong hands, and as often on
        average as he has done it so far. w: weights of the hands that he raises"""
        n, k = self.big.get(key, (0, 0))
        goal = (k + 0.15) / (n + 3)
        return steep(min(20.0, max(0.0, self.tilt * z)), PRE_U[0], w, goal), goal

    def see_raise(self, key, z, w, u):
        """counts his raise; w and u: weights of the raising hands before the size was known and the strength that he showed"""
        if z and u is not None:
            s, goal = self.big_raise(key, z, w)
            a = list(map(mul, w, s))
            t = sum(a) or 1.0
            m = sumprod(a, PRE_U[0]) / t
            v = sum(x * (b - m) ** 2 for x, b in zip(a, PRE_U[0])) / t
            self.tiltvar = 1 / (1 / self.tiltvar + z * z * v * (1 - goal))
            self.tilt += self.tiltvar * z * (u - 0.5 - m) * (1 - goal)
        c = self.big.setdefault(key, [0, 0])
        c[0] += 1
        c[1] += z > 0

    def pre_split(self, key, split):
        """shares of the raise sizes"""
        c = self.presize.get(key)
        if not c:
            return split
        t = 3 + sum(c[:len(split)])
        return [(3 * s + x) / t for s, x in zip(split, c)]

    def see_size(self, key, sizes):
        c = self.presize.setdefault(key, [0.0] * 6)
        for i, x in sizes:
            if 0 <= i < 6:
                c[i] += x


BP_CFG = {'open': [4, 6, 10], 'limp_raise': [6, 10], '3bet': 3.35, '4bet': 2.3, 'bet': {1: [0.33, 0.75, 1.5], 2: [0.6, 1.2], 3: [0.6, 1.2]}, 'raise': {1: [0.8], 2: [0.9], 3: [0.9]}, 'allin_spr': {1: 1.5, 2: 1.8, 3: 2.5}, 'maxraise': {1: 3, 2: 2, 3: 2}, 'merge': 0.62}

DATA = "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;5}p?0bKw9ZjVD93Vltj5RdT>MHUWK@2{~HiH_dH&@c!h{#Ry4o1k&+g$&_3akbeJCSpi>q37?DlI40+*4Zns+ck;uJ@k_wREIf!DQ4qG2_c5MWAC<qv+)H6*`ZyuD=ZTUqESR1c`*gvU(#0;ZP444<%PXy)?upS#L7cd73tN;x3CDxLte9S%o^cv7Ux_oF`Ia1v|WR>Wue!(Bbm<oAt=o}!u6~svCO0k^v}M@7Acy%Z%RvBl4~_Ptl9HLFSCE;7qN<$cPdq%i2rNB>&|BNbzh^8d<Rj$?pPFg!r{6ry`TCuh%Fz6C={rzr!qS6o9`J`EmDoaZ8_e7BBa*(T7&I{hFYnXb~F;H7pl^9&~$SK28hj@r$F3WbJ)OS;JU=aGWS#dkHNp7*bhr8!Ui`sQTP?-S&nDqEFAqHWzvJOqSN@{FYz*B<uI`&@(AehRi$2y8Uz)r4^R33jlzz~Uh#y-TM8&KRdlL)+rmfhk?vj>Q9kzJZ@e^=$VKC)={J2Vi=+c%OmbM~5P>qznl~p;D|^Vz;{+C|egTF1Yg+PmUJzS~X53lc1%r1zBTZ`s*vR2-oeg#493lkkeLjLSeB?ww;J3gD2g>r8W7C*a>2{SJ?Z#|GS*q7)cB1NyBurq;yXD*VJEWn6;@6E0I$SWwoYA1BmEH5uQkLXCy`Wy6P@=l7l~P<x2M^+w{y9&=FNQVP@?y@I(?NjcR?Gv3NqDq-Q2qhgPB%vcITU77RmS;K=-Va08jiM-w^3!hap}!yhL*|fXuMz9)PxyNXY{{yT!T~$QfZ7Dam1rNN9rwvWaEWS@xXMrJ_{wIk9KeR&h&xO#el4I=4J9jalwjj7&PmQbh_TsVdk--M_?gh=SA`^-cG&k-P)fp9YrtTf1WeYmXk6`W+=FLyu!F-s%|8qeGJnTmv#4CSI30JVe*Z2$L+(=o+>@-uABurc7o?7a!n6oI%1|E?@L6)ft}V<hk4`L#z6vRKP1%*E}LsFgd4cU(4B?h2vW(<y#Xe{5ArO<EUU4W_t6i}nwwWA(5N2<e!K>qvK|A*2B7)SyStdJ0=_-k`7bqX`jCVRo0^t4?2-JOKt~rl+Pls5%R)E<k6i<qVy3_bIaHXIWvtH7W`6_d&pwXxxg`pFbT0;F&ZpqnfeOEt93?qHZQw3MrmqQd7@XbjkZ07%|0_9fIcHxnra?`hbDY=lJ0d*M26}4{HuQ4dAb872bBthg;E~AX@P_&b1gs5M^D~0OJGNkADs~gBX=9+_3%fjKIG08@A(-8(EP;}u)~StAq{U*TT{i+xxyXn+ew%m74E{!oVf<OkJI0$1{{R0KM~p@Tv(>UotZQ}%(rOWkjM`c6i@*d)83+f;qK5r;T)UzM7$b;ShWnA5vDL-#LBi?TW(*L0q|#*J@hmN&>Fu~0(FO|sUFqP0jEmx~<qm&P1p9wy&<>+Oc5u*}>LEl^<@s2FX)IEs&Q-H)ZLcZn#0R=h!bMpU0vp{|jSfZ{;odFft;9cq?N)0R+`=b3`W?r#Z-;M`5W_jR^>V!){2V8>yhHK2q8k?{@sK?-k{*EO7@mwnlizG+)OIkgD@_T}+APPkHFR@c)AzC^eBpsVQ3PSG`3!q3Jb=^-VYX<cwLg$e7-y_SkQTPEVl?x_C;1T?#J5-3z(+7us5&Ua2Ff#gb!`yM9tW(2XDJp=s4tJnq|Frlq<h8pV(|LoYvvX5Gj@9HQHp)Dycu)0D|%j=s%S&K%Cxj`n>TJT7qjyA17XSPYrfImPXrmjDxJUhgFYc7X>yOwOfYHkh&^9hBd0H^-mrOWkQ_@d<i83LlMSx51LP&pvf8nItvxw&{{igKTw;7JUtHfUxH_f69dmha3GTg<21p*uo^<?g+KOqd+ti4yKF5^QVRkMAk^e2P2W1IiSFLPk;8BS^plmtByv~ZYEc!rl!kTX+eti(Y1Y0ZA8|;QC+v#9r2k8_uq|87m2aO?j_6-(Iu$vZ}g&?G+9rzRb)8QB*!AQq;eO6k^E%l9G*8q^q_-#GTni>;@9LZ0mCB#Kr<AM`jvAoD0;t)|0Ew!`V!^S{LKK>)>OJF~I$4Iv=fc7Kc78bAzz7_-hE<_gI6yO*^60#$357Gs+18s$n?jW0Ytu#Mf9@poBP@py~kP_iDx&p{tT5Z9pB0|qOxbL}D$!vKis8ikNW5;3lqE<C`VnG<z6|ZRpZb@4>=j%0JrVHuMI#}iEMgAWgJ#oD%9H`!j(`Fq_30*v{1nVcpfGFcFhRFp+hC+j7WUJU+O2Vbea)g$?*Q^H54XTz8c8KD#O+aXm?i1t|k^(s|@H<6ejCBS9?DRd5`z(G=ue!W*-T_tc<~3~4pGhEzOJWk7j*E1xjZij14H>8VZ$F^-?-Q^28u5*&zD9xPD02Yg%`!qAGb4nBlN4M?+bVQQYs48{=Ec18zMYzW9Y}SCC3yoA5&#a(t`H@cnA*`&M}B90_exgioF)4mhI~S;^}hV3OnBtDiz7;<-lU;KXP}vSP&cM~E*oW5biS7-o`&3zFVe)Lyrb_ncJzJU0Px)L9g0wq(^mmN)P(ixF?UDK+PQeT$TM-PraWzp25t(X*f-Fw^XWcJv$-Q2PcW#EDgMBQzTc5s=U&R5k^J3*+z_tby<0jdvzr5;;Xk$sWf;TVP>6sgfFjeEr$m?S^PUzJKFGsUV)_Rw_@iRSE2!pqz+{+M*@lS3=0~$J{?@5`6~4o!mNccg5t83yj`|@Z$mh1?eXceG7j}sS>R6gNe^JJz;M#yCvYwE}%mU6NQq$Y9NCsE(2pTz?YN)r;6pIo&n%%-X4M;bzD4Rh3`?;5;P#ai<u5}OYxl|_<0g~65Fol-7C}gT^57m%S^fY}r{_T#kGw_{{hn@Yurc<^Da88Q1-;U@@R%(xMi`{LkWx=5GFJF2CLe80*TbhdZQMFrXiQ&!b&|amal{o0!y%=dMdepg+41BFF99!?F7+3(^#VVcc3p;%yQQTS`^$3kHT7j;aR{NVw?6I-&;~3N+1c$&~U7J?R5MGhGuMds0EP{m{hqI09?$@^K2N7zc>qmtUG*V15<=T1-S*WGwC7BOK`+{5rYYuI19tvq=FFRlzY_&~}$2JVO4>zl+yLvXTgL~~Ap*aVhGMfD%p`hS?-$<xG9|NrhoWV%uR0qhTITFw=EXKCLB^=D^Pj4kWzq(Odt&)=3wKsRq+f4_LT)mk8rqh|oVcZlxW&Z)iU)J&HuB27|G%Yy4;sQ!|7cGn1-WDE0rvaP`ZHb6w%;1dct^i)pHWUuOV2OswZMLP)1`S%Qt*Zmn2(5#)s!1}huCYvz_l!ye(4MgDs)w!(T&y-b9n#VcscRa2+#&v~9Hq`?cUNqP6Fzc`R=tv)jRb%zVUs-V;0-aAr=r0EWmBA&KMdIk6T^Lg^G1!~g+Fn^Ua$QPlorere<1|tv}FJPOx5gfK-}LCV+Mt}LTZm>Z)ulXKUrL3Cum3&U*ACb^h2Rbs@wxEY&x_YT7Nbhb70p-&qryhK^TiozarBb`SzpTPkeh;=4eMyFITR2$WE0|a@!2{NS;L{``Y!c=_ToUzFA!BS~RW>J)uMP&Qc?kE3#oCfmFPB`1{wNA-}1J$h}PGjLiNq1K!GdpLBp|n%{6sr${DfEuLtH19%c+{yoC6C)#vN2HX}LOp`_#rY{;f^4??wxNBLOqwFg2JzOw&p_U9G$um(Wg$I#X^G~E7y)VZ%<T2dbFS$9hvRYmCUr;UO9kmK#mx=@&7pGqQy{K`Pr{slj*I)%m=60!UA96JDJpXF+o5QcHAO8f$)QN5HK2rAV1`l1oE|hMVopb7Ehi$9^x$oef&G^%6qvLK^a?(g5F#DKIf5^BNDO>M12xd~V4QW_^lz(zQ!FX}6po3AKfn4@!M=A$h9DoWi6?de9Zc~$q!xM!d$cwZI8jcP?ZnZ^`Tg#my(E){fYBun|GvyAo5CF;X(GVY<FglI~Sj|PM)m$o!rKde2p2EY`amkNjGp*n?)2rvzZa|u{Br=qOijN@(NAZN+kUO8p3tqPFG6pXb3F2egBbKyTd-%xa-8?(MxPTPF;tBqHo!yAy<aqX79s=Q+dwBN%Ia>AGdawpZ@TAc0T9X`L5LrwvNA5*e-lZSCR0R%~?bSf?7~Jt}T6|x&k0WO8nnYSSj%R+}8=-jiPL#V4D?m(O80DwCczrS9G-SwwY?c|I)!%U;@1J-5u37W6i!M@28985E8r`si^A^2#_F2vNE{9ipu{o2nuF!YQPj0AE%(bSy@@u+=_gnw>PFv_3Ge{i5|4l(uyBaV1lN+?Loj^_a85VrNtGOU_A!4g9`&5#7ku<_O#z0N}h;uf2Kqln=7a3HAp7D8t)}AX>_36*f3Dv5R;8;P90x{ZJ<QjDowB@KxEKApWnByCqa-d*-CrB<>;Cjnck`sg-Xp$ps;7_C>)<1zZSKVa5qqIG^T-tlTo>-+V{_J5G{lgPuAk@6PIY!0@Dh&r#K<~R2;a>N|mSZ2Pjd{NNf}R~p$(Qr=mT&KY>lr7T*{4G=v7*ELkj-6vV$r`jvV5PGWV5GX{vmQla3oV~uz7%^toqUD?$q)}sY_8vt#wbhPB3{nE|@Q!BZlf9-BQYffY(Q|b{Fp>K2;R2&c|-D57r$7Q1@x9WI6a9l&5&5e*fey-VkyFz0d&S68pa4JMV_qjL@=49!U}<&UPv=CxRSI=BN(aeHt2rO_w3#|8#w5`d%Z_Ua0O1j{`=>*yoyKy>n`9KdV?3<kw~9P;%t!kHx_CcCPiM0~<VP>PMixuli$yn)LNmN)SIV)9MQecrXeOB3>P{8cMdB!R?=hc>X#uFxFH>J0H<%$o{7|Ld`uJiQ!eR^QS!EXI9~r2VgcXkdWdnH0**`;6^eE^rsK?-d)g4uC;$`a1w#;d(&Fuzg^RzuaCSwpZUf}Dc#F=O*E0JF9}3O<#n*so=jv$Hyx;f!<mIfN$Z9j=2$~K7WgEzAz`@AdDUBVN_azk9OH&DDq)n(22s^B8&cIU{Awt^w&cFX3@8&}^yD#4LFe8I5$X4rl?l{c7dSeHejVI9NCL}BMVhh6cef(!4Cb>I?kTt7NWSYx7y#H_bx|sQo^46=-~o08&g4YO{1=X+MLkcLy5O)OE~!!N77TXS+0!ycyHRw6otVHp=~*03qZFN^W^xVIoFj$)*vF0gb}~iH-IVh7n2-4+J6B|bpCO6&4fH5;hyy2&HdjY%AkwO`3BdY4wd{(H-rGkSxcN{tbZF9?Gx(C0jMnzj`OWoU=THCgnX{%gzx<Mizn=KV^UK!5zYr^Zv~wX}A&$P09nH*}SHU#Hh<zM&thV$|!b|~qNKGXjPh!-^R6GTcHx|yuqUWMQ=FOw7vr@OFjF_WppF@u*8K2Q-J2u}%157b6y?^mJY1tuVmh~b!>;~3MnYgV?AU`E<26-e2haTMufa7#L7+Pzz&tbOep<u=xtIm4%roLK;jFVmglWsI);-m+=v|NEw*BCTkrl3v?btP~OAkui>#{f+J*5)LGfyW09-}_2$7cWM03ZVMKOZkKoW3=;`T-SA_z-oYtY$LgN;ISGo<V$h|6KxP;>5;bcbvJcc)8A<bB@E6l7<R3>I$ntc)Fk^jw<Rs~3g3BlZ0T9Myz_ZlEQ{^k21Up5^fJ*~+W5F558ajMa(MfK*2=66GHkb}8Tl*+z<t;*=+R+z&@(E#V+-F-^!BDtOxd@t<z_6$AchYCWOQNc^NeNwqtabbJ2t&lY$7Pa6nGp|D6IXV9&}P+U<**40<3@hE3?EkST~afxW4~7gz2~uYOVvU!#s`p;w-bdAuT8m4YY%GsPN52DN*PxPo<qjK>Yo4)jR@XL6N9Kykg8CAu#Kj{T=6Y#7(I4!2ycy8C6!+S4Q+O`Iab+{Oq+nl^%_V5ClAB2a|Ik{?T$ByGa!{8KvnyGjN~@F85&CJ(E&uoD%Aa=iz&PJGc^>QA<#9Dc8B4vv~~!-Jof+a7Z15x1M_K?D#O1I_hf!p>*ykLC?|~l;}DrX^2EGcn%|0oYP_*XS-@S4-TnEDdB6~<SmtARgtU52rW&@Asb2DT{U;BJ5sCu?kJFYHce7VbwiPF?}BA5^BAzLsW8n2c03U6WJYv5f!W=#5c|ZITr0%~HD*sM^YfwhBmf&Zi}e)LC>wBHCi}${jcfW^X<6%fOdG*ks4QbLbulT00vaT{K<f)oIVRGOYhvGZ=u9WU#`vPF-Vz5>&PVlcm{W-CHB$Fs=Colkzm{Lc>mI4TUOtw`Vm_JPY|s!eOX8<rz|^+V4r|uW1QYO;fc2OeWP*J552NAVDjF4G;zAi3&PJeVZ>Wf)3j{?%|GIUdntYt!f*@y0PC>|y-NJQ%w)#!Jf2ZvC1zb-+%np8@Mf}J#+11!4A!9{hn}>@ywv*W~O4=5zl?@tobcf_Z_5BE1X6=uAvirAd!TO;OK@Poh<MS~gf05yNC_;*(EsURD%Vv`%%~g#P#qqU95gI?-xH)&(nArmZk(ug7T=8d&WJ!acK{DE0gMa<1ru1sUStH#IBB+@-+<fYLc9+Mzuk<e=L3iemCE#JW;;ZOIqJ-C<%?1X92Cs1m#zHG<b~(7#HQV1XS89v=<SvF+o|LdJfhMj#`ztFmUqBh5|DEdxylU=%Pj3Em%B{oCA-$*|5nu8jBOoNg{l2Y+c<7mjEaUfM9|zY_wVa)|YL@~Rf{k>nv2s02i>+K7p(lq5$2R;J@u}k+7+B3a0BCo`5KB>1PUa%=8vn5TXB~nls(o<*%aSg_s$iN;G-B9JNrKqf2J6ptH*uJ>yQYs-cCm@&)7M&OuUXRIFUOJN3pA3sXL?kZmfknTL>qOu`f*Hr;VP62;R?i-tQGpV>!8qV`~j}RHz$`TCEVIUBUiW+F{O1Wd2aV01aZeISpi+Kdv<N9haM~AmVEtGB@uA+j;4>3x(UvkCzl3Fn!Q5})qE)FEIFsFPmwF|g(BKyNC!CKZ1yj2{hqpks^Sh5aNZ-rfuE>3d}Ra_*Na|}LzUS>THNjw{hex-hMm{SME&UW4IhY3U57OBm(gtNYGNOc7eYz6FaDjd`%D<Innkb<L^7mA&L*kU&dSETgWcSa1DZG%3EjQo{idKf?PcLlvc|#YAv8(*9dIEY5U!vE=`+JMB%}CRXDgj6uFetOwSXx-NZ+Eq5eZ&k{s&y-(jpR$#Qwg(CcikOee7EZ?={uuFKRfnW(M(ah5n5uNM9!uvr_8nq}svK^|t1nOZl<peUpkSi_ASi&6t1`?I`h!@EieM@Vrg(UbbaCDYdh%4u_eg2103x7t)3@ZH1&gH3f0dRu62V9V#UiB`yI!{w(fhD=8<0qIAuD`RL9FCTSs#og9~I)6G*M2@1cK^WQKms9GmNbzsCe=|WEKa$p6mx&h!sL|H|Hkt1@KtDHvtIVg+&7`cd|l<M4MGb#iP3)+2-bnQT#a^2P0euXw%5k9m^>4^Ew2&*%Fi!(Q3=w{nsO%?~8$S@peL5~aCMjF1pr=D{pqv=>m!0n|oY13jW)e8OCt=bKbQ!3d7GjvQXQW8IhkcHHY=}z0t6;#f1BGP;myRuJ2{Zr}x&{~8FT1j&!<&_hX-2CN_kV!_cNf<rod|}|`oK+>V$o}a&b|!!&i<mO1w`#o}qO&CK0^R=)<j|0x(of31H@f~-{b8-qBe34f@d&>ykG^B6@ogaf$Lyh7jceSrv}!H{SYgaB?nwk|sUo&XJH8lCdl=?tBDt=Chs<cn=t-H;5m;cSsNBk*r6o@XnEJH2f5!aMt(flc>oT3?IrrLh(Um}au?ZON0I(9>=R_#n+Dhn6D^+d-b9TCOKtL+s2|1$xi$1NB|H>fhm0NPUTg4iJgi?eBN+03~gvgiT-d-X$90N#6I#p=<8@|f=sHM{)l0e)9#v9wWPtV7Wl1AQll#`OSF_b|hR)$)x<VcI5J9)6Dvw5PEM9V#E(+7Sg*MpQdR{TlP>90LXVdd1u+!3iP6Vlq_FY#lF)aBpw6G@U=f9YPTQ770%n01k<)ab`Q>3kTSj(qQHM8X`#;+o{#!(@MZFxy7ok*S6S!A1g4fS+?ekrlvd49K9>k(I-1;8!SLdWeq^KH_G`9^A<Z$50j==1AHKmw4mW>u%Z?Nm$`gjk#H;FEWl(UVD;hlRZV_xc01^c`52J{}JA$aX=^q;c30{fn?$;em2(;D=9HQs>XqFQfF|K0~Vy5F~2!LOYS#`6xzq;DQagq2TcPXZ)-elkgQP#@nPim2+{>N>Hc)onaJwq!fE9EOwo*MxK9v)B)0I54aFa09HM5B8V~Y(EZ(0^z8Kf*L+vc277o{-N9H!RD4mwo6GB&WjZhQpz|z`I6z@%U29BS7$OCjwu7nE_r&=D#Pt~^IZqnci7J<2@9MBi6qbhp3^AzP~&K11V1|5h4r15x}Y*N5S`l$ZLQX|AfS#3n1m(2c_leyV`R$%dnEF%kDSjE<jhb4ALi9(;cOg<H%{0kijt|b~AOQy}WH#O`_XjXd0r9T5o$^05~d5`gB;oaf-LCu5I{Bz9Bb?lXJIu?JdlGuT%#18XWp5nuQ?T!@HLJ|fKt4_X{)?_q@89EID*{i4XIhqMsOB)-_ojd#q{Sr6WYfwDsxZ&ZIJJ^&;G6RK`V#bK5(Z1_*0F9*CD6S`#9{V~A-<(O&p_kZ#N>-(2+&+AR>a%l|32+rL6loFGiv|4tGKu{K+H{@O?h+ljJ?Nf$=b$zqp@&<DB?q-AJMFXN)8|i0Zm{<~jA`^>N515l_qBj;MJ4fRkAkQ)TvK<QycC9qKsx2BwN;L3ZW860s1u^F<6(x&Nby1C#KWCIV}Z*mCDi?%z!jDxbH~~?`~%7s^2pqpo?_E_FQeoA4I=s)6)?qGZw?5%MLFS7YPr%#Li`u#x3!ZXT1;nLb*I_qC@(o}J4Q->&>>gvGf+v>MY1SCl-G^(Cy5m^0!rYx1Z`yLn)`7BCY<uNV=O*}9w)*dso-`Vmw-hG3w0cmk4nI<<93I;<t6b^4B{%uqktGAJ7BcwlQt6WCCDtvZm7@cohvRLWzQWsoj&tZ?3g!yK_-o^-;D686f>Tf6rU#^V&XACZh>k|77N8%cjhp{6qR88K{?_Wy#h;kVn+kg)&ShEOb;O((&GonXJdvU5dl|rcKs@Aub`qZD`S49jYn#dm0gZosjAm`j`PCCn+pHGd};7}6Y<0!PJzPUu2wuC=-V#o-nb-4(H*Hu<1Yy<j}Chk@pB-|JpX-$$L6|SsSU0JhS&u6au4;Do_UeT(1Lw69Clu|AuBbJrJ~=GRIx3wBCN~!4>PdUKij%<&aVht;{U@CSN(P~$nh1s1zo1uueMb&Zs7Cu+km^U1;~H(m?isKVr#m&e@*GkS)B0417&h7B=`7HvWH7Kf#l-eq^y|P5XW1<5dhX+Kh4z<f=4d87F^T7yU8ek#=A<9D5!6}a?AOZ&a^Slmu%fDQsfnpxx6oLDBO=Kj3tZ<YqoBFkm`YeJ{3y_)K+pb-yl>{E&Vync{jZmf1`0-Taa*kKfm0-mJ}@3_NA~YUp|}MEh}J%_f;y|kGgy9rJ#|xM=68nZdGia<IX-tbNM=_|D%?4V*S4#68c&XK`{1iJ4Hr@iKsbAuLe8r?OY9k(gUNj6i+Y(a>$+y;@5lbx$EJw1p}ZRLXC`4fgP=?YjqyaF6anYF;|%r?z?X%S6ffygi)3^!af!ZLu<ey3n#E(PJ7O9mF4AHzeLbiuiSFQq1wE;NUg=`7B`1aXrp+2+1WzZ`Yw_H#4F4**pa?drxc<A|Kpn;zS5*2<(n0Jw^BH$JCy8NG9F7<@bxnjx^0Ft<mAsiH(|%`vHosJ;MJZEWplfl0`+NLKp}BM$09P6DP3xTM~6e!{K7$_MYq#!CBc8~ykAT0T~^~w_&Bx1&8|rYx#}S=N??sxXmWB-P!ENH!uflBafCY}8NVb`59v^%MyL_B$2hmP^cqFqEaLBxDy~08+AU!k-ARrDfj*AfO(;gZ847M<0qaZ8`p;?(P>|8gOsppE;`Pp2nKR$hl1UB{#7${loetNAN|Os7HwqnT*Uv%jqDO>p5mQ(M9LCo0Ok@%2Ejf!^jk{1-HZ>6)D$HY6!Yd|%_**9vL(cMqB+Eq9)_5GrPllFa3(?3JeDrsSB`#cvbbD{KKDoQ400000@V+yUCO)D700Eso<$3@BD~o%?vBYQl0ssI200dcD"

EQ_DATA = "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;5Zy8EnNUW3@`=4&IgoYF4XqZDMT)fi*fEo+<$ODnMF!P8ed!`I=W-PUlTS>C9rC1zpsn}GdRY*z9vjkvX5)u$fVnp4t2ld`>t?a1*d*@5B<gr<j>DLzagF_?T)LSPwF4u&cxbp#sEKQG|eejpUr9!#(w(sZ}MADLH?*k=uzKyX!p|w5tKA+G%bK#%v_iSj+16?#V2>RV&z|Pv=g(F@74DEr*`9pq^D8`lyl!)hVYfM1Tp;pB-T$o(>wWNqpkT1*(dbt?uB+X4E|r_p-Oz_{pSIxt2p!#PVeW<PM-hP5Ueb3lZl)kx$N`-Xp=iOcuE-Gc=0O+{JM`ee26b;*_V=jJ3e4II#@bXV7NLvbk&EImC>^~*sy_<zbBQ+p%bU9>9p)^KicV-E0B3mdWeI9@mJv(<;rr)4Ehb{R=~N|4>tii6FulSX#H)lW)K2j>zol7<<XHC6pEJ8J3gpND{m5dMv$~)Qc-FEK3Ip@GZq!p7cNU**GF|FM#{d5Z4pSTw>~`mqSzT>jVfEo;LPyT$6gf>ei`Fifo(tyDuFTS9)Ohe74QF~-vZHwD*bh8-S)M>|8L`G;#9cI`iHPh21Ezn4Gf6kHT(k{hXD6p-1RQu1^AKugmelvl(&?V`mx!^xynT2O0h|$sE-#R-67b_3xC!jU&J1MLE040?f(7p2e!h?$VLsHW6uSw2&I2Tgl3)D;6VR6F(^nQuVy7Qu5Dif5MT~s`aPqr;hNve4d2H!Rt4X00kAnZ*t(eEE?=(ks-JD6{`vP8_N=K3OW6~4^&$>Yu{gw4A*Wa37dn=PywrE%(rjW~`7(Q$+&pZ|AyI~mQtK7S41aVQxsn*{wR@MPTSvcs;sB`%)=gW+GBwMo;Dh|zKU|7vBizV@`}4HTKHUJ2EPr)hq^2WVEo!E0{W)8ab)J`Wevi)4UvP3YLW>fnY4#JVVJ<%y+^aSbz6V_WE{XvOK^sj>)&he7=F&x{L!|#JUS?jx(Am!-{W0N5H_ip`h_h(yj{?!lcQ!Rtz#=jT+L!Q8D5Fz|Jljf`FFD~7SF5W=S`wk=*8twDc-{F3C?73K`s-stY*(V?R&%ioFAD^PUr<spNgBts#eQ6Mh~wfB(g5PP+2{%@YZPdiPNfZGV8MR(VQeAY3iCM3Y(@n-`k%|IhFePiybiK}4+!sQuGp2k5UuJJSMtX~#pNW?82?d`j*-f)s!<`3d8fSu7~%=rErmr0;8j8!Jl|{&n_~_!Z3d+5$$3B#;lC176fU7{*y#1rG$`)3Eo2wqwp!5|)9Hu_i0`9I{{P-AhFxOTx&3wD<hJn=-&UUsD{!U-vW7y*6W%aNq9^9b{++Vythzx~L|Y6f13|@tuH!6{i+b?V+5p9^(P@p7WvJF6_M?U9o)EwCzyA0m96M{9<5;QptXD>e3Cd|hU-W{FOp)I8fFRh_lybtx-G*CU({Qn_^8c75f!S5rTr=C6y3v#=Owm!$qvrXpRII-g-vNUp7o~-iLGxEL0NT(Clqpz7xj+SqyFre9<Z#R&S>IXpc<CuD7uHbzoMyiPMPjU6QOMZ-cKa^K;J9+d(XdBg=t#adjsUv^CYN;+?bTfQv%r0nFkZ65am~4zXUg9MK9$1+l_;d2%URDF2(pu{%4Q+9j@Kxp#MjkS*Hfz^m_p~qCWD!kW?35A`Hl21M4T6cxV%V1b%Gsx5hST$29;nC+k1PCq)?)WCCpHqz>j6SZC<)|H({agZaYg|+jhZ}RJ{C0><gz+PBUo|_KeDF%>gt5ZdADQY3zmi-AeY>Si|7}|7X0lj&zScDR(QjoMut#+pvx9_3e(uK}mGc7w72ICM{=uMxtnu;_YdYSQT;HL*?&iWxL{0k+O_I96|U<Yf`RM=A3wKO*px%wPlxu2um2}#3uxg6aW}O%fN1wkxjD2HwSGqJ4i@70&ddo3b?k-!K=(I&&^N^+gWM8Jw|B9t#pd#_8g?KMmi~OXm;#vKz?8D?qS%aIJ20NSK@68)Z)lGcIdhrq<&*RJ-3N$65n&9zn%h`cN11Yn}8}1mVN)NfJ93Fuxx?BStdDyHbmX~Ah)Zgqkow;R<yu__uez+<j=G444*_(d<l>Txc_F0kq+3zuge9<=B|w6xTg>e=XgPL$re@ga!lY8chz1vb0VU}2ZSc0;4I-j>!Kv?SA|$GLAypbgRrS4{E~90aD{e5#G6EJ4TG$dgdgurik>_(6{v?vcA~p?(v7GtPMJ4a;`&Wwg_vsY`dv<=t<q+c2O*?SvEx)$Wu#naZaW-94V}SI3un$8QycK=G?h44X|`|aG{{{!Id%Dcte`8&FSZ!)Hkf~ricCqXxOxZPbX2ARN)@!Oh+q^#LpE%QuIF#nuS$NcHqW&?W*mt>tXHN}?k5{bPJiMDIV^fL0V!a#BfO0$u1^6)t*Y3!(gZhTc@+uHa-crB4N9vShv<(4tReNuHMuPm4JL2I6buAZwKx(k_2s0^@JJCeExSZqBZPxWBtT2?+&ksPlLf%5O{dxz);fhwH*kI-l&kq;Lx`I`fMI!c?jj?mFpQx1jz7gw7(gce25`;6CV^|8{gF~yvxES!cTv@PHX{$q7D{x4SU(1KY3{8b{k|L6RLLc|^&k00UP!q~`pL&lv3YGr2`YzG!Nxab7p6>%g8?XFjU}AN!57#PPC^v@@`wRLex3dATfVw@pQDU8DGzdy)8CHXvX0ced%yHU)cuK6Ex723JVb_&)X;IQk&<CXi$EB+o6?ZrOB_nQI1$wjWqRCMw?)3-R=hyb4=O~d+j3k1IP}affq+$FbWO>qL2V20jlZO`Npm@<lrac=tF;2Mzziuj!eUFp&C?ftb@X#z{Mrc=;we+-9{-=uF<2KaFVAT1DgxqTAFTXEV#&~@52A}x<`qUDgRR(kpQO*P?956#jAnf%=@n+u-@LE#&1)4D)rc=X#~`-b5@<%W!cZd?p^7}o()oAGG0AL$w8?C=9_LQJI)FYJ1&lfVfk55CgmC=`MK2p7rip=?LmhL4r~*06jhadvL=i;jr2~Y=BKiUJ$)fOib3X!Og%PD0M>q-pfEir}w!7T4{B&`HQ++Hz7!tGWosv7WgikJWQNak3<}X}jkm&AWQ0S@*(6eDd4nfqe#4K(rqXoiJ!<;p6H1#YU>Tkv(W<X@Lh2eEx(F3Ak7Aeqof^{h`7&f2ttgrM7`D|^c#!n#2V4pV@Yh!QPY~o>F&hI0NS~d*Oq;^-qY2yETbNobq{s;+F_A5gSX#_{##CEwX%?E>_Qz)~44c7lAeFW{S#QoJYfw6#!W<d4Y{)86B5iJB28GS$OM2LA;P@j&iTu(A6Dc9(4Uuk)6ZKM4lY|aPOT@z#VHMMGy{1n+%qrY-ENZxf1Oe#CgR)3zlxr<U?$I1R(!6d)eKHlu?gLw`+v&C%D5Jw8`dap~8%`8K;q;QHb#^l*t8A#+#<^<8moHutIFlt3*N*DgWzdFM|AHdfU4koNTuBY6|nhFz3!?ASV=q%@BJ{5~}^Hn~kI}_G#8y&4kNq%KcHhkijDvcI`4f}!H{84Jypi4x3<z*1N49<=G@qCZhS%4jWTk?#`N8mV(bF5|I2C%6Q_n)uh%P|<92KE3w4VzF7B;yQ89gw|(D_arqo$F+}TZeB10MAZOFR3L{C%eoTW%GcL`c^H%{m?zA1}XbU{}S=7dQJHV-S1|Kgn<_E`}s#nmh!4hT>8bfeq?64v;?I{yF*5!RQNhs&^vj4!XJY2)lp%MNy{6u-q#5z#Z5^!uNfKW;2&eO%}^0uMDFyS?vuk%adP!C!fC$xfJLMBmNlscP%t?Jqa@6_VS!NOK+8%{GsLgj$^O<t((9l6abbDA8-plJpAqlv!G*5tQU7Q)1vk}Y0vz|ZXPKXJSobjIWv()&<@+7RCz;${b6thTm`Cv!Qmz*UenwkNvOzG$s8{N78}%?>KX$9g6h!2rkbDX8{q1gxedmZPAU7%`IQ<G$LD7>}3c~8$13~3;CVQ1jhtjVaArCF1GtgJ<V#manC3ARu*3#B9>+5gNE^pB)T^>FV7SFEZ03GWf{gMYDJcQ0gLtb5Igbh5c+;PW|%b+zHS=T1U2ml##o|W?Z5d1h~ru>et=lK`n(6yL76E2SgME%&3sFPZRC|+>%5LqKPI*G9nQDFRA@Ihw@Wd*?8XsJY4E3Ca5bm-WNJt+nAR&tG(?sk|N?A>;_!C3rjma)u#DF?w%J<JbX>^2q#g2j_4bVfSN6wD^%*9-*zOS+v|F3ROl4+WMCnjLwLBfl}S22i&NEHEOYh_7US4N@Qyxk7d9FGW!st?J)R0&Cvsc0~G+?ym=Lvj_mEc1{>?>4P}*=in5B8qf5dwcaLxFgbJ$R>nKQGOG86A&t3PLs0(OC1&3FOTEtIrg{2T(}8qvE(5p`d>dUgkN|rN7B6%Fq#nkY7FR%}+3;*PF(bkp5`^VE4XOw^MVBah?MqbkM{|-m8CeZYa!ZJSL<<gJSajh8oz15DJMGuFAV%Ml)UYBz(W>z@UL8j4b)Tmo@Ul>e%?CG{lI5zhdd;U_H#^PE*<J4KEDplGI0|Dr7oCo1RuCwh+=|6=zUJ}L$DMzZk96<;XaOM$P8?Ch+&v3FXsLaD2DIZpqM_HX>S>2!8JB^*hHkGm1n#XZF%Y`(!O$6h*FKCEbzAkB`X`__JH9L-DI-UAuE$~&_i$+Z&YI6K`cT8XT1>UWbey7R;Y;x5T$?m6?2Ezqn@Vu~-dHv9AlggnozxU-hQps0UP(;a-8@l9VseiiBBg~tsz>)MGeb2skad8;%=g0`i8wRdp=&|5%b-mbfGQH^3Ikmvlt0ru1MCIOI8~K#gU(85t{C3z-p&t_D1uv+YluTtO=FGbS%_V3L}hs}qHhB6e)9B5`jQ*P{^J?H&TxT|)lm((+$+6uFDv!)Q8NOWx|j!f&+hoMiE(%BXP!7v=LzWvli;26w@PhK5}r(J$wzsF=x*4X%4z#_fy*kmE<o+pi>YFc^f(-?o>AM6L{zxreV-k$6(l$iR?s=xo}sR8454aAqTTDUA#x*sMaMe@bsb2HYl*t%R|w2qU*nUJzw@jvzyYDb;J6qg`JW)7@b^(cW7LP2992Qf)OB^0)73dQZ~KYpNTrAoFbCWo3kwll+Hr)wvXLeG<Lrjn>@tUzm_##SzMt+Xp>rGC%Gx_@%7rnQ19>~`EIjZ?m9q6^ir)U3+g0lx1{no$@}$G`@<E+zMGsI}@L{NTHl$1AMpew~jvP0@K{SiMN6o(jK*AHA5YiO@fn%H|8QK+3=4d~V@3hk`nVxl?AN8**QVN*PfH??V!ZkOL!ONnml9T%Kt@!b=<ri+`_x8sTWTzPMOU&G_fK`&5`Os>}aRLjVNIgsEc{2)#_(XipaO%S4`#t!%!fPASeYGetQYd`J+<A5r(+3;R7dy7v2P6&bPCO=Q2^R_n&xkY)B|%xE3A$PzJAcYh$V(!rN2~X3p>JFvNB&<s@Z&Q5U*uq>kg-b=r0aXS7MSfwyxndDNh~aYZenu_u!AIzS#cLIcBdX8o-G3iE18`LK`;PC=*l1w;_H_52&o0c<LA!_9P1iBTg%rXe$-fIIJgRF8nl>7d6?LH@^-I_O>hMX55@$VBQ#~qo=3U7en5AU;@7val0hLwOykLl&v-Sn*A`H6X?IK~{yo_N3O5<Og3d7E;k~EqC$VmqB_=$M>1VxewAC-I1AUmut^aGFG%SKo)b3o8j;B<=UTj3Y2yhRg=t}_n$bb|aVx%RR9HnwXJ!*1iB*L1TfSM~+S||^gL}}^Z!TOaJXr@8JaJB<?xj3?`BA1ULqeR$gjHkppq}bNShr<<MdODk3n`BMfOPY#<VM{lxA-LpLqOhy8IqO6rXFA+EYO3K_I2Ni|l|nG!5q6?^lsU3o?0ST#Lt1z(z1Al$L7t?nFhSiD@%PK2o0>EC{dKc)R63$L)vhm@u|}_z_;tqvaSyNt;&KXG(!{wBfrw72>9}!K+G1_5=+X~N+E1{W1eK?|>4Xc#?gMqlPhQ1Lo)0RvaJ^%;+!FN-E{ewJV<{Q$GH>yk4wFnJ1W!{_fhsH6;Ax4WY%|xLXNX=%fh?h@Q@ge&{lN(i(vVy3%?*CH#$OQ4P877x*qP6B5=|xFQ2dGAY*s29bjbrmV88$a8F7#Y2L~dOEjeZ5?deTdSsv_y_@0eMI;THnj`=73!_fA1EElhle(^Q*iAG#BOIm-$&5P4K^geLLF!twJ1fK-26^O10m)n{QI1Cp?Bkju!VzEU+=JH==%WGBCvQ;<lj&6eSn}by0#!HZOToTrd#E!vV+u1-EI~xAt+~Xq665L~M5XncIr|ZhM6FiWLB`lxVXWoX27}pa&>PAXc9Eo4^JmDL===60!L6bT}=yqr2IW@pH0x3=kIbsFE9&aO!#K|2_4JlLYh%9~Q7ytGO<mpe&ZgcaG;5OeE&pocrH?qFBekr7&DZ-!fzZG#W0CsVd)0BoVVNWp6?2zM~B4^iewpvU4%!6(n*t^5QFUfK+Nq#5f4NeDuN}8!%3VmTztTz_Jgn?~k%hw2foD-qzciogb9(wj}ZDlER8gCe^e)k)RCU&?Xc~Yvn{keV)Qy5~Bpu)Kd<#*c1$C%tw@g3tXRWIuS;=~sO69epI0XQhUBGs=s?pMJ{K*T8U$pEg6ncf(sH@|bQ4y=Az%_k-Fb6WSP-=_}0fi0Jzb4_TNcihxg=4l_5mI8NeC=?5P{xHb6Z8vfUeL<ZkES7qZ3L~{G8zvMTpy1mXUM#A_I}y!)m;2`o*}2^0zN0;3p~^J}^U35U%_m0l(V1b?vfa_kV(9->+1ixa>TX@SHVj46=_&|x=oCyh3Hij8Xz$nVpJN+2YT{Fpm47{!GOJ1@2uCfPcd1ZFSK+znV8^l{2cj6Xwu*^M@ai3-|G66r>S&7K>~k%4L8YQPgy%E=r<iCE@}~!(v#Tq{RAEbW!k|LZ=+(H;){w2piCC5A__F`+Wi0V@T_72F^zCo(Q;)#Ay=ToJ^itCntxT$LOkZo1(7cCf(K2H32c(NFn{KzKCXO-MH?l9{_75!?6Gjie=R&H3j5&Db*@Fpj4h!b50NvBah4@7Kjf+~fA5DjGsMxxYmbxnP5CO}R$Y};#!S%rgz9Tc89%K&~=<Oq)Sp+Qj7}9fXE5iMf2=fs_bdFA!JFNA)XfXSM-sBwA_>{Pn-^GK_TFR>89$8tgHaAC;xgJ{Gy8A651490Q0LzKnen#oNyPrvDB`$C>^p4Hr--#|i7v9|aptwu{^xTrZxyVzyS#VZ?6q%;Z`n|J9f33071aM5%3L!_oHUP4&<){HSUcV72Qp$bo!L?_o0Z75#@XA%>c+jxPl$s5DZo4dvb(wY2*el`6uafam>c7*ER1taA$pKXKDSm<TG<XvgE|86g7mrMgZ?3s&v94puCa%1(1~NWo!Yva8*vG$4%1}@}IB`pXVR!CQ5fj1m^{yFfczvcj_hGhuq^=$Ebq%d_BX3Z;$eAPIyE+A0Q4+-iE5M%+RRz52#D$izje>|+lk|Y}w>N-$>rteF096q+Yh!P{9P&HH;T8{ssJM2#znHPs+q&tlPC8nM$OHmLaes(NN#FfGC#|x{M+s8b5P;>SZKRA)>GvQ>W#?lX`FQ4erry7AYJhq)w{_8@%&b)R9pkMkCiIiH7ZlPAIn84FVXd%p)>}zNkn8%pIRc@aGquS0cg}tuTKl9&k~BAwt*T;vlL*^wxnkU5m&G}|yNA24Up`HWZJOGGOS0xrguz+oJv?+n`C1Xg-KIt5yN(O8ZrL=zfL`h~Fb!j#dtgpSRZ+92_MkQfVn#WR4r)G-%pIo82D3dmu_UjeWeK`m-O1ErKpk8LXsddTxXTr`VcD9d{e(=kS~JH@J#uG!)zsvRR_~MHE4H{;Uy5Xrq=9U`>=JoCtHcoE_{#~c^Fkua9;L?O;RiXq<BGS1=OLqlDgtyOnEEUy!Nn*o$8V*sLr#w3NDjGSvJU7wB_Zua2%|^?m}b!8H|pUe_Wmq&#LSs^QLj1kg{^e|<F{JT<E}Xr2j28enR$}2I|Dc-N!LwG6sL+9y4sW(a!o+5izWD+hh>D5Je;8W5I?w<^Z~nlxZUHBilV?*YE=V;>eDF#L)fvMKw-V~W($zF&*(Bjpk|h1heH$qceVFH8kKb9EcI>i2ybPce<-zFi!l2zxuOxi60=ixNdg!;5x}M)Gl&8M(XVBI!~ZJ6M>9p~f>U5m=KVBQ7dT76ZR#gAM%PFj7U2;XZhyH5^x+u!cmnp0NKifM&eoFSoJN<7$GGzFscLrq-rbzNtScHR>bdkXhbxR@y%Le^A~+=$EDFECYYF+Cnx*qaUzY~!<WBK^DMOO?QJKO#1e$)O*+K9c;FTvuVxo%o76Ja=XhZRSJ%qtr0u$LG1>yJN8Wub1<X$0pe4D8mQMl6RZtZ~mL^YXYMh@A1#p{0L?x=nKqVM5xQ_MDpxqG~CGTfvG9!2X9f<M7*Z;~T%|1WC1mU!HVH__jHGM+x8;fLQE^<@sFz#~uUP#Cs@F2f`WD@p$~6b`O|XYSYfGzsrREuE+Y;6znWsIfkW0PR5u18YFFG7K@E7`3&B2l0@ijSVw?>d4jAMZ1)8MILvAYk@HCBhU>&G#wZ0_t@K2bw?7=je69g9-g;d$N_FmWz7~AM>uCk;eR)l6>GDQKe5)R1QYzKe4c?t_y0Y0f5$dx)bcx0AxDIEaO2)n35*(6t52ZuS;VrWMgV-0<}@w$5%Exzuz!r1oCKs2-hi<taux2<s)IIib_-hs>y1wE1I6@aN6sm{5f!4Lh@$#EoLXDMk1Z{7Nvsy<6J}`VdRM!?H#4*Fhm&`yZE0D)6L85QJ@^FM33laNTW#y4esE0P5F^y*XVVuX*-j&XOaV<_k{?&MifxVvh$`uRDeBn1hsdB{5+B0kPe45}qCRCsqvXzsje+-f82$tw;z^Jy*ny77l^QztF6g=Zu{lyB3iGf2F>Jn_MH6jIbH^4$KJHjyG^aLm4gY}-->;w<{?GjL5-cjoHwiD)^Sb5?C`*P5TU_d!UXCa9LdftE4mIBaa1i1HwSNBW%IR@LnoyO9!K_IDm_a4(d}o3sle!`w>StY$d206K#gTcwyoIK+ZoYK9%SNcbXz%QSSPKz{nL94ZYT*f>BIIsMOOiU7wX&kk>Bq~fDlAR}mn2*jaqTxz_bI@p2JtK~XFOynq%M_Kd>B5dZv}28b(Y)DFwsZg8C%07A9)}1gnkGQ16_r~pUqnKDnrqsT9s;GXWCdcg2eg`L+MNh1bd7=X_8Jz0Fk;JP~#sJ{pRF%_v$a@>pvIW)eyRd&Tba<UxEV77RoJZUIboJv!NJO;xo#u!>qgV1Pg>{Ta%vDmRaWAJ3~($j%aa=dc74e5no~Q`JltJn<m{zedoQe#alTuwn=c<yfnpEtepu*f6j_h_rjfkBX~BB$x!CvqXps$@gVE|D2(x7v>qfy($ndp_OJ*y3ek2_?cBiWv|m<2S)zoPyIJ|~TblQNW5UpM%W*f|3!Qsr6hYm~JGcn=O$-3>ZCy;dBfT4EE0*B1#>x&<rzsg%NX3#4TULSNs|zoM6*$%|7^h=7C^&Fhp8ZfI_86E>E1+g>4t)lc=L^>Pv=VuBz~%%<NeG}%@HdCB5ldf60@k^%hKln#YxtJ8MP11)sekZ_WO`_@{>lz+AXjl>_V6$6<YEMtP#>TMKRD=TIBe{e?>MytjdL#n!EhHTd54ndbkqyYoD^XB9zA)xfURKf!@X2@AFm$tw+3VDHak>!ktfP)X7#@{X2b4I4D*JPM6)BH7tZw}Ee9iIGMrfcZeQf^8THVL3)(7x!EZ~COwIUu`wo>bm7O~gGbRK@=bj=5%GB-lyT&9FCKt<l?$9QmWCBe3UVc2TXHtMZhm8McH~7zaFA0aEQ12}#Uet<z&Lfh~jwo?ZboJwFac@YutE#F^!RNZ*+teK<bkF^=W}?c&Vig|ra30qwVgfkLH?Do}Alw6$R=6SlV&2m8O2y7+5*K+T>Wl)It(zF2$ItES!5wtR1zgv+Dee3V@~Z08sy2uYwJuu~gVVvzvI5WB5Ko>G84PW2t9GGv(I`302)++zj)tOT&3Nb%*gBpNXN8ANo20Ak{AAL1%8|3;>6T?wUL$R{rJc;*#b|$@vr)Zyns%rHT8v8^V-r>EXQ0MOAz^QijTW#HxWHF=?{)G2%T%3`360J#%Pog^CGPu+WD!b2CqY@wcal9>Bh^c@;*nLL3JRP0^W^r|Gbyo&!D7Ez>`Ng4dpDh0XRp4*rE9R&a|VfVh$I?4P)K&(xFkq5-}@`jOs&kHhKFKQRp{XL)ac3~CVcTh>uWA#v^IMeBYPSFKvs-1amFda$28w0jx-qKSzzHY^O{cCtvQZGB%-#os=h~lh7{`E`ZLY=p{E`sGcFFW^?5}CoM^+J8P6V;!SMuS*{0W;){649a=X=2G;^-6UR4)+583STZ-~aEybBc*cbizcx2<T}c(fV}1EYIkKLEdVQ)FtG1-Ibt5j(OX?=H$gRj`n=Fu%F_4mV<8dEHWlAko>}Qlklg%50)aET*}yN&u+SP-Yj|E~t<>yLvmlEp5vFOjjLF(h_veaz)oQ0J!TqRv|I2Y*ow&gq8t^>R!>|8r_eLu3l{lwRqx4t{rYpzL)NCs=Ecs+ChzCit>5vp&Ik3vyOZ6blqdy&&a2>o4I`3!ELx;06~y2b-k1*X2!!Nv^Wl7&ZvosRo&CUemYt|MGa?6g2?wh;r6%Ng?|x^<22T;@AaRvra5*>(h*nw=$bKutm)WdOqt5GL%rLvgShyU%;&CJ(xswzlNug4zL!e<3~#(HAXUwTbOh(gFAg{cGcpcB(ZW@TmeTOWbbh<(k#l+%rcQ_5iY82YK5i^HP$vi~slfn1_x8AM*AyqJ7*Usq#!d`2tOYfu0mw<~32;$iNKlT0*o(ad5zs<Q^zfBcJ?8cyzzHg6@@}_e+bvfn%*qQ-IWqRp`gyhb$(6<rLYC2_ull%(m3*Yx03LRu(T5hj1zs+Iv5oUxS8WBoAsO#>SH#p%=pm?&g-~Tb3^uTeIy!~hUbaxJ;uikWEB9T?nDWLrO?KPI??0G@)ta07Hnv++AFFZD)osjz^5$<NLIjyPM3hV|o1O`gKI{Cw4^ZD@kcl1g#c%a~+6A-63K})$uj2fOhq|PAbxmF>qW0-rjv)N0lV}>T1_Yv<-UkjJ6x1{^Z___L6vau;Cd}vO&kQMw#I$Zez{Sy4iJ-J)MleEM(aQQz|0F*_(b{xuva8~KRK}WqQ<lsP0kN%7q6JGjqIdj5^#r%GWxqT7B}xqVvOH)uc$PfHu}ygc<x7PsO>m7)!|hT>oO}*<!2mi0NdlrKc3w(NiD!Y)w)ERo$z0p)NN7pZ_*j8KOM7I)rhbx!`uP9j(P{^<aX4bD3G}x%cEAA13A#96gZqr5R)w}F*-AVy5R|UXh?+zto`ql<KEZH3#|MKs{d>a~{xu~lWdGeR;Ab^MJ}p?AfM6>ZC#&E34S>So1jx=^*P3ej$AnD`$A8*c#*3o?16v|_Gk{A~GP>}D7ekRA@!7w002sV*jw5+-j5ve?bw_{fb81@E{s$riY}#$4{ZJ(m2zOhiACo<wY&flWuDA*yBJLvpml3wP<P!7F00wy!?|2J``NT$R#5IZVPxddwGT6wTWf{d+3QrzRYnr(PkD}b)U!~gsNSE9ZLrP|_Pq6RlpSoMBbQU`gkud}UMhTk^e+%nMprsw%MaY^GR0!OvZSp>9gy8_WXizAEyjZ*GN`a`u%@%Dn7@eJa5a8v#6|QG~?9kC~NEr9;Rh2DgW8s1(+G;eep8}3j3yKlq6j7r9NKTo!Rf@^dmW&}1oF!{|Hlrh;l6@T_a)nmF#Bl@JOXRV*?A^VV<I1q}-?=`yhY|_w*kTE;$r0%&QTW0s<=4z8`r-Zag06n9)4b2K5|YMZ+@4B%cWslMA}0Z^$d_J_aaYhzTDN^c5*0thf)d4bnBOMFZ=O?zK}W0{DtRn(LR1?d8W*Q3`+1@mGUjp(*a~v60A5tC;!c=F8O!Xq`6LnVC#Cwcrz`I^C$N*<$HKCpT&s>XFQK2GkO-zg{hi{}qMwdgQ+G1ZyKDCYmxRzBG8Y2bd{Cs1_!yuVk9;8^t0Ban$}VpWiI1|OxQ$Osr?&o_c1s-!;5lALiqGOpCYvz{P8116C#XKYQ2*Dpk5VEm-8xrJ8+6pRaGFZM_K{u@+Ov(Pj<q*!5o3<++?|KBs{-X0a5t8tLZ}4>m}7pUs)F=+lCNeVbZwK|AzSjohjGWEy!Tt_5C8uO%65olN>pT@l%WLg3+cn&`mIT^SP_$bAuF+X!PTGhBi&J4?U&4}-|#lL6H<Yq!i-B>l{|mn^_h&E`5bSH@`=Zp9=-E{P1{~_^Cqq9U9G^fPXjJ_r*_20H2u-+3(MQZc|Y+HlbO$Vy-3o4#yk28<+{%VWZdzU*-V3LSXdB*CO{A|;6Vf}x9k4H%kE{&Lwg$ek&Tt0r;l6p%7TpHPP`W*D$k)ZnKh_kCs2Y9y#1xBUO=>ZiJ|c9hedJ46XIUgFRE@9r~FBPIUV?e_@0jJ+2<5HxB(x-`+-wLS#zGs!{LXZ<=qN9gozKv><qlWT+-m#(hTeWZ33C^21MHmmxzks)k&Z0W5pC|47~%U2eB*H{!?wYjdbvovk4F0wGme6wgO;;5{{Z+-(p=y@$ayrQQ3ljq7n){9Uh^CS<P)JZ5LnDQJ;GtBqIa{77#(H_qgxOB~?{rJKR_MN-z@S7o8dl?uG4m(UOEFIi}AfyII&&;)XAH*-FWEO^fCAn2BHsO}db*_(wB9Y1_O~x0q!u0znI){#BYRY7WA9pVokyJH;<H=C4d3M3k0pYS%mfm17<)=F-^hxr-spEar+4g<i?+nL{1Cp^P6_*{c$ToZ~r#U>?~EZ{;Ib#uYD+5+zvpq#v$^KHSQc!rCNWt-lwOob0Xw7Odq8IOd`JrR>vRR#`&#*4lJCaK;fR(7{dfAa<XMCI1fqB-@bcI~Tc{mDXd^z~N?#e13pHAD5!I&%{S?zZN9M!(-%?SQJ^Z??V33ovCx~?}m%`02I%e#mIa_$&(9*NaSIyg>wQPp2m`4SSWN&v`|Q@!`I5xv0Ba+e^Ups`w9%OtoQLu!n2690000020bG;(^0Gx00GHRop1mELj`))vBYQl0ssI200dcD"

VAL_DATA = "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;3_{MGF<>C9|gzb+7IKxUOd=1M{~h~6HzXLq1YUr@MA;N_N+U$LdEe{IjDjix`C#ZroKZ4ITtiGFZ4ZZFHBkR-V^kv+nTah=bdt8B4mE4kJfRGnGrxIXafH4$*qxm&G{c?D2Fb`9nz7?s7r6#P{$)oqs-xPA^Ss_j(t%3i2$6Bw~w<O9+Z06L}AX6Ea9a5^1M6HO7kyZYoL$9?)U-E3oR#1Fl*S4HiLxIy(>@oNlph>)!WAhY=)>z$=D%qClaG%&#F`=?ioe6a5E1jdyl9cZ4--;P=QJ?nILk)^ikaS#!<|lXjo$Hr%%dLv)69s6mQ6i+SVGDySwXM_!b<kI+*{Ho70GrI26tsnAUTi50|GO{?~exTU>N5m)WKi6nwDa{6y){h3C-FSGK`iPvj;sn$RZSv+a6-gNLgOTFC#*lDKCnE0p>i7S1(xAr2!5^_(w27OTq!K>81eY>#c<)KBvq`VF*lKb}nnxae5~-vb@DU(DU4PyI0b2(tQdDQ`X&QWSIFHQJwBTzmm42dyq2<xKB;%eZHggWdmvy&910dUcrDt(l|7m5wdcGb;03jRCMWllRqJ0?4_1p46-(bf8QP5Uwb!%Yd;UrFp$r@WR?-A@;#36gyZ@DZR1hW!nZd-Sv%(<%^o!$JsK9-QutmLi<Gh;<iy4=)?IzfXE^K>(VMpbbFhpww1SO)D5pm21z|M4?o>%^k%SYK(}NMr=WD37{y25;)2zJ?fVEV(qliFb#6Yx`z&4IShDq!FIgaNbkEFlW;`PhBSXVFD9W29bIZ8I4Qi@wCP;ta)p{Z`!zPzp!F(ac?l1P`l@0p)cfxw&R)d^sOiFH6F7R!THk~Pfybw-a*se$c2TwSITZv);mbF_kowD%#8v{mnSy9)kK`~9ypYO<%@blCrO&UDl)1DIcH)+u?s=C$)lu!FlJ2i<;72KRnKiM2g*g`p|QFm{^qhav`r!!VKChgdSVRsky_4+H0axW<`t~{#Zp||p@r8vLr9y@vf!yeM73>*@i2a!Ogj|k71ieN#oov_=gcoDy!9pue!zU1jGx`zWwzHCp5{VuIWJ`PW7N{|KH<y_|FK2xT#+0uUar~Sf_jh7>fh6Qllr_&<9k#-*H3ZLD&5ZExdJw;NC@_+XMHVFWo?8;!GkiL5#gx3t$66m(AAF{jz*}Bs9%5Pn*df>3jy*5jFeX30#8$oNltR5CM8=}YmA}A6(IX!^!xOA?KPFPGZHvkEWt^HtWb2CtPy#~~yEj;GRCe@Vfbjt^4NX5_dafY}tRKV%D3h{I)x2}YUC82AyeJ5-#%u%2$KHRGkb!`7cbvb@Rz{2l>Su|Uub&o^SRU(ODwsxhCytYkAeh6L!+e4j?z$hvz+7>`QF1sh=hZlw%)WT=DWLB{yX0i03>#(Tb0z<k<N2PcI4A87Ed{BAue6%qd!M*l(<QI`U6R~OneD=p;Q!tl%SvHM}{oWb(e<+W4zR<ML66jp|;1=7@NGCH&-HAH`XtCgB(y?gDA-f6aMcWQ1f%7X<{2=Y04EC(hJ#n!tN`!K?rxBJ{IW7$jlY!t$yX;Aym~5EVka>}C3?^30Uz_&E^_lQN6IC)o<i{NA(zOl{=1&c-1ju>_6?GBXR&s`}@^Fx?BaC)0s>0<pA@~c~pByI5S6?w#M{~Gaa(?zNsk<BJr}GVHv-{ynD<$C>%H#NCXWg+(DJ%1~;o~^G0atPa-lYq#apxSBOO;burap<0JMq3o<e0bpq$kunpTQ7e&@|gD0abrDKALxQOh=tHj5}oVuf<d}#&Fe?*(#}o86nwQwPL|wFMZ3|2R*s7EFklQ!+c}s@oXn`w)Pa|N>a{fg$xH44q%pq*Si)4=7WFu&ihI~ULkG4hCRdA->nC3hxv#F2{I6oE(Yhtek+3I-8^iXR`qYZvHctPp)>FkutNfPc1l}>xG$e@hIBaq+})DH-o%XLU9{=HAfZXXG?gDmgWJ`Qk#zUCWXWyPM-Uma4w0T;H*8Lt;n%oqhv}w7%hCAlPTP(NDJTh8s0Y=y!aL{$b-9>+O>|D3goV=o@v5c;-M%d=%?=f(8nIC<&G*mIbwNBFcWqW*a!ZK}4ge?qGlf^BG#Ri4{(plAE}LoZ;LTlK{wmi!P?$*FOT_sb!bIW&>B~Iz8fhW7oqEwZjm4oL7|{VRN841!u~T+17ws@S#;A%KUTkIMhK`DpUn`rDix2!J^R4`Z@URPbA4LK(cGzO~Q!bIC4#)ks(#+VOu6|7+Zx0R4E}zyU&W1UJkbM_KEWox^mz_vb!5Cmz>YH>Wz_sm|P>m=RusA)CQh2w?;Gdh9u|+w#;2kV{1BS$Mond|p9s5|6o`nuFI~9*?<3dsyPs<*+VT<x0=9WbWVL^k_)}%%G1(_J54&&-+q#Jl+l9sP5N=u3X%ore;NIlZ^Kz*g5Fmb6NuFas#6fl%mq*m`uL_TjbSwxcmrG#Bvg%hBxp~rVCFaAk*<$Kp*60ci%R1QohSl#^Cp16@$>3PVpQF%kG+G)n5VWoysxJCYyHk6J}>rxW|!4<41H-<H4_i5&`f&Ij8sjs@BX#;Z91%JP7S%KFMQ|K~Zsg!Jh3`4Q4ZATc5ibI(#kn4gsoIZvDKiL}i9|v~dm8{BuINW}|xL=_1yFiV&Pt@z2RP&VpT}EALB4l*HdgoN2fY9%hK2SMCH0bscT~N5wE%|HB^(myjilFTs3xEan9DODR{cdonao3HgSK(K(#^tj4z>wff(lsc4xI)w_-aJ}`#MUY+Y9hv1DaP$R5B_A=qCAo-vl2AS=-c?xwIF-Ps*Psrra-NvsJ=5!O7?z`J)}r0WcPQPwPy{L3oKa2s0}azE06Cjp8!7R;{!<S(^g&7F!0GJDe!oav3p(#%RLKQFt|@AB<VNAn^_uIoNVK0nbggB84Qa3@6M~Xj>A8!hd)RoqpvmEM8jvRMsEUP;$Gr6!Id&R5{Z~h_d{ZLqV2_;C}*~R9sFbXTKr4qd0fQa(DodL5|d&c^P+1S#Z?Mlb$cA4%JAb`a-mkVgGh&1L<O?AFak!rlOh~+rkL_up)Je-xTwp3N&@T&#Gq7@>{ObUPL;KZr}d2kt}}THclse6jc*XhbDKVxC{`)X!;M4ERwnZ5`KC@E0u@V?{HOxuQF}RFS|oylc;5=n;zZ#>>3$v_s^Gj~pb>ocCKnxWMmw2^+z9Jkc3xcJFW3}y8K<|!Q6O(_dKB|4H9=BpnJi{Bp5x$ESdot40?a*Nh)(~US3%f;rOT(s<=x`Xh>@t}leer<<#2szzI~j_*qyoX73G~r$3<8d+9AkL@a=7rzVU}sZ=gHrA^gOZo|q&Twzk=0c6LcE!t>!t-MkYp{%O!zPFvD0&KVi$JUu{q>41#lQY}ikyxPt)s|E!pMYm#ue@X{x0IM{+UHkrsud>oFQcVn8#VBOjXG1Nq_Ly(>ysb0@c{yY)q4gw+xloh6B*7x4OJV7&QfriKV~|04*oI=g_&GujEbg0X@{@$w00GlZ8Y$jx&P7JjA|!7hw)yGlqA8ameyuP`&{ft{YHohNV;<WLxij!yx833&d7yfa*|>8gy8RA?uwmFE@pI-v%cSh8^(V;7b^ao3>;<+-9ku0%xxi0=g!WP(f5S<O-!aM>ofAy|B9M&_hwAYME+sE2{YW5#mk$u$OvtIfY=nI4ksAxpq6G+#)Ijwu(Ue0}1S^wZF&?`Cg?Ci$ai+sJ&ixR>m3W25Zzz`*QxZ=UIc@{F%idkTj>?_B!kxc?28ed>+q6gH%3=w8cms987EH+s&S@c^8#E{*J<%f|*xqA=fZdO^k)47`up_R@09LIknPwXKz!%J{^y)29s`0xeZN?0v+sS>4Q1*yTufpK2HN-0wd^J*a^!<CEMd~@r4qtwlP{YRc@Y7YTlafhO>s9V0T0MM4WCD2ZunVG9`FDVgGDMP&d|=MRS;>?2edy{nqzc~%3!vr+s^Qplid5~`YVeTmxftqz&IMl1pO^F8@TyYY{{3Apa;rXl*Zba~MPwrBcQ0eCFNYlrL{z*bjc|hwD{h`<HES$(^YM=5`>FMC^Gj3;!$k{t0m5##t^f<!Y}xN7I0*R&V*c@x8o-sw+0SczrdneE`&V86$Z$C-8gCQ_j+}e1Ok>lZ>%OV7*TWvTdI%4*Vc~|bts<xHqG&s~8p@{DXxes67skLr+o{aU%>Ooay$MYF<(~Jn!>gOS>rWsBP@K(nlW0Bn=MXWQ1VQ<?+lvV*c^HUrGbm>AWbe9Fm=vSSnk|A4C3I#93vv)oEN0Mr8gTqDTsAF$T)S0_Nd-X=SSsKDat8LqXc#Bjcb`cC=)#=?G(<{Jrmbt6t_8<mpmECeIzZ-j9#=SlYpUGxlDKFS7K|Mq$VXfVfx%}=wjd~Xy#?zE9pmzne^`JHp+Cy<ZTssKUu@DP7Pnn)wR3_K^?hp-t-bJgr8R@-4>4Q=({c2gqAJItIEBYWjrpgFm*o>_T>vATySf(PZpG^`+AnkRo)gj*$CaM*RJ!d0tFEGb&#EBNphxXBEQzx=#c<p!l|zlhjt4VdIjs_=Sj1R)tsP)2KUj$dx%MPiN_5JIWaz3n7wWN%LG>aV2;Y95g5=xxFA48*Wsn`1b@IRH80E*ov~vNNZNrA)?a}&YWFQBy-ifYrP|~>a%$XKs9AzM;?C#&xxABHrR?XR38hujN$q`D7>Oty!vm(%$w~9w|&@W@3wRpnQ%%W7i@YVfAbmW~VQH2b0sian@h1C%kt5R5aI-pZb%@?297qR<OQ8IDhz1LmXTxm&#&0*n7FvVRNK8(3`t{qmHZiJ`@n_Q)o7Qd)9OuizsY3EUSHZhi(xBuQg{WN@lKoN9oVvmjOa;?QyKyyI&oI`^JddA7=E=kVBJaz0?>t>6vty(3FtkQQaW9MwH3wwZnVANe&dM08nFNo~@0_?MqZfW2%zzm!g3<m%Y1~}7VA{%<A`sq~=3OQ)B^I!Xfm7QB~N~IJz&{o})%fvprP(tBF>F$M~XK|m&g!-|bZWo`cEJ@7PD7tLH?Q%O6p2=?4zPsnGlE&3Z8+_!qt$qz5k$9XP@>?0g=*uSCwT~aJ0M&xm_>>!)-rdiM3v;9%`3gBgnjK-s?>MvTDm*lVVRQYV9}4-YFmj!7(&y6FJo&-=8tIhgiKf%T%b~Ry3Jt%GE|fM65%i27jE8)6fxh#SZak>k(E#N_?b(Fk{Hxec1=z%v94y1KtC&Y7rPHagpFL~_3P19}IRaG#|AhF(^;+y$xv7EB^(0lVVaf*t%XZIbY@f`h#T^4;kYRv%rRdVL#ATS=If{#57Nk;_wle1^s%GI~x-iO4N2+21vp{Z9{Kdg&HHH)%3#GSI+wp;rcy8%Vil)_T7oT2DZDwqRL?y)bpv$9iu2?p;UN>e2i;spdH~8dl4f~9BY_V}zf;Wi$Yq?PHLr}}=qxA8GzFO$sf<!3bNM<W<!I%xjKKDWXa4X|yrfrL;+TVCsRVCW^;v62E9osoa9(pZnSTnkdEo;M!At(@yF29CI6i6)#>G7^YB5ls!G`KY-OiAkbTzq3oduST>Fv|yI*d(Jsh>Tu;hE<VUw*FqzW-zg|(xuB;)w5C*mq;v$JEQ%vxdy2lX(b#KQQu7v=ar1YnW9OG$WGK&L5(@yJ4)bt`{i%B>{IjKx$H?a%arb2ui|Cu-9Zv+_?b1LZcHOxlOOQ9N%(>xhq8$2e70mu`+rYSHQy+`m&#t=f$cZ^j@%RqN-o=;y7q-#*e<XEGqz&8`aQ}N^MlTWC+G1g6btTx)e6&dVP|*kZZtT)Q-mL;MMt`}_>=)2YQ^#IG?Q;^>wkrMGNmEtUNDzcL*8=s7qx??1y2EmN8rSO9pj@nL2)u2Nmxem9}aqTL6B+L2bTHAVVUjsW5<nN_cIT--rRaBxM)4L_3^{o0sabyyLdjBy0hZuWjo$Cam_15i~sKf`->;a@;KD{y>G<WH@cZ7_KIOy{G^Fv-%~JuoXCwGbaBJ7;Xwc1wP*?lS+*BZMzRDAFubv<@Otz&Aw|r#F;+d`JH*o1#@(zLs2pBMH5#(;9iGT#z{5l4z^d3YHjUF??_t-=A~uzd0<WuIq*^Lz1A*_)iiN?sU>)f}<U?z;)Zg^%Rjo9ofMERL3jHRRg|z=_tbv7l-MKET0RR$UDfs>4TNUCip*7rdKJUGRNtX>m>$vy5_s+Z{IgBn%AO>v74)SGy2(DT}RR7NwAi%0>i1`-t)>E@N_gTiLa9gu8=+-tb_*8eIP7PGvmE5C2;tS!=rGV?eX)DsDI;5tq2a(4>t85)GC^#(73r!WTs5QRu(I#IG-9WZEUhzKgf{Pc?TXf;fZb<G`|DCAcXO^3IQceuNr)zVu793Y8rq!Uy+jPTRcvnzAY@(8*9=i)J%l#@8R)TImvO2}zL!*AlADxxcc#t!9z}#0{$!f~;7$=0aIwsWr##7VphX`DImyFU0FY!-E9;0&8C8-V`QBv05_B0o13OLX|m;qHcFw!`SzrIEtPuufdy+spkf7^W`NK4pe+UzwAr|`@-^{J7S1$&t`vwP!=)yAg{>z7Jqo8IiqBCDa1uAE&_WKBz&zVRg`8XC$~@jsP9x(Nu`wacjE6c5rMP4|{+++u$ptVd%>CnAlO@Jq9D=+Y%lxz5%6RON$EojzCK-()$fP=5;REw-2R`azWWA0v@mCuI4EcpPkq{UAcj`#}VJW8(Y#{*9zgu7H;{z&U49KK3L!VYeGKJLmEu&J`4NEdyaNoh{&CHmrfIDV#l4xoI(PbwM(q(0b7>7R^669BA9{@D7Za+{_Tu=O~ciFC)C()qc&Nm3SOu#w5k(B^sxG6`LdXOc~%65&Ce=RM$%LP|eZ74u{1*F3(>fJvyvFJ7qZ_`aU?jsQ5d#kzuj9YiElZw-$^}J1!A^lE*dBB6M-v2pit251vGTTvWY937inYd2i09G7vcb#SusVc<>^s_PKF*R9u}TIcAQ*a4)~QQDFmq<f<x>k+EvJQV~_zwlw$wSbxN07!bV9$_aVM--z5goGq-6e}=64Yy(YAK;8*}nh|>!&=A1R&5yu(bR{-hYSA=sHqR=NRI(1WQ-pNJ$jnShr%*uHu*}$z46J5KeY-0cqisUW3UrXBPTYO@8t0Q*%`o{LG2=#!>I>gBoTKPd#2m8wR{b_THMYH3XYtnWiOZy{BW`#|+h8w8E$VY9wy5AY=T9m6@Ls<3xT@$IPJhA@U8D`M<+cxLlg5Em-D7M~>}x)fNx^8;t7`6qi$J5Y9S6%|Z1kd^0J%s#g2;J_u4_Vt!kGqSL2A>HMTlQ92kPq8G$~x#T(TH@X~}w6jpUxORcOL0!Hc35vzeWgnQ`(p9`R9QDY^*d)_k(9M<=IQ7~mVi9Us8noC?seo)O01+?u0f$ruPWTf9(jx=~Sd78IJUIn-0eQ;div(6N1lTaPHiGE?a$-7?PbqXDL`Kt(FM-JoakYd1BJeIsfgP>j?OMCvgeSC2PvTeGOfBfYj%(f6xOVaR=|#RZ2OhVv)BO{NxFG65Iorj|e^^Rx;0ijM%*0KeY;-Pcrc2&W|~dJN~%dc@mW6PVy){f#mx&G_~Y2SRV|Dw(S`vb1IkkQKd3q16VEu5UN@2rpwqc|GRqT~Eg{q)$PtG#-`*<Wa6O(GTI{s$YVmu1gbM*4$-2%Fc3Vlf&s^6+`%cIuPYR=o2%G8n2={uCh2k#O4uNurvE`cNK!Rs1b}c@6z4oXC8f(f?p(UsEM}@f{qCPee{_ei??hNWK0Tl2n8<Fw+&c~y;?C>5W74A`QY|^o{H(%-a)L>KGa&;t_Q@#$#=(|O!b(P_Ck%MiMK&Ot}hk#ckS-Gq5OshI*+)EMVq?+n@DuK9+6rzIKi87%%CU~iv~B-Ht#9ZApAjsVM0h~yI*s@t2tKc+=$jSVyGADI#yU@jnFPNkiLXsN_4VUgzMmE%4jrW>~19cf(;ebA3gmwdTN%7u<o(`tBV!`c$wql)HV9Iq@DEcf~#*H{hI(>gXM59sf+dVz<=`o#dkL;Q==StY3zM2&QF(^H>lYG%i(}!B~y#NYtz+Z^3XCb99?{OI`4J~5D_$9SLn&RC7Wltg-TbuM~fhT<tjK{nvcR@b%qLL5^M?+I)W|@S6&|J0(mmSF5WgtCwxhUzQ!DX{DLqY3KqDohLiMZvO&8QBaORWVo-DhP2y}+%FSPZS>6xAZbD_7adXA{ax|@y;N(aVZPP|hiU{X!omw}+bT2-dLw1|%*)&|Lc0M=}nH$tY3wGI9O4<J1{rEQxpK@m5AbsmDxD?DMI`O<d3+^HExyfW?!tyJ8Lgy+5<a1lQdcAG~8V(ny;(G<HI^N4qoG1BIT9+sbZC)S8yvNOZthEy=WrzV$#$#)KF`-6YP=bp@X~hK+Pn2W{BfDisTv;g$s|Mj<@KZ_%_Dd`oixk49?iKI}(PGz^+A2=JM`*}vcfvIz76H|y6Y%8f8mtlaei;#?)O_to)(={Tj#<McjFA)e@608)++YLNudOoj;8*QS0V%^eqDds_7hIM=W**?0cHm>&#bWcYDkRm^2fHdF6Do*=9vU@dHjBPfOG&0b_nQIu_Ki&bhkG?k&DhgZ;{PrU_EJ#)_hhlS4cyOV3?WGl%RtGBN-noh`rB4>poRRv&5`lO(hDG#SsVxXf{>p0b4>)g9e)H?Qq<x*sX)P3br3K^MsgUDdc`(7crmB8=rbS~1QC1(tl0T~?}NR43Sor$iXn5tPEv@%0SL&Bg)2|J$@x!{j!z{U7qKffM+r=6#65(qSWbToPI;zM%;0az>6A`YGRtr#a<|Z(l9d8rVsq4@YFX_6!aEDaFhSJ5i-A$Yn!{b0WB6QLuQF*E<Y-?f6)Mt03(i@3@Q%lT<0mZK64utLeMV7Krd5tU)nSsAWxH)|%A|4L$KSx&+0|}WawEOHTw@_*r6&6GQ83#QMWUm~mZ#~I(~RW9gqiFqeOR?_3c`<dCDu*O6XrZ0l|tU^$eJz#NnKaLvjN)njA5csWxKxRmIzd`NM;WgS{wuNGBJQ`fbO<WnhFv<R+*(Z?y(rBDJI}F_TvbKB}!IbP=6#%nDL37qI#EQ_!aRZ4E)IgP$Ll{USZx}tZ1%Vhxp`MCCSp)*FK*VIx%brCjQ~R%BulJx>>b8f&g6Y0Kldf%bQix5jn@>jImH;oVhY-R32LV2ZMXwrkyw*w9>rP6aD7rQ&lD!lp*P;>|EchjGk!K0h!Lu;~JCR*e2LkV1~5Hy$D(g^l*cQ#cN5Jt;Cm{!IbfI;d9L1Tgl2V35qdraF=ZkzJ9<A7+YNmN7X@ND(`LRrlp+;HYAfSz04`1y;SA*PC;uyE4*&%mdd?Kd_ljZ4EhkW+P3<IcvM;kXGu)!$F4|dhTX|G)lp3BDOs3XP|Tkd)3A4*9fDb$AuX=Q<PqS4Lnjpe#ENcnk!Y7pyEJ($1@psg(Ow`Zj4>*Z<R7`t97yg+E4bL12iYCr0$t}rxz5tRS+A27&3<1AS@-7CqpZ~VpIQ`u^a8bIZ?|ZO*gFsbo5$d6-Yz+U!u{|Uo!-1^<h3Cnq^*z#_i<j?-JT2qJ0A)8g6U-BKo}wCAukJWE;hnS=|+LSUdBV3KJhad?(TG7*$M=Mw`I2mYvW9@aQ+~RK(KD2t$HU7$D7zvDcF1D-wMqWvogq;b)Pyc-iGC;Em+8k0N+xSg@>RD{M+GdmK;{N##n0EPDP`nX4!Oy;JBa1S>O$PTKKFU=I>xCmQNv`r@Ji5JN{VE|Culb>Dmv^!w8=jr7HkdVPbF7J<QMROVv%w2Jgg?yx*hFe;-h(!YYal@w&(@cK<zBZL3Q>P4@57nW1;c<pu2%?F3g%u8cG9n{+c-m9$M=Xz5w%<^2A;PK(~p)EcJDC0-8@C&pCy@F3pe9C#8h2?{91G_oyiQ3sLGky(*iAVN~|4G!l83vgngrM?%J2}Zba_=w<p1ENti!SOp}j`4V~d9Hu9Z^Hx~o+8=v5XoUTh@Fx;8mzaVtLc~|>d(;fC`V}neN+<s9-hvLYo!-B9k=`oZMs!;>YMw=b{QsPgT0%1q3-!{+$CPPCCkhh5^!H0^pSJ$^Gx=Xlk-?(MA>u{+!h0on-ceQCxHR~GPzgQ4RT8`hdZQPA7BN2BJTf=>A1h54=10*?kOS^Z>+UzCWS{L?t(&&h@RSHX}LS0<M|EU<}C5ga+E%1@m9Rz8<Z4>hKI<RL*Wc-Jq4&xML`(!TlgF+G-E#_3Longi(Bsg`m6I^tE2nxH_uHPBza9~@BWnJK+x!$3O(?uCagHvsvf{6lkA_?X9%)kBh{{G*5d^!+oA!$_VYedq)QBqJbrcHX{E-DhXF*1N7V+-A1;nB%v^MlxeB0}R!R1l2F;tXS&5%EFxn?^!eI`?+Y$jF<@D>0n@?qOq#Skpe?P5amxLX(AP)V7dmh+f6$kftKwI@pq5ziG5VfVn>9Mc5HaGB(q%6r<P}FWB7`xAMQeFD(WiW(|8b!;BGcAGoCYMhG#8iTX?O2u~BIrPPj5u{j279dJUTnYM085qYG&a+@LiGb$eO#$4su+ffV7S#>G{g~<!_TJR&Fq!0-R%!qi`z^2EKD9jDB_4sA3RSlkz#hJWuNB7D!4aT&bFLr3vAG938+`o;gAq-c<_f)9qYJ8{TJB0;VK9_VRgegxCp=QYncBn)6NwR>05!Oib>pwQSq9LOb#&oF(a}U)rkKsY!2Ww8a=*|K@%b!3f}8$0NG_Z0BE4V+YI%sRxowVNA8daOQIGsx_?0FElRy;&3XM3)nH!@6c0FtwuzZ1xQ~zeqn@>ll$vpAI;*O~7Pc=*w51F6*WONl8F0$c=)cLWkuHN}>KS`)76Z)~Uto8wl2E1Q^gU8hvuUTa1-9Cl00000F;-q@P#~?~00GWIz*GPLTF89YvBYQl0ssI200dcD"

"""The preflop game, solved again during the match with the learned habits of the opponent.

Lines that reach a flop are valued with precomputed values of the equilibrium strategy, corrected for the change of the opponent's range.
Hand classes are numbered from the worst to the best starting hand (POS)."""

PRE_ORDER = sorted(range(169), key=PRE_EQ.__getitem__)      # worst to best starting hand
POS = [0] * 169
for _k, _b in enumerate(PRE_ORDER):
    POS[_b] = _k
COUNT = [6 if b < 13 else 4 if b < 91 else 12 for b in range(169)]


class PreData:
    """equity matrix, leaf values and everything else that both seats share"""

    def __init__(self, bp, eqraw, valraw):
        E = [[0.5] * 169 for _ in range(169)]
        o = 0
        for i in range(169):
            for j in range(i, 169):
                x = eqraw[o] / 255
                o += 1
                E[POS[i]][POS[j]] = x
                E[POS[j]][POS[i]] = 1 - x if i != j else 0.5
        self.E = E
        self.x = [COUNT[b] / 1326 for b in PRE_ORDER]
        self.bp = {i: [[r[b] for b in PRE_ORDER] for r in P] for i, P in bp.P.items()}
        self.leaves = {}
        self.flops = []                                # (pot, last raiser, values) of the lines that reach a flop
        o = 0

        def rec(t, r, last):
            nonlocal o
            if isinstance(t, tuple):
                return
            if t.street:
                pot = t.paid[0] + t.paid[1]
                res = []
                for p in (0, 1):
                    y = r[1 - p]
                    s = sum(y) or 1.0
                    eq = [sumprod(y, row) / s for row in E]
                    raw = valraw[o:o + 338]
                    o += 338
                    v = [0.0] * 169
                    for b in range(169):
                        v[POS[b]] = (raw[2 * b] * 256 + raw[2 * b + 1] - 20000) / 100
                    # slope of the value in the equity, from the hands that really get here
                    w = [a * b for a, b in zip(r[p], self.x)]
                    sw = sum(w) or 1.0
                    me, mv = sumprod(w, eq) / sw, sumprod(w, v) / sw
                    cov = sum(a * (e - me) * (x - mv) for a, e, x in zip(w, eq, v))
                    var = sum(a * (e - me) ** 2 for a, e in zip(w, eq)) + 1e-9
                    k = max(0.7 * pot, min(1.6 * pot, cov / var))
                    res.append(([x - k * e for x, e in zip(v, eq)], k))
                self.leaves[t.id] = res
                if t.line != "cc/":
                    self.flops.append((pot, last, res))
                return
            P = self.bp[t.id]
            for a, k in enumerate(t.kids):
                r2 = list(r)
                r2[t.player] = list(map(mul, r[t.player], P[a]))
                rec(k, r2, t.player if t.acts[a][0] == "r" else last)
        rec(bp.root, [self.x, self.x], None)

    def share(self, p, last, pot, c, q):
        """share of the pot that hand class c of player p wins after the flop with equity q"""
        x, _, res = min((f for f in self.flops if f[1] == last), key=lambda f: abs(log(f[0] / pot)))
        a, k = res[p]
        return (a[c] + k * q) / x + 0.5


class PreGame(Walker):
    """solver for the seat in which the opponent is player opp"""

    def __init__(self, data, root, opp, om, q):
        Walker.__init__(self, self.pshow, self.pflop, None, river_pct, om, opp, "preflop", q)
        self.d = data
        self.nodes = {}
        self.root = self.conv(root)
        init(self.root, (169, 169))
        self.its = 0

    def conv(self, t):
        n = Node()
        if isinstance(t, tuple):
            if t[0] == "fold":
                n.kind = FOLD
                n.fv = (-t[2], t[2]) if t[1] == 0 else (t[2], -t[2])
            else:
                n.kind = SHOW
                n.half = float(t[1])
            return n
        if t.street:
            n.kind = CHANCE
            n.sub = self.d.leaves[t.id]
            return n
        n.kind, n.p, n.E, n.mt = DEC, t.player, None, None
        n.size = (t.player, t.line == "", t.nraise, t.bets[1 - t.player], t.bets[t.player])
        n.acts, n.kids = [], []
        for a, k in zip(t.acts, t.kids):
            if a[1] == STACK and a[0] == "r" and t.player != self.opp and t.nraise < 2:
                continue                                # we never move all-in as the first or second raise
            n.acts.append(a)
            n.kids.append(self.conv(k))
        self.nodes[t.id] = n
        return n

    def pshow(self, half, p, y):
        s = sum(y)
        if s < 1e-7:
            return 0.0
        return [half * (2 * sumprod(y, r) - s) for r in self.d.E]

    def pflop(self, n, p, y):
        s = sum(y)
        if s < 1e-7:
            return 0.0
        a, k = n.sub[p]
        y = [k * x for x in y]
        return [s * x + sumprod(y, r) for x, r in zip(a, self.d.E)]

    def refresh(self, n, st, y):
        pass

    def prepare(self):
        """expected play of the opponent at all of his nodes"""
        for i, n in self.nodes.items():
            if n.p != self.opp:
                continue
            q = self.q[n.acts[0][0] == "f"]
            n.g = 1.0 - q
            spot = self.om.situation(*n.size)
            f, r = self.om.preflop(spot)
            f, r = [f[b] for b in PRE_ORDER], [r[b] for b in PRE_ORDER]
            fold = n.acts[0][0] == "f"
            B = self.d.bp[i][1 + fold:]
            m = [sumprod(x, self.d.x) for x in B]
            t = sum(m) or 1.0
            sh = self.om.pre_split(spot[0], [x / t for x in m])
            n.mt = [[q * (1 - a - b) for a, b in zip(f, r)]] + [[q * s * x for x in r] for s in sh]
            if fold:
                n.mt.insert(0, [q * x for x in f])
            if not sh:
                n.mt[-1] = [q * (1 - a) for a in f]

    def run(self, deadline, maxit):
        x = self.d.x
        self.prepare()
        t0 = perf_counter()
        for i in range(1, maxit + 1):
            self.its += 1
            self.begin(self.its)
            self.walk(self.root, 0, x)
            self.walk(self.root, 1, x)
            t = perf_counter()
            if t + 0.7 * (t - t0) / i > deadline:
                break

    def policy(self):
        """strategies of our nodes by starting hand"""
        out = {}
        for i, n in self.nodes.items():
            if n.p != self.opp:
                P = [[r[k] for k in POS] for r in average(n)]
                while len(P) < len(self.d.bp[i]):
                    P.append([0.0] * 169)               # the all-in raise that we left out is always the last action
                out[i] = P
        return out


# ================================================================ the bot
import gc
import random
from bisect import bisect_right

LIMIT = {"flop": 0.64, "turn": 0.58, "river": 0.42}   # seconds per decision
MAXIT = {"flop": 10 ** 6, "turn": 10 ** 6, "river": 10 ** 6}
FLOOR = 0.03             # every action keeps at least this likelihood for every hand
READ = 0.7               # weight of the learned model when we read the opponent's hand
DRIFT = 0.0004             # how fast the opponent's habits may change, per observation
READR, READC = 0.8, 0.7       # weight of the learned model when we read a preflop raise, and other actions
PTILT = 4.0
RT1, RT2 = 0.5, 1.5      # correction for his first raise and for re-raises before the flop
BIGZ = 1.2               # how much an unusually big raise before the flop tells us, whatever its size
CUT, TILT, TILT2 = 1.4, 3.0, 2.0      # where unusual sizes begin, what they mean at first
SLOPE = 0.5              # how much the meaning of a bet size may differ from street to street
DOUBT = 0.0              # share of the opponent's actions that we do not try to explain
QA, QF = 0.8, 0.7         # how far we trust the model where he may bet, and where he answers a bet ...
QA1, QF1, QN = 0.94, 0.88, 120            # ... and after many observations
QP, QP1 = (0.75, 0.65), (0.92, 0.85)                       # the same before the flop
RCLASSES = 72
SHAPE = {"flop": (4, 14), "turn": (4, 16)}         # clusters of runouts, river classes in each
OM = OpponentModel()

ALL = range(1326)
PRE = [pre_bucket(a, b) for a, b in COMBOS]
G_PRE = itemgetter(*PRE)
rng = random.Random()


def trust(act, face, q0=(QA, QF), q1=(QA1, QF1)):
    """weights of the learned model in the opponent's play, growing with the number of observations"""
    a, f = act.n / (act.n + QN), face.n / (face.n + QN)
    return q0[0] + (q1[0] - q0[0]) * a, q0[1] + (q1[1] - q0[1]) * f


class Blueprint:
    def __init__(self, cfg, blob):
        """blob: one nibble per bucket and action for all preflop nodes"""
        self.root, nodes = tree_build(cfg)
        self.P = {}
        o = 0
        for n in nodes:
            if n.street:
                continue
            rows = []
            for a in range(len(n.acts)):
                rows.append([x / 255 for x in blob[o:o + 169]])
                o += 169
            tot = [sum(c) or 1.0 for c in zip(*rows)]
            self.P[n.id] = [[x / t for x, t in zip(r, tot)] for r in rows]


def frac(node, a):
    """size of raise action a as a share of the pot after calling"""
    hi = max(node.bets)
    potc = sum(node.paid) + hi - node.bets[node.player]
    return (node.acts[a][1] - hi) / potc


def split_raise(node, f, allin):
    """maps a raise of f times the pot to raise actions of the tree: [(action, share)]"""
    rs = [(frac(node, a), a) for a, k in enumerate(node.acts) if k[0] == "r"]
    if not rs:
        return []
    rs.sort()
    last = node.acts[rs[-1][1]][1] - node.bets[node.player] >= STACK - node.paid[node.player]
    if allin and last:
        return [(rs[-1][1], 1.0)]
    if f <= rs[0][0]:
        return [(rs[0][1], 1.0)]
    if f >= rs[-1][0]:
        return [(rs[-1][1], 1.0)]
    for (x, a), (y, b) in zip(rs, rs[1:]):
        if x <= f <= y:
            pa = (y - f) * (1 + x) / ((y - x) * (1 + f)) if y > x else 1.0
            return [(a, pa), (b, 1 - pa)]
    return [(rs[-1][1], 1.0)]


class HandState:
    def __init__(self, cards, me):
        self.cards, self.me = cards, me
        self.done = 0
        self.states = [(BP.root, 1.0)]
        self.r = [[1.0] * 1326, [1.0] * 1326]
        self.board = []
        self.pend = None
        self.rt_street = None
        self.bets = [1, 2]
        self.paid = [1, 2]
        self.raises = 0
        self.first = True
        self.dead = set()
        self.idx = CIDX[cards]
        self.obs, self.preobs = [], []           # what the opponent did in this hand
        self.off = None
        self.mine = MINE[me]                     # our own preflop strategy, adapted to the opponent

    def see_board(self, board):
        """drops hands that use board cards"""
        for c in board:
            if c not in self.board:
                for i in HAS[c]:
                    if i not in self.dead:
                        self.dead.add(i)
                        self.r[0][i] = self.r[1][i] = 0.0
        self.board = list(board)

    # ---------------- before the flop
    def observe(self, p, act, amount):
        """a preflop action: updates the range of p and the blueprint states"""
        hi, mine = max(self.bets), self.bets[p]
        potc = sum(self.paid) + hi - mine
        allin = act == "raise" and amount - mine >= STACK - self.paid[p]
        like = [0.0] * 169
        new = {}
        if p != self.me:
            self.off = None                      # set if his raise is far from the sizes of our tables
        cls = None
        if p != self.me:
            cls = [0.0] * 169
            for i, x in enumerate(self.r[p]):
                cls[PRE[i]] += x
        sizes = {}
        for node, w in self.states:
            if node.player != p:
                continue
            P = BP.P[node.id] if cls else self.mine.get(node.id) or BP.P[node.id]
            if act == "raise":
                parts = split_raise(node, (amount - hi) / potc, allin) or [(len(node.acts) - 1, 1.0)]
            else:
                parts = [(next(a for a, x in enumerate(node.acts) if x[0] == ("f" if act == "fold" else "c")), 1.0)]
            for a, s in parts:
                z = s * w
                if z <= 0.0:
                    continue
                if act == "raise":
                    k = a - len([1 for x in node.acts if x[0] != "r"])
                    sizes[k] = sizes.get(k, 0.0) + z
                like = [y + z * x for x, y in zip(P[a], like)]
                kid = node.kids[a]
                if not isinstance(kid, tuple):
                    new[kid] = new.get(kid, 0.0) + z
        g = 1.0 - FLOOR
        like = [g * x + FLOOR for x in like]
        if cls:
            spot = OM.situation(p, p == 0 and self.first, self.raises, hi, mine)
            f, r = OM.preflop(spot)
            row = f if act == "fold" else r if act == "raise" else [1 - a - b for a, b in zip(f, r)]
            q = READR if act == "raise" else READC
            like = [q * x + (1 - q) * y for x, y in zip(row, like)]
            f = DOUBT * sumprod(like, cls) / (sum(cls) or 1.0)
            like = [(1 - f) * x + f for x in like]
            z, wr = 0.0, None
            if act == "raise":                   # his raises come from stronger hands than table and model say
                k = RT1 if p == 0 and self.first else RT2
                k = [exp(k * u) for u in PRE_U[0]]
                f = sumprod(cls, like) / (sumprod(list(map(mul, cls, like)), k) or 1.0)
                like = [min(1.0, f * x * y) for x, y in zip(like, k)]
                node = max((x for x in self.states if x[0].player == p), key=lambda x: x[1], default=(None,))[0]
                fr = [frac(node, a) for a, k in enumerate(node.acts) if k[0] == "r" and k[1] < STACK] if node else []
                f = (amount - hi) / potc
                if fr and f > 1.4 * max(fr) or not fr or allin:
                    self.off = "big"
                elif f < 0.65 * min(fr):
                    self.off = "small"
                z = BIGZ + (1 - 0.3 * BIGZ) * log(f / max(fr)) if fr and f > 1.4 * max(fr) else 0.0
                if z:                            # unusually big raises come from stronger hands
                    wr = list(map(mul, cls, like))
                    t, k = OM.big_raise(spot[0], z, wr)
                    like = [x * y / k for x, y in zip(like, t)]
            self.preobs.append((spot, cls, act, z, wr))
            if act == "raise":
                OM.see_size(spot[0], sizes.items())
        r = list(map(mul, self.r[p], G_PRE(like)))
        s = 1326 / (sum(r) or 1.0)
        self.r[p] = [x * s for x in r]
        top = sorted(new.items(), key=lambda x: -x[1])[:4]
        t = sum(w for _, w in top) or 1.0
        self.states = [(n, w / t) for n, w in top]
        if act == "raise":
            self.raises += 1
        self.first = False
        self.paid[p] += amount - mine
        self.bets[p] = amount

    def advance(self, h):
        """replays the new preflop actions"""
        acts = h["actions"]
        while self.done < len(acts) and acts[self.done][0] == "preflop":
            _, who, act, amount = acts[self.done]
            self.observe(self.me if who == "me" else 1 - self.me, act, amount)
            self.done += 1
        self.see_board([CARD[c] for c in h["board"]])

    def value_act(self, h):
        """answer to a raise that the tables do not cover, by our own estimate of the values: fold, call or all-in"""
        me, opp = self.me, 1 - self.me
        c = POS[PRE[self.idx]]
        bad = HAS[self.cards[0]] | HAS[self.cards[1]]
        y = [0.0] * 169
        for i, x in enumerate(self.r[opp]):
            if i not in bad:
                y[POS[PRE[i]]] += x
        t = sum(y) or 1.0
        y = [x / t for x in y]
        row = PD.E[c]
        q = sumprod(y, row)
        hi, mine = max(self.bets), self.bets[me]
        v = {"fold": -mine}
        if hi >= STACK or h["max_raise"] is None:
            v["call"] = (2 * q - 1) * STACK - 0.04 * (STACK - mine)          # a margin, because his range is a guess
        else:
            left = min(1.0, (STACK - hi) / 100)          # with few chips behind nobody folds after the flop: a call wins its equity
            v["call"] = 2 * hi * (left * PD.share(me, opp, 2 * hi, c, q) + (1 - left) * q) - hi
            if self.off == "big":
                f, _ = OM.preflop(OM.situation(opp, False, 9, STACK, hi))
                z = [x * (1 - 0.8 * left * f[b]) for x, b in zip(y, PRE_ORDER)]
                t = sum(z) or 1e-9
                v[h["max_raise"]] = (1 - t) * hi + t * (2 * sumprod(z, row) / t - 1) * STACK - 4
        self.info = (v, q)
        return max(v, key=v.get)

    def blueprint_act(self, h):
        """samples from the blueprint mixture"""
        if h["to_call"] > 0 and (self.off == "big" or max(self.bets) >= STACK):
            return self.value_act(h)
        a = self.table_act(h)
        if self.off == "small" and (a is None or isinstance(a, str)):
            return self.value_act(h)
        return a

    def table_act(self, h):
        b = PRE[self.idx]
        opts = {}
        hi, mine, pot = h["their_bet"], h["my_bet"], h["pot"]
        potc = pot + h["to_call"]
        for node, w in self.states:
            if node.player != self.me:
                continue
            P = self.mine.get(node.id) or BP.P[node.id]
            for a, (k, x) in enumerate(node.acts):
                q = w * P[a][b]
                if q <= 0.0:
                    continue
                if k == "f":
                    key = "fold"
                elif k == "c" or h["max_raise"] is None:
                    key = "call"
                else:
                    f = frac(node, a)
                    key = int(round(hi + f * potc))
                    if x - node.bets[self.me] >= STACK - node.paid[self.me] and (h["max_raise"] - hi) / potc <= 1.5 * f + 0.2:
                        key = h["max_raise"]
                    key = max(h["min_raise"], min(key, h["max_raise"]))
                    if key - mine > 0.6 * h["my_stack"]:
                        key = h["max_raise"]
                opts[key] = opts.get(key, 0.0) + q
        if not opts:
            return None
        return choose(opts, 0.07)

    # ---------------- after the flop
    def solve_act(self, h, t0):
        me, opp = self.me, 1 - self.me
        street = {3: "flop", 4: "turn", 5: "river"}[len(h["board"])]
        sa = [(me if a[1] == "me" else opp, a[2], a[3]) for a in h["actions"] if a[0] == street]
        if self.rt_street != street:
            # the opponent may have closed the previous street by a call or a check
            if self.pend is not None:
                prev = [a for a in h["actions"] if a[0] != street]
                if prev and prev[-1][1] == "them":
                    self.see(prev[-1][0], *self.pend, prev[-1][2])
                    self.apply_pending("call")
            self.pend = None
            self.rt_street = street
        elif self.pend is not None and sa:
            self.see(street, *self.pend, sa[-1][1], False)            # learned below, with the size he used
        pot0 = h["pot"] - h["my_bet"] - h["their_bet"]
        stack = h["my_stack"] + h["my_bet"]
        last = sa[-1] if sa else None
        # state before the last action of the opponent
        bets, nraise, step, n = [0, 0], 0, 2, 0
        for p, a, x in (sa[:-1] if last else sa):
            if a == "raise":
                step = max(step, x - max(bets))
                nraise += 1
            bets[p] = x
            n += 1
        who = opp if last else me
        extra = last[2] if last and last[1] == "raise" else None
        w = self.weights()
        small = 0.02 * 2 / (1326 - len(self.dead))
        live = [i for i in ALL if i not in self.dead and (w[0][i] + w[1][i] > small or i == self.idx)]
        solver = self.solve_river if street == "river" else self.solve_early
        prev = [a[1] for a in h["actions"] if a[0] != street and a[2] == "raise"]
        ag = None if not prev else me if prev[-1] == "me" else opp
        root, maps, evals, e = solver(street, w, live, pot0, stack, (bets, who, nraise, step, n > 0), extra, ag, t0)
        node = root
        if last:
            what = "raise" if extra is not None else last[1]
            self.see(street, root, maps[opp], e, what)
            a = next(i for i, x in enumerate(root.acts) if x[0] == ("raise" if extra is not None else "call"))
            self.update(opp, self.reading(root, a), maps[opp])
            node = root.kids[a]
        avg = average(node)
        c = maps[me][self.idx]
        probs = [r[c] for r in avg]
        ev = evals(node, me)
        if h["to_call"] > 0 and h["to_call"] >= min(h["my_stack"], h["to_call"] + h["their_stack"]) and street != "river":
            # calling ends the betting: use the exact equity against the range instead of the classes
            q = self.equity(live)
            ev[0] = -(pot0 / 2 + h["my_bet"])
            ev[1] = (2 * q - 1) * (pot0 / 2 + h["my_bet"] + h["to_call"])
            probs[0], probs[1] = max(probs[0], 0.2), max(probs[1], 0.2)
        best = max(ev)
        scale = 0.02 * (pot0 + sum(bets))
        opts = {}
        for (k, x), q, v in zip(node.acts, probs, ev):
            opts["fold" if k == "fold" else "call" if k == "call" else int(x)] = q * 2.718281828 ** max(-50.0, (v - best) / scale)
        if sum(opts.values()) <= 1e-12:
            opts = {k: (1.0 if v == best else 0.0) for k, v in zip(opts, ev)}
        a = choose(opts, 0.12)
        if a == "fold" and h["to_call"] == 0:
            a = "call"
        i = next(i for i, (k, x) in enumerate(node.acts) if (k == a if isinstance(a, str) else k == "raise" and x == a))
        self.update(me, avg[i], maps[me])
        self.pend = (node.kids[i], maps[opp], e) if node.kids[i].kind == DEC else None
        self.info = (node.acts, probs, ev)
        return a

    def see(self, street, node, cmap, e, what, keep=True):
        """remembers what the opponent did at a solved node"""
        y = [0.0] * len(node.S[0])
        r = self.r[1 - self.me]
        for i, c in cmap.items():
            y[c] += r[i]
        if keep:
            self.obs.append((street, node, y, river_pct(y), e, what, cmap))

    def reading(self, node, a):
        """likelihood of action a of the opponent by hand class: part learned model, part equilibrium"""
        avg = average(node)[a]
        if node.mt is None:
            return avg
        q = 1 - node.g
        w = max(1.0, READ / q)                        # node.mt is already multiplied by q
        k = (1 - w * q) / node.g
        return [w * m + k * max(0.0, x - m) for m, x in zip(node.mt[a], avg)]

    def update(self, p, like, cmap):
        """multiplies the range of p with the likelihood of his action; a small part of every hand always survives"""
        r = self.r[p]
        f = FLOOR
        if p != self.me:
            s = t = 0.0
            for i, c in cmap.items():
                a = r[i]
                s += a
                t += a * like[c]
            f += DOUBT * t / (s or 1.0)
        g = 1.0 - f
        like = [g * x + f for x in like]
        out = [0.0] * 1326
        for i, c in cmap.items():
            out[i] = r[i] * like[c]
        s = sum(out)
        if s > 0:
            s = 1326 / s
            self.r[p] = [x * s for x in out]

    def apply_pending(self, kind):
        node, cmap, _ = self.pend
        for i, (k, x) in enumerate(node.acts):
            if k == kind:
                self.update(1 - self.me, self.reading(node, i), cmap)
                return

    def weights(self):
        out = []
        for r in self.r:
            s = sum(r) or 1.0
            out.append([x / s for x in r])
        return out

    def equity(self, live):
        """equity of our two cards against the current range of the opponent"""
        w = self.r[1 - self.me]
        mine = self.idx
        hands = [i for i in live if i not in HAS[self.cards[0]] and i not in HAS[self.cards[1]] and w[i] > 0]
        used = set(self.board) | set(self.cards)
        rest = [c for c in range(52) if c not in used]
        runs = [(c,) for c in rest] if len(self.board) == 4 else [r for r in sample_runs(self.board + list(self.cards), rng, 6)]
        num = den = 0.0
        for run in runs:
            v = strengths(self.board + list(run))
            m = v[mine]
            bad = HAS[run[0]] | HAS[run[-1]]
            for i in hands:
                if i not in bad:
                    a = w[i]
                    den += a
                    x = v[i]
                    if x < m:
                        num += a
                    elif x == m:
                        num += 0.5 * a
        return num / den if den > 0 else 0.5

    def blocked(self, p, live, cmap, n):
        """class weights of player p without the hands that contain one of our cards"""
        bad = HAS[self.cards[0]] | HAS[self.cards[1]]
        w = self.r[p]
        y = [0.0] * n
        for i in live:
            if i not in bad:
                y[cmap[i]] += w[i]
        s = sum(y) or 1.0
        return [x / s for x in y]

    def solve_river(self, street, w, live, pot0, stack, state, extra, ag, t0):
        v = strengths(self.board)
        cl, n = river_classes(v, w[0], w[1], live, RCLASSES)
        cmap = {i: cl[v[i]] for i in live}
        x = [[0.0] * n, [0.0] * n]
        for i, c in cmap.items():
            x[0][c] += w[0][i]
            x[1][c] += w[1][i]
        root = build(pot0, stack, *state, RIVER, show_leaf, extra, ag)
        y = [0.0] * n
        for c in cmap.values():
            y[c] += 1.0
        e = OM.hand(river_pct(x[self.me]), river_pct(y))             # equity of every class against our range and a random hand
        wk = Walker(river_show, None, None, river_pct, OM, 1 - self.me, "river", trust(OM.bet, OM.fold), e)
        self.its = solve(root, x, (n, n), wk, Clock(t0, LIMIT["river"]), maxit=MAXIT["river"])

        def evals(node, me):
            y = self.blocked(1 - me, live, cmap, n)
            c = cmap[self.idx]
            out = [ev_walk(k, me, y, wk) for k in node.kids]
            return [z[c] if type(z) is list else z for z in out]
        return root, (cmap, cmap), evals, e

    def solve_early(self, street, w, live, pot0, stack, state, extra, ag, t0):
        """flop and turn: the rest of the hand after this street is played as one more betting round"""
        flop = street == "flop"
        s = TurnSetup(self.board, w[0], w[1], live, sample_runs(self.board, rng) if flop else None, *SHAPE[street])
        maps = tuple(dict(zip(live, s.tc[p])) for p in (0, 1))
        root = turn_tree(s, pot0, stack, *state, cfg=FLOP if flop else TURN, rcfg=TRIV if not flop else FLAT if stack > 6 * pot0 else FLAT_LOW, extra=extra, ag=ag)
        o = 1 - self.me
        t = [1e-12] * s.nt[o]                        # average equity and spread of the opponent's classes
        f = [[0.0] * s.nt[o] for _ in range(3)]
        for c, x, y, z, i in zip(s.tc[o], s.eq[o], s.en, s.sd, live):
            a = w[o][i] + 1e-7
            t[c] += a
            f[0][c] += a * x
            f[1][c] += a * y
            f[2][c] += a * z
        e = OM.hand(*[[x / y for x, y in zip(g, t)] for g in f])
        self.its, wk = turn_solve(s, root, Clock(t0, LIMIT[street]), maxit=MAXIT[street], om=OM, opp=1 - self.me,
                                  q=trust(OM.bet, OM.fold), qr=trust(OM.bet, OM.fold), street=street, e=e)

        def evals(node, me):
            y = self.blocked(1 - me, live, maps[1 - me], s.nt[1 - me])
            c = maps[me][self.idx]
            out = [ev_walk(k, me, y, wk, s) for k in node.kids]
            return [z[c] if type(z) is list else z for z in out]
        return root, maps, evals, e


def ev_walk(n, p, y, wk, setup=None):
    """values for player p when both follow the average strategies"""
    if n.kind == SHOW:
        return wk.show(n.half, p, y)
    if n.kind == FOLD:
        return wk.fold(n.fv[p], y) if wk.fold else n.fv[p] * sum(y)
    if n.kind == CHANCE:
        yr = [sumprod(y, c) for c in setup.cols[1 - p]]
        v = ev_walk(n.sub, p, yr, setup.river)
        return [sumprod(v, r) for r in setup.rows[p]] if type(v) is list else v
    st = average(n)
    if n.p == p:
        vals = [ev_walk(k, p, y, wk, setup) for k in n.kids]
        m = len(st[0])
        vals = [v if type(v) is list else [v] * m for v in vals]
        return list(map(sumprod, zip(*st), zip(*vals)))
    out = None
    for a, k in enumerate(n.kids):
        v = ev_walk(k, p, list(map(mul, y, st[a])), wk, setup)
        if out is None:
            out = v
        elif type(v) is list:
            out = list(map(add, out, v)) if type(out) is list else [out + q for q in v]
        else:
            out = [q + v for q in out] if type(out) is list else out + v
    return out


def choose(opts, cut):
    """samples an action after dropping rare ones"""
    tot = sum(opts.values())
    big = {k: v for k, v in opts.items() if v >= cut * tot}
    if not big:
        big = opts
    u = rng.random() * sum(big.values())
    for k, v in big.items():
        u -= v
        if u <= 0:
            return k
    return max(big, key=big.get)


H = None
MINE = [{}, {}]
PRE_S, PRE_IT, PRE_MIN = 0.35, 10 ** 6, 60


def adapt(me, deadline):
    """improves our preflop strategy for the given seat"""
    g = PG[me]
    g.q = trust(OM.pre["open/raise"], OM.pre["bbraise/fold"], QP, QP1)
    g.run(deadline, PRE_IT)
    if g.its >= PRE_MIN:
        MINE[me] = g.policy()


def fallback(h):
    """used only if something unexpected happens: equity against a random hand and pot odds"""
    if h["to_call"] <= 0:
        return "call"
    cards = [CARD[c] for c in h["cards"]]
    board = [CARD[c] for c in h["board"]]
    rest = [c for c in range(52) if c not in cards and c not in board]
    w = 0.0
    for _ in range(300):
        d = rng.sample(rest, 7 - len(board))
        b = board + d[2:]
        x, y = evaluate7(cards + b), evaluate7(d[:2] + b)
        w += 1.0 if x > y else 0.5 if x == y else 0.0
    e = w / 300
    odds = h["to_call"] / (h["pot"] + h["to_call"])
    return "call" if e > odds + 0.12 else "fold"


def act(h):
    global H
    t0 = perf_counter()
    try:
        cards = tuple(CARD[c] for c in h["cards"])
        me = 0 if h["button"] else 1
        if H is None or H.cards != cards or H.me != me or len(h["actions"]) < H.done:
            H = HandState(cards, me)
        H.advance(h)
        a = H.solve_act(h, t0) if h["board"] else H.blueprint_act(h)
        return fallback(h) if a is None else a
    except Exception:                       # should never happen
        return fallback(h)


def learn(h):
    global H
    t0 = perf_counter()
    try:
        cards, me = tuple(CARD[c] for c in h["cards"]), 0 if h["button"] else 1
        if H is None or H.cards != cards or H.me != me:
            H = HandState(cards, me)                       # he folded before we had to act: that counts as well
        if h["actions"]:
            street, who, what, x = h["actions"][-1]
            if street == "preflop":
                if who == "them" and len(h["actions"]) > H.done:
                    H.advance({"actions": h["actions"], "board": []})
            elif who == "them" and H.pend is not None and H.rt_street == street:
                H.see(street, *H.pend, what)
            i = CIDX[CARD[h["their_cards"][0]], CARD[h["their_cards"][1]]] if h["their_cards"] else -1
            for spot, w, what, z, wr in H.preobs:
                OM.learn_preflop(spot, w, what, PRE[i] if i >= 0 else None)
                if what == "raise":
                    OM.see_raise(spot[0], z, wr, U169[PRE[i]] if i >= 0 else None)
            for street, node, w, u, e, what, cmap in H.obs:
                OM.learn(street, node, w, u, e, what, cmap.get(i))
    except Exception:
        pass
    H = None
    try:
        if PRE_IT:
            adapt(1 if h["button"] else 0, t0 + PRE_S)          # the seat of the next hand
    except Exception:
        pass
    gc.collect()      # the automatic collector is off, so that it never interrupts a decision



def _load():
    import base64
    import lzma
    f = lambda s: lzma.decompress(base64.b85decode(s))
    bp = Blueprint(BP_CFG, f(DATA))
    d = PreData(bp, f(EQ_DATA), f(VAL_DATA))
    return bp, d


BP, PD = _load()
PG = [PreGame(PD, BP.root, 1 - me, OM, QP) for me in (0, 1)]
gc.collect()
gc.freeze()
gc.disable()
