"""Heads-up Hold'em. All estimates and learning are local to this seat."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import sqrt, exp
from random import Random
from time import perf_counter

# Separate playing and sampling streams.
_coin = Random(97261).random
_roll = Random(185833)
RANK = '23456789TJQKA'
NUM = {r+s: 4*i+j for i,r in enumerate(RANK) for j,s in enumerate('cdhs')}
CARDS = range(52)
PAIRS = list(combinations(CARDS, 2))
INDEX = {p:i for i,p in enumerate(PAIRS)}
KILL = [[i for i,p in enumerate(PAIRS) if c in p] for c in CARDS]
RPAIRS = list(combinations_with_replacement(range(13), 2))
RID = {r:i for i,r in enumerate(RPAIRS)}
PAIR_RANK = [RID[a//4, b//4] for a,b in PAIRS]
UNIT = [1 << (3*r) for r in range(13)]
ADDS = [UNIT[a]+UNIT[b] for a,b in RPAIRS]


def _straight(m):
    four = m & (m<<1)
    four &= four<<2
    s = four & (m<<4)
    if s:
        return s.bit_length()-1
    return 3 if m & 4111 == 4111 else 0


def _tables():
    """Rank multiplicities and flush ranks are independent lookup keys."""
    flush = [0]*8192
    high = [0]*8192
    straight = [_straight(m) for m in range(8192)]
    for m in range(1,8192):
        bits = [i for i in range(12,-1,-1) if m>>i&1]
        high[m] = sum(1<<r for r in bits[:5])
        if len(bits)>=5:
            flush[m] = (8<<20)+straight[m] if straight[m] else (5<<20)+high[m]
    table = {}
    for n in (5,6,7):
        for rs in combinations_with_replacement(range(13),n):
            if any(rs[i]==rs[i+4] for i in range(n-4)):
                continue
            key = sum(UNIT[r] for r in rs)
            one = two = three = four = 0
            for r in rs:
                b = 1<<r
                four |= three & b
                three |= two & b
                two |= one & b
                one |= b
            if four:
                value = (7<<20) + (four.bit_length()<<8) + (one^four).bit_length()
            elif three and two & (two-1):
                t = three.bit_length()-1
                value = (6<<20) + (t<<8) + (two^(1<<t)).bit_length()
            elif straight[one]:
                value = (4<<20) + straight[one]
            elif three:
                kick = one^three
                k = kick.bit_length()-1
                value = (3<<20) + (three.bit_length()<<12) + (k<<8) + (kick^(1<<k)).bit_length()
            elif two & (two-1):
                a = two.bit_length()-1
                b = (two^(1<<a)).bit_length()-1
                value = (2<<20) + (a<<12) + (b<<8) + (one^(1<<a)^(1<<b)).bit_length()
            elif two:
                rest = one^two
                while rest.bit_count()>3:
                    rest &= rest-1
                value = (1<<20) + (two.bit_length()<<13) + rest
            else:
                value = high[one]
            table[key] = value
    return table, flush


_NONFLUSH, _FLUSH = _tables()


@lru_cache(maxsize=9000)
def _values(key):
    return [_NONFLUSH.get(key+v,0) for v in ADDS]


# Only one suit can make a flush. Cache just the hands it changes.
_SUIT_PAIRS = []
for _s in range(4):
    _SUIT_PAIRS.append([(i, (1<<(a//4) if a%4==_s else 0) |
                            (1<<(b//4) if b%4==_s else 0))
                        for i,(a,b) in enumerate(PAIRS) if a%4==_s or b%4==_s])


@lru_cache(maxsize=2200)
def _flushes(s, mask):
    return [(i, f) for i,add in _SUIT_PAIRS[s] if (f:=_FLUSH[mask|add])]


def _scores(board):
    key = 0
    masks = [0]*4
    for c in board:
        key += UNIT[c//4]
        masks[c%4] |= 1<<(c//4)
    v = _values(key)
    vals = [v[p] for p in PAIR_RANK]
    for s,mask in enumerate(masks):
        if mask.bit_count() >= 3:
            if mask.bit_count()==5:
                base = _FLUSH[mask]
                vals = [max(x,base) for x in vals]
            for i,f in _flushes(s,mask):
                if f>vals[i]:
                    vals[i] = f
            break
    for c in board:
        for i in KILL[c]:
            vals[i] = 0
    return vals



def _allin_flop(board, hero, probs, estimate, deadline):
    """For close decisions for the entire stack, enumerate all 1,081
    runouts. Each opposing holding is live on exactly C(45, 2) of them.
    """
    deck = [c for c in CARDS if c not in board and c not in PAIRS[hero]]
    total = [0]*1326
    for j,run in enumerate(combinations(deck,2)):
        if j%32==0 and perf_counter()>deadline:
            return estimate
        vals = _scores(board+run)
        our = vals[hero]
        total = [s+(2 if our>v else our==v) if v else s for s,v in zip(total,vals)]
    return sum(total[i]*w for i,w in probs)/1980


def _percentiles(scores, exact):
    # Rank all hands together. On the river remove both hole cards
    # from each comparison as well (notably important on paired boards).
    counts = Counter(scores)
    counts.pop(0)
    total = sum(counts.values())
    below, pct = 0, {0:0}
    for v,n in sorted(counts.items()):
        pct[v] = below + n*.5
        below += n
    if not exact:
        inv = 1/total
        return [pct[x]*inv for x in scores]
    groups = [sorted(scores[i] for i in ids if scores[i]) for ids in KILL]
    inv = 1/990
    out = [0.]*1326
    for i,(a,b) in enumerate(PAIRS):
        if (x:=scores[i]):
            u,v = groups[a],groups[b]
            adjust = bisect_left(u,x)+bisect_right(u,x)+bisect_left(v,x)+bisect_right(v,x)
            out[i] = (pct[x]-.5*(adjust-1))*inv
    return out


def _runouts(hero, board, valid, rounds):
    """Stratify flop rollouts so every live card appears equally often.
    On a turn use the entire deck. Accumulate four integer counters for
    every opponent holding in one pass through the same future boards.
    """
    deck = [c for c in CARDS if c not in board and c not in PAIRS[hero]]
    if len(board)==4:
        runs = [(c,) for c in deck]
    else:
        _roll.shuffle(deck)
        # Disjoint cycles through all 1,081 possible two-card runouts.
        runs = [(deck[j],deck[j-d]) for d in range(1,rounds+1) for j in range(47)]
    sums = [0]*1326
    for run in runs:
        scores = _scores(board+run)
        our = scores[hero]
        counts = Counter(scores)
        counts.pop(0)
        code = {0:0}
        below = 0
        for v,n in sorted(counts.items()):
            mid = 2*below+n
            below += n
            # Valid count, strong finishes, showdown points, strength.
            code[v] = 1 + ((mid>=1910)<<8) + (((our>v)+(our>=v))<<16) + (mid<<25)
        sums = [s+code[v] for s,v in zip(sums,scores)]
    eq, final, high = [0.]*1326, [0.]*1326, [0.]*1326
    for i in valid+[hero]:
        x = sums[i]
        n = x&255
        eq[i] = ((x>>16)&511)*.5/n
        final[i] = (x>>25)/(2162*n)
        high[i] = ((x>>8)&255)/n
    return eq,final,high

# Preflop all-in equities, Monte Carlo (300,000 boards per class before rejecting card collisions).
# 0: random (1326 combinations)
# 1: 66+ A7s+ K9s+ Q9s+ J9s+ T9s 98s ATo+ KJo+ (198 combinations)
# 2: 99+ ATs+ KQs AQo+ (80 combinations)
# 3: QQ+ AKs AKo (34 combinations)
# 4: KK+ (12 combinations)
PF_EQ = {
    'AA': (0.85047, 0.83997, 0.84215, 0.84228, 0.77415),
    'AKs': (0.66756, 0.61486, 0.53983, 0.41929, 0.23144),
    'AKo': (0.64986, 0.59590, 0.51609, 0.38892, 0.18587),
    'AQs': (0.66125, 0.56851, 0.43718, 0.28767, 0.25588),
    'AQo': (0.64271, 0.54472, 0.40714, 0.24484, 0.21400),
    'AJs': (0.65211, 0.52869, 0.37699, 0.29085, 0.25919),
    'AJo': (0.63455, 0.50114, 0.33807, 0.25157, 0.21653),
    'ATs': (0.64464, 0.48485, 0.34548, 0.29439, 0.26215),
    'ATo': (0.62492, 0.45543, 0.30556, 0.25189, 0.22107),
    'A9s': (0.62646, 0.45212, 0.31774, 0.28659, 0.25361),
    'A9o': (0.60628, 0.42063, 0.27737, 0.24513, 0.21062),
    'A8s': (0.61809, 0.43408, 0.31736, 0.28866, 0.25342),
    'A8o': (0.59754, 0.40100, 0.27881, 0.24811, 0.21076),
    'A7s': (0.60781, 0.42360, 0.32120, 0.29171, 0.25719),
    'A7o': (0.58606, 0.38822, 0.28209, 0.25088, 0.21481),
    'A6s': (0.59747, 0.41422, 0.31703, 0.28883, 0.25335),
    'A6o': (0.57467, 0.38043, 0.27798, 0.24840, 0.21095),
    'A5s': (0.59853, 0.42341, 0.33172, 0.30405, 0.26962),
    'A5o': (0.57542, 0.38894, 0.29280, 0.26233, 0.22635),
    'A4s': (0.58922, 0.42150, 0.32832, 0.29920, 0.26441),
    'A4o': (0.56602, 0.38864, 0.28899, 0.25928, 0.22380),
    'A3s': (0.58072, 0.41833, 0.32377, 0.29360, 0.25977),
    'A3o': (0.55671, 0.38449, 0.28460, 0.25355, 0.21929),
    'A2s': (0.57140, 0.41656, 0.32027, 0.28878, 0.25703),
    'A2o': (0.54704, 0.38147, 0.28042, 0.24973, 0.21537),
    'KK': (0.82242, 0.74750, 0.69369, 0.57301, 0.22516),
    'KQs': (0.63298, 0.47422, 0.34871, 0.25098, 0.15958),
    'KQo': (0.61343, 0.44598, 0.31030, 0.20734, 0.11405),
    'KJs': (0.62433, 0.43628, 0.34506, 0.25883, 0.16352),
    'KJo': (0.60582, 0.40383, 0.30706, 0.21557, 0.11823),
    'KTs': (0.61636, 0.41089, 0.33256, 0.26053, 0.16762),
    'KTo': (0.59564, 0.37765, 0.29549, 0.21997, 0.12365),
    'K9s': (0.59894, 0.39020, 0.31240, 0.24832, 0.15833),
    'K9o': (0.57756, 0.35605, 0.27405, 0.20582, 0.11303),
    'K8s': (0.58127, 0.37211, 0.30684, 0.24358, 0.14599),
    'K8o': (0.55771, 0.33617, 0.26791, 0.19922, 0.09869),
    'K7s': (0.57473, 0.36815, 0.31052, 0.24695, 0.15120),
    'K7o': (0.55003, 0.33217, 0.27222, 0.20468, 0.10524),
    'K6s': (0.56539, 0.36677, 0.31140, 0.24721, 0.14931),
    'K6o': (0.54032, 0.33068, 0.27374, 0.20394, 0.10360),
    'K5s': (0.55823, 0.36522, 0.30986, 0.24642, 0.14854),
    'K5o': (0.53266, 0.32831, 0.27147, 0.20118, 0.10256),
    'K4s': (0.54794, 0.36231, 0.30681, 0.23972, 0.14393),
    'K4o': (0.52248, 0.32605, 0.26894, 0.19766, 0.09799),
    'K3s': (0.53988, 0.35866, 0.30345, 0.23641, 0.14018),
    'K3o': (0.51457, 0.32119, 0.26334, 0.19264, 0.09308),
    'K2s': (0.53045, 0.35458, 0.29745, 0.23098, 0.13572),
    'K2o': (0.50368, 0.31770, 0.25954, 0.18728, 0.08795),
    'QQ': (0.79927, 0.68495, 0.59374, 0.40282, 0.18293),
    'QJs': (0.60231, 0.40828, 0.33617, 0.28523, 0.18420),
    'QJo': (0.58199, 0.37556, 0.29850, 0.24701, 0.14373),
    'QTs': (0.59442, 0.40033, 0.32530, 0.28870, 0.18902),
    'QTo': (0.57332, 0.36718, 0.28763, 0.25015, 0.14738),
    'Q9s': (0.57687, 0.37942, 0.30594, 0.27779, 0.18475),
    'Q9o': (0.55322, 0.34487, 0.26666, 0.23992, 0.14346),
    'Q8s': (0.56031, 0.36342, 0.29858, 0.26944, 0.17663),
    'Q8o': (0.53601, 0.32815, 0.25993, 0.23136, 0.13456),
    'Q7s': (0.54286, 0.34895, 0.29109, 0.25983, 0.16622),
    'Q7o': (0.51814, 0.31329, 0.25200, 0.21836, 0.12368),
    'Q6s': (0.53565, 0.34846, 0.29289, 0.26381, 0.16919),
    'Q6o': (0.50953, 0.31306, 0.25396, 0.22289, 0.12744),
    'Q5s': (0.52875, 0.34709, 0.29205, 0.26108, 0.16865),
    'Q5o': (0.50206, 0.31142, 0.25289, 0.22089, 0.12595),
    'Q4s': (0.51749, 0.34339, 0.28835, 0.25724, 0.16304),
    'Q4o': (0.49105, 0.30760, 0.24986, 0.21706, 0.12077),
    'Q3s': (0.50954, 0.34128, 0.28340, 0.25467, 0.15932),
    'Q3o': (0.48137, 0.30429, 0.24487, 0.21318, 0.11602),
    'Q2s': (0.50109, 0.33871, 0.27981, 0.24953, 0.15488),
    'Q2o': (0.47227, 0.29976, 0.24058, 0.20791, 0.11150),
    'JJ': (0.77368, 0.62650, 0.51826, 0.36292, 0.18723),
    'JTs': (0.57590, 0.38799, 0.33703, 0.29277, 0.20485),
    'JTo': (0.55260, 0.35402, 0.30159, 0.25465, 0.16421),
    'J9s': (0.55730, 0.37018, 0.32050, 0.28678, 0.20152),
    'J9o': (0.53291, 0.33490, 0.28228, 0.24730, 0.16010),
    'J8s': (0.54084, 0.35526, 0.31142, 0.27906, 0.19177),
    'J8o': (0.51568, 0.31880, 0.27431, 0.24078, 0.15148),
    'J7s': (0.52299, 0.34138, 0.30350, 0.26921, 0.18064),
    'J7o': (0.49658, 0.30375, 0.26547, 0.23038, 0.13961),
    'J6s': (0.50755, 0.33088, 0.29427, 0.25860, 0.16772),
    'J6o': (0.48044, 0.29128, 0.25534, 0.21944, 0.12546),
    'J5s': (0.50090, 0.33134, 0.29556, 0.26036, 0.17179),
    'J5o': (0.47196, 0.29331, 0.25682, 0.22172, 0.12938),
    'J4s': (0.49155, 0.32811, 0.29155, 0.25624, 0.16669),
    'J4o': (0.46052, 0.29040, 0.25237, 0.21583, 0.12411),
    'J3s': (0.48271, 0.32574, 0.28887, 0.25256, 0.16202),
    'J3o': (0.45188, 0.28582, 0.24917, 0.21201, 0.11924),
    'J2s': (0.47401, 0.32039, 0.28416, 0.24823, 0.15800),
    'J2o': (0.44309, 0.28173, 0.24449, 0.20809, 0.11567),
    'TT': (0.74928, 0.57455, 0.46001, 0.36476, 0.18904),
    'T9s': (0.54048, 0.36871, 0.31956, 0.29899, 0.21624),
    'T9o': (0.51631, 0.33398, 0.28336, 0.26213, 0.17714),
    'T8s': (0.52296, 0.35613, 0.31127, 0.29202, 0.20935),
    'T8o': (0.49634, 0.32142, 0.27362, 0.25416, 0.16894),
    'T7s': (0.50574, 0.34108, 0.30185, 0.28387, 0.19778),
    'T7o': (0.47872, 0.30616, 0.26544, 0.24640, 0.15783),
    'T6s': (0.48952, 0.32979, 0.29304, 0.27215, 0.18416),
    'T6o': (0.46034, 0.29360, 0.25482, 0.23314, 0.14330),
    'T5s': (0.47249, 0.31940, 0.28136, 0.25997, 0.17225),
    'T5o': (0.44274, 0.28261, 0.24261, 0.21993, 0.12877),
    'T4s': (0.46583, 0.32057, 0.28107, 0.26008, 0.17064),
    'T4o': (0.43513, 0.28289, 0.24192, 0.21997, 0.12798),
    'T3s': (0.45642, 0.31413, 0.27635, 0.25491, 0.16574),
    'T3o': (0.42553, 0.27659, 0.23724, 0.21582, 0.12416),
    'T2s': (0.44652, 0.31102, 0.27231, 0.25003, 0.16238),
    'T2o': (0.41603, 0.27347, 0.23376, 0.20969, 0.11887),
    '99': (0.71938, 0.52181, 0.39973, 0.35733, 0.19134),
    '98s': (0.50825, 0.36086, 0.31199, 0.29968, 0.22079),
    '98o': (0.48199, 0.32537, 0.27503, 0.26203, 0.18141),
    '97s': (0.49087, 0.34584, 0.30566, 0.29427, 0.21000),
    '97o': (0.46382, 0.31025, 0.26992, 0.25936, 0.17175),
    '96s': (0.47517, 0.33572, 0.29944, 0.28730, 0.19850),
    '96o': (0.44592, 0.29862, 0.26066, 0.24812, 0.15713),
    '95s': (0.45702, 0.32246, 0.28580, 0.27276, 0.18359),
    '95o': (0.42758, 0.28702, 0.24797, 0.23527, 0.14390),
    '94s': (0.43825, 0.31123, 0.27187, 0.25743, 0.16691),
    '94o': (0.40762, 0.27316, 0.23280, 0.21887, 0.12481),
    '93s': (0.43305, 0.31014, 0.27095, 0.25928, 0.16794),
    '93o': (0.40084, 0.27162, 0.23229, 0.21780, 0.12415),
    '92s': (0.42348, 0.30629, 0.26811, 0.25248, 0.16236),
    '92o': (0.39040, 0.26788, 0.22823, 0.21293, 0.12011),
    '88': (0.69036, 0.49125, 0.38209, 0.35834, 0.19258),
    '87s': (0.47971, 0.35432, 0.31364, 0.30912, 0.22449),
    '87o': (0.45025, 0.31840, 0.27691, 0.27176, 0.18498),
    '86s': (0.46147, 0.34336, 0.30585, 0.29832, 0.21073),
    '86o': (0.43081, 0.30734, 0.27072, 0.26128, 0.17120),
    '85s': (0.44446, 0.33255, 0.29628, 0.28689, 0.19854),
    '85o': (0.41376, 0.29675, 0.25891, 0.24890, 0.15763),
    '84s': (0.42613, 0.31903, 0.28177, 0.27049, 0.18028),
    '84o': (0.39333, 0.28333, 0.24444, 0.23247, 0.13944),
    '83s': (0.40817, 0.30442, 0.26767, 0.25599, 0.16360),
    '83o': (0.37446, 0.26774, 0.22814, 0.21598, 0.12200),
    '82s': (0.40217, 0.30366, 0.26701, 0.25469, 0.16349),
    '82o': (0.36843, 0.26740, 0.22773, 0.21383, 0.12051),
    '77': (0.66057, 0.46450, 0.38176, 0.36024, 0.19704),
    '76s': (0.45300, 0.34839, 0.31922, 0.31217, 0.22614),
    '76o': (0.42253, 0.31435, 0.28371, 0.27596, 0.18839),
    '75s': (0.43684, 0.33872, 0.30894, 0.29858, 0.21242),
    '75o': (0.40608, 0.30433, 0.27315, 0.26234, 0.17456),
    '74s': (0.41808, 0.32601, 0.29478, 0.28501, 0.19671),
    '74o': (0.38532, 0.29165, 0.25810, 0.24639, 0.15631),
    '73s': (0.40166, 0.31369, 0.28092, 0.26903, 0.17996),
    '73o': (0.36668, 0.27789, 0.24338, 0.22999, 0.13882),
    '72s': (0.38296, 0.30090, 0.26668, 0.25544, 0.16352),
    '72o': (0.34807, 0.26296, 0.22753, 0.21533, 0.12080),
    '66': (0.63274, 0.44107, 0.38190, 0.35846, 0.19526),
    '65s': (0.43336, 0.34762, 0.32259, 0.31295, 0.22668),
    '65o': (0.39993, 0.31240, 0.28543, 0.27563, 0.18689),
    '64s': (0.41352, 0.33577, 0.30834, 0.29781, 0.21040),
    '64o': (0.37979, 0.30096, 0.27228, 0.26059, 0.17099),
    '63s': (0.39421, 0.32223, 0.29329, 0.28266, 0.19209),
    '63o': (0.36064, 0.28698, 0.25574, 0.24376, 0.15165),
    '62s': (0.37620, 0.30866, 0.27945, 0.26666, 0.17580),
    '62o': (0.34035, 0.27231, 0.24253, 0.22773, 0.13436),
    '55': (0.60295, 0.43080, 0.38019, 0.35712, 0.19515),
    '54s': (0.41343, 0.34492, 0.31989, 0.30728, 0.21763),
    '54o': (0.38059, 0.31123, 0.28392, 0.27100, 0.17932),
    '53s': (0.39766, 0.33263, 0.30723, 0.29445, 0.20297),
    '53o': (0.36242, 0.29782, 0.27059, 0.25613, 0.16270),
    '52s': (0.37743, 0.31780, 0.29075, 0.27820, 0.18499),
    '52o': (0.34185, 0.28335, 0.25459, 0.23952, 0.14457),
    '44': (0.56873, 0.42512, 0.37399, 0.35109, 0.18915),
    '43s': (0.38538, 0.33063, 0.30368, 0.29054, 0.19731),
    '43o': (0.35200, 0.29609, 0.26671, 0.25393, 0.15840),
    '42s': (0.36835, 0.31836, 0.28797, 0.27533, 0.18208),
    '42o': (0.33281, 0.28267, 0.25108, 0.23621, 0.14000),
    '33': (0.53563, 0.41861, 0.36844, 0.34594, 0.18409),
    '32s': (0.35909, 0.31370, 0.28426, 0.26919, 0.17756),
    '32o': (0.32391, 0.27720, 0.24694, 0.23120, 0.13641),
    '22': (0.50394, 0.41298, 0.36369, 0.34066, 0.18044),
}


def _class(a,b):
    return RANK[b//4] + RANK[a//4] + ('' if a//4==b//4 else 's' if a%4==b%4 else 'o')


def _playability(h):
    x,y = RANK.index(h[0]),RANK.index(h[1])
    v = PF_EQ[h][0]
    if x==y:
        return v+.062-.002*x
    v += .029*(h[-1]=='s') + .007*(x==12)
    v += max(0, 4-x+y)*.008 + .009*(y>=8)
    return v


TYPE = [_class(a,b) for a,b in PAIRS]
_ORDER = sorted(map(_playability,TYPE))
TOP = {h:1-(bisect_left(_ORDER,_playability(h))+bisect_right(_ORDER,_playability(h)))/2652
       for h in PF_EQ}
PR = [TOP[h] for h in TYPE]


def clip(x,low=0.,high=1.):
    return low if x<low else high if x>high else x


def sigmoid(x):
    return 1/(1+exp(-x))


# Each entry describes the decision *before* an action, including the
# price of the last raise measured relative to the pot after calling.
_STREET = {'preflop':0, 'flop':3, 'turn':4, 'river':5}


def _line(hand, current=False):
    events = []
    ip = hand['button']
    pot, money = 3, {'me':2-ip, 'them':1+ip}
    street, nr, lead, agg, faced = 0,0,'','',0.
    seq = hand['actions']
    if current:
        seq = seq+[(('preflop','','','flop','turn','river')[len(hand['board'])], 'me','?',0)]
    for name,who,act,bet in seq:
        n = _STREET[name]
        if n!=street:
            street, nr, lead, agg, faced = n,0,agg,'',0.
            money = {'me':0, 'them':0}
        other = 'them' if who=='me' else 'me'
        call = money[other]-money[who]
        pos = (who=='me')==ip
        size = (bet-money[other])/(pot+call) if act=='raise' else 0.
        if not n:
            if not nr:
                ctx = 'open' if pos else 'iso'
            elif nr==1:
                ctx = 'def' if not pos else 'vis'
            elif nr==2:
                ctx = 'v3' if pos else 'vlr'
            else:
                ctx = 'v4' if nr==3 else 'v5'
        elif nr:
            ctx = 'price' if nr==1 else 'raised' if nr==2 else 'again'
        elif lead==who:
            ctx = 'cbip' if pos else 'cboop'
        elif pos:
            ctx = 'stab'
        elif lead:
            ctx = 'lead'
        else:
            ctx = 'probe'
        events.append((n,who,ctx,act,bet,size,faced,money[other],pot,call))
        if act=='raise':
            agg = who
            nr += 1
            faced = size
        pot += bet-money[who]
        money[who] = bet
    return events


# Weighted frequencies. The priors carry more weight in rare lines.
_STATS = defaultdict(Counter)
_SIZES = defaultdict(list)
_TELL = defaultdict(list)
_SHOW = defaultdict(lambda: [0,0.,0.,0.])


def rate(key, action, base, n=18):
    c = _STATS[key]
    return (c[action]+n*base)/(c['n']+n)


def _observe(key, act):
    c = _STATS[key]
    c[act] += 1
    c['n'] += 1


def _sd(key, u):
    c = _SHOW[key]
    c[0] += 1
    c[1] += u
    c[2] += u<.48
    c[3] += u>.85


def _band(size):
    return bisect_left((.34,.425,.55,.72,.89,1.12,1.6,2.4), size)


def _open_width(bet):
    normal = rate('open','raise',.72,14)
    # Large opens often form a separate, much tighter range.
    if bet>=10:
        same = rate('open','large',.045,10)
        normal = min(normal,same*1.35+.015)
    else:
        sizes = _SIZES['open']
        if len(sizes)>=10:
            upper = sum(x>=bet for x in sizes)/len(sizes)
            normal *= .48 + .52*min(1,upper*1.6)
        elif bet>=8:
            normal *= .80
    return clip(normal,.02,.99)


def _three_width():
    return rate('def','raise',.135,26)


def _pf_allin(h, ctx, bet):
    if ctx in ('open','iso','def','vis'):
        opportunities = _STATS[ctx]['n']
        huge = _STATS[ctx]['huge']
        if huge>=2 and huge/(opportunities+1)>.05:
            width = (huge+.6)/(opportunities+7)
        else:
            width = (.035 if ctx in ('open','iso') else .029) + huge/(opportunities+40)
    else:
        # The frequency in this branch is conditional on earlier raises.
        if ctx=='v3':
            width = rate('v3','raise',.063,20)*rate('open','raise',.73,15)
            if bet>110:
                width *= .8
        else:
            width = .024 + max(0,_three_width()-.14)*.09
    p = PF_EQ[h]
    for i,(l,r) in enumerate(((1.,.15),(.15,.06),(.06,.026),(.026,.009))):
        if width>=r:
            t = clip((sqrt(width)-sqrt(r))/(sqrt(l)-sqrt(r)))
            return p[i]*t+p[i+1]*(1-t)
    return p[-1]


def _pre(hand, hero):
    h = TYPE[hero]
    x,y = RANK.index(h[0])+2, RANK.index(h[1])+2
    suit, pair = h[-1]=='s', x==y
    p, roll = TOP[h], _coin()
    his, mine = hand['their_bet'], hand['my_bet']
    odds = hand['to_call']/(hand['pot']+hand['to_call'])
    three = _three_width()
    fold = rate('def','fold',.34,18)
    if not hand['actions']:
        # Play a lot of pots in position. Cut off the bottom against
        # active re-raisers and steal relentlessly against tight blinds.
        width = clip(.894+.59*(fold-.33)-.75*(three-.14),.60,1)
        if three<.22:
            width += clip(.43*(rate((3,'price'),'fold',.39,35)-.42),0,.085)
        if fold>.43 and three<.18:
            width = 1.
        if p<width or suit and (three<.2 or x-y<=3):
            if three<.08 and fold<.21 and p<.13 and roll<.48:
                return 8
            if roll<(.32 if p<.12 else .105 if p<.45 else .063) and three<.22:
                return 6
            return 5 if roll<(.735 if p<.34 else .41) else 4
        if rate('iso','raise',.42,8)<.4 and p<.986:
            return 'call'
        return 'fold'
    if his==2:
        # Isolate a weak limp with a reasonably linear range.
        limp = rate('open','call',.14,15)
        limit = clip(.455+.23*limp+.6*(rate('vis','fold',.34,9)-.34),.28,.96)
        if p<limit or suit and x-y<=2 and roll<.6:
            return 10 if p<.12 else 8
        return 'call'

    ctx = _line(hand)[-1][2]
    if his>=78 or his>=48 and mine<=6:
        e = _pf_allin(h,ctx,his)
        if (pair and x>=13) or e>max(.555,odds+.08):
            return 200 if his<200 else 'call'
        if e>=odds+(.011 if his<135 else 0):
            return 'call'
        return 'fold'
    if mine==2 and not hand['button']:
        width = _open_width(his)
        fold3 = rate('v3','fold',.43,14)
        # 3-bet linear value, with blockers and playable bluffs added
        # when the opponent releases too many hands to a re-raise.
        cut = clip(.135+.17*(width-.7)-.009*max(0,his-6),.012,.185)
        if width<.25:
            cut *= .64
        value = p<cut or pair and x>=9 and width>.44
        light = (suit and (x==14 or x==13 or x-y<=3) or x==14 and y>=6 or p<.29)
        post_fold = rate((3,'price'),'fold',.39,30)
        mix = clip(.251+1.72*(fold3-.43)+.55*(width-.71)+.57*(post_fold-.43),.0,.95)
        bluff = ((light and roll<mix or p<.8 and roll<(fold3-.525)*1.8)
                 and his<=8 and width>.37 and rate('v3','raise',.08,14)<.18)
        if value or bluff:
            if his>=20:
                return 200 if pair and x>=12 or h.startswith('AK') else 'call'
            return round(his*(4 if his<=5 else 3.55)) + (2 if p<.04 and roll<.55 else 0)
        limit = {3:.99,4:.818,5:.694,6:.598,7:.518,8:.454,9:.393}.get(his,.35)
        limit += (width-.71)*(.57 if width>.4 else .8)
        if his>=10:
            limit = min(limit,width*.82+.02, max(.055,.38-(his-10)*.02))
        if (p<limit or pair and his<=15 or
                suit and his<=8 and width>.35 and (x-y<4 or x>=12)):
            return 'call'
        return 'fold'
    if mine==2:  # Limped on the button.
        return 'call' if his<=5 or suit and his<=8 else 'fold'
    if mine<=7 and hand['button']:
        # Facing a 3-bet, position and suitedness matter considerably.
        if his>=26:
            three = min(three,.058+rate('def','large3',.012,25))
        if pair and x>=13 or pair and x==12 and three>.075 or h[:2]=='AK' and three>.09:
            if his>=25:
                return 200 if his>=32 or three>.19 else round(2.19*his)
            return max(29,round(his*2.35))
        if three>.20 and (pair and x>=10 or h[:2]=='AQ' and (suit or three>.26)):
            return round(his*2.3)
        if (suit and x==14 and y<=5 and his<=21 and three>.12
                and rate('v4','fold',.45,7)>.41 and roll<.46):
            return round(his*2.25)
        limit = clip(.252+1.31*(three-.13)+1.55*(.36-odds)-.006*(his-18),.036,.91)
        if (p<limit or pair and (his<=20 or x>=10)
                or his<=21 and suit and (x>=13 or x-y<=2 and y>=5) and three>.078
                or his<=12 and suit or h[:2]=='AK' or pair and x>=12):
            return 'call'
        return 'fold'
    # Four-bet or limp re-raise. Don't pay off a narrow range too lightly.
    f4 = rate('v3','raise',.072,22)
    loose = f4>.122 or ctx=='vlr' and rate('vis','raise',.07,9)>.15
    if pair and x>=13 or pair and x==12 and (loose or f4>=.072) or h[:2]=='AK' and loose:
        return 200
    if pair and x>=11 or h[:2]=='AK' or loose and (p<.064 or pair and x>=9):
        return 'call'
    if (odds<.29 and (p<.086 or pair and (x>=8 or his-mine<13))
            or odds<.22 and (p<.18 or suit and x-y<=3 or pair)):
        return 'call'
    return 'fold'


def _prior(h, events):
    """Likelihood of preflop actions, before applying card removal."""
    p = TOP[h]
    pair = h[0]==h[1]
    strength = 1.
    for n,who,ctx,act,bet,sz,faced,other,_,_ in events:
        if n or who=='me':
            continue
        if ctx=='open':
            if act=='raise':
                w = _open_width(bet)
                v = sigmoid((w-p)/(.025+.14*w))
            else:
                w = rate('open','raise',.72,14)
                last = 1-rate('open','fold',.19,14)
                v = (.09+.91*sigmoid((p-w+.08)/.10))*sigmoid((last+.025-p)/.078)
        elif ctx=='iso':
            w = rate('iso','raise',.4,14)
            v = .05+.9*sigmoid((w-p)/.095)
            if act=='check':
                v = 1-v
        elif ctx in ('def','vis'):
            w = _three_width() if ctx=='def' else rate(ctx,'raise',.08,13)
            if act=='raise' and bet>=26:
                w = min(w,.048+rate('def','large3',.01,25))
            r = .94*sigmoid((w*.85-p)/(.012+.23*w))
            if act=='raise':
                v = r + .07*min(w/.14,1)*(.35+.65*(h[-1]=='s' or h[0]=='A'))*(1-p)
            else:
                last = 1-rate(ctx,'fold',.34,20)
                last -= clip(.043*(other-5),-.11,.28)
                v = (1-r)*sigmoid((last-p)/.107)
        elif ctx in ('v3','vlr'):
            if act=='raise':
                w = clip(rate(ctx,'raise',.078,20)*.69,.019,.24)
                v = .96*sigmoid((w-p)/(.008+.15*w)) + (.016 if h[0]=='A' else .004)
            else:
                w = clip(.31+.68*(.45-rate(ctx,'fold',.45,17))-.009*(other-18),.10,.81)
                v = sigmoid((w-p)/.072)*(.15+.85*sigmoid((p-.044)/.016))
                if pair:
                    v = max(v,.62 if p>.025 else .22)
        else:
            if act=='raise':
                v = sigmoid((.028-p)/.011) + .002
            else:
                v = sigmoid((.115-p)/.042)*(.19+.81*sigmoid((p-.024)/.014))
        strength *= .002+.998*v
    return strength


class _Street:
    def __init__(self, hero, board, rounds):
        blocked = set(board + PAIRS[hero])
        self.alive = [i for i,(a,b) in enumerate(PAIRS) if a not in blocked and b not in blocked]
        self.vals = scores = _scores(board)
        n = len(board)
        self.made = made = _percentiles(scores,n==5)
        self.draw = draw = [0.]*1326
        if n==5:
            self.raw = self.power = made
            self.eq = [(scores[hero]>x)+.5*(scores[hero]==x) for x in scores]
            self.high = [float(x>.89) for x in made]
        else:
            self.eq,self.raw,self.high = _runouts(hero,board,self.alive,rounds)
            self.power = [.83*x+.17*y for x,y in zip(self.raw,made)]
            for i in self.alive+[hero]:
                d = (self.high[i]-.033)/(.33 if n==3 else .186)
                draw[i] = clip(d)*clip((.87-made[i])/.28)
        self.strength = [0.]*1326

    def relative(self, weights):
        # Blend absolute strength with rank inside the surviving range.
        # Use a histogram to give all tied hands the same percentile.
        hist = [0.]*251
        power = self.power
        for i in self.alive:
            hist[int(power[i]*250)] += weights[i]
        inv = 1/max(1e-100,sum(hist))
        run = 0.
        for j,w in enumerate(hist):
            hist[j] = (run+.5*w)*inv
            run += w
        s = self.strength
        for i in self.alive:
            v = power[i]
            s[i] = .74*v + .26*hist[int(v*250)]


_cache = {}


def _state(hero, board, rounds=2):
    key = hero,board
    if key not in _cache:
        _cache[key] = _Street(hero,board,rounds)
    return _cache[key]


def _mean(key, prior, n):
    t,total,_,_ = _SHOW[key]
    return (total+n*prior)/(n+t)


def _air(key, prior, n):
    t,_,k,_ = _SHOW[key]
    return (k+n*prior)/(n+t)


def _bet_model(n, ctx):
    # Unknown opponent priors, then pool nearby situations when little
    # evidence is available for this particular street/line.
    base = {'cbip':.64, 'cboop':.54, 'lead':.16, 'probe':.37, 'stab':.5}[ctx]
    base += (.045 if n==3 else -.02 if n==5 else 0)
    freq = rate((n,ctx),'raise',rate(ctx,'raise',base,16),17)
    ip = ctx in ('cbip','stab')
    air = (.12 if ip else .063) + (.046 if n==3 else 0.) + .69*(freq-base)
    if ctx=='lead':
        air = .038 + .40*(freq-base)
    if freq>.63:
        air += .67*(freq-.63)
    if n==4 and ctx in ('cbip','cboop','probe','stab'):
        air += clip((freq-.43)*.34,0,.18)
    if ctx.startswith('cb'):
        air += .105 if n==3 else .025
    across = _air('bet',.19,22)
    sd = _air(('bet',n),across,13)
    air += .38*(sd-.19)
    air = clip(air,.012,.93)
    cut = (.603 if n==3 else .677 if n==4 else .744)
    cut += (.062 if ctx=='lead' else -.021 if ip else 0)-.46*(freq-base)
    cut = clip(cut,.35,.9)
    ceiling = clip(.92+.26*(freq-base),.69,.99)
    if ctx=='lead':
        ceiling = clip(freq*3,.11,.93)
    draw = .27 if ip else .22
    return cut,air,ceiling,draw


def _size_model(n, sz, raise_bet):
    """How much information is in this bet size? Uniform sizings get
    little weight. Compare relative sizes and actual showdown strength.
    """
    group = 'reraise' if raise_bet else 'bet'
    cutoff = _band(sz)
    vals = _SIZES[(group,n)]
    if len(vals)<10:
        vals = _SIZES[group]
    avg = (sum(vals)+6*.66)/(len(vals)+6)
    same = sum(abs(x-sz)<.072 for x in vals)
    other = (len(vals)-same+7)/(len(vals)+8)
    dev = (min(sz,1.35)-avg)*(.65+.58*other)
    # Once pot-sized bets become a routine part of a line, they
    # cannot all be value. Keep the weight on missed hands.
    if not raise_bet and .87<=sz<=1.17:
        dev -= clip((sum(.87<=x<=1.17 for x in vals)-.26*len(vals))/(len(vals)+20),0,.42)*.73
    # A rare overbet is usually a lot stronger than a routine bet.
    delta = clip(dev*3.2,-1.,1.45)
    sd = _mean(group,.845 if raise_bet else .681,15)
    mean = _mean((group,"size",cutoff),sd,5)
    street = _mean((group,n,cutoff),mean,4)
    signal = clip((street-sd)*6,-1.45,1.45)
    air = _air(group,.085 if raise_bet else .2,14)
    weak = _air((group,"size",cutoff),air,6)
    return delta,signal,clip((weak-air)*4,-.79,1.6)


def _local_tell(n, sz, pool):
    # A 5-chip bet in a 10-chip pot may be a rounded 46% or 54%.
    # Only distinguish sizes more finely when the pots allow it.
    items = _TELL[n]
    if len(items)<5:
        return 0.
    band = max(.037,.53/pool)
    near = score = total = global_sum = 0.
    for size,margin,y,wt in items:
        d = abs(size-sz)/(band+margin)
        k = wt/(1+d**4)
        near += k
        score += k*y
        total += wt
        global_sum += wt*y
    if near<.6:
        return 0.
    overall = (global_sum+3*.65)/(total+3)
    return clip(4.6*(score-overall*near)/(near+4),-1.,1.)


def _observe_bet(st, w, n, ctx, act, size, pool):
    cut,air,ceiling,draw = _bet_model(n,ctx)
    if act=='raise':
        size_tell, sd, bluff = _size_model(n,size,False)
        local = _local_tell(n,size,pool)
        if .87<=size<=1.17 and rate((n,ctx),'raise',.45,12)>.64:
            size_tell -= .32
        shift = clip(size_tell*.81+.84*sd+.95*local,-1.45,2.)
        big = size>1.17
        air *= clip(1-.38*size_tell-.23*sd+.71*bluff-.78*local,.16,2.55)
        if big:
            air *= .71
        cut = clip(cut+.088*shift+.055*big,.32,.94)
    else:
        shift = 0
    for i in st.alive:
        v = st.strength[i]
        value = ceiling*sigmoid((v-cut)*21)
        semi = draw*st.draw[i]*min(1,ceiling*1.6)
        bluff = air*(1-.63*clip((v-.25)*3))
        prob = value+(1-value)*min(.97,bluff+semi)
        if act=='check':
            likelihood = 1-prob
        else:
            # Small bets when large ones are also common frequently
            # indicate capped hands. Large bets weight the top more.
            if shift<0:
                prob *= 1-clip(-shift*.84,0,.94)*clip((v-.605)*3.5)
            elif shift>0:
                prob *= 1+shift*clip((v-.73)*4)
            likelihood = prob
        w[i] *= .003+.997*likelihood


def _response(n, ctx, price):
    """Distribution of folding, flatting and raising a bet. Use both
    observed tendencies and pot odds to predict responses to new sizes.
    """
    vs_raise = ctx!='price'
    prior = .43 if vs_raise else (.335 if n==3 else .397 if n==4 else .445)
    avg_fold = rate(ctx,'fold',.43 if vs_raise else .377,26)
    band = 0 if price<.47 else 1 if price<.87 else 2
    expected = prior + (avg_fold-(.43 if vs_raise else .377))*.88
    f = rate((n,ctx),'fold',expected,21)
    adjustment = (-.079,0,.072)[band]
    by_size = rate((ctx,band),'fold',avg_fold+adjustment,22)
    diff = clip(f-prior+.53*(by_size-avg_fold-adjustment),-.32,.38)
    raises = rate((n,ctx),'raise',rate(ctx,'raise',.111 if not vs_raise else .135,25),25)
    odds = price/(1+2*price)
    call_cut = odds+(.09 if n==3 else .133 if n==4 else .166)
    if vs_raise:
        call_cut += .143+(.045 if ctx=='again' else 0)
    call_cut += .85*diff+.10*clip(price-.82,0,1.4)
    call_cut = clip(call_cut,.055,.91)
    raise_cut = (.828 if n==3 else .881 if n==4 else .917)
    raise_cut += .049*vs_raise + .036*(min(price,1.5)-.55) - .56*(raises-.112)
    raise_cut = clip(raise_cut,.54,.988)
    bluff = (.006 if n==5 else .012)+.26*(raises-.11)
    if raises>.15:
        bluff += .43*(raises-.15)
    bluff += .27*(_air('reraise',.074,14)-.074)
    if vs_raise:
        bluff *= .51
    bluff = clip(bluff,.0015,.32)
    return call_cut,raise_cut,clip(.72+1.9*(raises-.11),.24,.96),bluff


def _observe_response(st, weights, n, ctx, act, size, price):
    c,r,m,b = _response(n,ctx,price)
    if act=='raise':
        dev,sd,bluff = _size_model(n,size,True)
        r += clip(.039*dev+.06*sd,-.08,.055)
        b *= clip(1+bluff-.42*dev,.18,2.6)
    slope = 14 if n==3 else 12
    for i in st.alive:
        s,d = st.strength[i],st.draw[i]
        p_raise = m*sigmoid((s-r)*34)
        p_raise += (1-p_raise)*min(.75,b+.096*d*(1 if ctx=='price' else .23))
        if act=='raise':
            w = p_raise
        else:
            stick = sigmoid((s-c+.099*d)*slope)
            w = (1-p_raise)*stick
        weights[i] *= .0007+.9993*w


def _posterior(hero, board, events):
    # Allocate extra simulations to re-raised pots.
    rounds = 4 if any(e[0]==0 and e[4]>=12 for e in events) else 2
    pf = {h:_prior(h,events) for h in PF_EQ}
    weights = [pf[h] for h in TYPE]
    for n,who,ctx,act,bet,size,price,_,pot,cost in events:
        if not n or who!='them':
            continue
        st = _state(hero,board[:n],rounds)
        st.relative(weights)
        if ctx in ('price','raised','again'):
            _observe_response(st,weights,n,ctx,act,size,price)
        else:
            _observe_bet(st,weights,n,ctx,act,size,pot+cost)
    st = _state(hero,board,rounds)
    st.relative(weights)
    norm = 1/sum(weights[i] for i in st.alive)
    probs = [(i,weights[i]*norm) for i in st.alive]
    # Repeated barrels are correlated decisions. Multiplying street
    # likelihoods can prune virtually all bluffs by the river. Reserve
    # a separate component for missed hands against habitual big bettors.
    if len(board)==5 and events[-1][2]=='price':
        ctx, size = events[-2][2],events[-2][5]
        if size>.56:
            big = rate('initiative','big',.09,45)
            routine = clip((big-.105)*5.5)
            pressure = rate((5,ctx),'raise',rate('late','raise',.42,22),14)
            weak = _air(('bet','size',_band(size)),.18,13)
            mix = (.021+routine*.285)*clip((pressure-.284)*3.9)
            mix *= clip(1+2.6*(weak-.18),.45,1.3)*clip((size-.54)*3)
            if size>1.3:
                mix *= .42
            if mix>.004:
                missed = [pf[TYPE[i]]*(1-st.raw[i])**2 for i in st.alive]
                scale = mix/max(1e-10,sum(missed))
                probs = [(i,(1-mix)*p+v*scale) for (i,p),v in zip(probs,missed)]
    return st,probs


def _decision_groups(st, probabilities):
    # Compress similar responses, retaining the total equity in each group.
    groups = {}
    for i,prob in probabilities:
        key = (round(st.strength[i]*60), round(st.draw[i]*3))
        if key in groups:
            g = groups[key]
            g[0] += prob
            g[1] += prob*st.eq[i]
        else:
            groups[key] = [prob,prob*st.eq[i]]
    return [(v/60,d/3,w,e) for (v,d),(w,e) in groups.items()]


def _predict(groups,n,against,frac,allin):
    c,r,m,b = _response(n,against,frac)
    slope = 14 if n==3 else 12
    if frac>1:
        c += .048*min(1.7,frac-1)
        slope += 3
    if allin:
        c += .036*(frac>.49)
        if rate(against,'fold',.4,17)<.17:
            c *= .59
    folds = calls = call_eq = raise_eq = 0.
    for s,d,p,q in groups:
        play = sigmoid((s-c+.099*d)*slope)
        if allin:
            raise_prob = 0.
        else:
            raise_prob = m*sigmoid((s-r)*34)
            raise_prob += (1-raise_prob)*min(.75,b+.096*d*(1 if against=='price' else .23))
        call_prob = (1-raise_prob)*play
        folds += p*(1-raise_prob)*(1-play)
        calls += p*call_prob
        call_eq += q*call_prob
        raise_eq += q*raise_prob
    return folds,calls,call_eq,raise_eq


def _target(hand, frac):
    top = hand['max_raise']
    target = round(hand['their_bet']+frac*(hand['pot']+hand['to_call']))
    if target>=top-.14*hand['their_stack']:
        return top
    return max(hand['min_raise'],target)


def _post(hand, hero, board):
    deadline = perf_counter()+.59
    events = _line(hand,True)
    st,probs = _posterior(hero,board,events)
    n = len(board)
    ip = hand['button']
    cost = hand['to_call']
    pool = hand['pot']+cost
    odds = cost/pool
    spr = hand['their_stack']/pool
    ctx, price = events[-1][2],events[-1][6]
    rr = ctx in ('raised','again')
    vs = 'price' if not cost else 'again' if rr else 'raised'
    eq = sum(p*st.eq[i] for i,p in probs)
    now = sum(p*((st.vals[hero]>st.vals[i])+.5*(st.vals[hero]==st.vals[i])) for i,p in probs)
    draw = st.draw[hero]
    strong = st.high[hero]
    roll = _coin()
    river = n==5
    flop = n==3
    response = 'call'
    active = False
    if cost:
        last = events[-2][2]
        active = rate((n,last),'raise',.47,13)>.579
        if n>3 and last=='probe':
            active = rate((n,last),'raise',.407,15)>.485
        # How much of our all-in equity can we actually realize? Strong
        # draws benefit from implied odds while weak pairs suffer from
        # another round of betting, particularly out of position.
        risk = (.065 if flop else .039 if not river else 0.)
        risk += (.032 if flop else .018 if not river else 0)*(not ip)
        risk += (.022 if rr and not river else 0.)
        risk -= (.072 if flop else .082)*draw
        risk -= .017*clip((strong-.23)*3)
        risk *= min(1.,spr*1.35)
        buffer = .009+.017*rr+.017*clip(price-.55,0,1.3)
        if active and not rr:
            buffer -= .026 if not river else .032
        if price<.25:
            buffer -= .016
        if flop and not hand['their_stack'] and abs(eq-odds-buffer)<.054:
            eq = _allin_flop(board,hero,probs,eq,deadline)
        if eq<odds+risk+buffer:
            response = 'fold'
        if river and st.vals[hero]>=max(st.vals[i] for i in st.alive):
            response = 'call'
        if hand['max_raise'] is None:
            return response
        if (rr and eq<.72) or (eq<.155 and price>.57):
            return response
    elif ctx=='lead':
        # Leave room for continuation bets when defending the blind.
        cb = rate('cbip','raise',.61,18)
        if roll<clip(.76+.77*(cb-.46)-.33*(not flop)-.28*(river and eq>.75),.19,.96):
            return 'call'
    live = min(1,spr)
    against = rate(vs,'fold',.38 if not cost else .43,20)
    if cost:
        if eq<.61 and draw<=.36 and price>.4 and against<.50 and roll>(.38 if active else .14):
            return response

    groups = _decision_groups(st,probs)
    # Compare expected payoffs relative to calling, in units of the pot
    # after calling. A winning check on the river is worth exactly one.
    best = eq if response=='call' else odds
    if not cost and not river:
        best *= 1-(.058 if ip else .136)*live*clip(1.1-eq)
    if not cost and river and not ip:
        best -= .031*clip((.76-eq)*3)
    if cost:
        sizes = [.49,.76,1.05]
        if active and price>=.68 and not rr and against>.51:
            sizes.append(.39)
        if eq>.78:
            sizes.append(1.45)
    else:
        sizes = [.35,.51,.73,1.]
        if eq>.72 or river and eq<.24:
            sizes.append(1.37)
    if eq>.87:
        sizes.append(1.87)
    if river and eq>.96 and against<.22:
        sizes.append(spr)
    if eq>.945 or eq>.86 and spr<2.75:
        sizes.append(min(spr,3.8))
    if spr<1.6:
        sizes.append(spr)
    candidates = {_target(hand,x) for x in sizes}
    best_action = response
    bluff_ok = _coin()
    for target in sorted(candidates):
        jam = target==hand['max_raise']
        frac = (target-hand['their_bet'])/pool
        fold,call,ce,re = _predict(groups,n,vs,frac,jam)
        raised = max(0.,1.-fold-call)
        cont = (ce+re)/max(.00001,1-fold)
        value = cont>(.535 if not river else .516) and eq>(.57 if not cost else .633)
        # Keep additional chips out of the middle with fragile bluff
        # catchers and underrepresented sets in the opponent's range.
        if value:
            if cost and (eq<(.659 if flop else .697 if not river else .723)
                         or rr and eq<.795):
                continue
            if flop and frac>1.52 and against>.27 and spr>2.2:
                continue
            if (frac>1.61 and cont<.741) or (frac>1.1 and cont<.603):
                continue
        else:
            if cost:
                if rr or frac>1.02 or spr<1 and eq<.38:
                    continue
                mix = (.074 if river else .098)+.48*draw
                mix += .34*(price<.34)+1.65*(against-.43)+(.16 if flop else .08)*active
                if bluff_ok>mix or now>.68:
                    continue
            else:
                if frac>1.1 or river and eq>.50:
                    continue
                if river:
                    mix = .40+.55*(ip or ctx=='probe')+2*(against-.40)
                else:
                    mix = .33+.36*(ctx in ('cbip','stab','cboop'))+.47*draw
                    mix += 1.65*(against-.375)-.18*(not flop)
                if bluff_ok>mix and fold<.57:
                    continue
                if not river and eq>.49 and draw<.32 and frac>.55:
                    continue

        ev = fold+ce*(1+2*frac)-call*frac
        if cost and not value and not rr and active and against>.46:
            # Remain willing to re-raise aggressive c-bets that get
            # abandoned too often. Use a pooled prior for small samples.
            empirical = rate('raised','fold',.45,21)
            if empirical>fold:
                ev += min(.125,(empirical-fold)*.49)*(1+frac)
        # Anticipate facing a raise. We can release air and continue
        # strong hands, paying a premium with marginal hands.
        if raised>1e-6:
            er = re/raised
            extra = min(spr-frac,(.76 if not river else .89)*(1+2*frac))
            vs_raise = (1+2*(frac+extra))*er-frac-extra
            ev += raised*max(-frac,vs_raise)
        if not jam and not river:
            # Expected cost of future betting into a much stronger
            # continuing range. Position and nut draws mitigate it.
            behind = min(1,(spr-frac)/(1+2*frac))
            ev -= (1+2*frac)*call*behind*(.031 if ip else .059)*clip(1.-draw-.6*cont)
        if value:
            # Discount uncertain calls to overbets and favor building
            # a pot with strong vulnerable hands before the river.
            ev -= (1-fold)*max(0,frac-1)*(.063+.15*(1-cont))
            if not river:
                ev += (.049 if eq>.73 else .029)*min(1,frac)*min(1.,spr)
            ev -= (.022 if cost else .01)*min(1.,frac)
        else:
            # Hedge fold prediction error. Demand more of a semi-bluff
            # when the opponent can check-raise or is very sticky.
            ev -= (.034+.06*bool(cost)+.028*(not ip))*min(1,frac+.3)
            ev -= .062*max(0,frac-.57)
            if against<.30:
                ev -= (.30-against)*.4
            if not cost and not river:
                ev += .033*draw+.014*(ctx=='cbip')
                if flop and ctx in ('cboop','cbip') and against>.36:
                    ev += (.057 if ctx=='cboop' else .023)*min(1,spr)*clip((1.13-frac)*2.1)
            if not cost and river and eq<.28 and against>.48:
                ev += .032
        # Always give a worse hand a chance to pay off the nuts.
        if ev>best or (river and eq>.999999 and best_action=='call'):
            best = ev
            best_action = target
    if isinstance(best_action,int):
        if best_action<hand['max_raise']:
            # Slight variation away from stack-committing bets.
            amount = best_action-hand['their_bet']
            if amount>=9:
                best_action = _target(hand,amount*(.928+.144*_coin())/pool)
        return best_action
    return response


def act(hand):
    hero = INDEX[tuple(sorted(NUM[c] for c in hand['cards']))]
    if not hand['board']:
        return _pre(hand,hero)
    board = tuple(NUM[c] for c in hand['board'])
    return _post(hand,hero,board)


def learn(hand):
    board = tuple(NUM[c] for c in hand['board'])
    hero = INDEX[tuple(sorted(NUM[c] for c in hand['cards']))]
    other = hand['their_cards']
    if other:
        vil = INDEX[tuple(sorted(NUM[c] for c in other))]
    events = _line(hand)
    for j,(n,who,ctx,act,bet,size,price,_,pot,cost) in enumerate(events):
        if who!='them':
            continue
        _observe(ctx,act)
        if not n:
            if act=='raise':
                _SIZES[ctx].append(bet)
                _STATS[ctx]['large'] += bet>=10
                _STATS[ctx]['large3'] += bet>=26
                _STATS[ctx]['huge'] += bet>=48
            continue
        _observe((n,ctx),act)
        facing = ctx in ('price','raised','again')
        if not facing:
            _observe('initiative','big' if size>.86 else 'small')
            if n>3:
                _observe('late',act)
        if facing:
            band = 0 if price<.47 else 1 if price<.87 else 2
            _observe((ctx,band),act)
        if act=='raise':
            key = 'reraise' if facing else 'bet'
            _SIZES[key].append(min(size,1.35))
            _SIZES[key,n].append(min(size,1.35))
            if other:
                st = _cache.get((hero, board[:n]))
                if st:
                    u = st.raw[vil]
                    if not facing:
                        _TELL[n].append((size,.53/(pot+cost),u,1.))
                    _sd(key,u)
                    _sd((key,n),u)
                    _sd((key,"size",_band(size)),u)
                    _sd((key,n,_band(size)),u)
            elif not facing and j+2<len(events) and events[j+1][3]=='raise':
                # A fold to our raise is weak evidence of a light bet.
                reply = events[j+2][3]
                u = .365 if reply=='fold' else .74 if reply=='call' else .86
                _TELL[n].append((size,.53/(pot+cost),u,.52))
    _cache.clear()

