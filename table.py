"""The poker table: heads-up no-limit Texas Hold'em between two bot files.

python table.py bot_a.py bot_b.py [--deals 1000] [--seed 1] [--out hands.jsonl]

Every deal is played twice. The second time, the bots swap cards and seats.
Without --seed, the cards depend on the two bot files, so nobody can pick them.
--out writes every hand to a file, with the reason for every problem.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cards import DECK, strength

PLAYER = Path(__file__).with_name("player.py")
STACK, SMALL_BLIND, BIG_BLIND = 200, 1, 2
LIMIT = 1.3  # the bots are told 1 second, the rest is for hiccups of the computer
HANGS = 10  # after this many seconds the bot is restarted
LOADS = 30  # the bots are told 20 seconds
MAX_SIZE = 1_000_000
STREETS = [("preflop", 0), ("flop", 3), ("turn", 4), ("river", 5)]


class Bot:
    """A bot file in its own process. It never sees the other bot, only what we send."""

    def __init__(self, file, folder):
        self.file, self.folder = Path(file).resolve(), folder
        self.slowest = 0
        self.start()

    def start(self):
        env = {name: os.environ[name] for name in ("SYSTEMROOT", "PATH") if name in os.environ}
        self.process = subprocess.Popen([sys.executable, "-I", "-S", str(PLAYER), str(self.file)], cwd=self.folder, env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        reply = self.read(LOADS)
        if "error" in reply:
            raise RuntimeError(f"{self.file.name} does not start: {reply['error']}")

    def read(self, limit):
        alarm = threading.Timer(limit, self.process.kill)
        alarm.start()
        line = self.process.stdout.readline()
        alarm.cancel()
        return json.loads(line) if line else {"error": "stopped or hanging, restarted", "seconds": limit}

    def ask(self, question, hand):
        """Returns (action, seconds, problem)."""
        try:
            self.process.stdin.write(json.dumps([question, hand]) + "\n")
            self.process.stdin.flush()
        except OSError:
            pass  # the process is gone, read() notices
        reply = self.read(HANGS)
        self.slowest = max(self.slowest, reply["seconds"])
        problem = reply.get("error")
        if not problem and reply["seconds"] > LIMIT:
            problem = "too slow"
        if problem and (problem.startswith("stopped") or question == "learn" and reply["seconds"] > LIMIT):
            self.stop()
            try:
                self.start()
            except RuntimeError:
                pass  # the next question tries again
        return reply.get("action"), reply["seconds"], problem

    def stop(self):
        self.process.kill()
        self.process.wait()


def play_hand(bots, deck, button):
    """Plays one hand. bots[0] gets the first two cards of the deck, bots[1] the next two."""
    holes, community = [deck[0:2], deck[2:4]], deck[4:9]
    paid, bets = [0, 0], [0, 0]  # paid = whole hand, bets = this street
    history, problems = [], []
    folded = None

    def pay(who, amount):
        paid[who] += amount
        bets[who] += amount

    def view(who, board):
        other = 1 - who
        can_raise = paid[other] < STACK
        highest = bets[who] + STACK - paid[who]
        return {
            "cards": holes[who], "board": board, "button": who == button,
            "pot": sum(paid), "to_call": bets[other] - bets[who],
            "my_stack": STACK - paid[who], "their_stack": STACK - paid[other],
            "my_bet": bets[who], "their_bet": bets[other],
            "min_raise": min(bets[other] + step, highest) if can_raise else None,
            "max_raise": highest if can_raise else None,
            "actions": [[street, "me" if actor == who else "them", action, amount] for street, actor, action, amount, _ in history],
        }

    pay(button, SMALL_BLIND)
    pay(1 - button, BIG_BLIND)
    for street, visible in STREETS:
        board = community[:visible]
        step = BIG_BLIND  # a raise must be at least as big as the last one
        if street != "preflop":
            bets[:] = [0, 0]
        who = button if street == "preflop" else 1 - button
        waiting = 0 if STACK in paid else 2  # how many bots still have to act
        while waiting:
            hand = view(who, board)
            action, seconds, problem = bots[who].ask("act", hand)
            if action == "check" and hand["to_call"]:
                problem = "check is not possible"
            if problem:
                problems.append([who, problem])
                action = "fold"
            if action == "check":
                action = "call"
            if action == "fold" and hand["to_call"] == 0:
                action = "call"  # nobody has to fold for free
            if isinstance(action, int) and not hand["max_raise"]:
                action = "call"

            if action == "fold":
                history.append((street, who, "fold", bets[who], seconds))
                folded = who
                break
            if action == "call":
                pay(who, hand["to_call"])
                history.append((street, who, "call" if hand["to_call"] else "check", bets[who], seconds))
                waiting -= 1
            else:
                target = max(hand["min_raise"], min(action, hand["max_raise"]))
                step = max(step, target - bets[1 - who])
                pay(who, target - bets[who])
                history.append((street, who, "raise", target, seconds))
                waiting = 1
            who = 1 - who
        if folded is not None:
            break

    if folded is not None:
        won = paid[folded] if folded == 1 else -paid[folded]
    else:
        board = community
        first, second = (strength(hole + community) for hole in holes)
        won = 0 if first == second else paid[1] if first > second else -paid[0]
    for who in (0, 1):
        end = view(who, board)
        end = {key: end[key] for key in ("cards", "board", "button", "pot", "actions")}
        end["their_cards"] = holes[1 - who] if folded is None else None
        end["won"] = won if who == 0 else -won
        _, _, problem = bots[who].ask("learn", end)
        if problem:
            problems.append([who, "learn: " + problem])
    return {"button": button, "cards": holes, "board": board, "pot": sum(paid), "won": won,
            "showdown": folded is None, "actions": history, "problems": problems}


def play_half(files, decks, swapped):
    """All deals once. If swapped, the second bot sits in the first bot's seat."""
    hands = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        bots = [Bot(file, folder) for file in (files[::-1] if swapped else files)]
        try:
            for number, deck in enumerate(decks):
                hands.append({"deal": number, "swapped": swapped, **play_hand(bots, deck, number % 2)})
        finally:
            for bot in bots:
                bot.stop()
    slowest = [bot.slowest for bot in bots]
    return hands, slowest[::-1] if swapped else slowest


def match(files, deals, seed):
    shuffle = random.Random(seed)
    decks = [shuffle.sample(DECK, 9) for _ in range(deals)]
    with ThreadPoolExecutor(2) as pool:  # separate processes: nobody may remember the cards from the first half
        halves = list(pool.map(lambda swapped: play_half(files, decks, swapped), (False, True)))
    hands = halves[0][0] + halves[1][0]
    return hands, [max(times) for times in zip(halves[0][1], halves[1][1])]


def summary(hands, deals):
    """Chips of the first bot, the 95 % range, and the problems of both bots."""
    per_deal, problems = [0] * deals, [0, 0]
    for hand in hands:
        per_deal[hand["deal"]] += -hand["won"] if hand["swapped"] else hand["won"]
        for who, _ in hand["problems"]:
            problems[1 - who if hand["swapped"] else who] += 1
    total = sum(per_deal)
    mean = total / deals
    spread = (sum((x - mean) ** 2 for x in per_deal) / max(deals - 1, 1)) ** 0.5
    return total, 1.96 * spread * deals ** 0.5, problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bots", nargs=2)
    parser.add_argument("--deals", type=int, default=1000)
    parser.add_argument("--seed")
    parser.add_argument("--out")
    options = parser.parse_args()

    for file in options.bots:
        if Path(file).stat().st_size > MAX_SIZE:
            parser.error(f"{file} is larger than {MAX_SIZE:,} bytes")
    if options.out:
        Path(options.out).parent.mkdir(parents=True, exist_ok=True)
        open(options.out, "w").close()  # better to fail now than after the match

    files = sorted(Path(file).read_bytes() for file in options.bots)  # sorted: the order of the bots does not change the cards
    seed = options.seed or hashlib.sha256(b"".join(files)).hexdigest()
    hands, slowest = match(options.bots, options.deals, seed)
    total, margin, problems = summary(hands, options.deals)
    if options.out:
        with open(options.out, "w") as file:
            file.writelines(json.dumps(hand) + "\n" for hand in hands)
    print(f"{options.deals} deals, {len(hands)} hands, seed {seed[:12]}")
    for i, name in enumerate(options.bots):
        print(f"{name:>24}: {total if i == 0 else -total:+6d} chips, {problems[i]} problems, slowest answer {slowest[i]:.2f} s")
    print(f"95 % range for {options.bots[0]}: {total - margin:+.0f} to {total + margin:+.0f} chips")
