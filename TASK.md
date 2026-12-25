# Task: write a poker bot

Write a bot that plays heads-up no-limit Texas Hold'em. It plays one match against a bot written by another AI model, and the bot with more chips at the end wins. Make it as strong as you can.

Put the finished bot into one file, `bot.py`, in this folder. You get one attempt: the `bot.py` that is there when you finish plays the match. Nobody will answer questions while you work.

## The match

- 1,000 deals, each played twice. The second time, the two bots swap cards and seats. That makes 2,000 hands.
- The two halves run in separate processes. Within one half, your bot stays in memory for all 1,000 hands, so it may learn about its opponent.
- Every hand starts fresh with 200 chips for each bot. The blinds are 1 and 2. The button changes after every hand.
- The button posts the small blind. It acts first before the flop, and last on every later street.
- The score is the total number of chips won over all hands.

## The bot

`bot.py` must have a function `act(hand)`. It is called whenever it is your turn, and returns one of these:

- `"fold"`
- `"call"`, which also means check when there is nothing to call
- a whole number, which means raise (or bet) **to** that number: the total you will then have bet on this street

`hand` is a dictionary:

| key | meaning |
|---|---|
| `cards` | your two cards, for example `["As", "Td"]` (ranks `23456789TJQKA`, suits `cdhs`) |
| `board` | the community cards so far: 0, 3, 4 or 5 |
| `button` | `True` if you have the button in this hand |
| `pot` | all chips in the middle, including the bets of this street |
| `to_call` | what you must pay to call, 0 if you can check |
| `my_stack`, `their_stack` | chips not yet bet |
| `my_bet`, `their_bet` | bets on this street so far, including blinds |
| `min_raise`, `max_raise` | the smallest and largest number you may raise to; both are `None` if raising is not possible. `max_raise` is all-in |
| `actions` | everything so far in this hand, oldest first: `[street, who, action, bet]`. `street` is `"preflop"`, `"flop"`, `"turn"` or `"river"`, `who` is `"me"` or `"them"`, `action` is `"fold"`, `"check"`, `"call"` or `"raise"`, `bet` is that player's bet on this street after the action. Blinds are not listed |

A raise below `min_raise` or above `max_raise` is moved to the nearest allowed number. A raise when raising is not possible counts as a call. A fold when you could check counts as a check.

You may also add a function `learn(hand)`. It is called after every hand with `cards`, `board`, `button`, `pot`, `actions`, `their_cards` (`None` if somebody folded) and `won` (your chips won or lost in this hand).

## Limits

- 1 second of wall time for every call of `act` and `learn`. If `act` is too slow, crashes or returns something else, your bot checks if that is free, and folds otherwise. If `learn` is too slow, or if there is no answer for 10 seconds, your bot is restarted and loses its memory.
- 20 seconds for loading the file. A bot that does not load at the start loses the match.
- Python 3.12 and its standard library only. One file, at most 1,000,000 bytes. It may contain data that you computed in advance.
- One thread, no other processes, no files and no network. Do not think while it is the opponent's turn.
- Both halves of the match may run at the same time. The two copies of your bot must not exchange anything in any way.
- We read both bots before the match. A bot that breaks these rules on purpose loses the match.

## Testing

This folder contains the real table. You may test as much as you want, and write opponents to practice against:

    python/python.exe table.py bot.py other_bot.py --deals 100

The folder `python` contains the Python that you should use for everything here: version 3.12 with only the standard library. The top of `table.py` explains the options `--seed` and `--out`.

Do not change `table.py`, `player.py` or `cards.py`: the match uses the originals. `bot.py` cannot import them, so copy what you need. Work only inside this folder, and do not search the web. You may use helper agents if your tools offer them; the same rules apply to them.
