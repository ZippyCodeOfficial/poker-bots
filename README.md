# Opus 5.6 vs GPT-6.3 Astra: poker bots

The code from the video. Claude Opus 5.6 and GPT-6.3 Astra each wrote one bot for heads-up no-limit Texas Hold'em, and the bots played 2,000 hands against each other. Opus 5.6's bot won by 7,266 chips.

- `opus.py`, `astra.py`: the two bots, exactly as the models wrote them
- `table.py`, `player.py`, `cards.py`: the poker table. It plays every deal twice, the second time with swapped cards and seats
- `TASK.md`: the task both models got, word for word
- `hands.jsonl`: all 2,000 hands of the match. Each line is one hand. `won` is the number of chips the first seat won. Opus 5.6's bot has the first seat when `swapped` is false, GPT-6.3 Astra's bot when it is true. Add the first half and subtract the second, and you get 7,266.

You need Python 3.12, nothing else.

```
python table.py opus.py astra.py --deals 100
```

To let your own bot play, write a file with a function `act(hand)`, as described in `TASK.md`, and put it in the place of one of the two bots.
