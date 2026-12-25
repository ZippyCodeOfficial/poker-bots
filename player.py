"""Runs one poker bot in its own process. Reads one JSON line per question, answers with one JSON line."""
import json
import sys
import time
import types
from pathlib import Path

answers, sys.stdout, sys.__stdout__ = sys.stdout, sys.stderr, sys.stderr  # prints of the bot must not end up between the answers


def answer(**line):
    print(json.dumps(line), file=answers, flush=True)


def clean(action):
    if action in ("fold", "call", "check"):
        return action
    if isinstance(action, (int, float)) and not isinstance(action, bool):
        return int(action)
    raise ValueError(f"not an action: {action!r}")


def error_text(error):
    return f"{type(error).__name__}: {error}"[:200]


try:
    bot = sys.modules["bot"] = types.ModuleType("bot")
    bot.__file__ = sys.argv[1]
    exec(compile(Path(sys.argv[1]).read_bytes(), sys.argv[1], "exec"), bot.__dict__)  # always the file as it is now, no cache
    bot.act
except Exception as error:
    answer(error=error_text(error))
    sys.exit()
answer(ready=True)

for line in sys.stdin:
    question, hand = json.loads(line)
    reply = {}
    start = time.perf_counter()
    try:
        if question == "act":
            reply["action"] = clean(bot.act(hand))
        elif hasattr(bot, "learn"):
            bot.learn(hand)
    except Exception as error:
        reply["error"] = error_text(error)
    answer(seconds=round(time.perf_counter() - start, 4), **reply)
