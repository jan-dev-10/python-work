from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
from typing import Iterable


DEFAULT_TRAINING_CORPUS = """
Hello friend! Welcome to the tiny Markov chatbot lab.
Hello again, how are you doing today? I am building a Python script that learns from text.
When you type a message, the model splits sentences into clean tokens and keeps punctuation separate.
A single word cannot teach a transition, so a bigger corpus makes every reply sound much smoother.
Sometimes a short prompt starts a calm story about coding late at night with warm tea.
Sometimes a curious prompt jumps toward rainy sidewalks, bright streetlamps, and quiet music.
If the model remembers pairs of words, it keeps grammar steadier than a one-word chain.
If a pair has never been seen before, it backs off to a single word so it never gets stuck.
You can teach it new lines while chatting, inspect the top word transitions, or save memory to JSON.
Good code stays readable, handles weird input safely, and lets you experiment without crashing.
Every small test teaches something useful about loops, dictionaries, probability weights, and text cleanup.
Hello world, hello neighbor, hello builder: type anything you want and see where the chain wanders!
"""


TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[,.;:!?]")
SENTENCE_ENDERS = {".", "!", "?"}
NO_SPACE_BEFORE = {",", ".", ";", ":", "!", "?"}


def tokenize(text: str) -> list[str]:
    """Split raw text into lowercase words and standalone punctuation tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def detokenize(tokens: list[str]) -> str:
    """Join tokens back into a readable sentence with clean spacing and casing."""
    if not tokens:
        return ""

    parts: list[str] = []
    capitalize_next = True

    for token in tokens:
        if token in NO_SPACE_BEFORE and parts:
            parts[-1] = parts[-1] + token
        else:
            display = token.capitalize() if capitalize_next else token
            if display == "i":
                display = "I"
            parts.append(display)
            capitalize_next = False

        if token in SENTENCE_ENDERS:
            capitalize_next = True

    result = " ".join(parts)
    if result[-1] not in SENTENCE_ENDERS:
        result += "."
    return result


@dataclass
class ChatbotConfig:
    order: int = 2
    max_words: int = 18
    min_words: int = 4
    temperature: float = 1.0
    seed: int | None = None
    memory_file: Path = field(default_factory=lambda: Path("markov_memory.json"))


class MarkovChatbot:
    """Multi-order Markov text generator with backoff, weighting, and persistence."""

    def __init__(self, config: ChatbotConfig | None = None) -> None:
        self.config = config or ChatbotConfig()
        if self.config.order < 1:
            raise ValueError("order must be at least 1")
        self.rng = random.Random(self.config.seed)
        self.transitions: dict[int, dict[tuple[str, ...], Counter[str]]] = {
            k: defaultdict(Counter) for k in range(1, self.config.order + 1)
        }
        self.starters: list[tuple[str, ...]] = []
        self.vocabulary: Counter[str] = Counter()
        self.documents_learned: int = 0

    def learn_from_text(self, text: str) -> int:
        """Train all n-gram orders up to config.order and return token count added."""
        tokens = tokenize(text)
        if len(tokens) < 2:
            return 0

        self.vocabulary.update(tokens)
        self.documents_learned += 1

        self._record_starters(tokens)

        for n in range(1, self.config.order + 1):
            table = self.transitions[n]
            if len(tokens) <= n:
                continue
            for idx in range(len(tokens) - n):
                context = tuple(tokens[idx : idx + n])
                follower = tokens[idx + n]
                table[context][follower] += 1

        return len(tokens)

    def learn_from_lines(self, lines: Iterable[str]) -> int:
        total = 0
        for line in lines:
            stripped = line.strip()
            if stripped:
                total += self.learn_from_text(stripped)
        return total

    def _record_starters(self, tokens: list[str]) -> None:
        n = self.config.order
        if len(tokens) >= n and tokens[0] not in NO_SPACE_BEFORE:
            self.starters.append(tuple(tokens[:n]))
        for idx, token in enumerate(tokens[:-n]):
            if token in SENTENCE_ENDERS and tokens[idx + 1] not in NO_SPACE_BEFORE:
                self.starters.append(tuple(tokens[idx + 1 : idx + 1 + n]))

    def _weighted_choice(self, counter: Counter[str]) -> str:
        items = list(counter.keys())
        raw_counts = [counter[item] for item in items]
        temp = max(self.config.temperature, 0.05)
        weights = [count ** (1.0 / temp) for count in raw_counts]
        return self.rng.choices(items, weights=weights, k=1)[0]

    def _pick_follower(self, history: list[str]) -> str | None:
        max_n = min(self.config.order, len(history))
        for n in range(max_n, 0, -1):
            context = tuple(history[-n:])
            candidates = self.transitions[n].get(context)
            if candidates:
                return self._weighted_choice(candidates)
        return None

    def _choose_seed_context(self, prompt: str) -> list[str]:
        prompt_tokens = [t for t in tokenize(prompt) if t not in NO_SPACE_BEFORE]
        n = self.config.order

        if len(prompt_tokens) >= n:
            for start in range(len(prompt_tokens) - n + 1):
                candidate = tuple(prompt_tokens[start : start + n])
                if candidate in self.transitions[n]:
                    return list(candidate)

        for token in prompt_tokens:
            if (token,) in self.transitions[1]:
                return [token]

        if self.starters:
            return list(self.rng.choice(self.starters))

        unigrams = list(self.transitions[1].keys())
        return list(self.rng.choice(unigrams))

    def write_reply(self, prompt: str = "", max_words: int | None = None) -> str:
        if not self.transitions[1]:
            return "Add at least two words to the training corpus first."

        limit = max_words if max_words is not None else self.config.max_words
        limit = max(limit, 2)

        generated = self._choose_seed_context(prompt)
        word_count = sum(1 for tok in generated if tok not in NO_SPACE_BEFORE)

        while word_count < limit:
            nxt = self._pick_follower(generated)
            if nxt is None:
                break
            generated.append(nxt)
            if nxt not in NO_SPACE_BEFORE:
                word_count += 1
            if nxt in SENTENCE_ENDERS and word_count >= self.config.min_words:
                break

        return detokenize(generated)

    def top_followers(self, phrase: str, limit: int = 5) -> list[tuple[str, int]]:
        tokens = tokenize(phrase)
        if not tokens:
            return []
        n = min(len(tokens), self.config.order)
        context = tuple(tokens[-n:])
        counter = self.transitions[n].get(context)
        if not counter:
            return []
        return counter.most_common(limit)

    def stats(self) -> dict[str, int]:
        return {
            "documents_learned": self.documents_learned,
            "unique_tokens": len(self.vocabulary),
            "total_tokens_seen": sum(self.vocabulary.values()),
            "unigram_contexts": len(self.transitions[1]),
            "max_order_contexts": len(self.transitions[self.config.order]),
            "starters": len(self.starters),
        }

    def save_memory(self, path: Path | None = None) -> Path:
        target = path or self.config.memory_file
        payload = {
            "order": self.config.order,
            "documents_learned": self.documents_learned,
            "vocabulary": dict(self.vocabulary),
            "starters": [list(s) for s in self.starters],
            "transitions": {
                str(n): {
                    json.dumps(list(ctx)): dict(counts)
                    for ctx, counts in table.items()
                }
                for n, table in self.transitions.items()
            },
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def load_memory(self, path: Path | None = None) -> None:
        target = path or self.config.memory_file
        payload = json.loads(target.read_text(encoding="utf-8"))
        loaded_order = int(payload["order"])
        self.config.order = loaded_order
        self.documents_learned = int(payload.get("documents_learned", 0))
        self.vocabulary = Counter(payload.get("vocabulary", {}))
        self.starters = [tuple(s) for s in payload.get("starters", [])]
        self.transitions = {
            n: defaultdict(Counter) for n in range(1, loaded_order + 1)
        }
        for n_str, raw_table in payload.get("transitions", {}).items():
            n = int(n_str)
            for ctx_json, counts in raw_table.items():
                ctx = tuple(json.loads(ctx_json))
                self.transitions[n][ctx] = Counter(counts)


def run_chat_loop(bot: MarkovChatbot) -> None:
    print("Markov Chatbot ready.")
    print("Commands: /teach <text>, /next <phrase>, /stats, /temp <num>, /save, /load, quit")
    while True:
        try:
            typed = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not typed:
            print("AI:", bot.write_reply(""))
            continue

        low = typed.lower()
        if low == "quit":
            break
        if low.startswith("/teach "):
            added = bot.learn_from_text(typed[7:])
            print(f"Learned {added} tokens.")
            continue
        if low.startswith("/next "):
            matches = bot.top_followers(typed[6:])
          print("Next tokens:", matches if matches else "No matches yet.")
continue
if low == "/stats":
print("Stats:", bot.stats())
continue
if low.startswith("/temp "):
try:
bot.config.temperature = float(typed[6:])
print(f"Temperature set to {bot.config.temperature}.")
except ValueError:
print("Usage: /temp 0.8")
continue
if low == "/save":
saved = bot.save_memory()
print(f"Saved memory to {saved}.")
continue
if low == "/load":
try:
bot.load_memory()
print("Loaded saved memory.")
except FileNotFoundError:
print("No saved memory file found yet.")
continue
print("AI:", bot.write_reply(typed))
if name == "main":
chatbot = MarkovChatbot(ChatbotConfig(order=2, max_words=18))
chatbot.learn_from_text(DEFAULT_TRAINING_CORPUS)
run_chat_loop(chatbot)
