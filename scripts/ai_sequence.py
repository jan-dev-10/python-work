import random
from collections import defaultdict


def learn_from_text(text: str) -> dict[str, list[str]]:
  words = text.lower().split()
  next_words: dict[str, list[str]] = defaultdict(list)
  for word, follower in zip(words, words[1:]):
    next_words[word].append(follower)
  return next_words


def write_reply(
    memory: dict[str, list[str]], start_word: str, max_words: int = 12
) -> str:
  if not memory:
    return "Add at least two words to sample_text first."

  word = start_word.lower()
  if word not in memory:
    word = random.choice(list(memory.keys()))

  sentence = [word]
  for _ in range(max_words - 1):
    choices = memory.get(word)
    if not choices:
      break
    word = random.choice(choices)
    sentence.append(word)
  return " ".join(sentence).capitalize() + "."


sample_text = """
two words
"""

if __name__ == "__main__":
  memory = learn_from_text(sample_text)
  print("done")
  while True:
    typed = input("You: ").strip()
    if typed.lower() == "quit":
      break
    first_word = typed.split()[0] if typed else ""
    print("AI:", write_reply(memory, first_word))
