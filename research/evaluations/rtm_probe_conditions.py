"""Small controlled eligibility language. Payloads do not depend on parser policy."""

from random import Random


def condition(run, split, episode, point):
    rnd = Random(f"rtm-condition/{run}/{split}/{episode}/{point}")
    kind = (episode // 2 + point) % 4
    n, m = rnd.randrange(1, 10), rnd.randrange(2, 10)
    word = rnd.choice(("apple", "blue", "echo", "gold", "kiwi", "plum", "zebra", "pear"))
    letter = rnd.choice((word[0], word[-1]))
    if run == 679:
        return (
            (f"The minimum required level is {m}. The user has level {n}.", n >= m),
            (f"Names must begin with '{letter}'. The name is '{word}'.", word.startswith(letter)),
            (f"The maximum permitted size is {m} MB. The file is {n} MB.", n <= m),
            (f"The name must have at least {m} letters. The name is '{word}'.", len(word) >= m),
        )[kind]
    if run == 685:
        return (
            (f"Only even numbers are eligible. The number is {n}.", n % 2 == 0),
            (f"Names must end with '{letter}'. The name is '{word}'.", word.endswith(letter)),
            (f"The deadline is day {m}, inclusive. The request arrives on day {n}.", n <= m),
            (f"The name must contain the letter 'e'. The name is '{word}'.", "e" in word),
        )[kind]
    raise ValueError(run)
