# API

## textutil

`slugify(text)` lowercases `text`, replaces every run of non-alphanumeric characters with a single
hyphen and strips leading and trailing hyphens. An empty result raises `ValueError`.

`truncate(text, width, suffix="...")` returns `text` unchanged when it fits in `width` characters.
Otherwise it returns the first `width - len(suffix)` characters followed by `suffix`. `width` must be
at least `len(suffix)`, otherwise `ValueError` is raised.

`count_words(text)` returns the number of whitespace-separated words.

## mathutil

`clamp(value, low, high)` returns `low` if `value < low`, `high` if `value > high`, else `value`.
`low` must not exceed `high`.

`mean(values)` returns the arithmetic mean and raises `ValueError` for an empty sequence.

`is_prime(n)` returns `True` for primes; numbers below 2 are not prime.

## stack

`BoundedStack(capacity)` holds at most `capacity` items. `push` raises `OverflowError` when full and
`pop` raises `IndexError` when empty. `peek` returns the top item without removing it.
