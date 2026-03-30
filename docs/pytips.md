# Python Tips & Best Practices

## Why Python?

Python is the most popular language for data science, machine learning, and scripting. Its simple syntax lets you focus on solving problems rather than fighting the language. This guide covers practical tips that separate beginners from experienced developers.

## Virtual Environments

Always use a virtual environment for each project. This isolates dependencies and prevents version conflicts.

```bash
python -m venv venv          # create
source venv/bin/activate     # activate (Linux/Mac)
venv\Scripts\activate        # activate (Windows)
pip install -r requirements.txt
```

Why it matters: without virtual environments, a package upgrade for one project can break another.

## List Comprehensions

List comprehensions are faster and more Pythonic than explicit for-loops for building lists.

```python
# Instead of this:
squares = []
for x in range(10):
    squares.append(x ** 2)

# Write this:
squares = [x ** 2 for x in range(10)]

# With a filter:
even_squares = [x ** 2 for x in range(10) if x % 2 == 0]
```

## f-strings for String Formatting

Since Python 3.6, f-strings are the preferred way to format strings. They're readable and fast.

```python
name = "Alice"
score = 95.678

print(f"Hello, {name}!")                # Hello, Alice!
print(f"Score: {score:.2f}")            # Score: 95.68
print(f"2 + 2 = {2 + 2}")              # 2 + 2 = 4
```

## Unpacking and the * Operator

Python lets you unpack iterables elegantly.

```python
first, *rest = [1, 2, 3, 4, 5]
# first = 1, rest = [2, 3, 4, 5]

a, b = b, a   # swap variables without a temp variable

# Merge dicts (Python 3.9+)
merged = {**dict1, **dict2}
```

## Context Managers (with statements)

Always use `with` when working with files, database connections, or locks. It guarantees cleanup even if an error occurs.

```python
# Bad — file may not be closed if an error occurs:
f = open("data.txt")
content = f.read()
f.close()

# Good — guaranteed to close:
with open("data.txt") as f:
    content = f.read()
```

## Generators for Memory Efficiency

Generators produce items one at a time instead of storing everything in memory. Essential for large datasets.

```python
# This loads ALL numbers into memory:
big_list = [x ** 2 for x in range(10_000_000)]

# This computes one number at a time:
big_gen = (x ** 2 for x in range(10_000_000))
```

## Dataclasses

Dataclasses reduce boilerplate for simple data containers.

```python
from dataclasses import dataclass

@dataclass
class Point:
    x: float
    y: float

    def distance_to_origin(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5

p = Point(3.0, 4.0)
print(p.distance_to_origin())  # 5.0
print(p)                        # Point(x=3.0, y=4.0)
```

## Error Handling

Be specific with exception types. Catching bare `Exception` hides bugs.

```python
# Too broad:
try:
    result = 10 / x
except Exception:
    print("Something went wrong")

# Better:
try:
    result = 10 / x
except ZeroDivisionError:
    print("Cannot divide by zero")
except TypeError:
    print("x must be a number")
```

## Performance Tips

- Use `collections.Counter` instead of manually counting with dicts
- Use `set` for membership tests (O(1) vs O(n) for lists)
- Use `enumerate()` instead of `range(len(...))`
- Use `zip()` to iterate multiple lists in parallel
- Profile before optimizing: use `cProfile` or `line_profiler`

## Type Hints

Type hints make code self-documenting and enable IDE auto-complete and static analysis.

```python
def greet(name: str, times: int = 1) -> str:
    return f"Hello, {name}! " * times

def process(items: list[int]) -> dict[str, int]:
    return {"sum": sum(items), "count": len(items)}
```

Use `mypy` to check types statically: `pip install mypy && mypy your_file.py`