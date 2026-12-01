"""A bounded stack."""


class BoundedStack:
    """A LIFO stack holding at most ``capacity`` items."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._items: list[object] = []

    def push(self, item: object) -> None:
        """Add ``item`` on top."""
        if len(self._items) >= self.capacity:
            raise OverflowError("stack is full")
        self._items.append(item)

    def pop(self) -> object:
        """Remove and return the top item."""
        if not self._items:
            raise IndexError("pop from empty stack")
        item = self._items[-1]
        del self._items[-1]
        return item

    def peek(self) -> object:
        """Return the top item without removing it."""
        if not self._items:
            raise IndexError("peek at empty stack")
        return self._items[-1]

    def __len__(self) -> int:
        return len(self._items)
