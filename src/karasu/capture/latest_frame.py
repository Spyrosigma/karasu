from threading import Condition
from typing import Generic, TypeVar

T = TypeVar("T")


class Latest(Generic[T]):
    def __init__(self):
        self._condition = Condition()
        self._version = 0
        self._value: T | None = None

    def put(self, value: T | None) -> None:
        with self._condition:
            self._value = value
            self._version += 1
            self._condition.notify_all()

    def get(self) -> T | None:
        with self._condition:
            return self._value

    def after(self, version: int, timeout: float = 0.05) -> tuple[int, T | None]:
        with self._condition:
            if self._version == version:
                self._condition.wait_for(lambda: self._version != version, timeout)
            return self._version, self._value
