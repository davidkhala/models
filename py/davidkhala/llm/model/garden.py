from abc import ABC, abstractmethod
from functools import cached_property
from typing import Sequence

from davidkhala.utils.protocol import ID


class GardenAlike(ABC):
    @abstractmethod
    def list_models(self) -> Sequence[ID]: ...

    @cached_property
    def models(self) -> list[str]:
        return [m.id for m in self.list_models()]


class TrialAvailable(ABC):
    @cached_property
    @abstractmethod
    def free_models(self) -> list[str]: ...
