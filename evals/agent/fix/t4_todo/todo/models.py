from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class Task:
    id: int
    title: str
    done: bool = False
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec='seconds'))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)
