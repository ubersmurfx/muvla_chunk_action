"""The sweep grid: metric group x data config x vector kind x backend.

A **family** is one ``group__data__vector`` point — the four backends that share
it are what a per-episode probability plot overlays, so the family is also the
unit of work handed to a worker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from classifiers.common.views import DATA_CONFIGS, METRIC_GROUPS, VECTOR_KINDS

GROUPS = ("action", "vlm_memory", "cumulative", "all12")
DATA = ("remembercolor5", "takeitback", "shellgamepush", "all3")
VECTORS = VECTOR_KINDS
BACKENDS = ("mlp", "lstm", "xgboost", "catboost")
SEEDS = tuple(20260802 + offset for offset in range(10))

assert set(GROUPS) == set(METRIC_GROUPS), "GROUPS out of sync with METRIC_GROUPS"
assert set(DATA) == set(DATA_CONFIGS), "DATA out of sync with DATA_CONFIGS"

SEPARATOR = "__"


@dataclass(frozen=True)
class Family:
    group: str
    data: str
    vector: str

    @property
    def family_id(self) -> str:
        return SEPARATOR.join((self.group, self.data, self.vector))

    @property
    def tasks(self) -> tuple[str, ...]:
        return DATA_CONFIGS[self.data]

    def cells(self) -> tuple["Cell", ...]:
        return tuple(Cell(self.group, self.data, self.vector, backend) for backend in BACKENDS)


@dataclass(frozen=True)
class Cell:
    group: str
    data: str
    vector: str
    backend: str

    @property
    def cell_id(self) -> str:
        return SEPARATOR.join((self.group, self.data, self.vector, self.backend))

    @property
    def family(self) -> Family:
        return Family(self.group, self.data, self.vector)


def iter_families() -> Iterator[Family]:
    """Families ordered by data config first.

    Sharding takes ``families[k::n]``, so a data-major order hands every worker
    the same number of expensive ``all3`` families as cheap single-task ones.
    """
    for data in DATA:
        for group in GROUPS:
            for vector in VECTORS:
                yield Family(group, data, vector)


def iter_cells() -> Iterator[Cell]:
    for family in iter_families():
        yield from family.cells()


def parse_cell_id(cell_id: str) -> Cell:
    parts = cell_id.split(SEPARATOR)
    if len(parts) != 4:
        raise ValueError(f"malformed cell id {cell_id!r}; expected group__data__vector__backend")
    group, data, vector, backend = parts
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r} in {cell_id!r}")
    if data not in DATA:
        raise ValueError(f"unknown data config {data!r} in {cell_id!r}")
    if vector not in VECTORS:
        raise ValueError(f"unknown vector kind {vector!r} in {cell_id!r}")
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r} in {cell_id!r}")
    return Cell(group, data, vector, backend)


def parse_family_id(family_id: str) -> Family:
    parts = family_id.split(SEPARATOR)
    if len(parts) != 3:
        raise ValueError(f"malformed family id {family_id!r}; expected group__data__vector")
    return parse_cell_id(SEPARATOR.join([*parts, BACKENDS[0]])).family
