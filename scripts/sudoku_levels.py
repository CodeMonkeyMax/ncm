"""The released Sudoku levels. Each level has its own checkpoint and puzzle file under
sudoku/<level>/; all three share the same solved grids and differ only in clues removed."""

from __future__ import annotations

from pathlib import Path

SUDOKU_TASKS = ("sudoku-easy", "sudoku-medium", "sudoku-hard")


def is_sudoku(task: str) -> bool:
    return task in SUDOKU_TASKS


def sudoku_path(task: str) -> Path:
    """Artifact sub-path of a Sudoku level, e.g. sudoku/hard."""
    if not is_sudoku(task):
        raise ValueError(f"not a Sudoku task: {task}")
    return Path("sudoku") / task.split("-", 1)[1]
