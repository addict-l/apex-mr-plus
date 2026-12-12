"""Map archived run references to the portable regression fixtures."""

from pathlib import Path


def recorded_path(root, record):
    path = Path(record)
    if path.parts[:1] == ("results",):
        return root.joinpath("tests", "fixtures", *path.parts[1:])
    return root / path
