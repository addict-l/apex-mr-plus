"""Write intermediate motion records and evaluate workcell transforms."""
from pathlib import Path
import json
import time
import numpy as np


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    deadline = time.monotonic() + 3.0
    while True:
        try:
            tmp.replace(path)
            return
        except PermissionError as error:
            # A Windows status reader can briefly deny replacement of the file.
            if getattr(error, "winerror", None) not in {5, 32, 33} or time.monotonic() >= deadline:
                raise
            time.sleep(0.03)


def transform(sim, handle, relative=-1):
    value = np.eye(4)
    value[:3] = np.asarray(sim.getObjectMatrix(handle, relative), dtype=float).reshape(3, 4)
    return value
