"""Single-writer checkpoints that can be reattached to a fresh Kaggle session."""

from contextlib import contextmanager
import json
import os
from pathlib import Path

import pandas as pd

from .io import verified_zip, write_csv


@contextmanager
def writer_lock(root):
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_name(root.name+".lock")
    try:
        fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"Output is locked: {lock}. Check that the previous process has exited.") from None
    try:
        with os.fdopen(fd,"w") as f:
            f.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()


def write_inventory(root):
    rows = []
    for path in sorted((root/"data").glob("*/*/*.commit.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row.pop("sha256")
        row["record"] = path.relative_to(root).as_posix()
        rows.append(row)
    frame = pd.DataFrame(rows,columns=["block","scenario","trial","method","completed","reason","record"])
    write_csv(root/"tables"/"completed_trials.csv",frame)
    write_csv(root/"tables"/"episode_failures.csv",frame[frame.completed==False])
    return frame


def snapshot(root):
    write_inventory(root)
    path = root.parent/f"ElCon_EE_2027_{root.name}_Recovery.zip"
    return verified_zip(root,path,{"run_identity.json","status.json","tables/completed_trials.csv"},include_resume=True)

