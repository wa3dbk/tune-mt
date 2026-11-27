"""Training data: TSV files without quoting, several files with up-sampling, groups, flags."""

from __future__ import annotations

import csv
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ConfigError

csv.field_size_limit(1 << 30)
ROLES = ("src", "tgt", "group", "train_flag", "rejected")


@dataclass
class DataSource:
    """One training file. `columns` maps roles (src, tgt, group, train_flag, rejected) to a 0-based index or,
    with header=True, a column name. Missing roles fall back to the global column options."""
    path: str
    upsample: int = 1
    columns: dict = field(default_factory=dict)
    header: bool | None = None

    @classmethod
    def parse(cls, spec) -> "DataSource":
        """'file.tsv', 'file.tsv*4', or a dict {path, upsample, columns, header}."""
        if isinstance(spec, DataSource):
            return spec
        if isinstance(spec, dict):
            d = dict(spec)
            if "path" not in d:
                raise ConfigError(f"train entry without 'path': {spec}")
            return cls(path=str(d["path"]), upsample=int(d.get("upsample", 1)),
                       columns=dict(d.get("columns") or {}), header=d.get("header"))
        s = str(spec)
        if "*" in s:
            p, _, n = s.rpartition("*")
            if n.isdigit():
                return cls(path=p, upsample=int(n))
        return cls(path=s)

    def to_dict(self):
        return {"path": self.path, "upsample": self.upsample, "columns": self.columns, "header": self.header}


@dataclass
class Dataset:
    src: list
    tgt: list
    group: list | None        # None when no group column anywhere
    train_rows: list          # indices usable as targets
    rejected: list | None     # per row: str or None
    run_start: list           # per row: index of the first row of its contiguous group run
    n_files: int

    def __len__(self):
        return len(self.src)


def _resolve_col(col, header_row, path):
    if col is None:
        return None
    if header_row is not None:
        if isinstance(col, int) or (isinstance(col, str) and col.isdigit() and col not in header_row):
            return int(col)
        if col not in header_row:
            raise ConfigError(f"{path}: column {col!r} not in header {header_row}")
        return header_row.index(col)
    try:
        return int(col)
    except ValueError:
        raise ConfigError(f"{path}: column {col!r} is a name but the file has no header (use --header)")


def read_tsv(path, header=False):
    """Yield (line_number, fields). Tabs separate fields; quotes are ordinary characters."""
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for i, row in enumerate(r, 1):
            yield i, row


def load(sources, columns: dict, header: bool = False) -> Dataset:
    src, tgt, group, flags, rej = [], [], [], [], []
    any_group = any_rej = any_flag = False
    sources = [DataSource.parse(s) for s in sources]
    if not sources:
        raise ConfigError("no training data (--train)")
    for fi, ds in enumerate(sources):
        if not Path(ds.path).is_file():
            raise ConfigError(f"training file not found: {ds.path}")
        hdr = ds.header if ds.header is not None else header
        cols = {**columns, **ds.columns}
        rows = read_tsv(ds.path)
        header_row = None
        if hdr:
            _, header_row = next(rows, (0, None))
            if header_row is None:
                raise ConfigError(f"{ds.path}: empty file")
        idx = {r: _resolve_col(cols.get(r), header_row, ds.path) for r in ROLES}
        if idx["src"] is None or idx["tgt"] is None:
            raise ConfigError(f"{ds.path}: src and tgt columns are required")
        need = max(v for v in idx.values() if v is not None)
        f_src, f_tgt, f_grp, f_flag, f_rej = [], [], [], [], []
        for ln, row in rows:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) <= need:
                raise ConfigError(f"{ds.path}:{ln}: {len(row)} column(s), but column {need} is needed")
            f_src.append(row[idx["src"]])
            f_tgt.append(row[idx["tgt"]])
            f_grp.append(row[idx["group"]] if idx["group"] is not None else "")
            f_flag.append(row[idx["train_flag"]].strip() == "1" if idx["train_flag"] is not None else True)
            if idx["rejected"] is not None:
                v = row[idx["rejected"]]
                f_rej.append(v if v.strip() not in ("", "-") else None)
            else:
                f_rej.append(None)
        any_group |= idx["group"] is not None
        any_rej |= idx["rejected"] is not None
        any_flag |= idx["train_flag"] is not None
        for copy in range(max(1, ds.upsample)):
            src += f_src
            tgt += f_tgt
            group += [f"{fi}.{copy}:{g}" for g in f_grp]
            flags += f_flag
            rej += f_rej
    train_rows = [i for i, f in enumerate(flags) if f]
    if not train_rows:
        raise ConfigError("the train-flag column selects no rows (only rows with value 1 are targets)")
    run_start, start = [0] * len(group), 0
    for i in range(len(group)):
        if i > 0 and group[i] != group[i - 1]:
            start = i
        run_start[i] = start
    return Dataset(src=src, tgt=tgt, group=group if any_group else None, train_rows=train_rows,
                   rejected=rej if any_rej else None, run_start=run_start, n_files=len(sources))


def fingerprint(sources) -> str:
    """Cheap identity of the training data: sizes plus hashes of the first and last MB of each file."""
    h = hashlib.sha256()
    for ds in (DataSource.parse(s) for s in sources):
        st = os.stat(ds.path)
        h.update(f"{os.path.basename(ds.path)}|{st.st_size}|{ds.upsample}|{sorted(ds.columns.items())}".encode())
        with open(ds.path, "rb") as f:
            h.update(f.read(1 << 20))
            if st.st_size > (1 << 20):
                f.seek(max(0, st.st_size - (1 << 20)))
                h.update(f.read())
    return h.hexdigest()[:16]


def read_lines(path) -> list[str]:
    """Plain text, one segment per line; blank lines are kept (as empty strings)."""
    import sys
    f = sys.stdin if path == "-" else open(path, encoding="utf-8")
    try:
        return [l.rstrip("\n").rstrip("\r") for l in f]
    finally:
        if f is not sys.stdin:
            f.close()


def read_column(path, col, header=False) -> list[str]:
    rows = read_tsv(path)
    hdr = None
    if header:
        _, hdr = next(rows)
    c = _resolve_col(col, hdr, path)
    out = []
    for ln, row in rows:
        if len(row) <= c:
            if not row:
                out.append("")
                continue
            raise ConfigError(f"{path}:{ln}: no column {c}")
        out.append(row[c])
    return out
