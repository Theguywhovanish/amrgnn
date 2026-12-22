"""Common I/O, immutable artifacts, MIC parsing, reproducible grouped splits."""
import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

class Blocked(RuntimeError):
    pass

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def read_table(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if str(path).endswith(".tsv") else ","))

def write_table(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)

def save_json(path, data, immutable=False):
    path = Path(path)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if immutable and path.exists() and path.read_text(encoding="utf-8") != text:
        raise Blocked(f"Immutable artifact differs: {path}; use a new output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")

def fasta(path):
    name, seq = None, []
    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq).upper()
                name, seq = line[1:].split()[0], []
            else:
                if name is None:
                    raise ValueError(f"Sequence before FASTA header: {path}")
                seq.append(line)
    if name is not None:
        yield name, "".join(seq).upper()

def genome_info(path):
    h, contigs, total, invalid = [], set(), 0, 0
    for name, seq in fasta(path):
        if name in contigs:
            raise ValueError(f"Duplicate contig {name}: {path}")
        contigs.add(name)
        if not seq:
            raise ValueError(f"Empty contig {name}: {path}")
        invalid += len(set(seq)-set("ACGTRYSWKMBDHVN"))
        total += len(seq)
        # Header/order independent, but not reverse-complement invariant.
        h.append(hashlib.sha256(seq.encode()).hexdigest())
    if not contigs or invalid:
        raise ValueError(f"Invalid FASTA: {path}, invalid bases={invalid}")
    return dict(sha256=digest(path), sequence_sha256=fingerprint(sorted(h)),
                contigs=len(contigs), bases=total)

MIC_RE = re.compile(r"^\s*(<=|>=|<|>|=)?\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*$")
def parse_mic(value):
    raw = str(value)
    normalized = raw.strip().replace("≤", "<=").replace("≥", ">=")
    match = MIC_RE.fullmatch(normalized)
    if not match:
        status="unsupported_combination_mic" if "/" in normalized and all(c in "0123456789./<>= " for c in normalized) else "invalid_or_missing"
        return dict(raw_mic=raw, operator="", bound="", log2_bound="", label_status=status)
    op, val = match.group(1) or "=", float(match.group(2))
    if val <= 0 or not math.isfinite(val):
        return dict(raw_mic=raw, operator=op, bound="", log2_bound="", label_status="invalid_or_missing")
    return dict(raw_mic=raw, operator=op, bound=val, log2_bound=math.log2(val), label_status="valid")

def command(argv, log, timeout=3600, stdout=None):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log.open("a", encoding="utf-8") as err:
        err.write(json.dumps({"argv": [str(a) for a in argv], "start": time.time()}) + "\n")
        err.flush()
        if stdout is not None:
            with open(stdout, "w", encoding="utf-8") as out:
                result = subprocess.run([str(a) for a in argv], stdout=out, stderr=err, timeout=timeout, check=False)
        else:
            result = subprocess.run([str(a) for a in argv], stdout=err, stderr=err, timeout=timeout, check=False)
        err.write(json.dumps({"returncode": result.returncode, "seconds": time.monotonic()-start}) + "\n")
    if result.returncode:
        raise Blocked(f"Command failed ({result.returncode}); see {log}")
    return time.monotonic() - start

def required(path):
    if not path or not Path(path).is_file() or Path(path).stat().st_size == 0:
        raise Blocked(f"Required nonempty file missing: {path}")
    return Path(path)


def verify_checksums(checksums, context):
    """Check upstream artifacts before consuming a completed stage."""
    if not checksums:
        raise Blocked(f"Missing {context} checksums; rerun the producing stage")
    for name, expected in checksums.items():
        if digest(required(name)) != expected:
            raise Blocked(f"{context} checksum mismatch: {name}; rerun the producing stage")
