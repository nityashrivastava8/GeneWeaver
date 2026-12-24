"""Genomic parser: FASTA ingestion, cleaning, encoding and chunking."""
from dataclasses import dataclass
from math import ceil
from typing import Iterator, List

import numpy as np
from Bio import SeqIO

# A=0, C=1, G=2, T=3, anything else (N, IUPAC codes) = 4
UNKNOWN = 4
_LUT = np.full(256, UNKNOWN, dtype=np.uint8)
for _code, _base in enumerate("ACGT"):
    _LUT[ord(_base)] = _code
    _LUT[ord(_base.lower())] = _code

PAM_LEN = 3  # NGG


@dataclass
class Chunk:
    chrom: str
    offset: int        # start position of this chunk in the chromosome
    data: np.ndarray   # uint8-encoded bases
    new_bp: int        # bases not already covered by the previous chunk


def encode_sequence(seq: str) -> np.ndarray:
    """Convert a DNA string to a uint8 array (A,C,G,T -> 0..3, other -> 4)."""
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def stream_fasta(path: str) -> Iterator[tuple]:
    """Yield (record_id, sequence_string), one record at a time."""
    for record in SeqIO.parse(path, "fasta"):
        yield record.id, str(record.seq)


def sequence_lengths(path: str) -> List[int]:
    return [len(r.seq) for r in SeqIO.parse(path, "fasta")]


def chunk_array(chrom: str, enc: np.ndarray, chunk_size: int, overlap: int) -> Iterator[Chunk]:
    """Split one encoded chromosome into overlapping chunks.

    overlap must be (pattern_length - 1) so a site spanning a chunk
    boundary is fully contained in exactly one chunk.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    stride = chunk_size - overlap
    n = len(enc)
    for off in range(0, n, stride):
        data = enc[off: off + chunk_size]
        if len(data) <= overlap:
            break
        yield Chunk(chrom, off, data, min(stride, n - off))
        if off + chunk_size >= n:
            break


def iter_chunks(path: str, chunk_size: int, overlap: int) -> Iterator[Chunk]:
    for chrom, seq in stream_fasta(path):
        yield from chunk_array(chrom, encode_sequence(seq), chunk_size, overlap)


def count_chunks(lengths: List[int], chunk_size: int, overlap: int) -> int:
    """Total chunk count, used for progress bars."""
    stride = chunk_size - overlap
    total = 0
    for n in lengths:
        if n > overlap:
            total += 1 + ceil(max(0, n - chunk_size) / stride)
    return total


_COMP = str.maketrans("ACGTN", "TGCAN")


def revcomp_str(s: str) -> str:
    """Reverse complement of a DNA string."""
    return s.translate(_COMP)[::-1]


def revcomp_codes(arr: np.ndarray) -> np.ndarray:
    """Reverse complement of a uint8-encoded sequence (A<->T, C<->G, N stays N)."""
    return np.where(arr < UNKNOWN, 3 - arr.astype(np.int16), UNKNOWN).astype(np.uint8)[::-1].copy()