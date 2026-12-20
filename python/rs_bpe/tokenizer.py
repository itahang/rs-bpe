import os
import pickle
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import BinaryIO

import regex as re
from tqdm import tqdm

from ._core import train_bpe

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def find_chunk_boundaries(
    file: BinaryIO, desired_num_chunks: int, split_special_token: bytes, mini_chunk_size=4096
) -> list[int]:

    file.seek(0, os.SEEK_END)
    file_size = file.tell()

    chunk_size = file_size // desired_num_chunks
    boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    boundaries[-1] = file_size
    overlap = len(split_special_token) - 1

    for bi in range(1, len(boundaries) - 1):
        position = boundaries[bi]
        file.seek(position)
        tail = b""
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if not mini_chunk:
                boundaries[bi] = file_size
                break
            # keep the previous tail so a token split across two reads is still found
            window = tail + mini_chunk
            found_at = window.find(split_special_token)
            if found_at != -1:
                boundaries[bi] = position - len(tail) + found_at
                break
            position += len(mini_chunk)
            tail = window[-overlap:] if overlap else b""

    return sorted(set(boundaries))


def _count_chunk(args) -> Counter:
    input_path, start, end, special_tokens = args
    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if special_tokens:
        split_pat = "|".join(re.escape(s) for s in sorted(special_tokens, key=len, reverse=True))
        documents = re.split(split_pat, text)
    else:
        documents = [text]

    counts: Counter = Counter()
    for doc in documents:
        for m in PAT.finditer(doc):
            counts[m.group()] += 1
    return counts


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    num_processes = os.cpu_count() or 1

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for sp in special_tokens:
        vocab[len(vocab)] = sp.encode("utf-8")

    if special_tokens:
        split_token = "<|endoftext|>" if "<|endoftext|>" in special_tokens else special_tokens[0]
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, num_processes * 16, split_token.encode("utf-8"))
    else:
        boundaries = [0, os.path.getsize(input_path)]

    t0 = time.time()
    jobs = [(input_path, s, e, special_tokens) for s, e in zip(boundaries, boundaries[1:])]
    total: Counter = Counter()
    if num_processes > 1 and len(jobs) > 1:
        with Pool(min(num_processes, len(jobs))) as pool:
            results = pool.imap_unordered(_count_chunk, jobs)
            for counts in tqdm(results, total=len(jobs), desc="Counting words", unit="chunk"):
                total.update(counts)
    else:
        for job in tqdm(jobs, desc="Counting words", unit="chunk"):
            total.update(_count_chunk(job))
    words = [(list(w.encode("utf-8")), c) for w, c in total.items()]
    print(f"[bpe] {len(words):,} unique words, {sum(total.values()):,} total (pretokenized in {time.time() - t0:.2f}s)")

    num_merges = max(vocab_size - len(vocab), 0)
    print(f"[bpe] training {num_merges:,} merges in Rust")
    t1 = time.time()
    _, rs_merges = train_bpe(words, num_merges)  # type: ignore
    print(f"[bpe] trained {len(rs_merges):,} merges in {time.time() - t1:.2f}s")

    merges: list[tuple[bytes, bytes]] = []
    for a, b in rs_merges:
        a, b = bytes(a), bytes(b)
        merges.append((a, b))
        vocab[len(vocab)] = a + b

    return vocab, merges

