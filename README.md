# rs-bpe

A small BPE tokenizer trainer written in Rust. I only use Rust for the computationally heavy part (training), because doing that in pure Python is painfully slow.

## Installation

### Option 1: Prebuilt wheel (no Rust needed)

Download the wheel for your platform from the [latest release](https://github.com/itahang/rs-bpe/releases/latest), then install it:

```bash
uv add ./rs_bpe-0.1.0-cp39-abi3-win_amd64.whl
```

Or install straight from the release URL (pick the file that matches your OS):

```bash
uv add https://github.com/itahang/rs-bpe/releases/download/v0.1.0/rs_bpe-0.1.0-cp39-abi3-win_amd64.whl
```

Wheels are built by GitHub Actions for Windows, Linux, and macOS, and work on Python 3.9+.

### Option 2: Build from source

Requires the [Rust toolchain](https://rustup.rs) (plus MSVC build tools on Windows):

```bash
uv add git+https://github.com/itahang/rs-bpe
```

## Usage

```python
from rs_bpe.tokenizer import run_train_bpe

vocab, merges = run_train_bpe(
    input_path="data/corpus.txt",
    vocab_size=1000,
    special_tokens=["<|endoftext|>"],
)
```

### `run_train_bpe`

```python
def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
```

Trains a byte-level BPE tokenizer and returns the vocabulary and merge list.

**Arguments**

- `input_path`: path to the training dataset (text file).
- `vocab_size`: the final vocabulary size, including the 256 base bytes and the special tokens. The number of merges performed is `vocab_size - 256 - len(special_tokens)`.
- `special_tokens`: strings that are never merged. They are also used to split the corpus into separate documents before counting pairs.

**Returns**

- `vocab`: `dict[int, bytes]` mapping token ID to token bytes.
- `merges`: `list[tuple[bytes, bytes]]` of merges in the order they were created.
