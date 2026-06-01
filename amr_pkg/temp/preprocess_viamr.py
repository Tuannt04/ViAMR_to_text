#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import penman
from underthesea import word_tokenize


# Parsing helpers

def parse_amr_block(text: str) -> tuple[str | None, str | None]:
    """Split a ViAMR text block into (Vietnamese sentence, Penman graph string).

    Handles both `# ::snt` (with space) and `#::snt` (without space) prefixes.
    """
    lines = text.strip().split("\n")
    sent: str | None = None
    graph_lines: list[str] = []
    for line in lines:
        # Match '# ::snt ...' or '#::snt ...' (both appear in AMR corpora)
        if line.startswith("# ::snt "):
            sent = line[len("# ::snt "):].strip()
        elif line.startswith("#::snt "):
            sent = line[len("#::snt "):].strip()
        elif line.startswith("# ::snt") or line.startswith("#::snt"):
            # Prefix present but no trailing space (empty sentence edge case)
            sent = line.split("snt", 1)[1].strip()
        elif line.startswith("#"):
            continue
        else:
            graph_lines.append(line)
    graph_str = "\n".join(graph_lines).strip() or None
    return sent, graph_str


def extract_nodes_and_edges(
    g: penman.Graph,
) -> tuple[list[str], dict[str, list]]:
    """
    Convert a penman Graph into (node_list, edge_dict).

    Traversal: follows the penman triple order (DFS order matching the
    Penman string). For each non-:instance triple (src, role, tgt):
      - src variable → registered as a new node on first occurrence
      - tgt variable → registered as a new node on first occurrence
                        (or reuses existing index for re-entrant nodes)
      - tgt constant  → always added as a NEW leaf node

    Returns
    -------
    node_list : list[str]
        AMR concept / constant tokens, 0-indexed.
    edge_dict : {str(src_idx): [[role_str, dst_idx], ...]}
        Matches the JSON format expected by data.py.
    """
    variables = g.variables()
    concepts: dict[str, str] = {}
    for src, role, tgt in g.triples:
        if role == ":instance":
            concepts[src] = tgt

    nodes: list[str] = []
    var_to_idx: dict[str, int] = {}
    edges: dict[int, list] = defaultdict(list)

    for src, role, tgt in g.triples:
        if role == ":instance":
            continue
        if role == ":wiki":
            continue

        # Register source variable
        if src not in var_to_idx:
            var_to_idx[src] = len(nodes)
            nodes.append(concepts.get(src, src))
        src_idx = var_to_idx[src]

        if tgt in variables:
            # Edge to another AMR variable (re-entrant or first visit)
            if tgt not in var_to_idx:
                var_to_idx[tgt] = len(nodes)
                nodes.append(concepts.get(tgt, tgt))
            tgt_idx = var_to_idx[tgt]
        else:
            val = str(tgt)
            if val.startswith('"') and val.endswith('"'):
                val = val[1:-1]
            tgt_idx = len(nodes)
            nodes.append(val)

        edges[src_idx].append([role, tgt_idx])

    if g.top not in var_to_idx:
        var_to_idx[g.top] = len(nodes)
        nodes.append(concepts.get(g.top, g.top))

    edge_dict = {str(k): v for k, v in edges.items()}
    return nodes, edge_dict


def process_examples(texts: list[str]) -> tuple[list[tuple], int]:
    """
    Parse and extract all valid examples from a list of raw text blocks.

    Returns (records, n_skipped) where each record is
    (src_tokens: list[str], tgt_tokens: list[str], edge_dict: dict).
    """
    records: list[tuple] = []
    skipped = 0
    for text in texts:
        try:
            sent, graph_str = parse_amr_block(text)
            if not sent or not graph_str:
                skipped += 1
                continue
            g = penman.decode(graph_str)
            nodes, edge_dict = extract_nodes_and_edges(g)
            if not nodes:
                skipped += 1
                continue
            src_toks = [tok.lower() for tok in nodes]
            tgt_toks = word_tokenize(sent.lower().strip(), format="text").split()
            if not tgt_toks:
                skipped += 1
                continue
            records.append((src_toks, tgt_toks, edge_dict))
        except Exception:
            skipped += 1
    return records, skipped


SPECIALS = ["_PAD", "_GO", "_EOS", "_UNK"]


def build_vocab(
    token_iters: list[list[str]],
    max_size: int | None = None,
) -> list[str]:
    counter: Counter = Counter()
    for toks in token_iters:
        counter.update(toks)
    vocab = list(SPECIALS)
    for tok, _ in counter.most_common():
        if tok not in SPECIALS:
            vocab.append(tok)
        if max_size and len(vocab) >= max_size:
            break
    return vocab


def write_split(records: list[tuple], out_dir: Path, split: str) -> None:
    with open(out_dir / f"{split}.src", "w", encoding="utf-8") as fs, \
         open(out_dir / f"{split}.tgt", "w", encoding="utf-8") as ft, \
         open(out_dir / f"{split}.edge", "w", encoding="utf-8") as fe:
        for src_toks, tgt_toks, edge_dict in records:
            fs.write(" ".join(src_toks) + "\n")
            ft.write(" ".join(tgt_toks) + "\n")
            fe.write(json.dumps(edge_dict, ensure_ascii=False) + "\n")
    print(f"  {split:5s}: {len(records):6d} examples → {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_dir", default="../data/viamr",
                   help="Directory for output files (created if needed).")
    p.add_argument("--word_vocab_size", type=int, default=30000,
                   help="Maximum word vocabulary size (default 30000).")
    p.add_argument("--valid_ratio", type=float, default=0.05,
                   help="Fraction of training data used for validation (default 5%%).")
    p.add_argument("--min_valid", type=int, default=2000,
                   help="Minimum number of validation examples.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache_dir", default=None,
                   help="HuggingFace datasets cache directory.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading ViAMR-v1.0 from HuggingFace …")
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("Install 'datasets': pip install datasets")
    ds = load_dataset("MochiVN/ViAMR-v1.0", cache_dir=args.cache_dir)
    print(f"  train rows : {len(ds['train'])}")
    print(f"  test  rows : {len(ds['test'])}")

    # Each HF row is ONE LINE of text. Group consecutive non-empty lines
    # into blocks (each block = one AMR example).
    def group_into_blocks(split) -> list[str]:
        blocks: list[str] = []
        buf: list[str] = []
        for ex in split:
            line = ex["text"]
            if line.strip() == "":
                if buf:
                    blocks.append("\n".join(buf))
                    buf = []
            else:
                buf.append(line)
        if buf:
            blocks.append("\n".join(buf))
        return blocks

    print("  Grouping train lines into blocks …")
    train_blocks = group_into_blocks(ds["train"])
    print("  Grouping test lines into blocks …")
    test_blocks = group_into_blocks(ds["test"])
    print(f"  train blocks: {len(train_blocks)}")
    print(f"  test  blocks: {len(test_blocks)}")

    # Shuffle and split train → train + valid
    rng = random.Random(args.seed)
    train_texts: list[str] = train_blocks
    test_texts: list[str] = test_blocks
    rng.shuffle(train_texts)
    n_valid = max(args.min_valid, int(len(train_texts) * args.valid_ratio))
    valid_texts = train_texts[:n_valid]
    train_texts = train_texts[n_valid:]

    print(f"\n  → train {len(train_texts)}  valid {len(valid_texts)}  test {len(test_texts)}")

    print("\nExtracting train …")
    train_rec, sk = process_examples(train_texts)
    print(f"  ok {len(train_rec)}, skipped {sk}")

    print("Extracting valid …")
    valid_rec, sk = process_examples(valid_texts)
    print(f"  ok {len(valid_rec)}, skipped {sk}")

    print("Extracting test …")
    test_rec, sk = process_examples(test_texts)
    print(f"  ok {len(test_rec)}, skipped {sk}")

    # Build vocabularies from training data only
    print("\nBuilding vocabularies …")
    word_token_lists = [src for src, _, _ in train_rec] + \
                       [tgt for _, tgt, _ in train_rec]
    word_vocab = build_vocab(word_token_lists, max_size=args.word_vocab_size)

    edge_label_lists: list[list[str]] = []
    for _, _, edge_dict in train_rec:
        for edges in edge_dict.values():
            edge_label_lists.append([role for role, _ in edges])
    edge_vocab = build_vocab(edge_label_lists)   # no cap: edge set is small

    print(f"  word vocab : {len(word_vocab)} (cap {args.word_vocab_size})")
    print(f"  edge vocab : {len(edge_vocab)}")

    # Write vocab files
    (out / "vocab").write_text("\n".join(word_vocab) + "\n", encoding="utf-8")
    (out / "evocab").write_text("\n".join(edge_vocab) + "\n", encoding="utf-8")

    # Write data files
    print("\nWriting data splits …")
    write_split(train_rec, out, "train")
    write_split(valid_rec, out, "valid")
    write_split(test_rec, out, "test")

    print("\n✓ Done.")
    print(f"  Data  : {out}/{{train,valid,test}}.{{src,tgt,edge}}")
    print(f"  Vocabs: {out}/vocab  {out}/evocab")
    print()
    print("To train, run from amr_pkg/code/:")
    print(f"  python train.py \\")
    print(f"    --data_dir {out.resolve()} \\")
    print(f"    --word_vocab {out.resolve()}/vocab \\")
    print(f"    --edge_vocab {out.resolve()}/evocab \\")
    print(f"    --glove_path ''  \\")
    print(f"    --dim 512 --num_heads 2 --enc_layers 6 --dec_layers 6 \\")
    print(f"    --batch_size 64 --max_steps 150000 --warmup 6000")


if __name__ == "__main__":
    main()
