import os
import json
import re
from collections import Counter

import penman

SPECIAL_TOKENS = ["_PAD", "_GO", "_EOS", "_UNK"]


def parse_amr_graph(amr_str):
    amr_str = re.sub(r'#[^\n]*\n?', '', amr_str).strip()
    if not amr_str:
        return None, None
    try:
        graph = penman.decode(amr_str)
    except Exception:
        return None, None

    instances = {t.source: t.target for t in graph.instances()}
    if not instances:
        return None, None

    visited = []
    def dfs(var):
        if var in visited:
            return
        visited.append(var)
        for edge in graph.edges(source=var):
            if edge.target in instances:
                dfs(edge.target)
    dfs(graph.top)
    for v in instances:
        if v not in visited:
            visited.append(v)

    var_to_idx = {v: i for i, v in enumerate(visited)}
    concepts = [instances[v] for v in visited]
    
    const_to_idx = {}
    for attr in graph.attributes():
        if attr.role == ':wiki':
            continue
        val = str(attr.target)
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1].lower()
        if val not in const_to_idx:
            const_to_idx[val] = len(concepts) + len(const_to_idx)
    concepts = concepts + list(const_to_idx.keys())

    edges = {}
    for edge in graph.edges():
        if edge.source in var_to_idx and edge.target in var_to_idx:
            p = str(var_to_idx[edge.source])
            item = [edge.role, var_to_idx[edge.target]]
            edges.setdefault(p, [])
            if item not in edges[p]:
                edges[p].append(item)

    for attr in graph.attributes():
        if attr.role == ':wiki':
            continue
        if attr.source in var_to_idx:
            p = str(var_to_idx[attr.source])
            val = str(attr.target)
            if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
                val = val[1:-1].lower()
            c = const_to_idx.get(val)
            if c is not None:
                item = [attr.role, c]
                edges.setdefault(p, [])
                if item not in edges[p]:
                    edges[p].append(item)

    return concepts, edges


def build_vocab(lines, special_tokens, min_freq=2, max_vocab_size=None):
    counter = Counter()
    for line in lines:
        counter.update(line.strip().lower().split())
    words = [w for w, c in counter.most_common() if c >= min_freq]
    if max_vocab_size is not None:
        words = words[:max_vocab_size - len(special_tokens)]
    return special_tokens + words


def preprocess(data_dir):
    splits = {'train.txt': 'train', 'test.txt': 'test', 'validation.txt': 'dev'}
    all_tgt_sentences = []
    all_edge_labels = set()

    # Step 1: parse AMR blocks into parallel src/tgt/edge files
    for in_name, out_prefix in splits.items():
        in_path = os.path.join(data_dir, in_name)
        if not os.path.exists(in_path):
            print(f"Skipping missing file: {in_name}")
            continue

        with open(in_path, 'r', encoding='utf-8') as f:
            blocks = re.split(r'\n\s*\n', f.read())

        src_lines, tgt_lines, edge_lines = [], [], []
        for block in blocks:
            snt_match = re.search(r'#::snt\s+(.*)', block)
            amr_body = [l for l in block.split('\n')
                        if l.strip() and not l.startswith('#')]
            if not snt_match or not amr_body:
                continue

            concepts, edges = parse_amr_graph(" ".join(amr_body))
            if not concepts:
                continue

            sentence = snt_match.group(1).strip().lower()
            src_lines.append(" ".join(concepts) + "\n")
            tgt_lines.append(sentence + "\n")
            edge_lines.append(json.dumps({k: v for k, v in edges.items() if v}) + "\n")

            if out_prefix == 'train':
                all_tgt_sentences.append(sentence)
                for neighbors in edges.values():
                    for label, _ in neighbors:
                        all_edge_labels.add(label)

        for ext, data in [('src', src_lines), ('tgt', tgt_lines), ('edge', edge_lines)]:
            out_path = os.path.join(data_dir, f"{out_prefix}.{ext}")
            with open(out_path, 'w', encoding='utf-8') as f:
                f.writelines(data)
        print(f"Wrote {out_prefix}: {len(src_lines)} examples")

    # Step 2: build vocabularies
    with open(os.path.join(data_dir, 'train.src'), encoding='utf-8') as f:
        src_lines = f.readlines()
    with open(os.path.join(data_dir, 'train.tgt'), encoding='utf-8') as f:
        tgt_lines = f.readlines()

    cvocab = build_vocab(src_lines + tgt_lines, SPECIAL_TOKENS, min_freq=2)
    with open(os.path.join(data_dir, 'cvocab'), 'w', encoding='utf-8') as f:
        f.write("\n".join(cvocab))
    print(f"cvocab: {len(cvocab)} tokens")

    evocab = SPECIAL_TOKENS + sorted(all_edge_labels)
    with open(os.path.join(data_dir, 'evocab'), 'w', encoding='utf-8') as f:
        f.write("\n".join(evocab))
    print(f"evocab: {len(evocab)} edge labels")

    print("Done. Next: extract GloVe 840B 300d vectors for cvocab into amr_vector.txt")


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    preprocess(target)
