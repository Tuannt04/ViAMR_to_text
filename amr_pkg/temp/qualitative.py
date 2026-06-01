#!/usr/bin/env python3

import re
from pathlib import Path
import sacrebleu
import nltk.translate.meteor_score as meteor_lib

CKPT      = Path("/workspace/amr_pkg/code/ckpt_viamr4")
DATA      = Path("/workspace/amr_pkg/data/viamr_vlsp")
RAW_TEST  = Path("/tmp/viamr_vlsp/ground_truth_public_test.txt")
LOGS      = Path("/workspace/amr_pkg/logs")


def parse_blocks(path: Path):
    blocks = []
    buf = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "":
            if buf:
                blocks.append("\n".join(buf))
                buf = []
        else:
            buf.append(line)
    if buf:
        blocks.append("\n".join(buf))

    result = []
    for block in blocks:
        sent, graph = None, []
        for line in block.splitlines():
            if re.match(r"#\s*::snt\s*", line):
                sent = re.sub(r"^#\s*::snt\s*", "", line).strip()
            elif line.startswith("#"):
                continue
            else:
                graph.append(line)
        if sent and graph:
            result.append((sent, "\n".join(graph).strip()))
    return result


hyps = (CKPT / "test_hyp.txt").read_text().splitlines()
refs = (CKPT / "test_ref.txt").read_text().splitlines()
raw  = parse_blocks(RAW_TEST)

def normalize(s: str) -> str:
    return s.lower().replace("_", " ").strip()

raw_norm = {normalize(sent): (sent, graph) for sent, graph in raw}


def has_repetition(text, n=3):
    toks = text.split()
    for i in range(len(toks) - n + 1):
        if len(set(toks[i:i+n])) == 1:
            return True
    return False

scored = []
for i, (h, r) in enumerate(zip(hyps, refs)):
    bleu = sacrebleu.sentence_bleu(h, [r]).score
    chrf = sacrebleu.sentence_chrf(h, [r], word_order=2).score
    met  = meteor_lib.single_meteor_score(r.split(), h.split()) * 100

    key  = normalize(r)
    hit  = raw_norm.get(key, None)
    if hit is None:
        prefix = key[:40]
        for nk, nv in raw_norm.items():
            if nk[:40] == prefix:
                hit = nv
                break
    orig_sent = hit[0] if hit else r
    amr       = hit[1] if hit else "(AMR not found)"
    scored.append((bleu, chrf, met, i, h, r, orig_sent, amr))


SEP = "=" * 80

with open(LOGS / "qualitative_all.txt", "w", encoding="utf-8") as f:
    f.write("ViAMR Run 4 — All Test Examples\n")
    f.write("Corpus: BLEU=28.94  METEOR=49.75  chrF++=45.71\n")
    f.write(SEP + "\n\n")
    for bleu, chrf, met, idx, h, r, orig_sent, amr in sorted(scored, key=lambda x: -x[0]):
        f.write(f"[#{idx+1:03d}]  BLEU={bleu:5.1f}  chrF++={chrf:5.1f}  METEOR={met:5.1f}\n\n")
        f.write(f"SRC (original sentence): {orig_sent}\n\n")
        f.write(f"AMR Graph:\n{amr}\n\n")
        f.write(f"REF : {r}\n")
        f.write(f"HYP : {h}\n")
        f.write(SEP + "\n\n")

print(f"Wrote: {LOGS}/qualitative_all.txt  ({len(scored)} examples)")


GOOD_MIN_BLEU   = 45
GOOD_MIN_TOKENS = 5

good = [
    x for x in scored
    if x[0] >= GOOD_MIN_BLEU
    and len(x[5].split()) >= GOOD_MIN_TOKENS
    and not has_repetition(x[4])
]
good.sort(key=lambda x: -x[0])

with open(LOGS / "qualitative_good.txt", "w", encoding="utf-8") as f:
    f.write("ViAMR Run 4 — High-Quality Examples (BLEU ≥ 45, no repetition)\n")
    f.write(f"Corpus: BLEU=28.94  METEOR=49.75  chrF++=45.71  |  {len(good)} examples selected\n")
    f.write(SEP + "\n\n")
    for bleu, chrf, met, idx, h, r, orig_sent, amr in good:
        f.write(f"[#{idx+1:03d}]  BLEU={bleu:5.1f}  chrF++={chrf:5.1f}  METEOR={met:5.1f}\n\n")
        f.write(f"SRC (original sentence): {orig_sent}\n\n")
        f.write(f"AMR Graph:\n{amr}\n\n")
        f.write(f"REF : {r}\n")
        f.write(f"HYP : {h}\n")
        f.write(SEP + "\n\n")

print(f"Wrote: {LOGS}/qualitative_good.txt  ({len(good)} examples, BLEU≥{GOOD_MIN_BLEU})")
