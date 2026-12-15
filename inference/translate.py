"""Translate arbitrary text with a trained SylMix-9 model.

Examples
  python inference/translate.py --model nllb600m --src C3 --tgt C6 --text "tumi amake ajke math porate parbe na"
  python inference/translate.py --model nllb600m --src C4 --tgt C7 --text "আজ news এ দেখলাম যে tomorrow weather নাকি খারাপ থাকবে"
  python inference/translate.py --model banglat5 --src C3 --tgt C9 --file my_sentences.txt --out out.txt
  python inference/translate.py --model nllb600m --src C3 --tgt C6 --text "..." --all_targets   # C6, C7, C8, C9

Views: C1 Standard Bangla | C2 Romanized Bangla | C3 Banglish (code-mixed, Latin) |
       C4 Code-mixed Bangla (mixed script) | C5 English |
       C6 Sylheti (Bangla script) | C7 Code-mixed Sylheti | C8 Romanized Sylheti | C9 Code-mixed Romanized Sylheti
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling import config as C  # noqa: E402
from modeling import models as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="nllb600m", choices=list(C.MODELS))
    ap.add_argument("--run", default="multiview")
    ap.add_argument("--src", required=True, choices=["C1", "C2", "C3", "C4", "C5"])
    ap.add_argument("--tgt", default="C6", choices=["C6", "C7", "C8", "C9"])
    ap.add_argument("--all_targets", action="store_true", help="translate into all four Sylheti views")
    ap.add_argument("--text", help="a single sentence")
    ap.add_argument("--file", help="one sentence per line")
    ap.add_argument("--out", help="write translations here (default: stdout)")
    ap.add_argument("--num_beams", type=int, default=None)
    args = ap.parse_args()
    if not (args.text or args.file):
        ap.error("give --text or --file")

    texts = [args.text] if args.text else [l.rstrip("\n") for l in open(args.file, encoding="utf-8") if l.strip()]
    model, tok = M.load_trained(args.model, args.run)
    targets = ["C6", "C7", "C8", "C9"] if args.all_targets else [args.tgt]
    lines = []
    for tgt in targets:
        if (args.src, tgt) not in C.TRAIN_DIRECTIONS:
            print(f"[warn] {args.src}->{tgt} was not a training direction (zero-shot)", file=sys.stderr)
        hyps = M.generate(model, tok, args.model, texts, args.src, tgt, num_beams=args.num_beams)
        for x, h in zip(texts, hyps):
            lines.append(f"{args.src}->{tgt}\t{x}\t{h}" if len(targets) > 1 or len(texts) > 1 else h)
    out = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(out + "\n", encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(out)


if __name__ == "__main__":
    main()
