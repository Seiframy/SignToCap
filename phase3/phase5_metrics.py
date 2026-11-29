"""Score paired Phase 5 predictions and export evidence for human review."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import sys

from sacrebleu import __version__
from sacrebleu.metrics import BLEU, CHRF

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from captions import repeated_phrase

NUMERALS = re.compile(r"(?<!\w)[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)")


def numerals(text):
    return Counter(token.replace(",", "") for token in NUMERALS.findall(text))


def score(report):
    if __version__ != "2.5.1":
        raise RuntimeError("Use SacreBLEU 2.5.1")
    output = {}
    matched = None
    for name, condition in report["conditions"].items():
        clips = condition["clips"]
        references = {row["id"]: row["reference"] for row in clips}
        if not clips or len(clips) != len(references) or (matched is not None and references != matched):
            raise ValueError("All conditions must cover the same unique clips and references")
        matched = references
        truth = [[row["reference"] for row in clips]]
        captions = [row["caption"] for row in clips]
        bleu, chrf = BLEU(tokenize="13a"), CHRF()
        pairs = []
        for row in clips:
            want, got = numerals(row["reference"]), numerals(row["caption"])
            pairs.append(dict(id=row["id"], reference=row["reference"], caption=row["caption"],
                              missing_numerals=list((want - got).elements()),
                              extra_numerals=list((got - want).elements()),
                              reference_has_numerals=bool(want),
                              repeated_phrase=repeated_phrase(row["caption"]),
                              eos_terminated=row.get("eos_terminated"),
                              hit_token_limit=row["hit_token_limit"],
                              review=dict(meaning=None, number_fidelity=None, named_entity_fidelity=None,
                                          unsupported_content=None, notes=None)))
        output[name] = dict(bleu=bleu.corpus_score(captions, truth).score, bleu_signature=str(bleu.get_signature()),
                            chrf=chrf.corpus_score(captions, truth).score, chrf_signature=str(chrf.get_signature()),
                            model_median_ms=statistics.median(row["model_ms"] for row in clips),
                            clips=len(clips), numeral_mismatch_clips=sum(bool(p["missing_numerals"] or p["extra_numerals"]) for p in pairs),
                            repetition_clips=sum(p["repeated_phrase"] for p in pairs),
                            eos_clips=sum(p["eos_terminated"] is True for p in pairs),
                            token_limit_clips=sum(p["hit_token_limit"] for p in pairs), review=pairs)
    if not output:
        raise ValueError("Expected at least one condition")
    return dict(split=report["split"], conditions=output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = score(json.loads(args.predictions.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
