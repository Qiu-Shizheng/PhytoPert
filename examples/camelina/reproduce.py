"""Predict and score held-out Camelina root cell types for all 35 support sets."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCORE_KEYS = ["treatment", "target_replicate", "reference", "response", "method"]


def read_summary(path):
    return pd.read_csv(path, sep="\t").set_index(SCORE_KEYS).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("camelina_results"))
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for model inference.")
    parser.add_argument("--keep-predictions", action="store_true", help="Save per-family predictions as well as scores.")
    parser.add_argument("--verify", action="store_true", help="Compare all direction summaries with the supplied reference.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")

    def run(script, *arguments):
        subprocess.run([sys.executable, str(script), *map(str, arguments)], env=env, check=True)

    with tempfile.TemporaryDirectory(dir=out) as temp_dir:
        tmp = Path(temp_dir)
        primary = tmp / "primary_predictions.npz"
        encoders = tmp / "encoder_predictions.npz"
        scores = tmp / "scores"
        run(HERE / "model/replay_model.py", "--model-repo", REPO,
            "--checkpoint", REPO / "checkpoints/arabidopsis", "--out", primary,
            "--threads", args.threads)
        run(HERE / "encoders/replay.py", "--output", encoders)
        run(HERE / "score_fixed_support.py", "--model", primary,
            "--encoders", encoders, "--out", scores)
        result = read_summary(scores / "scores_by_direction.tsv")
        if args.verify:
            expected = read_summary(HERE / "expected_scores.tsv")
            pd.testing.assert_frame_equal(result, expected, check_exact=False, rtol=1e-5, atol=1e-6)
            print(f"Verified {len(expected)} direction summaries.")
        primary_scores = result.xs(("disjoint control", "cell-type deviation", "PhytoPert"),
                                  level=["reference", "response", "method"])
        print("Signed top-100 family recovery (percent)")
        print((100 * primary_scores[["correct_signed_top100", "swapped_signed_top100"]]).round(1))
        for path in scores.iterdir():
            path.replace(out / path.name)
        if args.keep_predictions:
            for path in [primary, encoders]:
                path.replace(out / path.name)


if __name__ == "__main__":
    main()
