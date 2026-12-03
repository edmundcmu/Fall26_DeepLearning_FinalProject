"""Analysis of finished runs: figures, per-configuration CSVs, summaries. CPU only; no model is run.

    common.py     DFT labels in prediction order, training logs, score keys, figure output
    runs.py       checkpoint_val comparisons: suite_report (scripts/run_suite.sh output) and the
                  regeneration of the Full / Random / preliminary Random LoRA analyses
    u0_test.py    the U0 analyses of the 1,035 test-family frames
    reproduce.py  regenerates every analysis committed under experiments/ and compares the files

    python -m src.analysis suite runs/final_s41 --out runs/final_s41/analysis --full --random
    python -m src.analysis reproduce --out /tmp/analysis_check
"""
