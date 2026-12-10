"""Lightweight CPU smoke tests for repository hygiene, scripts, evidence CSVs, and samples."""
from __future__ import annotations

import pathlib
import py_compile
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_all_python_scripts_compile(tmp_path: pathlib.Path) -> None:
    py_files = sorted(
        list((ROOT / "scripts").glob("*.py"))
        + list((ROOT / "evidence").glob("*.py"))
    )
    assert len(py_files) >= 18, f"Expected >= 18 Python files, found {len(py_files)}"
    for idx, src in enumerate(py_files):
        cfile = tmp_path / f"{idx}_{src.stem}.pyc"
        py_compile.compile(str(src), cfile=str(cfile), doraise=True)


def test_evidence_aggregates_schema_and_completeness() -> None:
    agg = pd.read_csv(ROOT / "evidence" / "aggregates.csv")
    expected_cols = [
        "target", "dataset", "cell", "rung", "metric",
        "n", "mean", "sd", "ci95_half", "ci95_lo", "ci95_hi", "cell_status",
    ]
    assert list(agg.columns) == expected_cols
    assert len(agg) == 583
    cells = agg[["target", "dataset", "cell"]].drop_duplicates()
    assert len(cells) == 67
    assert set(agg["cell_status"].unique()) == {"COMPLETE"}
    primary = agg[agg["metric"].isin(["macro_f1", "binary_macro_f1", "pr_auc", "multi_weighted_f1"])]
    assert (primary["n"] == 5).all()
    assert (agg["n"] >= 4).all()


def test_evidence_paired_diffs_and_long_table() -> None:
    paired = pd.read_csv(ROOT / "evidence" / "paired_diffs.csv")
    expected_paired = [
        "target", "dataset", "cell", "ref", "metric",
        "n_pairs", "mean_diff", "sd", "ci95_half", "ci95_lo", "ci95_hi",
        "ci_excludes_0", "note", "cell_status",
    ]
    assert list(paired.columns) == expected_paired
    assert len(paired) == 157

    long_df = pd.read_csv(ROOT / "evidence" / "long_table.csv")
    assert len(long_df) == 2903
    assert {"target", "dataset", "cell", "seed", "metric", "value"}.issubset(long_df.columns)


def test_sample_data_identical_55_column_schema() -> None:
    unsw = pd.read_csv(ROOT / "sample_data" / "nf_unsw_v3_sample.csv")
    cic18 = pd.read_csv(ROOT / "sample_data" / "nf_cic18_v3_sample.csv")
    assert len(unsw) == 20
    assert len(cic18) == 20
    assert len(unsw.columns) == 55
    assert list(unsw.columns) == list(cic18.columns)
    assert {"Label", "Attack"}.issubset(unsw.columns)


def test_readme_figures_exist_and_under_1mb() -> None:
    expected = [
        "fig_protocol_ladder.png",
        "fig_replication_gate.png",
        "fig_paired_deltas.png",
    ]
    for name in expected:
        p = ROOT / "figures" / name
        assert p.is_file(), f"Missing figure: {p}"
        assert 10_000 < p.stat().st_size < 1_048_576, f"Unexpected figure size for {name}: {p.stat().st_size}"
