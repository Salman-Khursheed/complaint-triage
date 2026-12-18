"""Rebuild everything from the raw CFPB batch: `python -m triage.pipeline all`.

Steps: download -> clean -> train -> evaluate -> assets. Each step can run alone.
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
import typer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from triage import config, data, samples, threshold, train

app = typer.Typer(add_completion=False, help=__doc__)

TOLERANCE = 0.002
CHECKED = ("threshold", "macro_f1", "coverage", "auto_accuracy")


@app.command()
def download() -> None:
    """Get the January-February 2025 batch into data/raw/ (manual fallback on HTTP 403)."""
    try:
        path = data.download()
    except data.ManualDownloadNeeded as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(1) from err
    typer.echo(f"raw batch: {path} ({path.stat().st_size / 1e6:.1f} MB)")


@app.command()
def clean() -> None:
    """Notebook 02: narratives only, redaction removed, conflicts and duplicates dropped."""
    raw = data.read_raw()
    df, log = data.build_clean(raw)
    overlaps = data.split_overlaps(df)
    assert all(v == 0 for v in overlaps.values()), overlaps
    assert df[config.ID_COLUMN].is_unique
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_CSV, index=False)
    log = pd.DataFrame(log)
    for _, r in log.iterrows():
        typer.echo(f"{r['step']:<42} {r['rows']:>9,}")
    v1 = pd.read_csv(config.CLEANING_LOG)
    same = log.equals(v1)
    typer.echo(f"row counts match reports/cleaning_log.csv: {same}")
    if not same:
        raise typer.Exit(1)


@app.command("train")
def train_model() -> None:
    """Notebook 03: fit TF-IDF + logistic regression on January 1-24.

    Writes models/tfidf_logreg_rebuilt.joblib; the app keeps serving the V1 model file.
    """
    df = data.load_clean()
    model = train.fit(df)
    config.MODELS.mkdir(exist_ok=True)
    joblib.dump(model, config.REBUILT_MODEL)
    n = len(model.named_steps["tfidf"].vocabulary_)
    size = config.REBUILT_MODEL.stat().st_size / 1e6
    typer.echo(f"rebuilt model: {n:,} terms, {size:.1f} MB -> {config.REBUILT_MODEL}")


def _scores(model, part: pd.DataFrame):
    conf, pred = threshold.confidence_and_pred(model, part["text"])
    return conf, pred, part[config.TARGET].to_numpy()


@app.command()
def evaluate() -> None:
    """Notebook 05 on the rebuilt model: threshold from validation, scores on February.

    Acceptance: each number within 0.002 of V1 (reports/05_triage_test.json).
    """
    df = data.load_clean()
    model = joblib.load(config.REBUILT_MODEL)

    conf_v, pred_v, y_v = _scores(model, df[df["split"] == "valid"])
    curve = threshold.triage_curve(conf_v, pred_v == y_v)
    pick = threshold.pick_threshold(curve)
    t = float(pick["t"])

    conf_t, pred_t, y_t = _scores(model, df[df["split"] == "test"])
    test = threshold.routing_scores(y_t, pred_t, conf_t, t)
    test["valid_coverage"] = float(pick["coverage"])
    test["valid_auto_accuracy"] = float(pick["auto_accuracy"])
    config.METRICS_JSON.write_text(json.dumps(test, indent=2), encoding="utf-8")

    v1 = json.loads(config.TRIAGE_JSON.read_text(encoding="utf-8"))
    typer.echo(f"{'measure':<16}{'V1 (notebook 05)':>18}{'pipeline':>12}{'diff':>10}  ok")
    ok_all = True
    for key in CHECKED:
        diff = test[key] - v1[key]
        ok = abs(diff) <= TOLERANCE
        ok_all &= ok
        typer.echo(f"{key:<16}{v1[key]:>18.4f}{test[key]:>12.4f}{diff:>+10.4f}  {ok}")
    if not ok_all:
        typer.echo(f"Acceptance FAILED (tolerance {TOLERANCE}).", err=True)
        raise typer.Exit(1)
    typer.echo("Acceptance passed.")

    # The served V1 model at the published threshold should give the published numbers exactly
    served = joblib.load(config.MODEL_FILE)
    conf_s, pred_s, _ = _scores(served, df[df["split"] == "test"])
    s = threshold.routing_scores(y_t, pred_s, conf_s, v1["threshold"])
    exact = all(round(s[k], 4) == v1[k] for k in CHECKED[1:])
    typer.echo(f"served V1 model reproduces reports/05_triage_test.json exactly: {exact}")


@app.command()
def assets() -> None:
    """Write the small files the app reads into app/assets/."""
    df = data.load_clean()
    model = joblib.load(config.MODEL_FILE)
    t = json.loads(config.TRIAGE_JSON.read_text(encoding="utf-8"))["threshold"]
    config.ASSETS.mkdir(parents=True, exist_ok=True)
    short = config.SHORT

    # 1. The validation curve behind the trade-off slider
    valid = df[df["split"] == "valid"]
    conf_v, pred_v, y_v = _scores(model, valid)
    threshold.triage_curve(conf_v, pred_v == y_v).to_csv(
        config.ASSETS / "triage_curve_valid.csv", index=False
    )

    # 2. February test: per team scores and the confusion matrix
    test = df[df["split"] == "test"].reset_index(drop=True)
    conf_t, pred_t, y_t = _scores(model, test)
    auto = conf_t >= t
    labels = list(short)
    p, r, f, n = precision_recall_fscore_support(y_t, pred_t, labels=labels, zero_division=0)
    by_team = pd.DataFrame(
        {"team": [short[x] for x in labels], "complaints": n, "precision": p, "recall": r, "f1": f}
    )
    d = pd.DataFrame({"y": y_t, "auto": auto, "correct": pred_t == y_t})
    by_team["auto_routed"] = [d.loc[d["y"] == x, "auto"].mean() for x in labels]
    by_team["auto_accuracy"] = [d.loc[(d["y"] == x) & d["auto"], "correct"].mean() for x in labels]
    by_team.to_csv(config.ASSETS / "test_by_team.csv", index=False)

    cm = confusion_matrix(y_t, pred_t, labels=labels)
    rows = [
        {
            "true": short[a],
            "predicted": short[b],
            "complaints": int(cm[i, j]),
            "share_of_true": cm[i, j] / cm[i].sum(),
        }
        for i, a in enumerate(labels)
        for j, b in enumerate(labels)
    ]
    pd.DataFrame(rows).to_csv(config.ASSETS / "confusion_test.csv", index=False)

    # 3. The hand-reviewed confident mistakes (notebook 06)
    review = pd.read_csv(config.ERROR_SAMPLE, dtype=str, keep_default_na=False)
    review.to_csv(config.ASSETS / "error_review.csv", index=False)

    # 4. Forty sample complaints, shown with their original (redacted) wording
    raw = data.read_raw()
    narrative = raw[raw[config.ID_COLUMN].isin(test[config.ID_COLUMN])].set_index(config.ID_COLUMN)[
        config.TEXT
    ]
    test = test.assign(
        conf=conf_t, pred=pred_t, auto=auto, narrative=test[config.ID_COLUMN].map(narrative)
    )
    review = review.rename(columns={"Complaint ID": config.ID_COLUMN})
    chosen = samples.pick(test, review)
    assert (data.clean_text(chosen["narrative"]) == chosen["text"]).all()
    out = chosen.rename(
        columns={
            config.ID_COLUMN: "complaint_id",
            "Date received": "date_received",
            config.TARGET: "filed_as",
            "Issue": "issue",
            "Company": "company",
        }
    )[["sample", "complaint_id", "date_received", "filed_as", "issue", "company", "kind",
       "narrative"]]  # fmt: skip
    out.to_csv(config.ASSETS / "sample_complaints.csv", index=False)
    typer.echo(f"assets written to {config.ASSETS} ({len(out)} samples)")


@app.command("all")
def run_all() -> None:
    """download, clean, train, evaluate, assets."""
    download()
    clean()
    train_model()
    evaluate()
    assets()


if __name__ == "__main__":
    app()
