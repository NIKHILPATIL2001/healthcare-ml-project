"""
CLI entry point for the ML Assessment project.

Commands
--------
    python main.py section1 --mode simulated    # synthetic before/after CNN plot
    python main.py section1 --mode cifar        # real CIFAR-10 cat-vs-dog run
    python main.py section2                     # full disease-prediction pipeline
    python main.py serve [--port 8000]          # launch FastAPI inference server
    python main.py predict --input sample.json  # offline single-sample inference
"""

import argparse
import sys
from pathlib import Path

# Ensure src is importable when running from repo root
sys.path.insert(0, str(Path(__file__).parent))

from src.config import set_seed, SEED
from src.logger import get_logger

log = get_logger("main")


def cmd_section1(args: argparse.Namespace) -> None:
    """Run CNN overfitting analysis (simulated or real CIFAR)."""
    set_seed(SEED)
    if args.mode == "simulated":
        log.info("Section 1 — generating synthetic training curves …")
        from src.cnn.simulate import generate_and_plot
        generate_and_plot()
        log.info("Section 1 complete — see artifacts/figures/cnn_curves.png")
    elif args.mode == "cifar":
        log.info("Section 1 — training real CNN on CIFAR-10 cat/dog subset …")
        from src.cnn.run_cifar import run
        run()
        log.info("Section 1 complete — real training finished")
    else:
        log.error("Unknown mode '%s'. Use 'simulated' or 'cifar'.", args.mode)
        sys.exit(1)


def cmd_section2(_args: argparse.Namespace) -> None:
    """Run the full disease-prediction pipeline end-to-end."""
    set_seed(SEED)
    log.info("Section 2 — disease prediction pipeline starting …")

    from src.disease.data import load_and_prepare
    from src.disease.eda import run_eda
    from src.disease.features import build_preprocessor
    from src.disease.models import build_models
    from src.disease.tuning import tune_models
    from src.disease.evaluate import evaluate_all, select_best_model, plot_confusion_matrix
    from src.disease.calibration import calibrate_model
    from src.disease.explain import explain_model
    from src.disease.best_model import save_best_model

    # 1. Data
    X_train, X_test, y_train, y_test = load_and_prepare()

    # 2. EDA
    run_eda(X_train, y_train)

    # 3. Preprocessor
    preprocessor = build_preprocessor(X_train)

    # 4. Build model pipelines
    pipelines = build_models(preprocessor)

    # 5. Tune
    tuned = tune_models(pipelines, X_train, y_train)

    # 6. Evaluate all models
    results = evaluate_all(tuned, X_test, y_test)

    # 7. Pick best
    best_name, best_pipeline = select_best_model(results, tuned)
    log.info("Best model: %s", best_name)

    # 8. Confusion matrix for the best model (before calibration, using tuned threshold)
    plot_confusion_matrix(
        best_pipeline, X_test, y_test,
        model_name=best_name,
        threshold=results[best_name]["threshold"],
    )

    # 9. Calibrate — returns (model, calibrated_threshold)
    # The threshold MUST be recomputed post-calibration: isotonic/sigmoid calibration
    # shifts the probability distribution, so the pre-calibration threshold is stale.
    calibrated, cal_threshold = calibrate_model(best_pipeline, X_train, y_train, X_test, y_test)

    # 10. Explain
    explain_model(calibrated, preprocessor, X_test, y_test)

    # 11. Build the final metrics record with the calibrated threshold
    # Override the pre-calibration threshold so the API uses the correct decision boundary.
    best_metrics = {**results[best_name], "threshold": round(cal_threshold, 4)}

    # 12. Save artifacts
    save_best_model(calibrated, preprocessor, best_name, best_metrics)

    log.info("Section 2 complete. Artifacts in artifacts/")


def cmd_serve(args: argparse.Namespace) -> None:
    """Launch FastAPI inference server."""
    import uvicorn
    log.info("Starting inference API on port %d …", args.port)
    uvicorn.run("src.disease.api:app", host="0.0.0.0", port=args.port, reload=False)


def cmd_predict(args: argparse.Namespace) -> None:
    """Offline inference from a JSON file, using the saved calibrated threshold."""
    import json
    import joblib
    import pandas as pd
    from src.config import MODELS_DIR
    from src.disease.schema import probability_to_risk_level

    model_path = MODELS_DIR / "model.joblib"
    metadata_path = MODELS_DIR / "metadata.json"
    if not model_path.exists():
        log.error("No saved model found at %s. Run 'section2' first.", model_path)
        sys.exit(1)

    model = joblib.load(model_path)

    # Load the calibrated threshold persisted during training.
    # Using 0.5 here would be WRONG: calibration shifts the probability distribution,
    # so the optimal recall boundary is no longer at 0.5.
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    threshold = metadata.get("test_metrics", {}).get("threshold", 0.5)
    model_version = metadata.get("version", "unknown")
    cal_method = metadata.get("calibration_method", "unknown")

    log.info(
        "Model loaded: version=%s  calibration=%s  threshold=%.4f",
        model_version, cal_method, threshold,
    )

    payload = json.loads(Path(args.input).read_text())
    if isinstance(payload, dict):
        payload = [payload]

    df = pd.DataFrame(payload)
    log.debug("Input payload: %s", df.to_dict(orient="records"))

    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)

    print(f"\n{'─'*55}")
    print(f"  Model: {model_version}  |  Calibration: {cal_method}  |  Threshold: {threshold:.4f}")
    print(f"{'─'*55}")
    for i, (p, pr) in enumerate(zip(pred, proba)):
        risk = probability_to_risk_level(pr)
        print(f"  Sample {i}: prediction={p}  probability={pr:.4f}  risk={risk}")
    print(f"{'─'*55}")
    print("  ⚠  Research/demo output — NOT for clinical use.\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main",
        description="ML Assessment CLI — CNN overfitting & disease prediction",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # section1
    p1 = sub.add_parser("section1", help="CNN overfitting analysis")
    p1.add_argument(
        "--mode",
        choices=["simulated", "cifar"],
        default="simulated",
        help="'simulated' for synthetic curves (fast), 'cifar' for real training",
    )

    # section2
    sub.add_parser("section2", help="Full disease prediction pipeline")

    # serve
    ps = sub.add_parser("serve", help="Launch FastAPI inference server")
    ps.add_argument("--port", type=int, default=8000)

    # predict
    pp = sub.add_parser("predict", help="Offline single/batch inference")
    pp.add_argument("--input", required=True, help="Path to JSON file with patient data")

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "section1": cmd_section1,
        "section2": cmd_section2,
        "serve": cmd_serve,
        "predict": cmd_predict,
    }
    dispatch[args.command](args)
