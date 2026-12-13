"""Train the complete TurbineOps model bundle and write evaluation reports."""

import argparse
import os
from pathlib import Path

from turbineops.config import ARTIFACT_DIR, DATA_DIR
from turbineops.data import load_dataset
from turbineops.modeling import train_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()

    print(f"Loading original UCI data from: {args.data_dir}")
    data = load_dataset(args.data_dir)
    print(f"Loaded {len(data):,} rows.")
    print("Training target models and the sensor anomaly detector...")
    bundle = train_models(data, args.artifact_dir)

    print("\nTraining complete. Locked 2015 test results:")
    for target, values in bundle["metrics"].items():
        print(f"\n{target} ({values['selected_model']})")
        for metric in ("mae", "rmse", "r2", "interval_coverage", "mean_interval_width"):
            print(f"  {metric}: {values[metric]:.4f}")
        if "high_emission_risk" in values:
            risk = values["high_emission_risk"]
            print(f"  high-emission precision: {risk['test_precision']:.4f}")
            print(f"  high-emission recall:    {risk['test_recall']:.4f}")
            print(f"  high-emission PR-AUC:    {risk['test_average_precision']:.4f}")

    print(f"\nModel bundle: {args.artifact_dir / 'turbineops_bundle.joblib'}")
    print(f"Evaluation report: {args.artifact_dir / 'evaluation_report.json'}")

    # MLflow is optional. The project remains fully usable without it.
    if os.getenv("ENABLE_MLFLOW", "0") == "1":
        try:
            import mlflow

            mlflow.set_experiment("TurbineOps-AI")
            with mlflow.start_run(run_name="chronological-baseline"):
                mlflow.log_param("fit_years", "2011-2013")
                mlflow.log_param("calibration_year", 2014)
                mlflow.log_param("locked_test_year", 2015)
                for target, values in bundle["metrics"].items():
                    for metric in ("mae", "rmse", "r2", "interval_coverage"):
                        mlflow.log_metric(f"{target}_{metric}", values[metric])
                mlflow.log_artifact(str(args.artifact_dir / "evaluation_report.json"))
            print("MLflow run logged locally.")
        except ImportError:
            print("ENABLE_MLFLOW=1 but MLflow is not installed. Run pip install -e '.[tracking]'.")


if __name__ == "__main__":
    main()
