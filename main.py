import argparse
import mlflow
import mlflow.sklearn
from model_pipeline import (
    prepare_data,
    prepare_test_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)
from elasticsearch import Elasticsearch
from datetime import datetime

# Configuration MLflow
mlflow.set_tracking_uri("http://localhost:5000")

# Connexion à Elasticsearch
es = Elasticsearch("http://localhost:9200")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate model")
    parser.add_argument(
        "--action",
        choices=["train", "evaluate", "save", "load"],
        required=True,
        help="Action à réaliser.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Chemin du dataset.",
    )
    args = parser.parse_args()

    try:
        if args.action == "train":
            with mlflow.start_run():
                (X_train, X_test, y_train, y_test, scaler, categories) = prepare_data(
                    args.dataset_path,
                )

                model = train_model(X_train, y_train)

                mlflow.log_param("model_type", "LogisticRegression")
                mlflow.sklearn.log_model(model, "model")

                accuracy = evaluate_model(model, X_test, y_test, categories)
                mlflow.log_metric("accuracy", accuracy)

                save_model(model, scaler)

                doc = {
                    "project": "mlops",
                    "action": "train",
                    "status": "completed",
                    "accuracy": accuracy,
                    "timestamp": datetime.now().isoformat(),
                }
                es.index(index="mlflow-metrics", document=doc)

        elif args.action == "evaluate":
            model, scaler = load_model("logistic_model.pkl", "scaler.pkl")
            X_test, y_test, categories = prepare_test_data(
                args.dataset_path,
                scaler,
            )
            with mlflow.start_run():
                accuracy = evaluate_model(model, X_test, y_test, categories)
                mlflow.log_metric("accuracy", accuracy)

                doc = {
                    "project": "mlops",
                    "action": "evaluate",
                    "status": "completed",
                    "accuracy": accuracy,
                    "timestamp": datetime.now().isoformat(),
                }
                es.index(index="mlflow-metrics", document=doc)

            print(f"Précision du modèle : {accuracy:.4f}")

        elif args.action == "save":
            (X_train, X_test, y_train, y_test, scaler, _) = prepare_data(
                args.dataset_path,
            )
            model = train_model(X_train, y_train)
            save_model(model, scaler)

        elif args.action == "load":
            model, _ = load_model("logistic_model.pkl", "scaler.pkl")
            print("Modèle chargé avec succès.")

    except FileNotFoundError as e:
        print(f"[ERREUR] {e}")

    except Exception as e:
        print(f"[ERREUR INCONNUE] {e}")


if __name__ == "__main__":
    main()
