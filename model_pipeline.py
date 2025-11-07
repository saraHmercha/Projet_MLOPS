import os
import glob
import numpy as np
import cv2
import joblib
import mlflow
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)


IMG_HEIGHT, IMG_WIDTH = 64, 64
CATEGORIES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]


def prepare_data(dataset_path):
    print(f"Loading images from: {dataset_path}")
    X, y = [], []
    for category in CATEGORIES:
        class_index = CATEGORIES.index(category)
        path = os.path.join(dataset_path, category)
        if not os.path.isdir(path):
            print(f"Warning: Directory not found - {path}")
            continue
        print(f"Loading category: {category}")
        for img_path in glob.glob(os.path.join(path, "*.jpg")):
            try:
                image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    print(f"Warning: Could not read image {img_path}")
                    continue
                image = cv2.resize(image, (IMG_HEIGHT, IMG_WIDTH))
                image = image.flatten()
                X.append(image)
                y.append(class_index)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
    if not X:
        raise ValueError("No images loaded.")
    X = np.array(X)
    y = np.array(y)
    print(f"Loaded {len(X)} images.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, CATEGORIES


def prepare_test_data(test_path, scaler):
    print(f"Loading test images from: {test_path}")
    X_test, y_test = [], []
    for category in CATEGORIES:
        class_index = CATEGORIES.index(category)
        path = os.path.join(test_path, category)
        if not os.path.isdir(path):
            print(f"Warning: Directory not found - {path}")
            continue
        print(f"Loading category: {category}")
        for img_path in glob.glob(os.path.join(path, "*.jpg")):
            try:
                image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    print(f"Warning: Could not read image {img_path}")
                    continue
                image = cv2.resize(image, (IMG_HEIGHT, IMG_WIDTH))
                image = image.flatten()
                X_test.append(image)
                y_test.append(class_index)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
    if not X_test:
        raise ValueError("No images loaded in test set.")
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    print(f"Loaded {len(X_test)} test images.")
    X_test_scaled = scaler.transform(X_test)
    return X_test_scaled, y_test, CATEGORIES


def train_model(X_train_scaled, y_train):
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=3000, solver="lbfgs")
    model.fit(X_train_scaled, y_train)
    print("Model training completed.")
    return model


def evaluate_model(model, X_test_scaled, y_test, categories):
    print("Evaluating model on test data...")
    y_pred = model.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    mlflow.log_metric("accuracy", test_accuracy)

    report = classification_report(
        y_test,
        y_pred,
        target_names=categories,
        output_dict=True,
    )

    precision_macro = report["macro avg"]["precision"]
    recall_macro = report["macro avg"]["recall"]
    f1_macro = report["macro avg"]["f1-score"]

    mlflow.log_metric("precision_macro", precision_macro)
    mlflow.log_metric("recall_macro", recall_macro)
    mlflow.log_metric("f1_macro", f1_macro)

    print("\nGenerating Confusion Matrix...")
    conf_matrix = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=categories,
        yticklabels=categories,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix (Logistic Regression)")
    cm_path = "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")
    mlflow.log_artifact(cm_path)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=categories))
    return test_accuracy


def save_model(
    model,
    scaler,
    model_path="logistic_model.pkl",
    scaler_path="scaler.pkl",
):
    print(f"Saving model to {model_path}")
    joblib.dump(model, model_path)
    print(f"Saving scaler to {scaler_path}")
    joblib.dump(scaler, scaler_path)
    print("Model and scaler saved.")


def load_model(model_path="logistic_model.pkl", scaler_path="scaler.pkl"):
    print(f"Loading model from {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model = joblib.load(model_path)
    print(f"Loading scaler from {scaler_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found at {scaler_path}")
    scaler = joblib.load(scaler_path)
    print("Model and scaler loaded.")
    return model, scaler
