import os
import torch
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from utils import TextDataset, EmbeddingClassifier  # assuming your classes are in train.py

# ------------------------------
# Load config
# ------------------------------
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

device = "cuda" if config["training"]["device"] == "auto" and torch.cuda.is_available() else "cpu"

# ------------------------------
# Load tokenizer
# ------------------------------
tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])

# ------------------------------
# Dataset loader
# ------------------------------
def load_data():
    if config["dataset"]["type"] == "huggingface":
        dataset = load_dataset(config["dataset"]["name"])
        train_texts = dataset["train"][config["dataset"]["text_column"]]
        train_labels = dataset["train"][config["dataset"]["label_column"]]
        test_texts = dataset["test"][config["dataset"]["text_column"]]
        test_labels = dataset["test"][config["dataset"]["label_column"]]

        val_size = int(len(train_texts) * config["dataset"]["val_split"])
        train_size = len(train_texts) - val_size
        full_train = TextDataset(train_texts, train_labels, tokenizer, config["training"]["max_length"])
        train_dataset, val_dataset = random_split(full_train, [train_size, val_size])
        test_dataset = TextDataset(test_texts, test_labels, tokenizer, config["training"]["max_length"])

    elif config["dataset"]["type"] == "csv":
        df = pd.read_csv(config["dataset"]["file_path"])
        texts = df[config["dataset"]["text_column"]].tolist()
        labels = df[config["dataset"]["label_column"]].tolist()
        total = len(df)
        train_size = int(total * config["dataset"]["train_split"])
        val_size = int(total * config["dataset"]["val_split"])
        test_size = total - train_size - val_size
        full_dataset = TextDataset(texts, labels, tokenizer, config["training"]["max_length"])
        train_dataset, val_dataset, test_dataset = random_split(full_dataset, [train_size, val_size, test_size])

    else:
        raise ValueError("dataset.type must be 'huggingface' or 'csv'")

    return train_dataset, val_dataset, test_dataset

train_dataset, val_dataset, test_dataset = load_data()
val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"])
test_loader = DataLoader(test_dataset, batch_size=config["training"]["batch_size"])

# ------------------------------
# Metrics helper
# ------------------------------
def compute_metrics(y_true, y_pred):
    metrics = {}
    if "accuracy" in config["training"]["metrics"]:
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
    if "f1" in config["training"]["metrics"]:
        metrics["f1"] = f1_score(y_true, y_pred, average="macro")
    if "precision" in config["training"]["metrics"]:
        metrics["precision"] = precision_score(y_true, y_pred, average="macro")
    if "recall" in config["training"]["metrics"]:
        metrics["recall"] = recall_score(y_true, y_pred, average="macro")
    return metrics

# ------------------------------
# Evaluate a model
# ------------------------------
def evaluate_model(model, loader, prefix="Test"):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating {prefix}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds)

    # Save metrics CSV
    os.makedirs("results", exist_ok=True)
    metrics_df = pd.DataFrame([metrics])
    metrics_csv = f"results/{prefix.lower()}_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    # Confusion matrix plot
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{prefix} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(f"results/{prefix.lower()}_confusion_matrix.png")
    plt.close()

    return metrics, cm

# ------------------------------
# Load fine-tuned model
# ------------------------------
ft_model = EmbeddingClassifier(config).to(device)
embedding_hf_dir = os.path.join(config["model"]["save_path"], "embedding_hf")
ft_model.embedding_model = AutoModel.from_pretrained(embedding_hf_dir).to(device)
ft_model.classifier.load_state_dict(torch.load(os.path.join(config["model"]["save_path"], "classifier_model.pt")))

# ------------------------------
# Load base model (pre-trained, not fine-tuned)
# ------------------------------
base_model = EmbeddingClassifier(config).to(device)
# keep pre-trained embeddings and random classifier
# optionally freeze embeddings if desired:
if config["model"]["freeze_embedding"]:
    for param in base_model.embedding_model.parameters():
        param.requires_grad = False

# ------------------------------
# Evaluate both models
# ------------------------------
print("Evaluating Fine-tuned Model...")
val_metrics_ft, val_cm_ft = evaluate_model(ft_model, val_loader, prefix="Validation_FT")
test_metrics_ft, test_cm_ft = evaluate_model(ft_model, test_loader, prefix="Test_FT")

print("Evaluating Base Model...")
val_metrics_base, val_cm_base = evaluate_model(base_model, val_loader, prefix="Validation_Base")
test_metrics_base, test_cm_base = evaluate_model(base_model, test_loader, prefix="Test_Base")

# ------------------------------
# Compare metrics
# ------------------------------
comparison = pd.DataFrame([val_metrics_ft, val_metrics_base, test_metrics_ft, test_metrics_base],
                          index=["Validation_FT","Validation_Base","Test_FT","Test_Base"])
comparison_csv = "results/metrics_comparison.csv"
comparison.to_csv(comparison_csv)
print(f"Metrics comparison saved to {comparison_csv}")

# ------------------------------
# Plot metrics comparison (bar chart)
# ------------------------------
comparison_plot = comparison.T.plot(kind="bar", figsize=(8,6))
plt.title("Fine-tuned vs Base Model Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/metrics_comparison.png")
plt.close()
print("Metrics comparison plot saved to results/metrics_comparison.png")
