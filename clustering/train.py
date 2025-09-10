import yaml
import random
import pandas as pd
from datasets import load_dataset
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.readers import InputExample
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.cluster import KMeans
import numpy as np
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import csv

# =====================
# Load Config
# =====================
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

loss_type = config["loss"]["type"]
base_model = config["base_model"]
log_root = config["output_dir"]
output_model_dir = config.get("output_model_path", "./trained_model")
os.makedirs(output_model_dir, exist_ok=True)

# Log directory for metrics, plots, training logs
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_dir = os.path.join(log_root, f"{config['experiment_name']}_{timestamp}")
os.makedirs(log_dir, exist_ok=True)

# Save config
with open(os.path.join(log_dir, "config_used.yaml"), "w") as f:
    yaml.dump(config, f)

# =====================
# Load Dataset
# =====================
if config["dataset"]["type"] == "csv":
    df = pd.read_csv(config["dataset"]["path"])
    texts = df[config["dataset"]["text_column"]].dropna().tolist()
elif config["dataset"]["type"] == "huggingface":
    dataset = load_dataset(config["dataset"]["path"])
    texts = dataset["train"][config["dataset"]["text_column"]]
else:
    raise ValueError("Unsupported dataset type")

# Split dataset
train_split = config["dataset"]["split"]["train"]
valid_split = config["dataset"]["split"]["valid"]
test_split  = config["dataset"]["split"]["test"]

N = len(texts)
train_texts = texts[:int(N*train_split)]
valid_texts = texts[int(N*train_split):int(N*(train_split+valid_split))]
test_texts  = texts[int(N*(train_split+valid_split)):]

print(f"Dataset loaded: {len(train_texts)} train, {len(valid_texts)} valid, {len(test_texts)} test")

# =====================
# Augmentation
# =====================
def augment(text):
    words = text.split()
    if len(words) > 1:
        random.shuffle(words)
        return " ".join(words)
    return text

# =====================
# Build Training Examples
# =====================
def build_training_examples(texts, loss_type):
    examples = []

    if loss_type in ["multiple_negatives_ranking", "info_nce"]:
        for text in texts:
            aug = augment(text)
            examples.append(InputExample(texts=[text, aug]))
    elif loss_type == "contrastive":
        for text in texts:
            pos = augment(text)
            neg = random.choice(texts)
            examples.append(InputExample(texts=[text, pos], label=1.0))
            examples.append(InputExample(texts=[text, neg], label=0.0))
    elif loss_type == "triplet":
        for text in texts:
            pos = augment(text)
            neg = random.choice(texts)
            examples.append(InputExample(texts=[text, pos, neg]))
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")

    return examples

train_examples = build_training_examples(train_texts, loss_type)
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=config["training"]["batch_size"])

# =====================
# Load Model
# =====================
model = SentenceTransformer(base_model)

# =====================
# Choose Loss
# =====================
if loss_type == "multiple_negatives_ranking":
    train_loss = losses.MultipleNegativesRankingLoss(model)
elif loss_type == "contrastive":
    train_loss = losses.ContrastiveLoss(model)
elif loss_type == "triplet":
    train_loss = losses.TripletLoss(model)
elif loss_type == "info_nce":
    train_loss = losses.MultipleNegativesRankingLoss(model)  # approximate InfoNCE
else:
    raise ValueError(f"Unsupported loss function: {loss_type}")

# =====================
# Setup Training Loss Logging
# =====================
loss_log_file = os.path.join(log_dir, "training_loss.csv")
with open(loss_log_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "batch", "loss"])

def batch_loss_callback(info):
    """Callback for logging batch-level loss during training."""
    epoch = info["epoch"]
    step = info["steps"]
    loss_value = float(info["loss_value"])
    with open(loss_log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, step, loss_value])

# =====================
# Training Loop
# =====================
epochs = config["training"]["epochs"]
warmup = config["training"]["warmup_steps"]

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=epochs,
    warmup_steps=warmup,
    show_progress_bar=True,
    callback=batch_loss_callback
)

# =====================
# Save Finetuned Model
# =====================
model.save(output_model_dir)
print(f"\n✅ Finetuned model saved to {output_model_dir}")

# =====================
# Compute Clustering Metrics
# =====================
calculate_metrics = config.get("metrics", {}).get("calculate", False)
metrics_list = config.get("metrics", {}).get("metrics_list", [])

if calculate_metrics:
    all_texts_for_metrics = train_texts + valid_texts + test_texts
    n_samples = len(all_texts_for_metrics)

    if n_samples < 3:
        print(f"⚠ Not enough samples ({n_samples}) to compute clustering metrics. Skipping metrics.")
        final_metrics = {}
    else:
        embeddings = model.encode(all_texts_for_metrics, convert_to_numpy=True, show_progress_bar=True)
        k = min(10, n_samples)
        kmeans = KMeans(n_clusters=k, random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings)

        final_metrics = {}
        if "silhouette" in metrics_list:
            final_metrics["silhouette"] = float(silhouette_score(embeddings, cluster_labels))
        if "davies_bouldin" in metrics_list:
            final_metrics["davies_bouldin"] = float(davies_bouldin_score(embeddings, cluster_labels))
        if "calinski_harabasz" in metrics_list:
            final_metrics["calinski_harabasz"] = float(calinski_harabasz_score(embeddings, cluster_labels))

        # Save metrics JSON
        with open(os.path.join(log_dir, "final_metrics.json"), "w") as f:
            json.dump(final_metrics, f, indent=2)

        # Visualization
        plt.figure(figsize=(6,4))
        names = list(final_metrics.keys())
        values = list(final_metrics.values())
        plt.bar(names, values, color='skyblue')
        plt.title("Clustering Metrics")
        plt.savefig(os.path.join(log_dir, "final_metrics.png"))
        plt.close()

        # Print metrics to console
        print("\n✅ Final clustering metrics:")
        for k, v in final_metrics.items():
            print(f"  {k}: {v:.4f}")

print("\n✅ Training complete. Logs, metrics, visualization, and model are saved.")
