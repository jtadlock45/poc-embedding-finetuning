import yaml
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import os
import json
import matplotlib.pyplot as plt
import numpy as np

# =====================
# Load Config
# =====================
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Dataset
if config["dataset"]["type"] == "csv":
    df = pd.read_csv(config["dataset"]["path"])
    texts = df[config["dataset"]["text_column"]].dropna().tolist()
elif config["dataset"]["type"] == "huggingface":
    from datasets import load_dataset
    dataset = load_dataset(config["dataset"]["path"])
    texts = dataset["train"][config["dataset"]["text_column"]]
else:
    raise ValueError("Unsupported dataset type")

# Output paths
log_root = config["output_dir"]
timestamp = "eval_" + pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
log_dir = os.path.join(log_root, timestamp)
os.makedirs(log_dir, exist_ok=True)

base_model_path = config["base_model"]
finetuned_model_path = config["output_model_path"]

metrics_list = config.get("metrics", {}).get("metrics_list", ["silhouette","davies_bouldin","calinski_harabasz"])

# =====================
# Load Models
# =====================
print("Loading base model...")
base_model = SentenceTransformer(base_model_path)
print("Loading finetuned model...")
finetuned_model = SentenceTransformer(finetuned_model_path)

# =====================
# Compute Embeddings
# =====================
print("Encoding dataset with base model...")
base_embeddings = base_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
print("Encoding dataset with finetuned model...")
finetuned_embeddings = finetuned_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

# =====================
# Clustering & Metrics
# =====================
def compute_metrics(embeddings, metrics_list):
    n_samples = len(embeddings)
    if n_samples < 3:
        print(f"⚠ Not enough samples ({n_samples}) to compute clustering metrics. Skipping.")
        return {}
    
    k = min(10, n_samples)
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(embeddings)

    results = {}
    if "silhouette" in metrics_list:
        results["silhouette"] = float(silhouette_score(embeddings, labels))
    if "davies_bouldin" in metrics_list:
        results["davies_bouldin"] = float(davies_bouldin_score(embeddings, labels))
    if "calinski_harabasz" in metrics_list:
        results["calinski_harabasz"] = float(calinski_harabasz_score(embeddings, labels))
    return results

print("Computing metrics for base model...")
base_metrics = compute_metrics(base_embeddings, metrics_list)
print("Computing metrics for finetuned model...")
finetuned_metrics = compute_metrics(finetuned_embeddings, metrics_list)

# =====================
# Save Metrics
# =====================
metrics_output = {
    "base_model": base_metrics,
    "finetuned_model": finetuned_metrics
}

with open(os.path.join(log_dir, "comparison_metrics.json"), "w") as f:
    json.dump(metrics_output, f, indent=2)

# =====================
# Visualization
# =====================
plt.figure(figsize=(8,5))
x = np.arange(len(metrics_list))
width = 0.35

base_values = [base_metrics.get(m, 0) for m in metrics_list]
finetuned_values = [finetuned_metrics.get(m, 0) for m in metrics_list]

plt.bar(x - width/2, base_values, width, label='Base Model', color='skyblue')
plt.bar(x + width/2, finetuned_values, width, label='Finetuned Model', color='orange')

plt.xticks(x, metrics_list)
plt.ylabel("Metric Value")
plt.title("Clustering Metrics Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(log_dir, "comparison_metrics.png"))
plt.close()

print(f"\n✅ Evaluation complete. Results saved in {log_dir}")
print("Metrics JSON:", os.path.join(log_dir, "comparison_metrics.json"))
print("Visualization:", os.path.join(log_dir, "comparison_metrics.png"))
