import os
import pandas as pd
import yaml
import logging
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from retrieval_evaluator import RetrievalEvaluator

# =====================
# Utility functions
# =====================
def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_dir, "train.log"),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )
    logging.getLogger().addHandler(logging.StreamHandler())

def load_dataset(cfg):
    samples = []

    if cfg["dataset"]["type"] == "csv":
        df = pd.read_csv(cfg["dataset"]["path"], delimiter=cfg["dataset"]["delimiter"])
    else:
        from datasets import load_dataset as hf_load
        df = hf_load(cfg["dataset"]["path"], split="train").to_pandas()

    q_col = cfg["dataset"]["query_column"]
    pos_col = cfg["dataset"]["positives_column"]
    neg_col = cfg["dataset"]["negatives_column"]

    for _, row in df.iterrows():
        query = str(row[q_col])
        positives = eval(row[pos_col]) if isinstance(row[pos_col], str) else row[pos_col]
        negatives = eval(row[neg_col]) if isinstance(row[neg_col], str) else row[neg_col]

        if cfg["loss"]["type"] == "triplet":
            for pos in positives:
                for neg in negatives:
                    samples.append(InputExample(texts=[query, str(pos), str(neg)]))
        else:
            for pos in positives:
                samples.append(InputExample(texts=[query, str(pos)]))

    return samples

def split_dataset(samples, split_cfg):
    total = len(samples)
    train_size = int(total * split_cfg["train"])
    valid_size = int(total * split_cfg["valid"])
    train_samples = samples[:train_size]
    valid_samples = samples[train_size:train_size+valid_size]
    test_samples = samples[train_size+valid_size:]
    return train_samples, valid_samples, test_samples

def visualize_dataset(train_samples, valid_samples, test_samples, save_dir):
    """
    Visualize dataset statistics:
    - Number of samples per split
    - Average positives and negatives per sample
    - Distribution of positives and negatives
    """
    os.makedirs(save_dir, exist_ok=True)

    splits = ['train', 'valid', 'test']
    sample_counts = [len(train_samples), len(valid_samples), len(test_samples)]

    def compute_avg_pos_neg(samples):
        avg_pos = []
        avg_neg = []
        for s in samples:
            positives = 1  # first positive
            negatives = len(s.texts) - 2 if len(s.texts) > 2 else 0
            avg_pos.append(positives)
            avg_neg.append(negatives)
        return np.mean(avg_pos), np.mean(avg_neg)

    avg_pos_train, avg_neg_train = compute_avg_pos_neg(train_samples)
    avg_pos_valid, avg_neg_valid = compute_avg_pos_neg(valid_samples)
    avg_pos_test, avg_neg_test = compute_avg_pos_neg(test_samples)

    avg_positives = [avg_pos_train, avg_pos_valid, avg_pos_test]
    avg_negatives = [avg_neg_train, avg_neg_valid, avg_neg_test]

    # Plot number of samples
    plt.figure(figsize=(6,4))
    plt.bar(splits, sample_counts, color='skyblue')
    plt.ylabel("Number of samples")
    plt.title("Samples per Split")
    plt.savefig(os.path.join(save_dir, "dataset_samples.png"))
    plt.close()

    # Plot average positives/negatives
    x = np.arange(len(splits))
    width = 0.35
    plt.figure(figsize=(6,4))
    plt.bar(x - width/2, avg_positives, width, label="Avg Positives", color='green')
    plt.bar(x + width/2, avg_negatives, width, label="Avg Negatives", color='orange')
    plt.xticks(x, splits)
    plt.ylabel("Average count per sample")
    plt.title("Average Positives and Negatives per Sample")
    plt.legend()
    plt.savefig(os.path.join(save_dir, "dataset_avg_pos_neg.png"))
    plt.close()

    print(f"Dataset visualizations saved to {save_dir}")

def save_dataset_info(train_samples, valid_samples, test_samples, save_dir):
    """
    Save detailed dataset information: split sizes, average number of positives/negatives per sample, etc.
    """
    def compute_stats(samples):
        num_samples = len(samples)
        num_positives = [len(s.texts) - 1 for s in samples]  # assuming first text is query
        num_negatives = []
        for s in samples:
            # Triplet or multiple negatives handling
            if len(s.texts) > 2:
                num_negatives.append(len(s.texts) - 2)  # triplet: 1 query + 1 pos + n neg
            else:
                num_negatives.append(0)  # multiple_negatives_ranking may have 1 query + 1 pos

        return {
            "num_samples": num_samples,
            "avg_positives_per_sample": np.mean(num_positives) if num_positives else 0,
            "avg_negatives_per_sample": np.mean(num_negatives) if num_negatives else 0,
            "total_positives": np.sum(num_positives),
            "total_negatives": np.sum(num_negatives)
        }

    train_stats = compute_stats(train_samples)
    valid_stats = compute_stats(valid_samples)
    test_stats = compute_stats(test_samples)

    df_info = pd.DataFrame([
        {"split": "train", **train_stats},
        {"split": "valid", **valid_stats},
        {"split": "test", **test_stats}
    ])

    os.makedirs(save_dir, exist_ok=True)
    df_info.to_csv(os.path.join(save_dir, "dataset_info.csv"), index=False)
    print(f"Dataset info saved to {os.path.join(save_dir, 'dataset_info.csv')}")


def visualize_metrics(metrics, save_path):
    values = np.array(list(metrics.values()))
    max_val = max(values)
    if max_val > 1.0:
        values = values / max_val
    plt.figure(figsize=(8,4))
    plt.bar(list(metrics.keys()), values, color='skyblue')
    plt.xticks(rotation=45)
    plt.title("Metrics (normalized)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# =====================
# Main training
# =====================
def main():
    cfg = load_config()

    # Make folders
    os.makedirs(cfg["logging"]["log_dir"], exist_ok=True)
    os.makedirs(cfg["logging"]["log_dir"], exist_ok=True)
    os.makedirs(cfg["training"]["output_dir"], exist_ok=True)

    # Setup logging
    setup_logging(cfg["logging"]["log_dir"])
    logging.info("Starting training...")

    # Load dataset
    samples = load_dataset(cfg)
    train_samples, valid_samples, test_samples = split_dataset(samples, cfg["dataset"]["split"])
    visualize_dataset(train_samples, valid_samples, test_samples, cfg["logging"]["log_dir"])
    save_dataset_info(train_samples, valid_samples, test_samples, cfg["logging"]["log_dir"])
    logging.info(f"Dataset info saved. Train: {len(train_samples)}, Valid: {len(valid_samples)}, Test: {len(test_samples)}")

    # Load model
    model = SentenceTransformer(cfg["model"]["name"])
    model.max_seq_length = cfg["dataset"]["max_seq_length"]

    # DataLoader
    train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=cfg["training"]["batch_size"])

    # Loss
    loss_type = cfg["loss"]["type"]
    if loss_type == "multiple_negatives_ranking":
        train_loss = losses.MultipleNegativesRankingLoss(model)
    elif loss_type == "triplet":
        train_loss = losses.TripletLoss(model)
    elif loss_type == "margin":
        train_loss = losses.MarginMSELoss(model)
    else:
        raise ValueError(f"Unknown loss type {loss_type}")

    # Callback to save training loss per epoch
    epoch_losses = []

    # Train
    logging.info("Starting model.fit()...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=cfg["training"]["epochs"],
        warmup_steps=cfg["training"]["warmup_steps"],
        optimizer_params={'lr': float(cfg["training"]["lr"])},
        output_path=cfg["training"]["output_dir"],
        use_amp=cfg["training"]["use_amp"],
        show_progress_bar=True
    )
    logging.info("Training completed.")

    # Save model
    model.save(cfg["training"]["output_dir"])
    logging.info(f"Model saved to {cfg['training']['output_dir']}")

    # Evaluate validation
    metrics_to_compute = cfg["metrics"]["compute"]
    k_list = cfg["metrics"].get("recall_k", [1,5,10])
    val_evaluator = RetrievalEvaluator(valid_samples, metrics=metrics_to_compute, k_list=k_list)
    val_evaluator.compute_embeddings(model)
    val_evaluator.rank_candidates()
    val_metrics = val_evaluator.compute_metrics()
    logging.info(f"Validation Metrics: {val_metrics}")

    val_df = pd.DataFrame([val_metrics])
    val_csv = os.path.join(cfg["logging"]["log_dir"], "validation_metrics.csv")
    val_df.to_csv(val_csv, index=False)
    visualize_metrics(val_metrics, os.path.join(cfg["logging"]["log_dir"], "validation_metrics.png"))

    # Evaluate test
    test_evaluator = RetrievalEvaluator(test_samples, metrics=metrics_to_compute, k_list=k_list)
    test_evaluator.compute_embeddings(model)
    test_evaluator.rank_candidates()
    test_metrics = test_evaluator.compute_metrics()
    logging.info(f"Test Metrics: {test_metrics}")

    test_df = pd.DataFrame([test_metrics])
    test_csv = os.path.join(cfg["logging"]["log_dir"], "test_metrics.csv")
    test_df.to_csv(test_csv, index=False)
    visualize_metrics(test_metrics, os.path.join(cfg["logging"]["log_dir"], "test_metrics.png"))

if __name__ == "__main__":
    main()
