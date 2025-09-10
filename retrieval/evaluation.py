import os
import yaml
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from retrieval_evaluator import RetrievalEvaluator

# =====================
# Utility functions
# =====================
def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_model(model_path, local_only=False):
    """
    Load a SentenceTransformer model.
    - local_only=True: must exist locally
    - local_only=False: can be HF Hub model
    """
    if os.path.exists(model_path) and os.path.isdir(model_path):
        return SentenceTransformer(model_path)
    elif local_only:
        raise ValueError(f"Model path '{model_path}' does not exist locally.")
    else:
        # HF hub model
        return SentenceTransformer(model_path)

def compute_metrics_for_model(model, samples, cfg):
    evaluator = RetrievalEvaluator(
        samples,
        metrics=cfg["metrics"]["compute"],
        k_list=cfg["metrics"].get("recall_k", [1,5,10])
    )
    evaluator.compute_embeddings(model)
    evaluator.rank_candidates()
    return evaluator.compute_metrics()

def visualize_metrics_comparison(metrics_base, metrics_finetuned, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    labels = list(metrics_base.keys())
    base_values = list(metrics_base.values())
    ft_values = list(metrics_finetuned.values())

    # Normalize values >1 to avoid chart distortion
    all_values = base_values + ft_values
    max_val = max(all_values)
    if max_val > 1.0:
        base_values = [v/max_val for v in base_values]
        ft_values = [v/max_val for v in ft_values]

    x = range(len(labels))
    width = 0.35
    plt.figure(figsize=(10,5))
    plt.bar([i - width/2 for i in x], base_values, width, label="Base Model", color="skyblue")
    plt.bar([i + width/2 for i in x], ft_values, width, label="Fine-Tuned Model", color="orange")
    plt.xticks(x, labels, rotation=45)
    plt.ylabel("Metric Value (normalized)")
    plt.title("Base vs Fine-Tuned Model Metrics Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "metrics_comparison.png"))
    plt.close()

# =====================
# Main Evaluation
# =====================
def main():
    cfg = load_config()

    # Load dataset
    samples = []
    if cfg["dataset"]["type"] == "csv":
        import pandas as pd
        from sentence_transformers import InputExample
        df = pd.read_csv(cfg["dataset"]["path"], delimiter=cfg["dataset"]["delimiter"])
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
    else:
        # HF dataset
        from datasets import load_dataset as hf_load
        from sentence_transformers import InputExample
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

    # Load models
    print("Loading base model...")
    model_base = load_model(cfg["evaluation"]["base_model_name"], local_only=False)
    print("Loading fine-tuned model...")
    model_ft = load_model(cfg["evaluation"]["finetuned_model_path"], local_only=True)

    # Compute metrics
    print("Evaluating base model...")
    metrics_base = compute_metrics_for_model(model_base, samples, cfg)
    print("Base model metrics:", metrics_base)

    print("Evaluating fine-tuned model...")
    metrics_ft = compute_metrics_for_model(model_ft, samples, cfg)
    print("Fine-tuned model metrics:", metrics_ft)

    # Save CSV
    os.makedirs(cfg["evaluation"]["save_dir"], exist_ok=True)
    df_metrics = pd.DataFrame([metrics_base, metrics_ft], index=["base_model","fine_tuned"])
    df_metrics.to_csv(os.path.join(cfg["evaluation"]["save_dir"], "metrics_comparison.csv"))
    print(f"Metrics saved to {os.path.join(cfg['evaluation']['save_dir'], 'metrics_comparison.csv')}")

    # Visualize comparison
    visualize_metrics_comparison(metrics_base, metrics_ft, cfg["evaluation"]["save_dir"])
    print(f"Metrics comparison chart saved to {cfg['evaluation']['save_dir']}")

if __name__ == "__main__":
    main()
