import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
from utils import TextDataset, EmbeddingClassifier
# Hugging Face datasets
from datasets import load_dataset

# ------------------------------
# Directories and timestamp
# ------------------------------
os.makedirs("logs", exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = f"logs/train_{timestamp}.log"
model_save_path = f"saved_models/fine_tuned_model_{timestamp}"

def log(message):
    print(message)
    with open(log_file, "a") as f:
        f.write(message + "\n")

# ------------------------------
# Load config
# ------------------------------
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

device = config["training"]["device"]
if device.lower() == "auto":
    device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------
# Dataset class
# ------------------------------

tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])

def load_data():
    if config["dataset"]["type"] == "huggingface":
        dataset_name = config["dataset"]["name"]
        dataset = load_dataset(dataset_name)
        # Split train into train/val
        train_val_texts = dataset["train"][config["dataset"]["text_column"]]
        train_val_labels = [label for label in dataset["train"][config["dataset"]["label_column"]]]
        total = len(train_val_texts)
        val_size = int(total * config["dataset"]["val_split"])
        train_size = total - val_size
        full_dataset = TextDataset(train_val_texts, train_val_labels, tokenizer, config["training"]["max_length"])
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

        test_texts = dataset["test"][config["dataset"]["text_column"]]
        test_labels = [label for label in dataset["test"][config["dataset"]["label_column"]]]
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

# ------------------------------
# DataLoaders
# ------------------------------
train_loader = DataLoader(train_dataset, batch_size=config["training"]["batch_size"], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"])
test_loader = DataLoader(test_dataset, batch_size=config["training"]["batch_size"])

# ------------------------------
# Dataset info
# ------------------------------
def save_dataset_info():
    info = {}
    for name, dataset in zip(["train", "val", "test"], [train_dataset, val_dataset, test_dataset]):
        labels = [item["labels"].item() for item in dataset]
        info[name] = {
            "num_samples": len(dataset),
            "label_distribution": {i:int(labels.count(i)) for i in range(config["dataset"]["num_classes"])}
        }
    info_df = pd.DataFrame(info).T
    info_df.to_csv(f"logs/dataset_info_{timestamp}.csv")
    log(f"Dataset info saved to logs/dataset_info_{timestamp}.csv")
    # Plot label distribution
    plt.figure(figsize=(8,5))
    for idx, split in enumerate(info.keys()):
        plt.bar([i+0.2*idx for i in range(config["dataset"]["num_classes"])],
                list(info[split]["label_distribution"].values()), width=0.2, label=split)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title("Label distribution per split")
    plt.xticks(range(config["dataset"]["num_classes"]))
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"logs/label_distribution_{timestamp}.png")
    plt.close()
    log(f"Label distribution plot saved to logs/label_distribution_{timestamp}.png")

save_dataset_info()

# ------------------------------
# Model
# ------------------------------

model = EmbeddingClassifier(config).to(device)

# ------------------------------
# Loss
# ------------------------------
def get_loss_fn(loss_name):
    if loss_name=="CrossEntropyLoss": return nn.CrossEntropyLoss()
    elif loss_name=="LabelSmoothing": return nn.CrossEntropyLoss(label_smoothing=0.1)
    elif loss_name=="BCEWithLogits": return nn.BCEWithLogitsLoss()
    elif loss_name=="FocalLoss":
        class FocalLoss(nn.Module):
            def __init__(self, gamma=2):
                super().__init__()
                self.gamma=gamma
                self.ce = nn.CrossEntropyLoss()
            def forward(self, logits, labels):
                ce_loss = self.ce(logits, labels)
                pt = torch.exp(-ce_loss)
                return ((1-pt)**self.gamma*ce_loss).mean()
        return FocalLoss()
    else: raise NotImplementedError(f"{loss_name} not implemented")

loss_fn = get_loss_fn(config["training"]["loss_fn"])

# ------------------------------
# Optimizer
# ------------------------------
optimizer = optim.Adam([
    {"params": model.embedding_model.parameters(), "lr": float(config["training"]["lr_embedding"])},
    {"params": model.classifier.parameters(), "lr": float(config["training"]["lr_classifier"])}
])

# ------------------------------
# Metrics helper
# ------------------------------
def compute_metrics(y_true, y_pred, metrics_list):
    results={}
    for metric in metrics_list:
        if metric=="accuracy": results["accuracy"]=accuracy_score(y_true,y_pred)
        elif metric=="f1": results["f1"]=f1_score(y_true,y_pred,average="macro")
        elif metric=="precision": results["precision"]=precision_score(y_true,y_pred,average="macro")
        elif metric=="recall": results["recall"]=recall_score(y_true,y_pred,average="macro")
    return results

# ------------------------------
# Evaluation
# ------------------------------
# Training
# ------------------------------
train_losses, val_losses=[],[]
val_metrics_per_epoch=[]

def train():
    model.train()
    for epoch in range(config["training"]["num_epochs"]):
        # ------------------------------
        # Training loop
        # ------------------------------
        total_loss = 0
        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            # Optional: log training loss per step
            if (step + 1) % config["training"]["log_interval"] == 0:
                avg_loss = total_loss / (step + 1)
                log(f"Epoch {epoch+1}, Step {step+1}, Avg Training Loss: {avg_loss:.4f}")

        # ------------------------------
        # End of epoch training loss
        # ------------------------------
        epoch_train_loss = total_loss / len(train_loader)
        log(f"Epoch {epoch+1} finished | Avg Training Loss: {epoch_train_loss:.4f}")

        # ------------------------------
        # Validation evaluation (per epoch)
        # ------------------------------
        if val_loader:
            val_loss, val_metrics = evaluate(val_loader, prefix="Validation", return_loss=True)
            log(f"Epoch {epoch+1} | Avg Validation Loss: {val_loss:.4f} | Metrics: {val_metrics}")

    # ------------------------------
    # Save fine-tuned model after all epochs
    # ------------------------------
    save_path = config["model"]["save_path"]
    os.makedirs(save_path, exist_ok=True)

    # 1️⃣ Save embedding model
    model.embedding_model.save_pretrained(save_path + "/embedding_hf")
    tokenizer.save_pretrained(save_path + "/embedding_hf")

    log(f"Embedding model saved to {save_path}")

    # 2️⃣ Save classifier model
    torch.save(model.classifier.state_dict(),
            os.path.join(save_path, f"classifier_model_{timestamp}.pt"))
    log(f"Classifier model saved to {save_path}/classifier_model.pt")

# ------------------------------
# Evaluation
# ------------------------------
def evaluate(loader=None, prefix="Test", return_loss=False):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating ({prefix})"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if return_loss:
                total_loss += loss_fn(logits, labels).item()

    metrics = compute_metrics(all_labels, all_preds, config["training"]["metrics"])

    # Save results CSV
    metrics_df = pd.DataFrame([metrics])
    metrics_csv = f"logs/{prefix.lower()}_metrics_{timestamp}.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    log(f"{prefix} metrics saved to {metrics_csv}")

    # Confusion matrix visualization
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{prefix} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(f"logs/{prefix.lower()}_confusion_matrix_{timestamp}.png")
    plt.close()
    log(f"{prefix} confusion matrix saved to logs/{prefix.lower()}_confusion_matrix_{timestamp}.png")

    if return_loss:
        val_loss = total_loss / len(loader)
        return val_loss, metrics
    else:
        return metrics


# ------------------------------
# Run
# ------------------------------
if __name__ == "__main__":
    log(f"Training started | Device: {device} | Loss: {config['training']['loss_fn']}")
    train()
    log("Training finished.")
