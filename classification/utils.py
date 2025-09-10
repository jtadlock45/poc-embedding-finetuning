import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModel

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encodings = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in encodings.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item


class EmbeddingClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding_model = AutoModel.from_pretrained(config["model"]["name"])
        if config["model"]["freeze_embedding"]:
            for param in self.embedding_model.parameters():
                param.requires_grad = False
        self.classifier = nn.Linear(self.embedding_model.config.hidden_size, config["dataset"]["num_classes"])
    def forward(self, input_ids, attention_mask):
        outputs = self.embedding_model(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state[:,0,:]  # CLS token
        logits = self.classifier(embeddings)
        return logits
