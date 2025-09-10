import torch
import numpy as np

class RetrievalEvaluator:
    def __init__(self, examples, metrics=["cosine_similarity","recall@k","precision@k","ndcg","mrr"], k_list=[1,5,10], query_index=0, positive_index=1, negative_index=2):
        """
        Custom retrieval evaluator that computes only selected metrics from config.
        """
        self.examples = examples
        self.metrics_to_compute = metrics
        self.k_list = k_list
        self.query_index = query_index
        self.positive_index = positive_index
        self.negative_index = negative_index

        # Prepare dataset
        self.queries = [ex.texts[query_index] for ex in examples]
        self.positives = [ex.texts[positive_index] for ex in examples]
        self.negatives = [ex.texts[negative_index:] for ex in examples]

        # Candidate pool = all positives + all negatives
        self.candidates = list(set(self.positives + [neg for sub in self.negatives for neg in sub]))

    def compute_embeddings(self, model, batch_size=64):
        self.query_emb = model.encode(self.queries, convert_to_tensor=True, show_progress_bar=True, batch_size=batch_size)
        self.candidate_emb = model.encode(self.candidates, convert_to_tensor=True, show_progress_bar=True, batch_size=batch_size)

    def rank_candidates(self):
        sims = torch.nn.functional.cosine_similarity(
            self.query_emb.unsqueeze(1), self.candidate_emb.unsqueeze(0), dim=2
        ).cpu().numpy()

        self.ranks = []
        for i, ex in enumerate(self.examples):
            sim_scores = sims[i]
            sorted_idx = np.argsort(-sim_scores)  # descending
            sorted_candidates = [self.candidates[idx] for idx in sorted_idx]

            positive = self.positives[i]
            rank = sorted_candidates.index(positive) + 1  # 1-based
            self.ranks.append(rank)

        return self.ranks

    def compute_metrics(self):
        ranks = np.array(self.ranks)
        metrics = {}

        if "recall@k" in self.metrics_to_compute:
            for k in self.k_list:
                metrics[f"recall@{k}"] = np.mean(ranks <= k)

        if "precision@k" in self.metrics_to_compute:
            for k in self.k_list:
                metrics[f"precision@{k}"] = np.mean([1 if r <= k else 0 for r in ranks])

        if "mrr" in self.metrics_to_compute:
            metrics["mrr"] = np.mean(1.0 / ranks)

        if "ndcg" in self.metrics_to_compute:
            for k in self.k_list:
                dcg = np.sum(1.0 / np.log2(np.minimum(ranks, k)+1))
                ideal_ranks = np.arange(1, len(ranks)+1)
                idcg = np.sum(1.0 / np.log2(np.minimum(ideal_ranks, k)+1))
                metrics[f"ndcg@{k}"] = dcg / idcg if idcg > 0 else 0.0

        if "cosine_similarity" in self.metrics_to_compute:
            # Stack positive embeddings
            pos_emb = torch.stack([self.candidate_emb[self.candidates.index(p)] for p in self.positives])
            
            # Compute cosine similarity
            cos_sims = torch.nn.functional.cosine_similarity(self.query_emb, pos_emb)
            
            # Mean cosine similarity
            mean_cos_sim = cos_sims.mean().item()
            
            # Normalize to [0,1] to avoid negative values
            mean_cos_sim_normalized = (mean_cos_sim + 1.0) / 2.0
            metrics["mean_cosine_similarity"] = mean_cos_sim_normalized

        return metrics
