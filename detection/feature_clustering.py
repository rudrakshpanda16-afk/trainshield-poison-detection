import torch
import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm


class FeatureClusterDetector:
    """
    Stage 2: Feature-space anomaly detection using KMeans clustering
    on model embeddings.
    """

    def __init__(self, num_clusters=10):
        self.num_clusters = num_clusters

    def extract_embeddings(self, model, dataloader, device):
        model.eval()
        embeddings = []
        sample_ids = []
        true_labels = []

        with torch.no_grad():
            for images, labels, ids in tqdm(dataloader, desc="Extracting embeddings"):
                images = images.to(device)
                logits, feats = model(images, return_features=True)

                embeddings.append(feats.cpu().numpy())
                sample_ids.extend(ids.numpy())
                true_labels.extend(labels.numpy())

        embeddings = np.vstack(embeddings)
        return embeddings, np.array(sample_ids), np.array(true_labels)

    def cluster_embeddings(self, embeddings):
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=42)
        cluster_assignments = kmeans.fit_predict(embeddings)
        centroids = kmeans.cluster_centers_
        return cluster_assignments, centroids

    def compute_distances(self, embeddings, cluster_assignments, centroids):
        distances = []
        for i, emb in enumerate(embeddings):
            center = centroids[cluster_assignments[i]]
            distances.append(np.linalg.norm(emb - center))
        distances = np.array(distances)
        return distances

    def normalize_scores(self, distances):
        return (distances - distances.min()) / (np.ptp(distances) + 1e-8)

    def fit(self, model, dataloader, device="cpu"):
        # Step 1: Extract features
        embeddings, sample_ids, labels = self.extract_embeddings(model, dataloader, device)

        # Step 2: Cluster them
        cluster_assignments, centroids = self.cluster_embeddings(embeddings)

        # Step 3: Compute anomaly score = distance to cluster centroid
        distances = self.compute_distances(embeddings, cluster_assignments, centroids)

        # Normalize to [0,1]
        final_scores = self.normalize_scores(distances)

        return sample_ids, labels, final_scores, cluster_assignments
