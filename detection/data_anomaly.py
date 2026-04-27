import numpy as np
from sklearn.ensemble import IsolationForest
from tqdm import tqdm


class DataAnomalyDetector:
    """
    Stage 1: Data-level anomaly detection using statistical metrics
    and Isolation Forest.
    """

    def __init__(self, contamination=0.1):
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=200,
            random_state=42
        )

    def extract_features(self, dataloader):
        """
        Flatten images and compute simple statistical features.
        """
        features = []
        sample_ids = []

        for images, labels, ids in tqdm(dataloader, desc="Extracting features"):
            batch = images.view(images.size(0), -1)  # flatten
            batch_np = batch.numpy()
            features.append(batch_np)
            sample_ids.extend(ids.numpy())

        features = np.vstack(features)
        return features, np.array(sample_ids)

    def compute_z_scores(self, features):
        """
        Compute per-sample z-score magnitude.
        """
        mean = features.mean(axis=1)
        std = features.std(axis=1)
        z_scores = np.abs((mean - mean.mean()) / (mean.std() + 1e-8))
        return z_scores

    def fit(self, dataloader):
        """
        Fit the Isolation Forest and compute anomaly scores.
        """
        features, sample_ids = self.extract_features(dataloader)

        # Z-score anomaly
        z_scores = self.compute_z_scores(features)

        # Isolation Forest anomaly score (lower score → more anomalous)
        iso_scores = -self.model.fit(features).score_samples(features)

        # Normalize both to [0,1]
        z_norm = (z_scores - z_scores.min()) / (np.ptp(z_scores) + 1e-8)
        iso_norm = (iso_scores - iso_scores.min()) / (np.ptp(iso_scores) + 1e-8)

        # Final Stage-1 score
        final_scores = 0.4 * z_norm + 0.6 * iso_norm

        return sample_ids, final_scores
