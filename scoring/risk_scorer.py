import numpy as np


class UnifiedRiskScorer:
    """
    Phase 7: Combines anomaly scores from all detection stages
    into a unified risk score and flags poisoned samples.
    """

    def __init__(self, alpha=0.1, beta=0.7, gamma=0.2, threshold=0.20):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.threshold = threshold

    def align_scores(self, ids, scores):
        """
        Converts (ids, scores) into a dictionary.
        """
        return {int(i): float(s) for i, s in zip(ids, scores)}

    def compute_risk(
        self,
        data_scores,
        feature_scores,
        loss_scores
    ):
        """
        All inputs are dictionaries: {sample_id : score}
        """

        risk_scores = {}

        common_ids = set(data_scores.keys()) & \
                     set(feature_scores.keys()) & \
                     set(loss_scores.keys())

        for sid in common_ids:
            risk = (
                self.alpha * data_scores[sid] +
                self.beta * feature_scores[sid] +
                self.gamma * loss_scores[sid]
            )
            risk_scores[sid] = risk

        return risk_scores

    def flag_samples(self, risk_scores):
        """
        Flags samples whose risk exceeds threshold.
        """
        # Flag top 10% highest risk samples
        k = int(0.1 * len(risk_scores))

        sorted_scores = sorted(
            risk_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        flagged = {sid for sid, score in risk_scores.items() if score > 0.23}

        print("Total flagged samples:", len(flagged))
        return flagged