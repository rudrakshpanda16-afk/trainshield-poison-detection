import numpy as np


class LossMonitor:
    """
    Stage 3: Training loss dynamics anomaly detection.
    """

    def __init__(self):
        pass

    def compute_mean_loss(self, losses):
        return np.mean(losses)

    def compute_variance(self, losses):
        return np.var(losses)

    def compute_slope(self, losses):
        """
        Measures how fast loss decreases.
        Negative slope = learning.
        Near-zero or positive slope = suspicious.
        """
        x = np.arange(len(losses))
        y = np.array(losses)

        if len(losses) < 2:
            return 0.0

        slope = np.polyfit(x, y, 1)[0]
        return slope

    def normalize(self, arr):
        arr = np.array(arr)
        return (arr - arr.min()) / (np.ptp(arr) + 1e-8)

    def fit(self, loss_history):
        """
        loss_history:
        { sample_id : [loss_epoch1, loss_epoch2, ...] }
        """

        sample_ids = []
        mean_losses = []
        variances = []
        slopes = []

        for sid, losses in loss_history.items():
            sample_ids.append(sid)
            mean_losses.append(self.compute_mean_loss(losses))
            variances.append(self.compute_variance(losses))
            slopes.append(self.compute_slope(losses))

        mean_norm = self.normalize(mean_losses)
        var_norm = self.normalize(variances)

        # Slope: higher is worse (less learning)
        slope_norm = self.normalize(slopes)

        # Final loss-based anomaly score
        mean_losses = np.array(mean_losses)
        variances = np.array(variances)

        # normalize
        mean_norm = (mean_losses - mean_losses.min()) / (np.ptp(mean_losses) + 1e-8)
        var_norm = (variances - variances.min()) / (np.ptp(variances) + 1e-8)

        # weighted loss anomaly score
        final_loss_score = 0.7 * mean_norm + 0.3 * var_norm

        return np.array(sample_ids), final_loss_score
