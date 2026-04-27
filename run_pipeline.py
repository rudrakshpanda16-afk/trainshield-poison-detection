import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
import argparse

# Dataset
from data.loaders import get_dataset

# Attacks
from attacks.label_flip import LabelFlippedDataset
from attacks.badnets import BadNetsDataset

# Training
from train import train

# Detection
from detection.data_anomaly import DataAnomalyDetector
from detection.feature_clustering import FeatureClusterDetector
from detection.loss_monitor import LossMonitor

# Scoring
from scoring.risk_scorer import UnifiedRiskScorer


# =========================
# Metrics
# =========================
def compute_metrics(flagged, poisoned):
    tp = len(flagged & poisoned)
    fp = len(flagged - poisoned)
    fn = len(poisoned - flagged)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return precision, recall, f1


# =========================
# Main Pipeline
# =========================
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attack",
        type=str,
        default="label_flip",
        choices=["label_flip", "badnets"]
    )
    args = parser.parse_args()

    dataset_name = "cifar10"   # ✅ changed to CIFAR-10
    batch_size = 64

    print("\n=== Phase 1: Loading Dataset ===")
    dataset, meta = get_dataset(dataset_name, train=True)

    print("Dataset:", dataset_name)
    print("Dataset size:", len(dataset))

    # =========================
    # Phase 3: Poison Injection
    # =========================
    print("\n=== Phase 3: Injecting Poison Attack ===")

    if args.attack == "label_flip":

        poisoned_dataset = LabelFlippedDataset(
            dataset,
            flip_fraction=0.15,   # slightly higher for CIFAR
            num_classes=meta["num_classes"]
        )

    elif args.attack == "badnets":

        poisoned_dataset = BadNetsDataset(
            base_dataset=dataset,
            poison_fraction=0.15,
            target_label=0,
            trigger_size=3,
            trigger_value=1.0
        )

    poisoned_ids = poisoned_dataset.get_poisoned_ids()

    print("Attack type:", args.attack)
    print("Total poisoned samples:", len(poisoned_ids))

    loader = DataLoader(
        poisoned_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # =========================
    # Phase 2: Training
    # =========================
    print("\n=== Phase 2: Training Model ===")

    model, loss_history = train(loader, meta["num_classes"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================
    # Phase 4: Data Anomaly Detection
    # =========================
    print("\n=== Phase 4: Data Anomaly Detection ===")

    data_detector = DataAnomalyDetector(contamination=0.15)
    data_ids, data_scores = data_detector.fit(loader)

    data_dict = {int(i): float(s) for i, s in zip(data_ids, data_scores)}

    # =========================
    # Phase 5: Feature Clustering
    # =========================
    print("\n=== Phase 5: Feature Clustering ===")

    feature_detector = FeatureClusterDetector(num_clusters=meta["num_classes"])

    feat_ids, labels, feat_scores, clusters = feature_detector.fit(
        model,
        loader,
        device=device
    )

    feat_dict = {int(i): float(s) for i, s in zip(feat_ids, feat_scores)}

    # =========================
    # Phase 6: Loss Monitoring
    # =========================
    print("\n=== Phase 6: Loss Monitoring ===")

    loss_monitor = LossMonitor()
    loss_ids, loss_scores = loss_monitor.fit(loss_history)

    loss_dict = {int(i): float(s) for i, s in zip(loss_ids, loss_scores)}

    # =========================
    # Phase 7: Unified Risk Scoring
    # =========================
    print("\n=== Phase 7: Unified Risk Scoring ===")

    scorer = UnifiedRiskScorer(
        alpha=0.1,
        beta=0.6,
        gamma=0.3
    )

    risk_scores = scorer.compute_risk(
        data_dict,
        feat_dict,
        loss_dict
    )

    # =========================
    # Top-K Flagging
    # =========================
    k = int(0.20 * len(risk_scores))  # slightly higher for CIFAR

    sorted_scores = sorted(
        risk_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    flagged = {sid for sid, _ in sorted_scores[:k]}

    print("Total flagged samples:", len(flagged))

    # =========================
    # Evaluation
    # =========================
    print("\n=== Evaluation Metrics ===")

    precision, recall, f1 = compute_metrics(flagged, poisoned_ids)

    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-score: {f1:.3f}")

    # =========================
    # Plot Risk Distribution
    # =========================
    print("\n=== Generating Plot ===")

    clean_scores = [risk_scores[i] for i in risk_scores if i not in poisoned_ids]
    poison_scores = [risk_scores[i] for i in poisoned_ids if i in risk_scores]

    plt.figure()
    plt.hist(clean_scores, bins=50, alpha=0.6, label="Clean")
    plt.hist(poison_scores, bins=50, alpha=0.6, label="Poisoned")
    plt.xlabel("Risk Score")
    plt.ylabel("Frequency")
    plt.title(f"CIFAR-10 Risk Distribution ({args.attack})")
    plt.legend()
    plt.show()

    print("\n=== Pipeline Completed ===")


if __name__ == "__main__":
    main()