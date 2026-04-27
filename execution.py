from trainshield.scoring.risk_scorer import UnifiedRiskScorer

scorer = UnifiedRiskScorer(
    alpha=0.1,
    beta=0.7,
    gamma=0.2,
    threshold=0.20
)

data_dict = scorer.align_scores(data_ids, A_data)
feat_dict = scorer.align_scores(feat_ids, A_feat)
loss_dict = scorer.align_scores(loss_ids, A_loss)

risk_scores = scorer.compute_risk(
    data_dict,
    feat_dict,
    loss_dict
)

flagged_samples = scorer.flag_samples(risk_scores)

print("Total flagged samples:", len(flagged_samples))