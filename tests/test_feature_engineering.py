import numpy as np
import pandas as pd

from src.feature_engineering import TargetLabelGenerator, TextEmbeddingGenerator


def test_tfidf_empty_vocabulary_returns_zero_matrix():
    gen = TextEmbeddingGenerator(use_pretrained=False)
    emb = gen.generate_embeddings(["the and of", ""])
    assert emb.shape == (2, 384)
    assert np.all(emb == 0)


def test_similarity_features_use_shared_vocabulary():
    gen = TextEmbeddingGenerator(use_pretrained=False)
    same = gen.compute_similarity_features(
        ["openssh preauth buffer overflow exploit"],
        ["openssh preauth buffer overflow advisory"],
    )
    disjoint = gen.compute_similarity_features(
        ["openssh preauth buffer overflow exploit"],
        ["apache mod_proxy header smuggling"],
    )
    assert same["poc_intel_max_similarity"] > disjoint["poc_intel_max_similarity"]


def test_target_labels_leave_last_week_nan_and_handle_ties():
    df = pd.DataFrame({
        "honeypot_total_attacks": [10, 10, 10, 50, 100],
        "cve_critical_count": [1, 1, 1, 5, 10],
    })
    labeled = TargetLabelGenerator().generate_risk_labels(df)
    assert pd.isna(labeled["next_week_risk_level"].iloc[-1])
    assert pd.isna(labeled["next_week_elevated_risk"].iloc[-1])
    assert labeled["next_week_risk_level"].iloc[:-1].notna().all()
