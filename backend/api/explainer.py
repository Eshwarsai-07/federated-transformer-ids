import os
import json
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import shap
from pathlib import Path


class TransformerClassifierWrapper(nn.Module):
    """
    Wraps DualHeadRiskTransformer to return only classification logits (batch, 4)
    for GradientExplainer gradient computation.
    """
    def __init__(self, full_model):
        super().__init__()
        self.model = full_model

    def forward(self, x):
        logits, _, _ = self.model(x)
        return logits


class SHAPExplainerService:
    def __init__(
        self,
        model,
        preprocessor,
        class_names: list[str],
        background_path: str | Path,
        device: torch.device
    ):
        self.full_model = model
        self.preprocessor = preprocessor
        self.class_names = class_names
        self.device = device

        # Logit wrapper for PyTorch model
        self.wrapper = TransformerClassifierWrapper(self.full_model).to(self.device)
        self.wrapper.eval()

        # Load background dataset (100 representative samples)
        bg_array = np.load(background_path)
        self.bg_tensor = torch.tensor(
            bg_array,
            dtype=torch.float32,
            device=self.device
        )

        # Initialize GradientExplainer
        self.explainer = shap.GradientExplainer(
            self.wrapper,
            self.bg_tensor
        )

        # Precompute background expected values (baseline logits)
        with torch.no_grad():
            bg_logits = self.wrapper(self.bg_tensor)
            self.expected_values = bg_logits.mean(dim=0).cpu().numpy().tolist()

        # Build precise mapping from 122 transformed feature names to 41 raw features
        self.raw_features = list(preprocessor.feature_names_in_)
        transformed_names = list(preprocessor.get_feature_names_out())
        self.feature_to_indices: dict[str, list[int]] = {
            rf: [] for rf in self.raw_features
        }

        for idx, tname in enumerate(transformed_names):
            clean_name = tname.replace("num__", "").replace("cat__", "")
            matched = False
            for rf in self.raw_features:
                if clean_name == rf or clean_name.startswith(rf + "_"):
                    self.feature_to_indices[rf].append(idx)
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Unmatched transformed feature: {tname}")

        assert sum(len(idxs) for idxs in self.feature_to_indices.values()) == 122, (
            "Feature index mapping does not cover all 122 transformed features."
        )

    def explain(
        self,
        raw_flow: dict[str, Any],
        transformed_tensor: torch.Tensor,
        predicted_class: str,
        confidence: float,
        target_class: str | None = None,
        anomaly_detected: bool = False,
        anomaly_score: float = 0.0,
        ood_threshold: float = 2.25292
    ) -> dict[str, Any]:
        """
        Generates SHAP feature attributions for a single network flow.
        """
        # Determine target class index
        if target_class is None:
            explanation_target = predicted_class
        else:
            if target_class not in self.class_names:
                raise ValueError(
                    f"Invalid target_class '{target_class}'. Must be one of: {self.class_names}"
                )
            explanation_target = target_class

        target_idx = self.class_names.index(explanation_target)

        # Run GradientExplainer on transformed_tensor (shape: [1, 122])
        # GradientExplainer returns ndarray of shape (1, 122, 4) or list of 4 arrays of shape (1, 122)
        shap_raw = self.explainer.shap_values(transformed_tensor)

        if isinstance(shap_raw, list):
            target_shap = np.asarray(shap_raw[target_idx])[0]  # shape (122,)
        elif isinstance(shap_raw, np.ndarray):
            if shap_raw.ndim == 3:
                # Shape (1, 122, 4)
                target_shap = shap_raw[0, :, target_idx]  # shape (122,)
            elif shap_raw.ndim == 2:
                target_shap = shap_raw[0]
            else:
                raise RuntimeError(f"Unexpected SHAP array shape: {shap_raw.shape}")
        else:
            raise RuntimeError(f"Unexpected SHAP output type: {type(shap_raw)}")

        # Aggregate 122 transformed attributions into 41 original network features
        aggregated_shap: dict[str, float] = {}
        for rf in self.raw_features:
            indices = self.feature_to_indices[rf]
            total_attr = float(np.sum(target_shap[indices]))
            aggregated_shap[rf] = total_attr

        # Rank original features by absolute SHAP magnitude
        sorted_features = sorted(
            aggregated_shap.items(),
            key=lambda item: abs(item[1]),
            reverse=True
        )

        top_5 = sorted_features[:5]

        top_features_list = []
        for feat_name, shap_val in top_5:
            raw_val = raw_flow.get(feat_name, None)
            # Make numpy types JSON serializable
            if hasattr(raw_val, "item"):
                raw_val = raw_val.item()

            if shap_val > 0:
                contribution = f"Increases classification score of {explanation_target}"
            elif shap_val < 0:
                contribution = f"Decreases classification score of {explanation_target}"
            else:
                contribution = f"Neutral impact on classification score of {explanation_target}"

            top_features_list.append({
                "feature": feat_name,
                "raw_value": raw_val,
                "shap_value": round(shap_val, 6),
                "contribution": contribution
            })

        # Zero-day context disclaimer
        if anomaly_detected:
            disclaimer = (
                "Alert: Traffic flow is flagged as an out-of-distribution anomaly / potential zero-day attack. "
                f"SHAP feature attributions reflect proximity to the known class '{explanation_target}', "
                "and do not constitute definitive causal proof of an unknown threat."
            )
        else:
            disclaimer = (
                f"SHAP feature attributions explain the neural network's logit attribution for class '{explanation_target}' "
                "relative to baseline training distributions."
            )

        base_val = float(self.expected_values[target_idx])

        return {
            "success": True,
            "predicted_class": predicted_class,
            "confidence": float(confidence),
            "explanation_target": explanation_target,
            "base_value": round(base_val, 6),
            "top_features": top_features_list,
            "zero_day_context": {
                "anomaly_detected": bool(anomaly_detected),
                "anomaly_score": round(float(anomaly_score), 4),
                "ood_threshold": round(float(ood_threshold), 4),
                "disclaimer": disclaimer
            }
        }
