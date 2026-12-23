
import numpy as np
import pandas as pd
from .config import RiskConfig
from .base import  BaseStressTest
from typing import Callable


class DistributionStress(BaseStressTest):
    """Stress-test suite that evaluates model robustness under input perturbations.

    Supports four feature-level stress scenarios:
    - Gaussian white noise on numeric features
    - Additive distribution shifts scaled by feature standard deviation
    - Categorical corruption by replacing values with alternative categories
    - Controlled missingness injection (NaN)

    Each test computes baseline scores, perturbs features across a grid of
    severities defined by ``self.cfg.steps``, and summarizes absolute score drops.
    """

    def __init__(
        self,
        predict_proba_fn: Callable = lambda X: X,
        metric_fn: dict | None = None,
        cfg: RiskConfig | None = None,
    ) -> None:
        """Initialize the distribution stress tester.

        Args:
            predict_proba_fn: Callable returning predicted probabilities for input ``X``.
            metric_fn: Dictionary of metrics as callables.
            cfg: configuration as RiskConfig.
        """
        super().__init__(predict_proba_fn, metric_fn, cfg)


    def _summarize_results(
        self,
        rows: list[dict],
        meta_cols: list[str],
        score_orig: dict,
    ) -> pd.DataFrame:
        """Flatten stress-test rows and compute absolute drops vs. baseline scores.

        Args:
            rows: List of dictionaries containing metadata columns and a ``scores`` dict.
            meta_cols: Column names to preserve from each row (e.g., feature, severity).
            score_orig: Baseline metric scores keyed by metric name.

        Returns:
            DataFrame combining metadata, flattened metric scores, and ``<metric>_drop``
            columns equal to ``|score - score_orig[metric]|``.
        """
        
        stress = pd.DataFrame(rows)
        # Expand nested score dictionaries into separate columns.
        scores_df = pd.json_normalize(stress["scores"])
        r = pd.concat([stress[meta_cols], scores_df], axis=1)

        # Track absolute magnitude of change relative to unperturbed baseline.
        for k, orig_val in score_orig.items():
            if k in r.columns:
                r[f"{k}_drop"] = np.abs(r[k] - orig_val)
        return r


    def _evaluate_pass(self, df: pd.DataFrame) -> bool:
        """Determine whether all metric drops stay within ``self.cfg.threshold``.

        Args:
            df: Summarized stress-test DataFrame containing ``*_drop`` columns.

        Returns:
            ``True`` if no drop column exceeds the configured threshold (or if no
            drop columns exist), otherwise ``False``.
        """
        drop_cols = [c for c in df.columns if c.endswith("_drop")]
        if not drop_cols:
            return True
        exceeded = (df[drop_cols] > self.cfg.threshold).to_numpy()
        return not bool(exceeded.any())


    def run_white_noise_test(
        self,
        X,
        y,
        feature_list,
        noise_levels=(0.05, 1.0),
    ) -> pd.DataFrame:
        """Evaluate sensitivity to zero-mean Gaussian noise on selected features.

        Noise standard deviation for each feature is ``level * X[col].std()``.

        Args:
            X: Feature DataFrame.
            y: Ground-truth labels (passed to baseline scoring).
            feature_list: Iterable of column names to perturb one at a time.
            noise_levels: ``(min_level, max_level)`` range sampled linearly in
                ``self.cfg.steps`` steps.

        Returns:
            Summary DataFrame with feature, noise level, scores, and score drops.
        """
        _, y_pred = self.predict(X)    
        score_orig = self.eval_performance(y_pred,y)


        def apply_noise(col: str, level: float) -> pd.DataFrame:
            """Return a copy of ``X`` with Gaussian noise added to ``col``."""
            X_n = X.copy()
            std = float(X[col].std())
            sigma = level * std
            noise = np.random.normal(loc=0.0, scale=sigma, size=len(X_n))
            X_n[col] = X_n[col] + noise
            return X_n

        levels = np.linspace(noise_levels[0], noise_levels[1], self.cfg.steps).tolist()
        rows = []
        for col in feature_list:
            for lvl in levels:
                X_noisy = apply_noise(col, lvl)
                y_probs, y_pred = self.predict(X_noisy)
                # Note: matches original call signature (single-arg evaluation).
                score = self.eval_performance(y_pred)
                rows.append({"feature": col, "noise_level": lvl, "scores": score})

        return self._summarize_results(
            rows, meta_cols=["feature", "noise_level"], score_orig=score_orig
        )


    def run_distribution_shift_test(
        self,
        X,
        y,
        features,
        shifts=(0.05, 2.0),
    ) -> pd.DataFrame:
        """Evaluate sensitivity to constant location shifts on selected features.

        Each feature is shifted by ``shift * X[col].std()``.

        Args:
            X: Feature DataFrame.
            y: Ground-truth labels used for metric evaluation.
            features: Iterable of column names to shift one at a time.
            shifts: ``(min_shift, max_shift)`` range sampled linearly in
                ``self.cfg.steps`` steps.

        Returns:
            Summary DataFrame with feature, shift magnitude, scores, and score drops.
        """
        _, y_pred = self.predict(X)    
        score_orig = self.eval_performance(y_pred,y)


        def shift_distribution_feature(feature_name, shift):
            """Return a copy of ``X`` with a scaled additive shift on ``feature_name``."""
            std = X[feature_name].std()
            X_s = X.copy()
            X_s[feature_name] = X_s[feature_name] + shift * std
            return X_s

        shift_level = np.linspace(shifts[0], shifts[1], self.cfg.steps).tolist()
        rows = []

        for col in features:
            for v in shift_level:
                X_shifted = shift_distribution_feature(col, shift=v)
                y_probs, y_pred = self.predict(X_shifted)
                score = self.eval_performance(y_pred, y)
                rows.append({"feature": col, "shift": v, "scores": score})
        return self._summarize_results(
            rows, meta_cols=["feature", "shift"], score_orig=score_orig
        )


    def run_category_noise_test(
        self,
        X,
        y,
        feature_list,
        corruption_rates=(0.05, 0.5),
    ) -> pd.DataFrame:
        """Evaluate sensitivity to replacing categorical values with other categories.

        Args:
            X: Feature DataFrame.
            y: Ground-truth labels used for metric evaluation.
            feature_list: Iterable of categorical column names to corrupt.
            corruption_rates: ``(min_rate, max_rate)`` fraction of rows to replace,
                sampled linearly in ``self.cfg.steps`` steps.

        Returns:
            Summary DataFrame with feature, corruption rate, scores, and score drops.
        """
        _, y_pred = self.predict(X)    
        score_orig = self.eval_performance(y_pred,y)

        def sample_perturbed_series(col: str, rate: float) -> np.ndarray:
            """Swap a fraction ``rate`` of values in ``col`` for distinct alternatives."""
            src = np.array(X[col].to_numpy(copy=True), dtype=object, copy=True)
            n = len(src)
            k = int(round(np.clip(rate, 0.0, 1.0) * n))
            if k == 0 or n == 0:
                return src

            # Need at least two distinct non-null values to perform swaps.
            values = pd.Series(src).dropna().unique()
            if len(values) <= 1:
                return src

            out = src.copy()
            idx = np.random.choice(n, size=k, replace=False)
            orig_vals = out[idx]

            replacement = np.empty(k, dtype=object)
            for pos_in_idx, val in enumerate(orig_vals):
                # Exclude the current value so the sampled row actually changes.
                candidates = values if pd.isna(val) else values[values != val]
                if len(candidates) == 0:
                    replacement[pos_in_idx] = val
                else:
                    replacement[pos_in_idx] = np.random.choice(candidates)

            out[idx] = replacement
            return out

        levels = np.linspace(
            corruption_rates[0], corruption_rates[1], self.cfg.steps
        ).tolist()
        rows = []

        for col in feature_list:
            for rate in levels:
                X_pert = X.copy(deep=True)
                X_pert[col] = sample_perturbed_series(col, rate)
                y_probs, y_pred = self.predict(X_pert)
                score = self.eval_performance(y_pred, y)
                rows.append({"feature": col, "corruption_rate": rate, "scores": score})

        return self._summarize_results(
            rows, meta_cols=["feature", "corruption_rate"], score_orig=score_orig
        )


    def run_missingness_test(
        self,
        X,
        y,
        feature_list,
        missing_rates=(0.05, 0.25)
    ) -> pd.DataFrame:
        """Evaluate sensitivity to injecting ``np.nan`` values into features.


        Args:
            X: Feature DataFrame.
            y: Ground-truth labels used for metric evaluation.
            feature_list: Iterable of column names to mask with ``NaN``.
            missing_rates: ``(min_rate, max_rate)`` fraction of rows to set to ``NaN``,
                sampled linearly in ``self.cfg.steps`` steps.
            random_state: Optional seed for reproducible missingness masks.

        Returns:
            Summary DataFrame with feature, missing rate, scores, and score drops.
        """
        _, y_pred = self.predict(X)    
        score_orig = self.eval_performance(y_pred,y)
        rng = np.random.default_rng()

        def apply_missingness(col: str, rate: float) -> pd.DataFrame:
            """Return a deep copy of ``X`` with a fraction ``rate`` of ``col`` set to NaN."""
            X_m = X.copy(deep=True)
            n = len(X_m)
            k = int(round(np.clip(rate, 0.0, 1.0) * n))
            if k == 0 or n == 0:
                return X_m

            idx = rng.choice(n, size=k, replace=False)
            # Cast to object first so integer/bool columns can hold np.nan safely.
            col_vals = X_m[col].to_numpy(dtype=object, copy=True)
            col_vals[idx] = np.nan
            X_m[col] = col_vals
            return X_m

        levels = np.linspace(missing_rates[0], missing_rates[1], self.cfg.steps).tolist()
        rows = []

        for col in feature_list:
            for rate in levels:
                X_missing = apply_missingness(col, rate)
                _, y_pred = self.predict(X_missing)
                score = self.eval_performance(y_pred, y)
                rows.append({"feature": col, "missing_rate": rate, "scores": score})

        return self._summarize_results(
            rows, meta_cols=["feature", "missing_rate"], score_orig=score_orig
        )