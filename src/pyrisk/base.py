from dataclasses import dataclass
from abc import ABC, abstractmethod
from .config import RiskConfig
from typing import Callable




class BaseStressTest(ABC):
    """
    Base class for stress testing classes implementations
    """
    def __init__(self, predict_proba_fn: Callable = lambda X: X, metric_fn: dict | None = None, cfg: RiskConfig | None = None) -> None:    
        self.predict_proba_fn = predict_proba_fn
        self.metric_fns = metric_fn
        self.cfg =cfg
    
    
    def predict(self,X_val, threshold = 0.5):
        """
        Predict model performance on X_val with a given threshold separatting decision boundary
        """
        y_probs = self.predict_proba_fn(X_val)[:, 1]        
        y_pred = (y_probs >= threshold).astype(int)
        return y_probs, y_pred
        
    
    def eval_performance(self,y_pred,y):
        """
        Evaluate model performance by computing metrics defined in metric_fns dictionary of callables
        """
        scores = []
        metrics = []
        for metric, fun in self.metric_fns.items():
            scores.append(fun(y_pred,y))
            metrics.append(metric)
        return dict(zip(metrics, scores))