"""The models everything else has to beat."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..registry import model


class SklearnModel:
    """Wraps any scikit-learn classifier. `columns` limits what it sees."""

    def __init__(self, estimator, columns=None):
        self.estimator = estimator
        self.columns = columns

    def _pick(self, X):
        return X[self.columns] if self.columns else X

    def fit(self, X, y):
        self.estimator.fit(self._pick(X), y)
        return self

    def predict_pd(self, X):
        return self.estimator.predict_proba(self._pick(X))[:, 1]


class FirstColumn(SklearnModel):
    """The old rule: one cutoff on one variable, the dataset's first column."""

    def fit(self, X, y):
        self.columns = [X.columns[0]]
        return super().fit(X, y)


class MonotoneBoosting(SklearnModel):
    """Gradient boosting whose predicted risk only moves in the direction the dataset declares."""

    def set_direction(self, direction):
        self.estimator.set_params(monotonic_cst=direction)


@model("one-score-cutoff")
def one_score_cutoff():
    return FirstColumn(make_pipeline(StandardScaler(), LogisticRegression()))


@model("logistic")
def logistic():
    return SklearnModel(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))


@model("gradient-boosting")
def gradient_boosting():
    return SklearnModel(HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, random_state=0))


@model("gradient-boosting-monotone")
def gradient_boosting_monotone():
    # Same settings as gradient-boosting, so the two rows show what the constraints change.
    return MonotoneBoosting(HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, random_state=0))


@model("random-forest")
def random_forest():
    # Defaults grow trees down to single loans and overfit. The leaf size was chosen on the training months only.
    return SklearnModel(RandomForestClassifier(n_estimators=300, min_samples_leaf=100, random_state=0))
