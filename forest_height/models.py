"""The models that are compared. Scaling sits inside each pipeline, so the test
data never influences the training."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Training a support vector machine takes far longer as the data grows.
SVR_ROWS = 8000


def models(seed=0):
    return {
        "Mean height": DummyRegressor(),
        "Ridge regression": make_pipeline(StandardScaler(), RidgeCV([0.1, 1, 10, 100, 1000])),
        "Support vector machine": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.5, gamma=0.01)),
        "Random forest": RandomForestRegressor(200, min_samples_leaf=5, max_features=0.33,
                                               n_jobs=-1, random_state=seed),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=seed),
    }


def fit(name, model, x, y, seed=0):
    if name == "Support vector machine" and len(x) > SVR_ROWS:
        x = x.sample(SVR_ROWS, random_state=seed)
        y = y.loc[x.index]
    return model.fit(x, y)
