from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier


def create_models(y_train):

    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())

    if positives == 0:
        raise ValueError("No positive training samples")

    imbalance_ratio = negatives / positives

    return {

        "logistic_regression": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1500,
                    random_state=42
                )
            )
        ]),

        "random_forest": RandomForestClassifier(

            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=4
        ),

        "xgboost": XGBClassifier(

            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=2.0,

            scale_pos_weight=imbalance_ratio,

            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",

            random_state=42,
            n_jobs=4
        )
    }
