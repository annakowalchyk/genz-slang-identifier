"""Tune the Naive Bayes smoothing hyperparameter."""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def main():
    """Grid-search the Naive Bayes alpha on the training split and print the results."""
    train = pd.read_csv("data/processed/train.csv")

    X = train["text"].fillna("")
    y = train["label"].astype(int)
    groups = train["video_id"]

    pipeline = Pipeline(
        [
            ("vectorizer", CountVectorizer()),
            ("nb", MultinomialNB()),
        ]
    )

    param_grid = {"nb__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]}

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=make_scorer(f1_score, zero_division=0),
        cv=cv,
        n_jobs=-1,
    )

    grid_search.fit(X, y, groups=groups)

    results = pd.DataFrame(grid_search.cv_results_)

    print(results[["param_nb__alpha", "mean_test_score", "std_test_score"]].to_string(index=False))

    print("Best alpha:", grid_search.best_params_["nb__alpha"])
    print("Best CV F1:", grid_search.best_score_)


if __name__ == "__main__":
    main()
