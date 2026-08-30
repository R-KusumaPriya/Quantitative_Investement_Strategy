import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score


def make_model(random_state=42):
    return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=random_state, n_jobs=-1)


def fit_model(X_train, y_train, random_state=42):
    model = make_model(random_state)
    model.fit(X_train, y_train)
    return model


def predict_buy_probability(model, X):
    classes = list(model.classes_)
    idx = classes.index(1)
    return pd.Series(model.predict_proba(X)[:, idx], index=X.index, name="buy_probability")


def generate_buy_signals(buy_probability, threshold=0.70):
    return (buy_probability >= threshold).astype(int).rename("buy_signal")


def classifier_metrics(y_true, buy_probability, threshold=0.70):
    signal = generate_buy_signals(buy_probability, threshold)
    y_true = pd.Series(y_true, index=buy_probability.index).astype(int)
    return {
        "buy_threshold": float(threshold),
        "precision": float(precision_score(y_true, signal, zero_division=0)),
        "recall": float(recall_score(y_true, signal, zero_division=0)),
        "f1": float(f1_score(y_true, signal, zero_division=0)),
        "buy_signals": int(signal.sum()),
        "positive_days": int(y_true.sum()),
    }


def walk_forward_predict(df, feature_columns, initial_train_size=756, retrain_every=21, random_state=42):
    if len(df) <= initial_train_size:
        raise ValueError(f"Need more than {initial_train_size} usable rows; got {len(df)}.")
    predictions = []
    for start in range(initial_train_size, len(df), retrain_every):
        end = min(start + retrain_every, len(df))
        train, test = df.iloc[:start], df.iloc[start:end]
        model = fit_model(train[feature_columns], train["target"], random_state)
        probability = predict_buy_probability(model, test[feature_columns])
        block = test[["Close", "target"]].copy()
        block["buy_probability"] = probability
        predictions.append(block)
    return pd.concat(predictions).sort_index()
