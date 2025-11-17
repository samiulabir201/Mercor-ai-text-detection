from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from .features import BenfordFeatures, build_stylometric_features


@dataclass
class TrainingConfig:
    train_path: str
    test_path: str | None = None
    generate_submission: bool = True
    seed: int = 42
    n_splits: int = 10
    bundle_output_path: str = "ai_human_detector_bundle_base.pkl"
    submission_output_path: str = "submission_owner_safe_topic_free_local_base.csv"


def _load_data(cfg: TrainingConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(cfg.train_path)
    needed_cols = ["answer", "is_cheating"]
    missing = [c for c in needed_cols if c not in train_df.columns]
    if missing:
        raise ValueError(f"Train CSV must contain columns {needed_cols}, missing: {missing}")

    train_df = train_df[["answer", "is_cheating"]].copy()
    train_df["answer"] = train_df["answer"].astype(str)
    train_df["is_cheating"] = train_df["is_cheating"].astype(int)

    if cfg.generate_submission:
        if cfg.test_path is None:
            raise ValueError("test_path must be provided when generate_submission=True.")
        test_df = pd.read_csv(cfg.test_path)
        if "answer" not in test_df.columns:
            raise ValueError("Test CSV must contain an 'answer' column.")
        if "id" not in test_df.columns:
            test_df["id"] = np.arange(len(test_df))
        test_df = test_df[["id", "answer"]].copy()
    else:
        # dummy test data (used only to keep feature shapes consistent)
        test_df = pd.DataFrame({"id": np.arange(len(train_df)), "answer": train_df["answer"].copy()})

    return train_df, test_df


def _build_numeric_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stylometric + Benford features, returning aligned train/test numeric matrices."""
    print("\n🔧 Building stylometric & structural features ...")
    train_style = build_stylometric_features(train_df, use_textblob=True)
    test_style = build_stylometric_features(test_df, use_textblob=True)

    print("\n📊 Computing Benford-style features ...")
    benford = BenfordFeatures()
    train_benford = benford.transform(train_df["answer"].tolist())
    test_benford = benford.transform(test_df["answer"].tolist())

    train_num = pd.concat(
        [train_style.reset_index(drop=True), train_benford.reset_index(drop=True)],
        axis=1,
    )
    test_num = pd.concat(
        [test_style.reset_index(drop=True), test_benford.reset_index(drop=True)],
        axis=1,
    )

    # ensure same columns / order
    test_num = test_num.reindex(columns=train_num.columns, fill_value=0.0)

    print("Numeric feature space (train):", train_num.shape)
    print("Numeric feature space (test) :", test_num.shape)
    return train_num, test_num


def _build_tfidf_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[csr_matrix, csr_matrix, TfidfVectorizer, TfidfVectorizer, TfidfVectorizer]:
    print("\n📝 Building TF-IDF representations ...")

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_df=0.95,
        max_features=4000,
        sublinear_tf=True,
    )
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.90,
        max_features=5000,
        sublinear_tf=True,
        stop_words="english",
    )
    ai_vocab = [
        "in conclusion",
        "in summary",
        "overall",
        "however",
        "moreover",
        "furthermore",
        "additionally",
        "importantly",
        "notably",
        "on the other hand",
        "for example",
        "for instance",
        "in other words",
        "as a result",
        "consequently",
        "therefore",
    ]
    lex_tfidf = TfidfVectorizer(
        vocabulary=ai_vocab,
        analyzer="word",
        lowercase=True,
        binary=True,
    )

    train_txt = train_df["answer"].astype(str)
    test_txt = test_df["answer"].astype(str)

    X_char_tr = char_tfidf.fit_transform(train_txt)
    X_char_te = char_tfidf.transform(test_txt)
    X_word_tr = word_tfidf.fit_transform(train_txt)
    X_word_te = word_tfidf.transform(test_txt)
    X_lex_tr = lex_tfidf.fit_transform(train_txt)
    X_lex_te = lex_tfidf.transform(test_txt)

    X_train_txt = hstack([X_char_tr, X_word_tr, X_lex_tr]).tocsr()
    X_test_txt = hstack([X_char_te, X_word_te, X_lex_te]).tocsr()

    print("Text feature space:", X_train_txt.shape)

    return X_train_txt, X_test_txt, char_tfidf, word_tfidf, lex_tfidf


def _train_base_models(
    X_train_full: csr_matrix,
    X_test_full: csr_matrix,
    y_train: np.ndarray,
    cfg: TrainingConfig,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, List], Dict[str, List[float]]]:
    print("\n" + "=" * 80)
    print("🚀 Training base models with stratified K-fold (topic-free)")
    print("=" * 80)

    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)

    oof_pred = {k: np.zeros(len(y_train), dtype=float) for k in ["lgb", "xgb", "cat", "lr"]}
    test_pred = {k: np.zeros(X_test_full.shape[0], dtype=float) for k in ["lgb", "xgb", "cat", "lr"]}

    lgb_models: List = []
    xgb_models: List = []
    cat_models: List = []
    lr_models: List = []
    lr_scalers: List[StandardScaler] = []

    fold_auc = {"lgb": [], "xgb": [], "cat": [], "lr": []}

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_full, y_train), start=1):
        print(f"\n📂 Fold {fold}/{cfg.n_splits}")
        X_tr, X_val = X_train_full[tr_idx], X_train_full[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=2600,
            learning_rate=0.0075,
            max_depth=7,
            num_leaves=63,
            min_child_samples=8,
            subsample=0.85,
            colsample_bytree=0.7,
            reg_alpha=0.15,
            reg_lambda=0.15,
            min_split_gain=0.01,
            random_state=cfg.seed + fold,
            n_jobs=-1,
            verbosity=-1,
        )
        lgb_model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        p_val = lgb_model.predict_proba(X_val)[:, 1]
        p_te = lgb_model.predict_proba(X_test_full)[:, 1]
        oof_pred["lgb"][val_idx] = p_val
        test_pred["lgb"] += p_te / cfg.n_splits
        auc = roc_auc_score(y_val, p_val)
        fold_auc["lgb"].append(auc)
        print(f"  LGB AUC (CPU): {auc:.5f}")
        lgb_models.append(lgb_model)

        # XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=3000,
            learning_rate=0.01,
            max_depth=8,
            min_child_weight=1.0,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.0,
            reg_lambda=0.0,
            gamma=0.0,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            n_jobs=-1,
            random_state=cfg.seed + fold,
            verbosity=0,
            use_label_encoder=False,
            early_stopping_rounds=200,
        )
        xgb_model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        p_val = xgb_model.predict_proba(X_val)[:, 1]
        p_te = xgb_model.predict_proba(X_test_full)[:, 1]
        oof_pred["xgb"][val_idx] = p_val
        test_pred["xgb"] += p_te / cfg.n_splits
        auc = roc_auc_score(y_val, p_val)
        fold_auc["xgb"].append(auc)
        print(f"  XGB AUC (CPU hist): {auc:.5f}")
        xgb_models.append(xgb_model)

        # CatBoost
        cat_params = dict(
            iterations=1700,
            learning_rate=0.018,
            depth=6,
            l2_leaf_reg=3.0,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=cfg.seed + fold,
            verbose=False,
            od_type="Iter",
            od_wait=150,
            task_type="CPU",
        )
        cat_model = CatBoostClassifier(**cat_params)
        cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
        p_val = cat_model.predict_proba(X_val)[:, 1]
        p_te = cat_model.predict_proba(X_test_full)[:, 1]
        oof_pred["cat"][val_idx] = p_val
        test_pred["cat"] += p_te / cfg.n_splits
        auc = roc_auc_score(y_val, p_val)
        fold_auc["cat"].append(auc)
        print(f"  CAT AUC (CPU): {auc:.5f}")
        cat_models.append(cat_model)

        # Logistic Regression
        scaler = StandardScaler(with_mean=False)
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_val_scaled = scaler.transform(X_val)
        X_te_scaled = scaler.transform(X_test_full)

        lr_model = LogisticRegression(
            C=0.35,
            max_iter=1500,
            solver="saga",
            random_state=cfg.seed + fold,
            n_jobs=-1,
        )
        lr_model.fit(X_tr_scaled, y_tr)
        p_val = lr_model.predict_proba(X_val_scaled)[:, 1]
        p_te = lr_model.predict_proba(X_te_scaled)[:, 1]
        oof_pred["lr"][val_idx] = p_val
        test_pred["lr"] += p_te / cfg.n_splits
        auc = roc_auc_score(y_val, p_val)
        fold_auc["lr"].append(auc)
        print(f"  LR  AUC (CPU): {auc:.5f}")
        lr_models.append(lr_model)
        lr_scalers.append(scaler)

    print("\nFold-wise AUC summary:")
    for key, values in fold_auc.items():
        print(f"  {key.upper()}: {np.round(values, 5)}")

    models = {
        "lgb": lgb_models,
        "xgb": xgb_models,
        "cat": cat_models,
        "lr": lr_models,
        "lr_scalers": lr_scalers,
    }
    return oof_pred, test_pred, models, fold_auc


def _search_weights(
    oof_dict: Dict[str, np.ndarray],
    y: np.ndarray,
    n_iter: int = 2500,
    temp: float = 1.0,
    seed: int = 42,
) -> Tuple[Dict[str, float], float]:
    print("\n" + "=" * 80)
    print("⚖️  Searching ensemble weights on OOF predictions")
    print("=" * 80)

    rng = np.random.RandomState(seed)
    keys = list(oof_dict.keys())
    preds = np.vstack([oof_dict[k] for k in keys])
    best_w = np.ones(len(keys), dtype=float) / len(keys)
    best_auc = roc_auc_score(y, np.average(preds, axis=0, weights=best_w))
    for _ in range(n_iter):
        w = rng.dirichlet(alpha=np.ones(len(keys)) * temp)
        blended = np.average(preds, axis=0, weights=w)
        auc = roc_auc_score(y, blended)
        if auc > best_auc:
            best_auc, best_w = auc, w
    weights = dict(zip(keys, best_w))
    print("Best weights:", {k: round(v, 4) for k, v in weights.items()})
    print(f"Ensembled OOF AUC: {best_auc:.6f}")
    return weights, float(best_auc)


def _apply_weights(pred_dict: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    keys = list(pred_dict.keys())
    stacked = np.vstack([pred_dict[k] for k in keys])
    w = np.array([weights[k] for k in keys], dtype=float)
    return np.average(stacked, axis=0, weights=w)


def train_and_save_bundle(cfg: TrainingConfig) -> Dict:
    np.random.seed(cfg.seed)

    train_df, test_df = _load_data(cfg)

    # numeric features
    train_num, test_num = _build_numeric_features(train_df, test_df)
    X_num_tr = csr_matrix(train_num.values, dtype=np.float32)
    X_num_te = csr_matrix(test_num.values, dtype=np.float32)

    # tf-idf text features
    X_train_txt, X_test_txt, char_tfidf, word_tfidf, lex_tfidf = _build_tfidf_features(
        train_df, test_df
    )

    X_train_full = hstack([X_train_txt, X_num_tr]).tocsr()
    X_test_full = hstack([X_test_txt, X_num_te]).tocsr()
    y_train = train_df["is_cheating"].astype(int).values

    print("Final feature space:", X_train_full.shape)

    # base models
    oof_pred, test_pred, models, fold_auc = _train_base_models(
        X_train_full, X_test_full, y_train, cfg
    )

    # ensemble weights
    weights, best_auc = _search_weights(oof_pred, y_train, n_iter=2500, temp=1.0, seed=cfg.seed)

    oof_ens = _apply_weights(oof_pred, weights)
    test_ens = _apply_weights(test_pred, weights)

    # isotonic calibration
    print("\n" + "=" * 80)
    print("⚙️ Final isotonic calibration and smoothing (topic-free)")
    print("=" * 80)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_ens, y_train)
    test_iso = iso.transform(test_ens)
    test_iso = np.clip(test_iso, 1e-4, 1.0 - 1e-4)

    final_pred = 0.96 * test_iso + 0.04 * test_ens

    # Submission (optional)
    if cfg.generate_submission:
        assert "id" in test_df.columns, "Test dataframe must have an 'id' column."
        submission = pd.DataFrame({"id": test_df["id"], "is_cheating": final_pred})
        submission.to_csv(cfg.submission_output_path, index=False)
        print(f"\nSaved submission -> {cfg.submission_output_path}")
        print(submission["is_cheating"].describe())
    else:
        submission = None

    bundle = {
        "char_tfidf": char_tfidf,
        "word_tfidf": word_tfidf,
        "lex_tfidf": lex_tfidf,
        "train_num_columns": list(train_num.columns),
        "weights": weights,
        "iso": iso,
        "models": models,
        "config": {
            "seed": cfg.seed,
            "n_splits": cfg.n_splits,
        },
    }

    joblib.dump(bundle, cfg.bundle_output_path)
    print(f"\n💾 Saved model bundle -> {cfg.bundle_output_path}")

    return {
        "bundle_path": cfg.bundle_output_path,
        "submission_path": cfg.submission_output_path if submission is not None else None,
        "fold_auc": fold_auc,
        "best_oof_auc": best_auc,
        "weights": weights,
    }
