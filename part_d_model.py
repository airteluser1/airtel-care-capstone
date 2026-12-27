from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLS = ['line', 'contract', 'tenure_months', 'monthly_charges_inr', 'support_calls_30d', 'autopay', 'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets', 'usage_change_pct', 'usage_3m_avg_gb']
CAT_COLS = ['line', 'contract', 'autopay']
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]

def build_preprocessor():
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num', num_pipe, NUM_COLS), ('cat', cat_pipe, CAT_COLS)])

def eval_split(name, model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    return {'split': name, 'accuracy': round(float(accuracy_score(y, pred)), 4), 'precision': round(float(precision_score(y, pred, zero_division=0)), 4), 'recall': round(float(recall_score(y, pred, zero_division=0)), 4), 'f1': round(float(f1_score(y, pred, zero_division=0)), 4), 'roc_auc': round(float(roc_auc_score(y, prob)), 4)}

def main():
    os.makedirs('outputs', exist_ok=True)
    df = pd.read_csv('outputs/subscriber_features.csv')
    y = df['churned'].astype(int)
    X = df[FEATURE_COLS].copy()
    leakage_cols = [c for c in ['cancellation_reason', 'retention_offer_declined'] if c in FEATURE_COLS]
    assert not leakage_cols, f'Leakage columns present: {leakage_cols}'
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    lr_pipe = Pipeline([('prep', build_preprocessor()), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    lr_pipe.fit(X_train, y_train)
    metrics_rows = [{'model': 'logistic_regression', **eval_split('train', lr_pipe, X_train, y_train)}, {'model': 'logistic_regression', **eval_split('test', lr_pipe, X_test, y_test)}]
    dt_shallow = Pipeline([('prep', build_preprocessor()), ('clf', DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42))]).fit(X_train, y_train)
    dt_deep = Pipeline([('prep', build_preprocessor()), ('clf', DecisionTreeClassifier(max_depth=None, random_state=42))]).fit(X_train, y_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comp_rows = []
    for name, pipe in [('logistic_regression', lr_pipe), ('dt_shallow', dt_shallow), ('dt_deep', dt_deep)]:
        cv_f1 = cross_val_score(pipe, X, y, cv=cv, scoring='f1')
        cv_auc = cross_val_score(pipe, X, y, cv=cv, scoring='roc_auc')
        test_res = eval_split('test', pipe, X_test, y_test)
        comp_rows.append({'model': name, 'cv_f1_mean': round(float(cv_f1.mean()), 4), 'cv_f1_std': round(float(cv_f1.std()), 4), 'cv_roc_auc_mean': round(float(cv_auc.mean()), 4), 'test_f1': test_res['f1'], 'test_roc_auc': test_res['roc_auc']})
    pd.DataFrame(metrics_rows).to_csv('outputs/model_metrics.csv', index=False)
    pd.DataFrame(comp_rows).to_csv('outputs/model_comparison.csv', index=False)
    test_pred = lr_pipe.predict(X_test)
    test_prob = lr_pipe.predict_proba(X_test)[:, 1]
    pd.DataFrame(confusion_matrix(y_test, test_pred), index=['actual_0', 'actual_1'], columns=['pred_0', 'pred_1']).to_csv('outputs/confusion_matrix.csv')
    feat_names = lr_pipe.named_steps['prep'].get_feature_names_out()
    coefs = lr_pipe.named_steps['clf'].coef_[0]
    pd.DataFrame({'feature': feat_names, 'coefficient': np.round(coefs, 4), 'abs_coefficient': np.round(np.abs(coefs), 4)}).sort_values('abs_coefficient', ascending=False).to_csv('outputs/feature_importances.csv', index=False)
    dec_df = pd.DataFrame({'subscriber_id': df.loc[X_test.index, 'subscriber_id'].values, 'actual_churned': y_test.values, 'churn_prob': np.round(test_prob, 4), 'monthly_charges_inr': df.loc[X_test.index, 'monthly_charges_inr'].values})
    dec_df['action'] = np.where(dec_df['churn_prob'] >= 0.5, 'retention_offer', 'no_action')
    dec_df.to_csv('outputs/retention_decisions.csv', index=False)
    card = {'primary_model': 'logistic_regression', 'dataset_rows': int(len(df)), 'train_rows': int(len(X_train)), 'test_rows': int(len(X_test)), 'features_used': FEATURE_COLS, 'excluded_leakage_columns': ['cancellation_reason', 'retention_offer_declined'], 'test_metrics': metrics_rows[1], 'notes': 'Trained on SQL q09 features; imputed missing values inside sklearn Pipeline.'}
    Path('outputs/model_card.json').write_text(json.dumps(card, indent=2), encoding='utf-8')
    print(pd.DataFrame(metrics_rows).to_string(index=False))
    print(pd.DataFrame(comp_rows).to_string(index=False))

if __name__ == '__main__':
    main()
