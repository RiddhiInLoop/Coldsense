import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    mean_absolute_error, root_mean_squared_error, r2_score
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor
)
from sklearn.linear_model import LogisticRegression, Ridge

import xgboost as xgb
import lightgbm as lgb

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def engineer_features(df):
    df = df.copy()
    df['batch_date'] = pd.to_datetime(df['batch_date'])
    df['batch_month'] = df['batch_date'].dt.month
    df['batch_day_of_week'] = df['batch_date'].dt.dayofweek
    df['batch_quarter'] = df['batch_date'].dt.quarter

    # Domain engineered features
    df['thermal_stress_index'] = df['storage_temperature_celsius'] * df['storage_duration_hours']
    df['inventory_demand_ratio'] = df['inventory_level_kg'] / (df['demand_forecast_kg'].fillna(df['demand_forecast_kg'].median()) + 1.0)
    df['processing_delay_ratio'] = df['processing_delay_hours'] / (df['processing_duration_hours'] + 0.1)
    df['cold_chain_broken'] = (df['cold_chain_maintained'].str.lower() == 'no').astype(int)

    return df

def get_feature_columns():
    num_cols = [
        'quantity_produced_kg',
        'storage_temperature_celsius',
        'humidity_percent',
        'co2_concentration_ppm',
        'light_exposure_lux',
        'storage_duration_hours',
        'processing_duration_hours',
        'processing_delay_hours',
        'processing_stages_completed',
        'demand_forecast_kg',
        'inventory_level_kg',
        'delivery_time_days',
        'transport_cost_per_ton_inr',
        'supplier_reliability_score',
        'supply_chain_disruption',
        'extreme_weather_event',
        'quality_score_percent',
        'composite_risk_score',
        'batch_month',
        'batch_day_of_week',
        'batch_quarter',
        'thermal_stress_index',
        'inventory_demand_ratio',
        'processing_delay_ratio',
        'cold_chain_broken'
    ]

    cat_cols = [
        'shift',
        'product_type',
        'product_category',
        'cold_chain_maintained',
        'storage_zone',
        'equipment_used',
        'order_fulfillment_status'
    ]
    return num_cols, cat_cols

# Deep Learning PyTorch Tabular Neural Networks
class TabularDeepNet(nn.Module):
    def __init__(self, input_dim, num_classes=3, hidden_dims=[128, 64, 32], dropout_rate=0.25):
        super(TabularDeepNet, self).__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        feat = self.feature_extractor(x)
        return self.classifier(feat)

class TabularResNet(nn.Module):
    def __init__(self, input_dim, num_classes=3, hidden_dim=64, dropout_rate=0.2):
        super(TabularResNet, self).__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.block1_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.block1_bn1 = nn.BatchNorm1d(hidden_dim)
        self.block1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.block1_bn2 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.block2_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.block2_bn1 = nn.BatchNorm1d(hidden_dim)
        self.block2_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.block2_bn2 = nn.BatchNorm1d(hidden_dim)

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.input_layer(x)
        # Residual Block 1
        res = x
        out = self.relu(self.block1_bn1(self.block1_fc1(x)))
        out = self.dropout(out)
        out = self.block1_bn2(self.block1_fc2(out))
        x = self.relu(out + res)
        # Residual Block 2
        res = x
        out = self.relu(self.block2_bn1(self.block2_fc1(x)))
        out = self.dropout(out)
        out = self.block2_bn2(self.block2_fc2(out))
        x = self.relu(out + res)
        return self.classifier(x)

def train_pytorch(model, train_loader, val_loader, epochs=65, lr=0.003):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=4)

    best_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                out = model(batch_x)
                preds = torch.argmax(out, dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)

        val_acc = correct / total if total > 0 else 0
        scheduler.step(val_acc)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = model.state_dict().copy()

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

def evaluate_clf(name, y_true, y_pred, y_prob=None, class_names=None):
    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_r = recall_score(y_true, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()
    cm = confusion_matrix(y_true, y_pred).tolist()

    roc_auc = None
    if y_prob is not None:
        try:
            if y_prob.ndim == 1 or y_prob.shape[1] == 2:
                prob = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                roc_auc = float(roc_auc_score(y_true, prob))
            else:
                roc_auc = float(roc_auc_score(y_true, y_prob, multi_class='ovr'))
        except Exception:
            roc_auc = None

    return {
        "model": name,
        "accuracy": round(float(acc), 4),
        "accuracy_pct": f"{acc * 100:.2f}%",
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class_f1": [round(float(v), 4) for v in per_class_f1],
        "confusion_matrix": cm,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else "N/A"
    }

def main():
    print("=" * 65)
    print("   AI LOSS & WASTAGE PREDICTION: ML & DEEP LEARNING BENCHMARK   ")
    print("=" * 65)

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df_raw = pd.read_csv("fresh_produce_wastage_dataset.csv")
    df = engineer_features(df_raw)
    num_cols, cat_cols = get_feature_columns()

    # Preprocessing Pipeline
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_cols),
            ('cat', cat_pipeline, cat_cols)
        ]
    )

    # 1. Primary Classification Target: Wastage Risk Category ('Low', 'Medium', 'High')
    label_encoder = LabelEncoder()
    label_encoder.fit(['Low', 'Medium', 'High'])
    y_risk = label_encoder.transform(df['wastage_risk_category'])

    # 2. Secondary Classification Target: Spoilage Class ('Good'=0, 'Bad'=1)
    y_spoil = (df['spoilage_class'] == 'Bad').astype(int).values

    # 3. Regression Target: Continuous Wastage (actual_wastage_kg)
    y_vol = df['actual_wastage_kg'].values

    # Train / Test Split
    X_train_df, X_test_df, y_risk_train, y_risk_test, y_spoil_train, y_spoil_test, y_vol_train, y_vol_test = train_test_split(
        df[num_cols + cat_cols], y_risk, y_spoil, y_vol, test_size=0.20, random_state=SEED, stratify=y_risk
    )

    print(f"Dataset split: Train = {len(X_train_df)}, Test = {len(X_test_df)}")
    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)
    in_dim = X_train.shape[1]
    print(f"Transformed features dimension: {in_dim}")

    joblib.dump(preprocessor, "models/loss_preprocessor.joblib")
    joblib.dump(label_encoder, "models/loss_label_encoder.joblib")

    # ==============================================================
    # 1. TASK 1: WASTAGE RISK CATEGORY PREDICTION (MULTI-CLASS)
    # ==============================================================
    print("\n>>> TASK 1: WASTAGE RISK CATEGORY PREDICTION (Low / Med / High) <<<")
    risk_results = []

    # 1.1 LightGBM
    lgb_clf = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, max_depth=6, num_leaves=31, subsample=0.85, colsample_bytree=0.85, random_state=SEED, verbose=-1)
    lgb_clf.fit(X_train, y_risk_train)
    p_lgb = lgb_clf.predict(X_test)
    prob_lgb = lgb_clf.predict_proba(X_test)
    res_lgb = evaluate_clf("LightGBM Classifier", y_risk_test, p_lgb, prob_lgb, label_encoder.classes_)
    risk_results.append(res_lgb)
    print(f"1. LightGBM: Accuracy={res_lgb['accuracy_pct']}, Macro-F1={res_lgb['macro_f1']}, Weighted-F1={res_lgb['weighted_f1']}")

    # 1.2 XGBoost
    xgb_clf = xgb.XGBClassifier(n_estimators=250, learning_rate=0.04, max_depth=5, subsample=0.85, colsample_bytree=0.85, random_state=SEED, eval_metric='mlogloss')
    xgb_clf.fit(X_train, y_risk_train)
    p_xgb = xgb_clf.predict(X_test)
    prob_xgb = xgb_clf.predict_proba(X_test)
    res_xgb = evaluate_clf("XGBoost Classifier", y_risk_test, p_xgb, prob_xgb, label_encoder.classes_)
    risk_results.append(res_xgb)
    print(f"2. XGBoost:  Accuracy={res_xgb['accuracy_pct']}, Macro-F1={res_xgb['macro_f1']}, Weighted-F1={res_xgb['weighted_f1']}")

    # 1.3 Random Forest
    rf_clf = RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_split=4, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf_clf.fit(X_train, y_risk_train)
    p_rf = rf_clf.predict(X_test)
    prob_rf = rf_clf.predict_proba(X_test)
    res_rf = evaluate_clf("Random Forest Classifier", y_risk_test, p_rf, prob_rf, label_encoder.classes_)
    risk_results.append(res_rf)
    print(f"3. Random Forest: Accuracy={res_rf['accuracy_pct']}, Macro-F1={res_rf['macro_f1']}, Weighted-F1={res_rf['weighted_f1']}")

    # 1.4 Gradient Boosting (Sklearn)
    gb_clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=SEED)
    gb_clf.fit(X_train, y_risk_train)
    p_gb = gb_clf.predict(X_test)
    prob_gb = gb_clf.predict_proba(X_test)
    res_gb = evaluate_clf("Gradient Boosting (Sklearn)", y_risk_test, p_gb, prob_gb, label_encoder.classes_)
    risk_results.append(res_gb)
    print(f"4. Gradient Boosting: Accuracy={res_gb['accuracy_pct']}, Macro-F1={res_gb['macro_f1']}, Weighted-F1={res_gb['weighted_f1']}")

    # 1.5 Logistic Regression (L2)
    lr_clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    lr_clf.fit(X_train, y_risk_train)
    p_lr = lr_clf.predict(X_test)
    prob_lr = lr_clf.predict_proba(X_test)
    res_lr = evaluate_clf("Logistic Regression (L2)", y_risk_test, p_lr, prob_lr, label_encoder.classes_)
    risk_results.append(res_lr)
    print(f"5. Logistic Regression: Accuracy={res_lr['accuracy_pct']}, Macro-F1={res_lr['macro_f1']}, Weighted-F1={res_lr['weighted_f1']}")

    # Deep Learning (PyTorch)
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_risk_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_risk_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=128, shuffle=False)

    # 1.6 Deep Tabular MLP (PyTorch)
    dl_mlp = TabularDeepNet(input_dim=in_dim, num_classes=3, hidden_dims=[128, 64, 32], dropout_rate=0.25)
    dl_mlp = train_pytorch(dl_mlp, train_loader, val_loader, epochs=70, lr=0.003)
    dl_mlp.eval()
    with torch.no_grad():
        out_mlp = dl_mlp(X_test_t)
        prob_dl_mlp = torch.softmax(out_mlp, dim=1).numpy()
        p_dl_mlp = np.argmax(prob_dl_mlp, axis=1)
    res_mlp = evaluate_clf("Deep Tabular MLP (PyTorch)", y_risk_test, p_dl_mlp, prob_dl_mlp, label_encoder.classes_)
    risk_results.append(res_mlp)
    print(f"6. Deep Tabular MLP: Accuracy={res_mlp['accuracy_pct']}, Macro-F1={res_mlp['macro_f1']}, Weighted-F1={res_mlp['weighted_f1']}")

    # 1.7 Deep Tabular ResNet (PyTorch)
    dl_res = TabularResNet(input_dim=in_dim, num_classes=3, hidden_dim=64, dropout_rate=0.2)
    dl_res = train_pytorch(dl_res, train_loader, val_loader, epochs=80, lr=0.0025)
    dl_res.eval()
    with torch.no_grad():
        out_res = dl_res(X_test_t)
        prob_dl_res = torch.softmax(out_res, dim=1).numpy()
        p_dl_res = np.argmax(prob_dl_res, axis=1)
    res_res = evaluate_clf("Tabular ResNet (PyTorch)", y_risk_test, p_dl_res, prob_dl_res, label_encoder.classes_)
    risk_results.append(res_res)
    print(f"7. Tabular ResNet:   Accuracy={res_res['accuracy_pct']}, Macro-F1={res_res['macro_f1']}, Weighted-F1={res_res['weighted_f1']}")

    # 1.8 Mega Ensemble (Hybrid Soft Voting)
    prob_ens = (0.35 * prob_lgb + 0.30 * prob_xgb + 0.20 * prob_rf + 0.15 * prob_dl_res)
    p_ens = np.argmax(prob_ens, axis=1)
    res_ens = evaluate_clf("Mega Ensemble (Hybrid ML + DL)", y_risk_test, p_ens, prob_ens, label_encoder.classes_)
    risk_results.append(res_ens)
    print(f"8. Mega Ensemble:   Accuracy={res_ens['accuracy_pct']}, Macro-F1={res_ens['macro_f1']}, Weighted-F1={res_ens['weighted_f1']}")

    # ==============================================================
    # 2. TASK 2: SPOILAGE DETECTION (BINARY CLASSIFICATION)
    # ==============================================================
    print("\n>>> TASK 2: SPOILAGE DETECTION (Good vs Bad) <<<")
    spoil_results = []
    
    # LightGBM Spoilage
    lgb_spoil = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.04, random_state=SEED, verbose=-1)
    lgb_spoil.fit(X_train, y_spoil_train)
    p_spoil_lgb = lgb_spoil.predict(X_test)
    prob_spoil_lgb = lgb_spoil.predict_proba(X_test)
    res_spoil_lgb = evaluate_clf("LightGBM Spoilage Classifier", y_spoil_test, p_spoil_lgb, prob_spoil_lgb, ['Good', 'Bad'])
    spoil_results.append(res_spoil_lgb)
    print(f"LightGBM Spoilage: Accuracy={res_spoil_lgb['accuracy_pct']}, Macro-F1={res_spoil_lgb['macro_f1']}, ROC-AUC={res_spoil_lgb['roc_auc']}")

    # XGBoost Spoilage
    xgb_spoil = xgb.XGBClassifier(n_estimators=200, learning_rate=0.04, random_state=SEED, eval_metric='logloss')
    xgb_spoil.fit(X_train, y_spoil_train)
    p_spoil_xgb = xgb_spoil.predict(X_test)
    prob_spoil_xgb = xgb_spoil.predict_proba(X_test)
    res_spoil_xgb = evaluate_clf("XGBoost Spoilage Classifier", y_spoil_test, p_spoil_xgb, prob_spoil_xgb, ['Good', 'Bad'])
    spoil_results.append(res_spoil_xgb)
    print(f"XGBoost Spoilage:  Accuracy={res_spoil_xgb['accuracy_pct']}, Macro-F1={res_spoil_xgb['macro_f1']}, ROC-AUC={res_spoil_xgb['roc_auc']}")

    # ==============================================================
    # 3. TASK 3: LOSS VOLUME REGRESSION (CONTINUOUS KG)
    # ==============================================================
    print("\n>>> TASK 3: LOSS VOLUME REGRESSION (kg Wastage) <<<")
    reg_results = []

    lgb_reg = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, max_depth=6, random_state=SEED, verbose=-1)
    lgb_reg.fit(X_train, y_vol_train)
    p_reg_lgb = lgb_reg.predict(X_test)
    reg_results.append({
        "model": "LightGBM Regressor",
        "r2_score": round(float(r2_score(y_vol_test, p_reg_lgb)), 4),
        "mae_kg": round(float(mean_absolute_error(y_vol_test, p_reg_lgb)), 2),
        "rmse_kg": round(float(root_mean_squared_error(y_vol_test, p_reg_lgb)), 2)
    })

    rf_reg = RandomForestRegressor(n_estimators=250, max_depth=12, random_state=SEED, n_jobs=-1)
    rf_reg.fit(X_train, y_vol_train)
    p_reg_rf = rf_reg.predict(X_test)
    reg_results.append({
        "model": "Random Forest Regressor",
        "r2_score": round(float(r2_score(y_vol_test, p_reg_rf)), 4),
        "mae_kg": round(float(mean_absolute_error(y_vol_test, p_reg_rf)), 2),
        "rmse_kg": round(float(root_mean_squared_error(y_vol_test, p_reg_rf)), 2)
    })

    ridge_reg = Ridge(alpha=10.0)
    ridge_reg.fit(X_train, y_vol_train)
    p_reg_ridge = ridge_reg.predict(X_test)
    reg_results.append({
        "model": "Ridge Regressor",
        "r2_score": round(float(r2_score(y_vol_test, p_reg_ridge)), 4),
        "mae_kg": round(float(mean_absolute_error(y_vol_test, p_reg_ridge)), 2),
        "rmse_kg": round(float(root_mean_squared_error(y_vol_test, p_reg_ridge)), 2)
    })

    p_reg_ens = 0.50 * p_reg_lgb + 0.30 * p_reg_rf + 0.20 * p_reg_ridge
    reg_results.append({
        "model": "Mega Ensemble Regressor",
        "r2_score": round(float(r2_score(y_vol_test, p_reg_ens)), 4),
        "mae_kg": round(float(mean_absolute_error(y_vol_test, p_reg_ens)), 2),
        "rmse_kg": round(float(root_mean_squared_error(y_vol_test, p_reg_ens)), 2)
    })

    for r in reg_results:
        print(f"{r['model']}: R2={r['r2_score']}, MAE={r['mae_kg']} kg, RMSE={r['rmse_kg']} kg")

    # Save models
    joblib.dump(lgb_clf, "models/loss_classifier_lightgbm.joblib")
    joblib.dump(xgb_clf, "models/loss_classifier_xgboost.joblib")
    joblib.dump(rf_clf, "models/loss_classifier_rf.joblib")
    joblib.dump(lgb_spoil, "models/spoilage_classifier.joblib")
    joblib.dump(lgb_reg, "models/loss_regressor_lightgbm.joblib")
    joblib.dump(rf_reg, "models/loss_regressor_rf.joblib")
    torch.save(dl_res.state_dict(), "models/loss_classifier_resnet.pt")
    torch.save(dl_mlp.state_dict(), "models/loss_classifier_mlp.pt")

    # Generate Evaluation Figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cms = [
        ("Mega Ensemble (Risk)", confusion_matrix(y_risk_test, p_ens), ['Low', 'Med', 'High'], axes[0]),
        ("XGBoost (Risk)", confusion_matrix(y_risk_test, p_xgb), ['Low', 'Med', 'High'], axes[1]),
        ("LightGBM Spoilage", confusion_matrix(y_spoil_test, p_spoil_lgb), ['Good', 'Bad'], axes[2]),
    ]
    for title, mat, labels, ax in cms:
        im = ax.imshow(mat, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        for i in range(len(labels)):
            for j in range(len(labels)):
                color = "white" if mat[i, j] > mat.max() / 2 else "black"
                ax.text(j, i, format(mat[i, j], 'd'), horizontalalignment="center", color=color, fontweight='bold')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("reports/confusion_matrix_loss_models.png", dpi=300)
    plt.close()

    # Feature Importance
    cat_names = preprocessor.named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(cat_cols).tolist()
    all_feature_names = num_cols + cat_names
    feat_importances = lgb_clf.feature_importances_
    feat_df = pd.DataFrame({
        'feature': all_feature_names,
        'importance': feat_importances
    }).sort_values('importance', ascending=False)
    top_15_features = feat_df.head(15).to_dict(orient='records')

    # Save summary JSON
    metrics_summary = {
        "dataset_info": {
            "total_records": len(df),
            "train_records": len(X_train_df),
            "test_records": len(X_test_df),
            "primary_target": "wastage_risk_category",
            "primary_classes": ["Low", "Medium", "High"],
            "features_count": in_dim
        },
        "risk_classification_models": risk_results,
        "spoilage_classification_models": spoil_results,
        "regression_models": reg_results,
        "top_features": top_15_features
    }

    with open("reports/LOSS_MODEL_METRICS.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\nSaved artifacts to models/ and reports/!")

if __name__ == '__main__':
    main()
