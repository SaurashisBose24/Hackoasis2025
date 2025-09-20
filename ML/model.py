# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
import joblib
import os

MODEL_PATH = "lgb_irrigation_yearly_core.pkl"

def make_yearly_lags(df, lags=[1,2,3]):
    df = df.sort_values(['state','year']).copy()
    for col in ['LST','Rainfall','soil_moisture','NDVI','Irrigation_mm','Nutrient_Status']:
        for lag in lags:
            df[f'{col}_lag{lag}'] = df.groupby('state')[col].shift(lag)
    df['Rainfall_3y_mean'] = (
        df.groupby('state')['Rainfall']
          .rolling(3, min_periods=1).mean().reset_index(0, drop=True)
    )
    df['year_idx'] = df['year'] - df['year'].min()
    df['state_id'] = df['state'].astype('category').cat.codes
    return df

def prepare_supervised(df, target, forecast_horizon_years=1):
    df = df.copy().sort_values(['state','year'])
    df[f'{target}_tplus{forecast_horizon_years}'] = (
        df.groupby('state')[target].shift(-forecast_horizon_years)
    )
    return df

def train_and_save():
    df = pd.read_excel("dataset_with_irrigation_and_ndvi_class.xlsx")

    if 'system:index' in df.columns:
        df = df.drop(columns=['system:index'])

    df['Nutrient_Status'] = df['Nutrient_Status'].map({'low':0,'medium':1,'high':2})
    df_feats = make_yearly_lags(df, lags=[1,2,3])

    for col in ['Nutrient_Status_lag1','Nutrient_Status_lag2','Nutrient_Status_lag3']:
        if col in df_feats.columns:
            df_feats[col] = df_feats[col].map({'low':0,'medium':1,'high':2})

    df_feats = prepare_supervised(df_feats, target='Irrigation_mm', forecast_horizon_years=1)

    exclude = ['state','year','Irrigation_mm','Irrigation_mm_tplus1']
    features = [c for c in df_feats.columns if c not in exclude and not c.startswith('Irrigation_mm_tplus')]
    df_feats[features] = df_feats[features].fillna(0).apply(pd.to_numeric)

    train_df = df_feats.dropna(subset=['Irrigation_mm_tplus1']).copy()
    X = train_df[features]
    y = train_df['Irrigation_mm_tplus1']

    # GroupKFold for validation
    n_splits = min(2, len(train_df['state'].unique()))
    gkf = GroupKFold(n_splits=n_splits)

    maes = []
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=train_df['state']), 1):
        model = lgb.train(
            {'objective':'regression','metric':'mae','learning_rate':0.05,
             'num_leaves':31,'seed':42,'verbose':-1},
            lgb.Dataset(X.iloc[tr], label=y.iloc[tr]),
            num_boost_round=2000,
            valid_sets=[lgb.Dataset(X.iloc[va], label=y.iloc[va])],
            callbacks=[lgb.early_stopping(stopping_rounds=50)]
        )
        pred = model.predict(X.iloc[va], num_iteration=model.best_iteration)
        mae = mean_absolute_error(y.iloc[va], pred)
        print(f"Fold {fold} MAE: {mae:.3f}")
        maes.append(mae)

    print("CV Mean MAE:", np.mean(maes))

    # Train final model on full dataset
    final_model = lgb.train(
        {'objective':'regression','metric':'mae','learning_rate':0.05,
         'num_leaves':31,'seed':42,'verbose':-1},
        lgb.Dataset(X, label=y),
        num_boost_round=1000
    )

    joblib.dump(final_model, MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        train_and_save()
    else:
        print("Model already exists. Delete it if you want to retrain.")