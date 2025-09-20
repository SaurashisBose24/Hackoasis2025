import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
import joblib

def make_yearly_lags(df, lags=[1,2,3]):
    df = df.sort_values(['state','year']).copy()
    for col in ['LST','Rainfall','soil_moisture','NDVI','Irrigation_mm','Nutrient_Status']:
        for lag in lags:
            df[f'{col}_lag{lag}'] = df.groupby('state')[col].shift(lag)
    df['Rainfall_3y_mean'] = df.groupby('state')['Rainfall'].rolling(3, min_periods=1).mean().reset_index(0,drop=True)
    df['year_idx'] = df['year'] - df['year'].min()
    df['state_id'] = df['state'].astype('category').cat.codes
    return df

def prepare_supervised(df, target, forecast_horizon_years=1):
    df = df.copy()
    df = df.sort_values(['state','year'])
    df[f'{target}_tplus{forecast_horizon_years}'] = df.groupby('state')[target].shift(-forecast_horizon_years)
    return df

df = pd.read_excel("C:\Users\saurashis bose\Desktop\WebProjects\Hackoasis2025\ML\dataset_with_irrigation_and_ndvi_class.xlsx")

if 'system:index' in df.columns:
    df = df.drop(columns=['system:index'])

df['Nutrient_Status'] = df['Nutrient_Status'].map({'low':0, 'medium':1, 'high':2})

df_feats = make_yearly_lags(df, lags=[1,2,3])

for col in ['Nutrient_Status_lag1','Nutrient_Status_lag2','Nutrient_Status_lag3']:
    if col in df_feats.columns:
        df_feats[col] = df_feats[col].map({'low':0, 'medium':1, 'high':2})

df_feats = prepare_supervised(df_feats, target='Irrigation_mm', forecast_horizon_years=1)

exclude = ['state','year','Irrigation_mm','Irrigation_mm_tplus1']
features = [c for c in df_feats.columns if c not in exclude and not c.startswith('Irrigation_mm_tplus')]

df_feats[features] = df_feats[features].fillna(0)
df_feats[features] = df_feats[features].apply(pd.to_numeric)

train_df = df_feats.dropna(subset=['Irrigation_mm_tplus1']).copy()

n_splits = min(2, len(train_df['state'].unique()))
gkf = GroupKFold(n_splits=n_splits)

X = train_df[features]
y_irrig = train_df['Irrigation_mm_tplus1']

models = {}
fold = 0
maes = []

for train_idx, val_idx in gkf.split(X, y_irrig, groups=train_df['state']):
    fold += 1
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y_irrig.iloc[train_idx], y_irrig.iloc[val_idx]

    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

    params = {
        'objective': 'regression',
        'metric': 'mae',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'seed': 42,
        'verbose': -1
    }

    model = lgb.train(
        params,
        lgb_train,
        num_boost_round=2000,
        valid_sets=[lgb_val],
        callbacks=[lgb.early_stopping(stopping_rounds=50)]
    )

    y_pred = model.predict(X_val, num_iteration=model.best_iteration)
    mae = mean_absolute_error(y_val, y_pred)
    print(f'Fold {fold} MAE (irrigation):', round(mae,3))
    maes.append(mae)
    models[f'fold{fold}'] = model

print('CV mean MAE:', round(np.mean(maes),3))

lgb_train_full = lgb.Dataset(X, label=y_irrig)
final_params = {
    'objective': 'regression',
    'metric': 'mae',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'seed': 42,
    'verbose': -1
}

final_lgb = lgb.train(
    final_params,
    lgb_train_full,
    num_boost_round=1000
)

joblib.dump(final_lgb, 'lgb_irrigation_yearly_core.pkl')

X_all = df_feats[features].apply(pd.to_numeric)
df_feats['pred_irrigation'] = final_lgb.predict(X_all, num_iteration=final_lgb.best_iteration)

latest = df_feats.sort_values(['state','year']).groupby('state').tail(1).copy()
X_next = latest[features].apply(pd.to_numeric)
next_preds = final_lgb.predict(X_next, num_iteration=final_lgb.best_iteration)
results_next_year = latest[['state','year']].copy()
results_next_year['pred_irrigation_next_year'] = next_preds
results_next_year['pred_year'] = results_next_year['year'] + 1

df_feats.to_csv('all_years_pred_irrigation.csv', index=False)
results_next_year.to_csv('pred_irrigation_next_year_by_state.csv', index=False)

print("Predictions for all years and next year saved.")
print(results_next_year.head())