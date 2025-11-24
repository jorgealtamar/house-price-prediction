"""
Script de entrenamiento del modelo de predicción de precios de casas.

Este script entrena múltiples modelos, realiza hyperparameter tuning,
y guarda el mejor modelo junto con sus artefactos.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import joblib

from data_processing import preprocess_training_data
from utils import get_data_path, get_model_path, setup_logging, RANDOM_STATE, TEST_SIZE

logger = setup_logging()


def train_models(X_train: pd.DataFrame, X_test: pd.DataFrame,
                y_train: pd.Series, y_test: pd.Series) -> dict:
    """
    Entrena múltiples modelos y retorna resultados.
    
    Args:
        X_train, X_test: Features de entrenamiento y prueba
        y_train, y_test: Target de entrenamiento y prueba
    
    Returns:
        dict: Diccionario con modelos entrenados y métricas
    """
    results = {}
    
    # 1. Linear Regression
    logger.info("Entrenando Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    results['Linear Regression'] = {
        'model': lr,
        'test_rmse': np.sqrt(mean_squared_error(y_test, lr.predict(X_test))),
        'test_r2': r2_score(y_test, lr.predict(X_test))
    }
    
    # 2. Random Forest
    logger.info("Entrenando Random Forest...")
    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    results['Random Forest'] = {
        'model': rf,
        'test_rmse': np.sqrt(mean_squared_error(y_test, rf.predict(X_test))),
        'test_r2': r2_score(y_test, rf.predict(X_test))
    }
    
    # 3. Random Forest con tuning
    logger.info("Hyperparameter tuning para Random Forest...")
    rf_params = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    rf_random = RandomizedSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        rf_params, n_iter=15, cv=5, scoring='neg_root_mean_squared_error',
        random_state=RANDOM_STATE, n_jobs=-1, verbose=1
    )
    rf_random.fit(X_train, y_train)
    results['Random Forest (tuned)'] = {
        'model': rf_random.best_estimator_,
        'test_rmse': np.sqrt(mean_squared_error(y_test, rf_random.predict(X_test))),
        'test_r2': r2_score(y_test, rf_random.predict(X_test))
    }
    
    # 4. XGBoost
    logger.info("Entrenando XGBoost...")
    xgb_model = xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    xgb_model.fit(X_train, y_train)
    results['XGBoost'] = {
        'model': xgb_model,
        'test_rmse': np.sqrt(mean_squared_error(y_test, xgb_model.predict(X_test))),
        'test_r2': r2_score(y_test, xgb_model.predict(X_test))
    }
    
    # 5. XGBoost con tuning
    logger.info("Hyperparameter tuning para XGBoost...")
    xgb_params = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    xgb_random = RandomizedSearchCV(
        xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        xgb_params, n_iter=20, cv=5, scoring='neg_root_mean_squared_error',
        random_state=RANDOM_STATE, n_jobs=-1, verbose=1
    )
    xgb_random.fit(X_train, y_train)
    results['XGBoost (tuned)'] = {
        'model': xgb_random.best_estimator_,
        'test_rmse': np.sqrt(mean_squared_error(y_test, xgb_random.predict(X_test))),
        'test_r2': r2_score(y_test, xgb_random.predict(X_test))
    }
    
    return results


def main():
    """Función principal de entrenamiento."""
    logger.info("="*80)
    logger.info("INICIANDO ENTRENAMIENTO DE MODELOS")
    logger.info("="*80)
    
    # Cargar y preprocesar datos
    train_path = get_data_path("raw") / "train.csv"
    X, y, scaler, neighborhood_mapping, skewed_features = preprocess_training_data(str(train_path))
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Entrenar modelos
    results = train_models(X_train, X_test, y_train, y_test)
    
    # Encontrar mejor modelo
    best_model_name = max(results, key=lambda x: results[x]['test_r2'])
    best_model = results[best_model_name]['model']
    
    logger.info("\\n" + "="*80)
    logger.info("RESULTADOS DE MODELOS")
    logger.info("="*80)
    for name, res in results.items():
        logger.info(f"{name}:")
        logger.info(f"  Test RMSE (log): {res['test_rmse']:.4f}")
        logger.info(f"  Test R²: {res['test_r2']:.4f}")
    
    logger.info("\\n" + "="*80)
    logger.info(f"MEJOR MODELO: {best_model_name}")
    logger.info(f"Test R²: {results[best_model_name]['test_r2']:.4f}")
    logger.info("="*80)
    
    # Guardar artefactos
    models_path = get_model_path()
    models_path.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(best_model, models_path / "best_model.pkl")
    joblib.dump(scaler, models_path / "scaler.pkl")
    joblib.dump(X.columns.tolist(), models_path / "feature_names.pkl")
    joblib.dump(neighborhood_mapping, models_path / "neighborhood_mapping.pkl")
    joblib.dump(skewed_features, models_path / "skewed_features.pkl")
    
    logger.info(f"\\nModelo y artefactos guardados en: {models_path}")
    logger.info("Entrenamiento completado exitosamente!")


if __name__ == "__main__":
    main()
