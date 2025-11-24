"""
Módulo de predicción para el modelo de precios de casas.

Este módulo carga el modelo entrenado y realiza predicciones
sobre datos nuevos.
"""

import numpy as np
import joblib
from typing import Dict, Any
from pathlib import Path

from data_processing import preprocess_new_data
from utils import get_model_path, setup_logging

logger = setup_logging()


def predict_price(input_dict: Dict[str, Any]) -> float:
    """
    Predice el precio de una casa basado en sus características.
    
    Args:
        input_dict: Diccionario con las características de la casa.
                   Debe contener todas las features necesarias.
    
    Returns:
        float: Precio predicho en dólares
    
    Example:
        >>> features = {
        ...     'MSSubClass': 60,
        ...     'MSZoning': 'RL',
        ...     'LotArea': 8450,
        ...     'OverallQual': 7,
        ...     # ... más features
        ... }
        >>> price = predict_price(features)
        >>> print(f"Predicted price: ${price:,.2f}")
    """
    try:
        logger.info("Cargando modelo y artefactos...")
        models_path = get_model_path()
        
        # Cargar modelo y artefactos
        model = joblib.load(models_path / "best_model.pkl")
        scaler = joblib.load(models_path / "scaler.pkl")
        feature_names = joblib.load(models_path / "feature_names.pkl")
        neighborhood_mapping = joblib.load(models_path / "neighborhood_mapping.pkl")
        skewed_features = joblib.load(models_path / "skewed_features.pkl")
        
        logger.info("Preprocesando datos de entrada...")
        # Preprocesar datos
        X_processed = preprocess_new_data(
            input_dict, scaler, feature_names, neighborhood_mapping, skewed_features
        )
        
        logger.info("Realizando predicción...")
        # Predecir (en escala log)
        y_pred_log = model.predict(X_processed)[0]
        
        # Convertir a escala original
        y_pred = np.expm1(y_pred_log)
        
        logger.info(f"Predicción completada: ${y_pred:,.2f}")
        return float(y_pred)
    
    except Exception as e:
        import traceback
        logger.error(f"Error durante la predicción: {str(e)}")
        logger.error(traceback.format_exc())
        raise


def batch_predict(input_list: list) -> list:
    """
    Realiza predicciones para múltiples casas.
    
    Args:
        input_list: Lista de diccionarios con características de casas
    
    Returns:
        list: Lista de precios predichos
    """
    logger.info(f"Realizando predicciones batch para {len(input_list)} casas...")
    
    predictions = []
    for i, input_dict in enumerate(input_list):
        try:
            price = predict_price(input_dict)
            predictions.append(price)
        except Exception as e:
            logger.error(f"Error en predicción {i+1}: {str(e)}")
            predictions.append(None)
    
    logger.info(f"Predicciones batch completadas: {len([p for p in predictions if p is not None])}/{len(input_list)}")
    return predictions


if __name__ == "__main__":
    # Ejemplo de uso
    example_house = {
        'MSSubClass': 60, 'MSZoning': 'RL', 'LotFrontage': 65, 'LotArea': 8450,
        'Street': 'Pave', 'Alley': 'NA', 'LotShape': 'Reg', 'LandContour': 'Lvl',
        'Utilities': 'AllPub', 'LotConfig': 'Inside', 'LandSlope': 'Gtl',
        'Neighborhood': 'CollgCr', 'Condition1': 'Norm', 'Condition2': 'Norm',
        'BldgType': '1Fam', 'HouseStyle': '2Story', 'OverallQual': 7,
        'OverallCond': 5, 'YearBuilt': 2003, 'YearRemodAdd': 2003,
        'RoofStyle': 'Gable', 'RoofMatl': 'CompShg', 'Exterior1st': 'VinylSd',
        'Exterior2nd': 'VinylSd', 'MasVnrType': 'BrkFace', 'MasVnrArea': 196,
        'ExterQual': 'Gd', 'ExterCond': 'TA', 'Foundation': 'PConc',
        'BsmtQual': 'Gd', 'BsmtCond': 'TA', 'BsmtExposure': 'No',
        'BsmtFinType1': 'GLQ', 'BsmtFinSF1': 706, 'BsmtFinType2': 'Unf',
        'BsmtFinSF2': 0, 'BsmtUnfSF': 150, 'TotalBsmtSF': 856,
        'Heating': 'GasA', 'HeatingQC': 'Ex', 'CentralAir': 'Y',
        'Electrical': 'SBrkr', '1stFlrSF': 856, '2ndFlrSF': 854,
        'LowQualFinSF': 0, 'GrLivArea': 1710, 'BsmtFullBath': 1,
        'BsmtHalfBath': 0, 'FullBath': 2, 'HalfBath': 1, 'BedroomAbvGr': 3,
        'KitchenAbvGr': 1, 'KitchenQual': 'Gd', 'TotRmsAbvGrd': 8,
        'Functional': 'Typ', 'Fireplaces': 0, 'FireplaceQu': 'NA',
        'GarageType': 'Attchd', 'GarageYrBlt': 2003, 'GarageFinish': 'RFn',
        'GarageCars': 2, 'GarageArea': 548, 'GarageQual': 'TA',
        'GarageCond': 'TA', 'PavedDrive': 'Y', 'WoodDeckSF': 0,
        'OpenPorchSF': 61, 'EnclosedPorch': 0, '3SsnPorch': 0,
        'ScreenPorch': 0, 'PoolArea': 0, 'PoolQC': 'NA', 'Fence': 'NA',
        'MiscFeature': 'NA', 'MiscVal': 0, 'MoSold': 2, 'YrSold': 2008,
        'SaleType': 'WD', 'SaleCondition': 'Normal'
    }
    
    predicted_price = predict_price(example_house)
    print(f"\\nPrecio predicho: ${predicted_price:,.2f}")
