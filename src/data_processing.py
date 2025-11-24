"""
Módulo de procesamiento de datos para el proyecto de predicción de precios de casas.

Este módulo contiene todas las funciones necesarias para preprocesar los datos,
incluyendo imputación, creación de features, encoding y escalamiento.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

from utils import (
    get_data_path, get_model_path, setup_logging,
    COLUMNS_TO_DROP, QUALITY_MAPPINGS, CATEGORICAL_NONE,
    CATEGORICAL_MODE, NUMERIC_FILL_ZERO
)

logger = setup_logging()


def load_raw_data(file_path: str) -> pd.DataFrame:
    """
    Carga datos crudos desde un archivo CSV.
    
    Args:
        file_path: Ruta al archivo CSV
    
    Returns:
        pd.DataFrame: DataFrame con los datos cargados
    """
    logger.info(f"Cargando datos desde {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Datos cargados: {df.shape}")
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea nuevas features a partir de las existentes.
    
    Args:
        df: DataFrame con features originales
    
    Returns:
        pd.DataFrame: DataFrame con nuevas features añadidas
    """
    logger.info("Creando nuevas features...")
    
    df = df.copy()
    
    # TotalSF: Total square footage
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    
    # TotalBath: Total bathrooms
    df['TotalBath'] = (df['FullBath'] + 0.5 * df['HalfBath'] +
                       df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath'])
    
    # AgeHouse: Age of the house
    df['AgeHouse'] = df['YrSold'] - df['YearBuilt']
    
    # AgeRemodeled: Years since remodeling
    df['AgeRemodeled'] = df['YrSold'] - df['YearRemodAdd']
    
    # Binary features
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    df['Has2ndFloor'] = (df['2ndFlrSF'] > 0).astype(int)
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['HasBsmt'] = (df['TotalBsmtSF'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)
    
    logger.info(f"Features creadas. Nueva shape: {df.shape}")
    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputa valores faltantes en el DataFrame.
    
    Args:
        df: DataFrame con valores faltantes
    
    Returns:
        pd.DataFrame: DataFrame con valores imputados
    """
    logger.info("Imputando valores faltantes...")
    
    df = df.copy()
    
    # LotFrontage: imputar con mediana por Neighborhood
    if 'LotFrontage' in df.columns and 'Neighborhood' in df.columns:
        df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
            lambda x: x.fillna(x.median())
        )
    
    # MasVnrArea: imputar con 0
    if 'MasVnrArea' in df.columns:
        df['MasVnrArea'] = df['MasVnrArea'].fillna(0)
    
    # GarageYrBlt: imputar con YearBuilt
    if 'GarageYrBlt' in df.columns and 'YearBuilt' in df.columns:
        df['GarageYrBlt'] = df['GarageYrBlt'].fillna(df['YearBuilt'])
    
    # Numéricas: imputar con 0
    for col in NUMERIC_FILL_ZERO:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Categóricas: imputar con 'None'
    for col in CATEGORICAL_NONE:
        if col in df.columns:
            df[col] = df[col].fillna('None')
    
    # Categóricas: imputar con moda
    for col in CATEGORICAL_MODE:
        if col in df.columns and df[col].mode().shape[0] > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
    
    logger.info(f"Valores faltantes restantes: {df.isnull().sum().sum()}")
    return df


def apply_log_transform(df: pd.DataFrame, skew_threshold: float = 0.75, 
                        features_to_transform: list = None) -> Tuple[pd.DataFrame, list]:
    """
    Aplica transformación logarítmica a features con alta asimetría.
    
    Args:
        df: DataFrame con features numéricas
        skew_threshold: Umbral de skewness para aplicar transformación
        features_to_transform: Lista explícita de features a transformar (para inferencia)
    
    Returns:
        Tuple[pd.DataFrame, list]: DataFrame transformado y lista de features transformadas
    """
    logger.info("Aplicando transformaciones logarítmicas...")
    
    df = df.copy()
    
    if features_to_transform is None:
        # Modo entrenamiento: detectar skewness
        numeric_features = df.select_dtypes(include=[np.number]).columns
        skewed_features = df[numeric_features].apply(lambda x: x.skew())
        high_skew = skewed_features[abs(skewed_features) > skew_threshold].index.tolist()
    else:
        # Modo inferencia: usar lista predefinida
        high_skew = features_to_transform
    
    for feature in high_skew:
        if feature in df.columns:
            df[feature] = np.log1p(df[feature])
    
    logger.info(f"Transformación aplicada a {len(high_skew)} features")
    return df, high_skew


def encode_categorical(df: pd.DataFrame, target_col: Optional[str] = None,
                      neighborhood_mapping: Optional[Dict[str, float]] = None) -> Tuple[pd.DataFrame, Optional[Dict[str, float]]]:
    """
    Codifica variables categóricas (ordinal, target, y one-hot encoding).
    
    Args:
        df: DataFrame con variables categóricas
        target_col: Nombre de la columna target (para target encoding)
        neighborhood_mapping: Mapping pre-calculado para Neighborhood (para predicción)
    
    Returns:
        Tuple[pd.DataFrame, Optional[Dict]]: DataFrame codificado y mapping de Neighborhood
    """
    logger.info("Codificando variables categóricas...")
    
    df = df.copy()
    
    # Ordinal encoding para variables de calidad
    for col, mapping in QUALITY_MAPPINGS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
    
    # Target encoding para Neighborhood
    if 'Neighborhood' in df.columns:
        if neighborhood_mapping is None and target_col is not None and target_col in df.columns:
            # Crear mapping durante entrenamiento
            neighborhood_mapping = df.groupby('Neighborhood')[target_col].mean().to_dict()
        
        if neighborhood_mapping is not None:
            df['Neighborhood_Encoded'] = df['Neighborhood'].map(neighborhood_mapping)
            # Imputar con media global para neighborhoods no vistos
            global_mean = np.mean(list(neighborhood_mapping.values()))
            df['Neighborhood_Encoded'] = df['Neighborhood_Encoded'].fillna(global_mean)
            df = df.drop('Neighborhood', axis=1)
    
    # One-Hot encoding para variables categóricas restantes
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    if target_col in categorical_features:
        categorical_features.remove(target_col)
    
    if categorical_features:
        df = pd.get_dummies(df, columns=categorical_features, drop_first=True)
        logger.info(f"One-hot encoding aplicado a {len(categorical_features)} variables")
    
    return df, neighborhood_mapping


def preprocess_training_data(file_path: str) -> Tuple[pd.DataFrame, pd.Series, StandardScaler, Dict[str, float], list]:
    """
    Pipeline completo de preprocesamiento para datos de entrenamiento.
    
    Args:
        file_path: Ruta al archivo CSV de entrenamiento
    
    Returns:
        Tuple: (X_scaled, y, scaler, neighborhood_mapping)
    """
    logger.info("Iniciando preprocesamiento de datos de entrenamiento...")
    
    # Cargar datos
    df = load_raw_data(file_path)
    
    # Separar target
    y = df['SalePrice'].copy()
    df = df.drop('SalePrice', axis=1)
    
    # Eliminar columnas innecesarias
    df = df.drop([col for col in COLUMNS_TO_DROP if col in df.columns], axis=1)
    
    # Remover outliers extremos
    outliers_idx = df[(df['GrLivArea'] > 4000)].index
    if len(outliers_idx) > 0:
        df = df.drop(outliers_idx)
        y = y.drop(outliers_idx)
        df = df.reset_index(drop=True)
        y = y.reset_index(drop=True)
        logger.info(f"Outliers removidos: {len(outliers_idx)}")
    
    # Crear features
    df = create_features(df)
    
    # Imputar valores faltantes
    df = impute_missing_values(df)
    
    # Transformaciones logarítmicas
    df, skewed_features = apply_log_transform(df)
    y = np.log1p(y)
    
    # Encoding categórico
    df, neighborhood_mapping = encode_categorical(df, target_col=None)
    
    # Escalamiento
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    X_scaled = pd.DataFrame(X_scaled, columns=df.columns)
    
    logger.info(f"Preprocesamiento completado. Shape final: {X_scaled.shape}")
    
    return X_scaled, y, scaler, neighborhood_mapping, skewed_features


def preprocess_new_data(input_dict: Dict[str, Any], scaler: StandardScaler,
                       feature_names: list, neighborhood_mapping: Dict[str, float],
                       skewed_features: list) -> pd.DataFrame:
    """
    Preprocesa datos nuevos para predicción.
    
    Args:
        input_dict: Diccionario con features de entrada
        scaler: Scaler entrenado
        feature_names: Lista de nombres de features esperadas
        neighborhood_mapping: Mapping de Neighborhood a valores
        skewed_features: Lista de features que requieren log transform
    
    Returns:
        pd.DataFrame: Datos preprocesados listos para predicción
    """
    logger.info("Preprocesando datos nuevos para predicción...")
    
    # Convertir a DataFrame
    df = pd.DataFrame([input_dict])
    
    # Eliminar columnas innecesarias
    df = df.drop([col for col in COLUMNS_TO_DROP if col in df.columns], axis=1, errors='ignore')
    
    # Crear features
    df = create_features(df)
    
    # Imputar valores faltantes
    df = impute_missing_values(df)
    
    # Transformaciones logarítmicas
    df, _ = apply_log_transform(df, features_to_transform=skewed_features)
    
    # Encoding categórico
    df, _ = encode_categorical(df, target_col=None, neighborhood_mapping=neighborhood_mapping)
    
    # Asegurar que todas las features esperadas estén presentes
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    
    # Mantener solo las features esperadas en el orden correcto
    df = df[feature_names]
    
    # Escalamiento
    if df.isnull().sum().sum() > 0:
        logger.warning(f"NaNs detectados antes de escalamiento:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
        df = df.fillna(0) # Safety fill
        
    X_scaled = scaler.transform(df)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names)
    
    logger.info("Preprocesamiento de datos nuevos completado")
    
    return X_scaled
