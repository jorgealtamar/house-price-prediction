"""
Utilidades y funciones auxiliares para el proyecto.

Este módulo contiene funciones helper para logging, manejo de rutas,
y constantes del proyecto.
"""

from pathlib import Path
import logging
from typing import Union
import sys


def get_project_root() -> Path:
    """
    Obtiene la ruta raíz del proyecto.
    
    Returns:
        Path: Ruta absoluta al directorio raíz del proyecto
    """
    return Path(__file__).parent.parent


def get_data_path(subfolder: str = "") -> Path:
    """
    Obtiene la ruta al directorio de datos.
    
    Args:
        subfolder: Subcarpeta dentro de data/ (ej: 'raw', 'processed')
    
    Returns:
        Path: Ruta al directorio de datos
    """
    data_path = get_project_root() / "data"
    if subfolder:
        data_path = data_path / subfolder
    return data_path


def get_model_path() -> Path:
    """
    Obtiene la ruta al directorio de modelos.
    
    Returns:
        Path: Ruta al directorio de modelos
    """
    return get_project_root() / "models"


def setup_logging(log_level: int = logging.INFO) -> logging.Logger:
    """
    Configura el sistema de logging.
    
    Args:
        log_level: Nivel de logging (default: INFO)
    
    Returns:
        logging.Logger: Logger configurado
    """
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


# Constantes del proyecto
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Columnas a eliminar
COLUMNS_TO_DROP = ['Id', 'PoolQC', 'MiscFeature', 'Alley', 'Fence']

# Mappings para encoding ordinal
QUALITY_MAPPINGS = {
    'ExterQual': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'ExterCond': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'BsmtQual': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'BsmtCond': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'HeatingQC': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'KitchenQual': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'FireplaceQu': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'GarageQual': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'GarageCond': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'BsmtExposure': {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4},
    'BsmtFinType1': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'BsmtFinType2': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'GarageFinish': {'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3},
}

# Features categóricas para imputar con 'None'
CATEGORICAL_NONE = [
    'MasVnrType', 'BsmtQual', 'BsmtCond', 'BsmtExposure',
    'BsmtFinType1', 'BsmtFinType2', 'GarageType', 'GarageFinish',
    'GarageQual', 'GarageCond', 'FireplaceQu'
]

# Features categóricas para imputar con moda
CATEGORICAL_MODE = [
    'Electrical', 'MSZoning', 'Utilities', 'Exterior1st',
    'Exterior2nd', 'KitchenQual', 'Functional', 'SaleType'
]

# Features numéricas para imputar con 0
NUMERIC_FILL_ZERO = [
    'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
    'BsmtFullBath', 'BsmtHalfBath', 'GarageCars', 'GarageArea'
]
