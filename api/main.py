"""
API REST con FastAPI para predicción de precios de casas.

Este módulo implementa una API REST que permite realizar predicciones
de precios de casas usando el modelo entrenado.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import sys
from pathlib import Path

# Añadir src al path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from predict import predict_price

# Crear aplicación FastAPI
app = FastAPI(
    title="House Price Prediction API",
    description="API para predecir precios de casas usando Machine Learning",
    version="1.0.0"
)


class HouseFeatures(BaseModel):
    """Modelo Pydantic para validación de features de entrada."""
    
    MSSubClass: int = Field(..., description="Tipo de vivienda")
    MSZoning: str = Field(..., description="Clasificación de zonificación")
    LotFrontage: Optional[float] = Field(None, description="Pies lineales de calle conectados a la propiedad")
    LotArea: int = Field(..., description="Tamaño del lote en pies cuadrados")
    Street: str = Field(..., description="Tipo de acceso vial")
    Alley: Optional[str] = Field("NA", description="Tipo de acceso al callejón")
    LotShape: str = Field(..., description="Forma general de la propiedad")
    LandContour: str = Field(..., description="Planitud de la propiedad")
    Utilities: str = Field(..., description="Tipo de servicios disponibles")
    LotConfig: str = Field(..., description="Configuración del lote")
    LandSlope: str = Field(..., description="Pendiente de la propiedad")
    Neighborhood: str = Field(..., description="Ubicación física dentro de Ames")
    Condition1: str = Field(..., description="Proximidad a vía principal o ferrocarril")
    Condition2: str = Field(..., description="Proximidad a vía principal o ferrocarril (si hay segunda)")
    BldgType: str = Field(..., description="Tipo de vivienda")
    HouseStyle: str = Field(..., description="Estilo de vivienda")
    OverallQual: int = Field(..., ge=1, le=10, description="Calidad general del material y acabado")
    OverallCond: int = Field(..., ge=1, le=10, description="Calificación de condición general")
    YearBuilt: int = Field(..., description="Fecha de construcción original")
    YearRemodAdd: int = Field(..., description="Fecha de remodelación")
    RoofStyle: str = Field(..., description="Tipo de techo")
    RoofMatl: str = Field(..., description="Material del techo")
    Exterior1st: str = Field(..., description="Revestimiento exterior de la casa")
    Exterior2nd: str = Field(..., description="Revestimiento exterior (si hay más de un material)")
    MasVnrType: Optional[str] = Field("None", description="Tipo de revestimiento de mampostería")
    MasVnrArea: Optional[float] = Field(0, description="Área de revestimiento de mampostería en pies cuadrados")
    ExterQual: str = Field(..., description="Calidad del material exterior")
    ExterCond: str = Field(..., description="Condición actual del material exterior")
    Foundation: str = Field(..., description="Tipo de cimentación")
    BsmtQual: Optional[str] = Field("NA", description="Altura del sótano")
    BsmtCond: Optional[str] = Field("NA", description="Condición general del sótano")
    BsmtExposure: Optional[str] = Field("NA", description="Paredes del sótano al nivel del jardín")
    BsmtFinType1: Optional[str] = Field("NA", description="Calidad del área terminada del sótano")
    BsmtFinSF1: Optional[int] = Field(0, description="Pies cuadrados terminados tipo 1")
    BsmtFinType2: Optional[str] = Field("NA", description="Calidad del área terminada del sótano (si hay múltiples tipos)")
    BsmtFinSF2: Optional[int] = Field(0, description="Pies cuadrados terminados tipo 2")
    BsmtUnfSF: Optional[int] = Field(0, description="Pies cuadrados sin terminar del sótano")
    TotalBsmtSF: Optional[int] = Field(0, description="Pies cuadrados totales del sótano")
    Heating: str = Field(..., description="Tipo de calefacción")
    HeatingQC: str = Field(..., description="Calidad y condición de la calefacción")
    CentralAir: str = Field(..., description="Aire acondicionado central")
    Electrical: Optional[str] = Field("SBrkr", description="Sistema eléctrico")
    FirstFlrSF: int = Field(..., alias="1stFlrSF", description="Pies cuadrados del primer piso")
    SecondFlrSF: int = Field(..., alias="2ndFlrSF", description="Pies cuadrados del segundo piso")
    LowQualFinSF: int = Field(..., description="Pies cuadrados terminados de baja calidad")
    GrLivArea: int = Field(..., description="Pies cuadrados de área habitable sobre el nivel del suelo")
    BsmtFullBath: Optional[int] = Field(0, description="Baños completos en el sótano")
    BsmtHalfBath: Optional[int] = Field(0, description="Medios baños en el sótano")
    FullBath: int = Field(..., description="Baños completos sobre el nivel del suelo")
    HalfBath: int = Field(..., description="Medios baños sobre el nivel del suelo")
    BedroomAbvGr: int = Field(..., description="Número de dormitorios sobre el nivel del sótano")
    KitchenAbvGr: int = Field(..., description="Número de cocinas")
    KitchenQual: str = Field(..., description="Calidad de la cocina")
    TotRmsAbvGrd: int = Field(..., description="Total de habitaciones sobre el nivel del suelo")
    Functional: str = Field(..., description="Funcionalidad de la casa")
    Fireplaces: int = Field(..., description="Número de chimeneas")
    FireplaceQu: Optional[str] = Field("NA", description="Calidad de la chimenea")
    GarageType: Optional[str] = Field("NA", description="Ubicación del garaje")
    GarageYrBlt: Optional[float] = Field(None, description="Año de construcción del garaje")
    GarageFinish: Optional[str] = Field("NA", description="Acabado interior del garaje")
    GarageCars: Optional[int] = Field(0, description="Tamaño del garaje en capacidad de autos")
    GarageArea: Optional[int] = Field(0, description="Tamaño del garaje en pies cuadrados")
    GarageQual: Optional[str] = Field("NA", description="Calidad del garaje")
    GarageCond: Optional[str] = Field("NA", description="Condición del garaje")
    PavedDrive: str = Field(..., description="Entrada pavimentada")
    WoodDeckSF: int = Field(..., description="Área de terraza de madera en pies cuadrados")
    OpenPorchSF: int = Field(..., description="Área de porche abierto en pies cuadrados")
    EnclosedPorch: int = Field(..., description="Área de porche cerrado en pies cuadrados")
    ThreeSsnPorch: int = Field(..., alias="3SsnPorch", description="Área de porche de tres estaciones en pies cuadrados")
    ScreenPorch: int = Field(..., description="Área de porche con mosquitero en pies cuadrados")
    PoolArea: int = Field(..., description="Área de piscina en pies cuadrados")
    PoolQC: Optional[str] = Field("NA", description="Calidad de la piscina")
    Fence: Optional[str] = Field("NA", description="Calidad de la cerca")
    MiscFeature: Optional[str] = Field("NA", description="Característica miscelánea no cubierta en otras categorías")
    MiscVal: int = Field(..., description="Valor de característica miscelánea")
    MoSold: int = Field(..., ge=1, le=12, description="Mes vendido")
    YrSold: int = Field(..., description="Año vendido")
    SaleType: str = Field(..., description="Tipo de venta")
    SaleCondition: str = Field(..., description="Condición de venta")
    
    class Config:
        schema_extra = {
            "example": {
                "MSSubClass": 60,
                "MSZoning": "RL",
                "LotFrontage": 65,
                "LotArea": 8450,
                "Street": "Pave",
                "Alley": "NA",
                "LotShape": "Reg",
                "LandContour": "Lvl",
                "Utilities": "AllPub",
                "LotConfig": "Inside",
                "LandSlope": "Gtl",
                "Neighborhood": "CollgCr",
                "Condition1": "Norm",
                "Condition2": "Norm",
                "BldgType": "1Fam",
                "HouseStyle": "2Story",
                "OverallQual": 7,
                "OverallCond": 5,
                "YearBuilt": 2003,
                "YearRemodAdd": 2003,
                "RoofStyle": "Gable",
                "RoofMatl": "CompShg",
                "Exterior1st": "VinylSd",
                "Exterior2nd": "VinylSd",
                "MasVnrType": "BrkFace",
                "MasVnrArea": 196,
                "ExterQual": "Gd",
                "ExterCond": "TA",
                "Foundation": "PConc",
                "BsmtQual": "Gd",
                "BsmtCond": "TA",
                "BsmtExposure": "No",
                "BsmtFinType1": "GLQ",
                "BsmtFinSF1": 706,
                "BsmtFinType2": "Unf",
                "BsmtFinSF2": 0,
                "BsmtUnfSF": 150,
                "TotalBsmtSF": 856,
                "Heating": "GasA",
                "HeatingQC": "Ex",
                "CentralAir": "Y",
                "Electrical": "SBrkr",
                "1stFlrSF": 856,
                "2ndFlrSF": 854,
                "LowQualFinSF": 0,
                "GrLivArea": 1710,
                "BsmtFullBath": 1,
                "BsmtHalfBath": 0,
                "FullBath": 2,
                "HalfBath": 1,
                "BedroomAbvGr": 3,
                "KitchenAbvGr": 1,
                "KitchenQual": "Gd",
                "TotRmsAbvGrd": 8,
                "Functional": "Typ",
                "Fireplaces": 0,
                "FireplaceQu": "NA",
                "GarageType": "Attchd",
                "GarageYrBlt": 2003,
                "GarageFinish": "RFn",
                "GarageCars": 2,
                "GarageArea": 548,
                "GarageQual": "TA",
                "GarageCond": "TA",
                "PavedDrive": "Y",
                "WoodDeckSF": 0,
                "OpenPorchSF": 61,
                "EnclosedPorch": 0,
                "3SsnPorch": 0,
                "ScreenPorch": 0,
                "PoolArea": 0,
                "PoolQC": "NA",
                "Fence": "NA",
                "MiscFeature": "NA",
                "MiscVal": 0,
                "MoSold": 2,
                "YrSold": 2008,
                "SaleType": "WD",
                "SaleCondition": "Normal"
            }
        }


class PredictionResponse(BaseModel):
    """Modelo de respuesta para predicciones."""
    predicted_price: float = Field(..., description="Precio predicho en dólares")


@app.get("/")
async def root():
    """Endpoint raíz con información de la API."""
    return {
        "message": "House Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Predecir precio de una casa",
            "/health": "GET - Verificar estado de la API",
            "/docs": "GET - Documentación interactiva (Swagger UI)"
        }
    }


@app.get("/health")
async def health_check():
    """Endpoint de health check."""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(house: HouseFeatures):
    """
    Predice el precio de una casa basado en sus características.
    
    Args:
        house: Características de la casa (HouseFeatures)
    
    Returns:
        PredictionResponse: Precio predicho
    
    Raises:
        HTTPException: Si ocurre un error durante la predicción
    """
    try:
        # Convertir Pydantic model a dict
        house_dict = house.dict(by_alias=True)
        
        # Realizar predicción
        predicted_price = predict_price(house_dict)
        
        return PredictionResponse(predicted_price=predicted_price)
    
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail="Modelo no encontrado. Por favor entrene el modelo primero ejecutando 'python src/train.py'"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error durante la predicción: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)
