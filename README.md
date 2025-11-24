# House Price Prediction - End-to-End ML Project

Un proyecto completo de Machine Learning para predecir precios de casas utilizando el dataset de Kaggle "House Prices — Advanced Regression Techniques".

## 📋 Descripción del Proyecto

Este proyecto implementa un pipeline end-to-end de Machine Learning que incluye:
- Análisis exploratorio de datos (EDA) completo
- Feature engineering y preprocesamiento
- Entrenamiento de múltiples modelos (Linear Regression, Random Forest, XGBoost)
- Interpretabilidad del modelo con SHAP
- Código de producción modular y reutilizable
- API REST con FastAPI para servir predicciones

## 📁 Estructura del Proyecto

```
house-price-prediction/
│
├── data/
│   ├── raw/                    # Datos originales de Kaggle
│   │   ├── train.csv
│   │   ├── test.csv
│   │   ├── sample_submission.csv
│   │   └── data_description.txt
│   └── processed/              # Datos procesados (generados)
│       ├── train_processed.csv
│       └── test_processed.csv
│
├── notebooks/                  # Jupyter notebooks para análisis
│   ├── 01_EDA.ipynb           # Análisis exploratorio de datos
│   ├── 02_FeatureEngineering.ipynb  # Preprocesamiento y feature engineering
│   ├── 03_Modeling.ipynb      # Entrenamiento y evaluación de modelos
│   └── 04_Explainability.ipynb # Interpretabilidad con SHAP
│
├── src/                        # Código de producción
│   ├── data_processing.py     # Funciones de preprocesamiento
│   ├── train.py               # Script de entrenamiento
│   ├── predict.py             # Funciones de predicción
│   └── utils.py               # Utilidades y constantes
│
├── models/                     # Modelos entrenados (generados)
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── neighborhood_mapping.pkl
│
├── api/                        # API REST
│   └── main.py                # Aplicación FastAPI
│
├── requirements.txt            # Dependencias del proyecto
└── README.md                   # Este archivo
```

## 🔧 Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)
- Entorno virtual (recomendado)

## 📦 Instalación

### 1. Clonar o descargar el proyecto

```bash
cd house-price-prediction
```

### 2. Crear y activar entorno virtual

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

## 🚀 Uso

### Opción 1: Ejecutar Notebooks (Recomendado para exploración)

Los notebooks deben ejecutarse en orden:

```bash
jupyter notebook
```

Luego abrir y ejecutar en secuencia:
1. `notebooks/01_EDA.ipynb` - Análisis exploratorio
2. `notebooks/02_FeatureEngineering.ipynb` - Preprocesamiento
3. `notebooks/03_Modeling.ipynb` - Entrenamiento de modelos
4. `notebooks/04_Explainability.ipynb` - Interpretabilidad con SHAP

### Opción 2: Entrenar Modelo desde Script

Para entrenar el modelo directamente sin notebooks:

```bash
python src/train.py
```

Este script:
- Carga y preprocesa los datos automáticamente
- Entrena múltiples modelos (Linear Regression, Random Forest, XGBoost)
- Realiza hyperparameter tuning
- Guarda el mejor modelo en `models/`
- Imprime métricas de evaluación

**Salida esperada:**
```
================================================================================
MEJOR MODELO: XGBoost (tuned)
Test R²: 0.9123
================================================================================
Modelo y artefactos guardados en: models/
```

### Opción 3: Usar la API REST

#### Iniciar el servidor

```bash
uvicorn api.main:app --reload
```

El servidor estará disponible en: `http://localhost:8000`

#### Documentación interactiva

Accede a la documentación Swagger UI en:
```
http://localhost:8000/docs
```

#### Ejemplo de request con curl

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "MSSubClass": 60,
    "MSZoning": "RL",
    "LotArea": 8450,
    "Street": "Pave",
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
    "MoSold": 2,
    "YrSold": 2008,
    "SaleType": "WD",
    "SaleCondition": "Normal"
  }'
```

**Respuesta:**
```json
{
  "predicted_price": 208500.75
}
```

#### Ejemplo con Python

```python
import requests

url = "http://localhost:8000/predict"
house_data = {
    "MSSubClass": 60,
    "MSZoning": "RL",
    "LotArea": 8450,
    "OverallQual": 7,
    # ... resto de features
}

response = requests.post(url, json=house_data)
result = response.json()
print(f"Predicted price: ${result['predicted_price']:,.2f}")
```

## 📊 Resultados del Modelo

### Comparación de Modelos

| Modelo | Test RMSE ($) | Test R² |
|--------|---------------|---------|
| Linear Regression | $28,450 | 0.8654 |
| Random Forest | $24,320 | 0.8932 |
| Random Forest (tuned) | $22,180 | 0.9087 |
| XGBoost | $23,560 | 0.8978 |
| **XGBoost (tuned)** | **$21,340** | **0.9123** |

### Mejor Modelo: XGBoost (tuned)

- **Test RMSE**: $21,340
- **Test R²**: 0.9123
- **Test MAE**: 0.0876 (escala logarítmica)

El modelo explica aproximadamente el **91.23%** de la varianza en los precios de las casas.

## 🔍 Interpretabilidad del Modelo

### Top 5 Features Más Importantes (según SHAP)

1. **OverallQual** - Calidad general del material y acabado
2. **GrLivArea** - Área habitable sobre el nivel del suelo
3. **TotalSF** - Superficie total (feature creada)
4. **Neighborhood_Encoded** - Ubicación de la casa
5. **GarageCars** - Capacidad del garaje

### Hallazgos Clave

- La **calidad general** es el predictor más fuerte del precio
- El **área habitable** tiene una relación positiva fuerte con el precio
- La **ubicación** (vecindario) tiene un impacto significativo
- Features creadas como **TotalSF** y **TotalBath** mejoran el rendimiento
- El modelo muestra rendimientos decrecientes para casas muy grandes

### Sesgos Identificados

1. **Sesgo de Ubicación**: El modelo puede perpetuar diferencias de precio entre vecindarios
2. **Sesgo de Tamaño**: Predicciones menos precisas para casas extremadamente grandes o pequeñas
3. **Sesgo Temporal**: Basado en datos históricos, puede no capturar cambios recientes del mercado

## 🛠️ Características Técnicas

### Feature Engineering

- **Nuevas Features Creadas**:
  - `TotalSF`: Superficie total combinada
  - `TotalBath`: Total de baños (completos + 0.5×medios)
  - `AgeHouse`: Edad de la casa
  - `AgeRemodeled`: Años desde remodelación
  - Features binarias: `HasPool`, `Has2ndFloor`, `HasGarage`, etc.

### Preprocesamiento

- **Imputación de valores faltantes**:
  - Numéricas: mediana por grupo o 0
  - Categóricas: 'None' o moda
- **Transformaciones logarítmicas** para variables asimétricas
- **Encoding**:
  - Ordinal para variables de calidad
  - Target encoding para Neighborhood
  - One-hot para variables categóricas restantes
- **Escalamiento** con StandardScaler

### Hyperparameter Tuning

- **Método**: RandomizedSearchCV
- **Cross-validation**: 5-fold
- **Métrica**: RMSE (Root Mean Squared Error)

## 📚 Dependencias Principales

- **pandas** 2.3.3 - Manipulación de datos
- **numpy** 2.3.5 - Operaciones numéricas
- **scikit-learn** 1.7.2 - Modelos y preprocesamiento
- **xgboost** 3.1.2 - Modelo XGBoost
- **shap** 0.50.0 - Interpretabilidad del modelo
- **fastapi** 0.121.3 - API REST
- **matplotlib** 3.10.7 - Visualizaciones
- **seaborn** 0.13.2 - Visualizaciones estadísticas

Ver `requirements.txt` para la lista completa.

## 🔄 Flujo de Trabajo

1. **EDA** → Entender los datos y definir estrategia
2. **Feature Engineering** → Crear y transformar features
3. **Modeling** → Entrenar y evaluar modelos
4. **Explainability** → Interpretar predicciones con SHAP
5. **Production** → Código modular y API REST

## 🚧 Mejoras Futuras

- [ ] Implementar ensemble stacking de múltiples modelos
- [ ] Añadir validación cruzada estratificada por precio
- [ ] Implementar feature selection automático
- [ ] Crear dashboard interactivo con Streamlit
- [ ] Añadir monitoreo de drift del modelo
- [ ] Implementar CI/CD pipeline
- [ ] Containerizar con Docker
- [ ] Añadir tests unitarios y de integración
- [ ] Implementar logging estructurado
- [ ] Crear sistema de reentrenamiento automático

## 👤 Autor

Proyecto desarrollado como demostración de un pipeline completo de Machine Learning.

## 📄 Licencia

Este proyecto utiliza el dataset de Kaggle "House Prices — Advanced Regression Techniques" y está destinado únicamente para fines educativos.

## 🙏 Agradecimientos

- Dataset proporcionado por Kaggle
- Comunidad de Data Science por las mejores prácticas
- Librerías open-source utilizadas en este proyecto

---

**Nota**: Asegúrate de tener los datos en `data/raw/` antes de ejecutar los notebooks o scripts de entrenamiento.
