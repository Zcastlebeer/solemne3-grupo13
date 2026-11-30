# Dashboard Interactivo de Predicción de Compras en E-commerce — Grupo 13

Aplicación web desarrollada en Python con **Streamlit** y **Plotly** para la Solemne III de Introducción a la Ciencia de Datos (Universidad San Sebastián).

## Fuente de datos
- **Dataset:** Online Shoppers Purchasing Intention Dataset (UCI Machine Learning Repository)
- **DOI:** `10.24432/C5F88Q`
- **Muestra de trabajo:** 80% estratificado por `Revenue`, semilla aleatoria `13`.

## Estructura del repositorio
- `app.py`: código principal del dashboard interactivo.
- `modelo_grupo13.joblib`: pipeline entrenado (preprocesamiento + Random Forest).
- `metricas_test.json`: métricas oficiales y matriz de confusión sobre prueba reservada.
- `datos_test_dashboard.csv`: conjunto de prueba y probabilidades para exploración interactiva.
- `requirements.txt`: dependencias de Python.
- `01_EDA_y_Preparacion.ipynb` y `02_Modelado_y_Evaluacion.ipynb`: cuadernos reproducibles.

## Ejecución local
1. Clonar o descargar este repositorio y abrir una terminal en la carpeta del proyecto.
2. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
