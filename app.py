import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_score, recall_score, f1_score

st.set_page_config(
    page_title="Dashboard E-commerce | Grupo 13",
    page_icon="🛒",
    layout="wide"
)

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_grupo13.joblib")

@st.cache_data
def cargar_datos():
    with open("metricas_test.json", "r", encoding="utf-8") as f:
        metricas = json.load(f)
    df_test = pd.read_csv("datos_test_dashboard.csv")
    return metricas, df_test

try:
    modelo = cargar_modelo()
    metricas_json, df_test = cargar_datos()
except Exception as e:
    st.error(f"Error al cargar archivos del modelo o datos: {e}")
    st.stop()

# Encabezado y Contexto (Req. 9.6)
st.title("🛒 Predicción de Intención de Compra en E-commerce")
st.caption(
    "Proyecto Solemne III — Grupo 13 | Metodología CRISP-DM | "
    "Fuente: UCI Machine Learning Repository — Online Shoppers Purchasing Intention (DOI: 10.24432/C5F88Q)"
)

st.info(
    "**Contexto y decisión (Usuario: Jefe de E-commerce / Marketing Digital):** "
    "En este sitio solo el **15,5%** de las sesiones terminan en compra. Este dashboard permite identificar "
    "sesiones con alta probabilidad de conversión para activar campañas de retargeting o cupones oportunos.\n\n"
    "**Hallazgo principal:** `PageValues` concentra el **38,2%** de la importancia relativa del modelo, seguido por "
    "`ExitRates` (7,5%) y la duración de navegación. El modelo Random Forest detecta el **77,3%** de los compradores "
    "reales (`F1 = 0,6841`), permitiendo focalizar incentivos sin regalar descuentos de forma masiva."
)

# Controles interactivos en barra lateral (Req. 9.6)
st.sidebar.header("🎛️ Controles de exploración")
st.sidebar.write("Modifica estos filtros para actualizar los indicadores y gráficos de la pestaña 2:")

meses_disp = sorted(df_test["Month"].unique().tolist())
meses_sel = st.sidebar.multiselect("1. Filtrar por mes (Month):", options=meses_disp, default=meses_disp)

visitantes_disp = sorted(df_test["VisitorType"].unique().tolist())
visitantes_sel = st.sidebar.multiselect("2. Tipo de visitante (VisitorType):", options=visitantes_disp, default=visitantes_disp)

umbral = st.sidebar.slider(
    "3. Umbral de probabilidad para clasificar como Compra:",
    min_value=0.10, max_value=0.90, value=0.50, step=0.05,
    help="Bajar el umbral capta más compradores (mayor Recall), pero aumenta falsas alarmas (menor Precision)."
)

tab1, tab2, tab3 = st.tabs([
    "📊 1. Resultados del Modelo (Prueba)",
    "🔎 2. Exploración Interactiva",
    "🧪 3. Predecir Nuevo Registro"
])

# PESTAÑA 1: RESULTADOS OFICIALES DEL CUADERNO (Req. 9.2)
with tab1:
    st.subheader("Desempeño oficial en conjunto de prueba reservado (n = 2.934, umbral = 0,50)")
    m_rf = metricas_json["metricas_test"]
    m_base = metricas_json["metricas_base"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m_rf['Accuracy']:.4f}", f"{m_rf['Accuracy'] - m_base['Accuracy']:+.4f} vs base")
    c2.metric("Precision (Compra)", f"{m_rf['Precision (Compra=1)']:.4f}", f"{m_rf['Precision (Compra=1)'] - m_base['Precision (Compra=1)']:+.4f} vs base")
    c3.metric("Recall (Compra)", f"{m_rf['Recall (Compra=1)']:.4f}", f"{m_rf['Recall (Compra=1)'] - m_base['Recall (Compra=1)']:+.4f} vs base")
    c4.metric("F1-score (Compra)", f"{m_rf['F1-score (Compra=1)']:.4f}", f"{m_rf['F1-score (Compra=1)'] - m_base['F1-score (Compra=1)']:+.4f} vs base")
    c5.metric("ROC-AUC", f"{m_rf['ROC-AUC']:.4f}", f"{m_rf['ROC-AUC'] - m_base['ROC-AUC']:+.4f} vs base")

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        cm = np.array(metricas_json["matriz_confusion"])
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues",
            x=["Predicho: No Compra (0)", "Predicho: Compra (1)"],
            y=["Real: No Compra (0)", "Real: Compra (1)"],
            labels=dict(x="Predicción del modelo", y="Valor real", color="Sesiones"),
            title="Matriz de confusión en prueba (Random Forest)"
        )
        fig_cm.update_layout(height=420)
        st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown(
            "**Interpretación:** El modelo identifica correctamente **354 de 458 compras reales** (Recall = 77,3%) "
            "y genera 223 falsos positivos sobre 2.476 sesiones sin compra."
        )

    with col_g2:
        df_imp = pd.DataFrame(metricas_json["top_importancias"]).sort_values("Importancia", ascending=True)
        df_imp["Variable_limpia"] = df_imp["Variable"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
        fig_imp = px.bar(
            df_imp, x="Importancia", y="Variable_limpia", orientation="h",
            title="Top 10 variables más influyentes (Importancia relativa)",
            labels={"Importancia": "Importancia relativa (proporción)", "Variable_limpia": "Variable"},
            color="Importancia", color_continuous_scale="Teal"
        )
        fig_imp.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.markdown(
            "**Interpretación:** `PageValues` domina la predicción (38,2%), seguido por `ExitRates` (7,5%) y las "
            "variables de duración y páginas vistas creadas en ingeniería de características."
        )

    st.warning(
        "**Limitaciones importantes:** (1) Datos históricos de 2018 que no reflejan cambios recientes de e-commerce; "
        "(2) no incluye precio, margen ni categoría de producto; (3) variables como `PageValues`, `BounceRates` y "
        "`ExitRates` se consolidan al cierre de la sesión, por lo que el modelo es útil para retargeting post-sesión "
        "y requiere validación en vivo antes de automatizar ofertas en tiempo real."
    )

# PESTAÑA 2: EXPLORACIÓN INTERACTIVA (Req. 9.6)
with tab2:
    st.subheader("Simulación de segmento y umbral de decisión (sobre prueba reservada)")

    if not meses_sel or not visitantes_sel:
        st.error("Debes seleccionar al menos un **Mes** y un **Tipo de visitante** en el panel izquierdo para visualizar los gráficos.")
    else:
        df_filt = df_test[(df_test["Month"].isin(meses_sel)) & (df_test["VisitorType"].isin(visitantes_sel))].copy()
        if len(df_filt) == 0:
            st.warning("No existen registros para esa combinación de filtros. Amplía tu selección.")
        else:
            y_real_f = df_filt["Revenue_Real"]
            y_pred_f = (df_filt["Probabilidad_Compra"] >= umbral).astype(int)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Sesiones filtradas", f"{len(df_filt):,}")
            k2.metric("Precision (umbral actual)", f"{precision_score(y_real_f, y_pred_f, zero_division=0):.4f}")
            k3.metric("Recall (umbral actual)", f"{recall_score(y_real_f, y_pred_f, zero_division=0):.4f}")
            k4.metric("F1-score (umbral actual)", f"{f1_score(y_real_f, y_pred_f, zero_division=0):.4f}")

            col_e1, col_e2 = st.columns(2)
            with col_e1:
                fig_hist = px.histogram(
                    df_filt, x="Probabilidad_Compra",
                    color=df_filt["Revenue_Real"].map({0: "No Compra (0)", 1: "Compra (1)"}),
                    nbins=25, barmode="overlay", opacity=0.65,
                    title=f"Distribución de probabilidad predicha (umbral = {umbral:.2f})",
                    labels={"Probabilidad_Compra": "Probabilidad estimada de compra", "count": "Sesiones", "color": "Clase real"}
                )
                fig_hist.add_vline(x=umbral, line_dash="dash", line_color="red", annotation_text=f"Umbral {umbral:.2f}")
                st.plotly_chart(fig_hist, use_container_width=True)

            with col_e2:
                resumen_mes = (
                    df_filt.assign(Pred_Umbral=y_pred_f)
                    .groupby("Month", as_index=False)
                    .agg(Tasa_Real=("Revenue_Real", "mean"), Tasa_Predicha=("Pred_Umbral", "mean"))
                )
                resumen_mes["Tasa_Real (%)"] = (resumen_mes["Tasa_Real"] * 100).round(2)
                resumen_mes["Tasa_Predicha (%)"] = (resumen_mes["Tasa_Predicha"] * 100).round(2)

                fig_mes = go.Figure()
                fig_mes.add_trace(go.Bar(name="Compra real (%)", x=resumen_mes["Month"], y=resumen_mes["Tasa_Real (%)"], marker_color="#1f77b4"))
                fig_mes.add_trace(go.Bar(name="Clasificados como compra (%)", x=resumen_mes["Month"], y=resumen_mes["Tasa_Predicha (%)"], marker_color="#ff7f0e"))
                fig_mes.update_layout(
                    barmode="group", title="Tasa real vs. sesiones activadas por mes (%)",
                    xaxis_title="Mes", yaxis_title="Porcentaje de sesiones (%)"
                )
                st.plotly_chart(fig_mes, use_container_width=True)

            st.caption(
                f"Con el umbral **{umbral:.2f}**, el modelo activaría campaña en **{int(y_pred_f.sum())} sesiones** "
                f"({y_pred_f.mean()*100:.1f}% del segmento seleccionado), captando el "
                f"**{recall_score(y_real_f, y_pred_f, zero_division=0)*100:.1f}%** de las compras reales del segmento."
            )

# PESTAÑA 3: PREDICCIÓN DE NUEVOS REGISTROS Y MANEJO DE ERRORES (Req. 9.3 y 9.4)
COLUMNAS_BASE = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
    "SpecialDay", "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend"
]

def validar_y_preparar_df(df_in):
    errores = []
    faltantes = [c for c in COLUMNAS_BASE if c not in df_in.columns]
    if faltantes:
        return None, [f"Faltan columnas obligatorias en el archivo: {', '.join(faltantes)}."]

    df_proc = df_in[COLUMNAS_BASE].copy()

    if df_proc.isna().any().any():
        cols_na = df_proc.columns[df_proc.isna().any()].tolist()
        errores.append(f"Existen valores vacíos o nulos en: {', '.join(cols_na)}. Completa todos los campos.")

    cols_numericas = [
        "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
        "SpecialDay", "OperatingSystems", "Browser", "Region", "TrafficType"
    ]
    for col in cols_numericas:
        df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce")
        if df_proc[col].isna().any():
            errores.append(f"La columna '{col}' contiene texto o valores no numéricos. Ingresa solo números.")
        elif (df_proc[col] < 0).any():
            errores.append(f"La columna '{col}' no puede tener valores negativos. Corrígelo por un número >= 0.")

    for tasa in ["BounceRates", "ExitRates", "SpecialDay"]:
        if df_proc[tasa].notna().all() and ((df_proc[tasa] < 0) | (df_proc[tasa] > 1)).any():
            errores.append(f"La columna '{tasa}' debe estar entre 0 y 1 (por ejemplo, 0.05).")

    if df_proc["Weekend"].dtype == bool:
        df_proc["Weekend"] = df_proc["Weekend"].astype(int)
    else:
        mapa_wk = {"true": 1, "false": 0, "1": 1, "0": 0, "sí": 1, "si": 1, "no": 0}
        df_proc["Weekend"] = df_proc["Weekend"].astype(str).str.strip().str.lower().map(mapa_wk)
        if df_proc["Weekend"].isna().any():
            errores.append("La columna 'Weekend' solo acepta 0, 1, True o False.")

    if errores:
        return None, errores

    df_proc["Total_Pages"] = df_proc["Administrative"] + df_proc["Informational"] + df_proc["ProductRelated"]
    df_proc["Total_Duration"] = df_proc["Administrative_Duration"] + df_proc["Informational_Duration"] + df_proc["ProductRelated_Duration"]
    df_proc["Avg_Duration_Per_Page"] = df_proc["Total_Duration"] / (df_proc["Total_Pages"] + 1)

    return df_proc, []

with tab3:
    st.subheader("Evaluar una nueva sesión (Formulario individual o archivo CSV)")
    modo = st.radio("Elige el modo de ingreso:", ["Formulario manual", "Cargar archivo CSV"], horizontal=True)

    if modo == "Formulario manual":
        st.caption("Ingresa los datos de una sesión. Si introduces un valor negativo o una tasa > 1, el sistema te indicará cómo corregirlo.")
        with st.form("form_prediccion"):
            f1, f2, f3 = st.columns(3)
            with f1:
                admin = st.number_input("Páginas administrativas (Administrative)", value=2, step=1)
                admin_dur = st.number_input("Duración administrativa (seg)", value=60.0, step=10.0)
                info = st.number_input("Páginas informativas (Informational)", value=0, step=1)
                info_dur = st.number_input("Duración informativa (seg)", value=0.0, step=10.0)
                prod = st.number_input("Páginas de producto (ProductRelated)", value=25, step=1)
                prod_dur = st.number_input("Duración producto (seg)", value=900.0, step=30.0)
            with f2:
                bounce = st.number_input("BounceRates (0 a 1)", value=0.01, format="%.4f")
                exit_r = st.number_input("ExitRates (0 a 1)", value=0.02, format="%.4f")
                page_val = st.number_input("PageValues (USD aprox.)", value=15.0, step=1.0)
                special = st.number_input("SpecialDay (0 a 1)", value=0.0, step=0.2)
                month = st.selectbox("Mes (Month)", ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], index=8)
                visitor = st.selectbox("Tipo de visitante (VisitorType)", ["Returning_Visitor", "New_Visitor", "Other"])
            with f3:
                os_sys = st.number_input("Sistema operativo (código 1–8)", value=2, step=1)
                browser = st.number_input("Navegador (código 1–13)", value=2, step=1)
                region = st.number_input("Región (código 1–9)", value=1, step=1)
                traffic = st.number_input("Tipo de tráfico (código 1–20)", value=2, step=1)
                weekend = st.selectbox("¿Fin de semana? (Weekend)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")

            enviar = st.form_submit_button("🔮 Predecir intención de compra")

        if enviar:
            registro = pd.DataFrame([{
                "Administrative": admin, "Administrative_Duration": admin_dur,
                "Informational": info, "Informational_Duration": info_dur,
                "ProductRelated": prod, "ProductRelated_Duration": prod_dur,
                "BounceRates": bounce, "ExitRates": exit_r, "PageValues": page_val,
                "SpecialDay": special, "Month": month, "OperatingSystems": os_sys,
                "Browser": browser, "Region": region, "TrafficType": traffic,
                "VisitorType": visitor, "Weekend": weekend
            }])

            df_listo, errores = validar_y_preparar_df(registro)
            if errores:
                for err in errores:
                    st.error(f"⚠️ Dato inválido: {err}")
            else:
                try:
                    prob = float(modelo.predict_proba(df_listo)[0, 1])
                    pred = int(prob >= umbral)
                    if pred == 1:
                        st.success(f"**Resultado: COMPRA PROBABLE (Clase 1)** — Probabilidad estimada: **{prob*100:.1f}%** (umbral activo: {umbral:.2f}).")
                        st.write("💡 **Acción sugerida:** Priorizar seguimiento comercial / recordatorio de carrito sin necesidad de descuento agresivo.")
                    else:
                        st.info(f"**Resultado: NO COMPRA (Clase 0)** — Probabilidad estimada: **{prob*100:.1f}%** (umbral activo: {umbral:.2f}).")
                        st.write("💡 **Acción sugerida:** No asignar incentivo de alto costo; mantener campaña estándar de remarketing.")
                except Exception as e:
                    st.error(f"No se pudo procesar la predicción. Verifica el formato de los datos. Detalle técnico: {e}")

    else:
        st.write("Sube un archivo `.csv` con las 17 columnas base del conjunto UCI (las 3 variables adicionales se calculan automáticamente).")
        plantilla = df_test[COLUMNAS_BASE].head(3)
        st.download_button(
            "⬇️ Descargar CSV de ejemplo (3 filas válidas)",
            data=plantilla.to_csv(index=False).encode("utf-8"),
            file_name="ejemplo_nuevos_registros.csv",
            mime="text/csv"
        )

        archivo_csv = st.file_uploader("Selecciona tu archivo CSV", type=["csv"])
        if archivo_csv is not None:
            try:
                df_subido = pd.read_csv(archivo_csv)
                if len(df_subido) == 0:
                    st.error("⚠️ El archivo CSV está vacío. Agrega al menos una fila con datos.")
                else:
                    df_listo, errores = validar_y_preparar_df(df_subido)
                    if errores:
                        for err in errores:
                            st.error(f"⚠️ Error en el archivo CSV: {err}")
                    else:
                        probs = modelo.predict_proba(df_listo)[:, 1]
                        preds = (probs >= umbral).astype(int)
                        salida = df_subido.copy()
                        salida["Probabilidad_Compra"] = np.round(probs, 4)
                        salida["Prediccion_Clase"] = np.where(preds == 1, "Compra (1)", "No Compra (0)")
                        st.success(f"Se procesaron correctamente **{len(salida)} registros** con el umbral {umbral:.2f}.")
                        st.dataframe(salida, use_container_width=True)
            except Exception as e:
                st.error(f"⚠️ No se pudo leer el archivo CSV. Asegúrate de que esté separado por comas y sin daños. Detalle: {e}")
