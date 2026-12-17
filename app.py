import streamlit as st
import pandas as pd
import joblib
import numpy as np

# =====================================================================
# 🛠️ PARCHES DE COMPATIBILIDAD INTELIGENTES PARA SCIKIT-LEARN
# =====================================================================
# 1. Parche para ColumnTransformer (_RemainderColsList)
from sklearn.compose import _column_transformer as _ct
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList:
        def __init__(self, *args, **kwargs):
            pass
    _ct._RemainderColsList = _RemainderColsList

# 2. Parche inteligente para SimpleImputer (_fill_dtype)
from sklearn.impute import SimpleImputer
if not hasattr(SimpleImputer, "_fill_dtype"):
    def obtener_fill_dtype(self):
        if "_fill_dtype" in self.__dict__:
            return self.__dict__["_fill_dtype"]
        # Detectar dinámicamente si el imputador es numérico o de texto:
        if hasattr(self, "statistics_") and self.statistics_ is not None:
            dtype_stat = np.array(self.statistics_).dtype
            if np.issubdtype(dtype_stat, np.number):
                return np.float64
        return object  # Permite strings como 'other' sin romper
        
    SimpleImputer._fill_dtype = property(
        obtener_fill_dtype,
        lambda self, val: self.__dict__.__setitem__("_fill_dtype", val)
    )
# =====================================================================

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Rendimiento Escolar",
    page_icon="🎓",
    layout="wide"
)

# Título principal y descripción
st.markdown("<h1 style='text-align: center; color: #1E3A8A;'>🎓 Predicción de Rendimiento Escolar</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #4B5563; font-size: 1.1rem;'>Introduce los datos del estudiante para predecir su calificación final con Inteligencia Artificial</p>", unsafe_allow_html=True)
st.write("---")

# Cargar el modelo guardado con reparación adaptativa de imputadores
@st.cache_resource
def cargar_modelo():
    try:
        model = joblib.load("modelo_student_performance.pkl")
        
        # Función recursiva para reparar imputadores según su tipo de dato real
        def reparar_imputers(obj):
            if hasattr(obj, "steps"):
                for _, step in obj.steps:
                    reparar_imputers(step)
            elif hasattr(obj, "transformers_"):
                for _, trans, _ in obj.transformers_:
                    reparar_imputers(trans)
            elif hasattr(obj, "named_transformers_"):
                for trans in obj.named_transformers_.values():
                    reparar_imputers(trans)
            elif isinstance(obj, SimpleImputer):
                if not hasattr(obj, "_fill_dtype"):
                    if hasattr(obj, "statistics_") and obj.statistics_ is not None:
                        dtype_stat = np.array(obj.statistics_).dtype
                        obj._fill_dtype = np.float64 if np.issubdtype(dtype_stat, np.number) else object
                    else:
                        obj._fill_dtype = object

        reparar_imputers(model)
        return model
    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}. Asegúrate de que 'modelo_student_performance.pkl' está en la misma carpeta.")
        return None

model = cargar_modelo()

# Mapeo de clases (Soporta tanto strings 'A', 'B'... como números 0, 1...)
clases_letras = {
    # Soporte para letras
    'A': ("A (Sobresaliente)", "🟢 Excelente desempeño académico, alta disciplina y constancia."),
    'B': ("B (Bueno)", "🔵 Buen rendimiento general con áreas de oportunidad menores."),
    'C': ("C (Aceptable)", "🟡 Rendimiento regular. Se sugiere reforzar hábitos de estudio."),
    'D': ("D (Suficiente)", "🟠 Rendimiento bajo. Requiere atención o tutoría de apoyo."),
    'E': ("E (Insuficiente)", "🔴 Rendimiento en riesgo. Necesita intervención académica urgente."),
    'F': ("F (Reprobado)", "❌ No aprobatorio. Requiere plan de rescate inmediato."),
    # Soporte para números por si acaso
    0: ("A (Sobresaliente)", "🟢 Excelente desempeño académico, alta disciplina y constancia."),
    1: ("B (Bueno)", "🔵 Buen rendimiento general con áreas de oportunidad menores."),
    2: ("C (Aceptable)", "🟡 Rendimiento regular. Se sugiere reforzar hábitos de estudio."),
    3: ("D (Suficiente)", "🟠 Rendimiento bajo. Requiere atención o tutoría de apoyo."),
    4: ("E (Insuficiente)", "🔴 Rendimiento en riesgo. Necesita intervención académica urgente."),
    5: ("F (Reprobado)", "❌ No aprobatorio. Requiere plan de rescate inmediato.")
}

# Crear dos columnas principales
col_izq, col_der = st.columns([3, 2], gap="large")

with col_izq:
    st.subheader("📝 Formulario del Estudiante")
    
    with st.form("formulario_alumno"):
        # Bloque 1: Datos Personales
        st.markdown("#### **📌 Datos Generales**")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Edad", min_value=12, max_value=25, value=16)
            gender = st.selectbox("Género", ["female", "male"])
            school_type = st.selectbox("Tipo de Escuela", ["public", "private"])
        with c2:
            parent_education = st.selectbox(
                "Educación de los Padres", 
                ["no formal", "high school", "diploma", "graduate", "post graduate", "phd"]
            )
            travel_time = st.selectbox("Tiempo de Traslado a la Escuela", ["<15 min", "15-30 min", "30-60 min", ">60 min"])

        st.markdown("---")
        
        # Bloque 2: Hábitos y Entorno
        st.markdown("#### **📖 Hábitos de Estudio**")
        c3, c4 = st.columns(2)
        with c3:
            study_hours = st.number_input("Horas de estudio semanales", min_value=0, max_value=60, value=18)
            attendance_percentage = st.slider("Porcentaje de asistencia (%)", 0.0, 100.0, 92.0, step=0.5)
        with c4:
            internet_access = st.radio("Acceso a Internet", ["yes", "no"], horizontal=True)
            extra_activities = st.radio("Actividades Extracurriculares", ["yes", "no"], horizontal=True)
            study_method = st.selectbox("Método de Estudio", ["self-study", "group", "traditional", "tutoring", "online"])

        st.markdown("---")

        # Bloque 3: Calificaciones Actuales
        st.markdown("#### **📊 Calificaciones Actuales (0 - 100)**")
        c5, c6, c7 = st.columns(3)
        with c5:
            math_score = st.slider("Matemáticas", 0, 100, 85)
        with c6:
            science_score = st.slider("Ciencias", 0, 100, 88)
        with c7:
            english_score = st.slider("Inglés", 0, 100, 82)
            
        # Calcular automáticamente el overall_score
        overall_score = round((math_score + science_score + english_score) / 3, 1)
        st.info(f"Promedio calculado automáticamente (Overall Score): **{overall_score}**")

        # Botón de envío
        submit_btn = st.form_submit_button("🔮 Calcular Predicción", use_container_width=True)

# Lógica de la predicción en la columna derecha
with col_der:
    st.subheader("🎯 Resultado de la Predicción")
    
    if submit_btn:
        if model is not None:
            # Crear DataFrame con el nuevo alumno
            nuevo_alumno = pd.DataFrame([{
                "age": age,
                "gender": gender,
                "school_type": school_type,
                "parent_education": parent_education,
                "study_hours": study_hours,
                "attendance_percentage": attendance_percentage,
                "internet_access": internet_access,
                "travel_time": travel_time,
                "extra_activities": extra_activities,
                "study_method": study_method,
                "math_score": math_score,
                "science_score": science_score,
                "english_score": english_score,
                "overall_score": overall_score
            }])
            
            # Realizar predicción y probabilidad
            prediccion = model.predict(nuevo_alumno)[0]
            probabilidades = model.predict_proba(nuevo_alumno)[0]
            
            # 🎯 Encontrar el índice numérico correcto para calcular la confianza
            idx = 0
            if hasattr(model, "classes_"):
                try:
                    idx = list(model.classes_).index(prediccion)
                except (ValueError, TypeError):
                    try:
                        idx = int(prediccion)
                    except:
                        idx = 0
            else:
                try:
                    idx = int(prediccion)
                except:
                    idx = 0
            
            # Asegurar índice dentro de rango
            if idx < len(probabilidades):
                confianza = probabilidades[idx] * 100
            else:
                confianza = max(probabilidades) * 100

            # Obtener etiqueta y descripción
            letra_pred, descripcion = clases_letras.get(prediccion, (f"Clase {prediccion}", ""))

            # Mostrar resultado principal
            st.success(f"### Calificación Predicha: **{letra_pred}**")
            st.metric(label="Nivel de Confianza", value=f"{confianza:.2f}%")
            st.write(f"_{descripcion}_")
            
            # Mostrar barras de probabilidad
            st.markdown("#### **Desglose de Probabilidades:**")
            letras_orden = ["Clase A", "Clase B", "Clase C", "Clase D", "Clase E", "Clase F"]
            
            # Si el modelo tiene classes_ explícitas, usar sus nombres
            if hasattr(model, "classes_"):
                letras_orden = [f"Clase {c}" for c in model.classes_]
                
            for i, p in enumerate(probabilidades):
                letra_label = letras_orden[i] if i < len(letras_orden) else f"Clase {i}"
                st.write(f"**{letra_label}** ({p*100:.2f}%)")
                st.progress(float(p))
        else:
            st.warning("El modelo no está disponible.")
    else:
        st.info("Introduce los datos en el formulario y haz clic en 'Calcular Predicción' para ver el análisis.")