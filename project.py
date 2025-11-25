import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Análisis Inmobiliario Melbourne",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 20px;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        padding: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Título principal
st.markdown('<h1 class="main-header">🏡 Análisis del Mercado Inmobiliario en Melbourne</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666;">Una solución analítica para entender y predecir los precios de las propiedades.</p>', unsafe_allow_html=True)
st.markdown("---")

# Cargar datos
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/melb_data.csv', encoding='utf-8')
        return df
    except FileNotFoundError:
        st.error("⚠️ Archivo 'melb_data.csv' no encontrado. Asegúrate de que esté en la carpeta 'data/'.")
        st.info("Por favor, coloca el archivo CSV en la carpeta 'data/' y recarga la aplicación.")
        st.stop()

@st.cache_data
def clean_data(df):
    """Limpia el dataframe, manejando valores nulos."""
    df_cleaned = df.copy()
    # Eliminar filas donde el precio es nulo, ya que es nuestro objetivo
    df_cleaned.dropna(subset=['Price'], inplace=True)
    
    # Imputar valores nulos para columnas numéricas con la media
    for col in ['Car', 'BuildingArea', 'YearBuilt']:
        if df_cleaned[col].isnull().any():
            df_cleaned[col].fillna(df_cleaned[col].mean(), inplace=True)
            
    # Para columnas categóricas, podríamos rellenar con el más frecuente o una categoría 'Desconocido'
    # Por simplicidad, para este modelo, nos enfocaremos en columnas con pocos nulos.
    df_cleaned.dropna(subset=['CouncilArea'], inplace=True)
    
    return df_cleaned

# Preparar datos para ML
@st.cache_data
def prepare_data_for_ml(_df):
    """Prepara los datos para machine learning"""
    df_ml = _df.copy()
    
    # Codificar variables categóricas
    encoders = {}
    categorical_cols = ['Type', 'Method', 'Regionname']
    for col in categorical_cols:
        le = LabelEncoder()
        df_ml[f'{col}_encoded'] = le.fit_transform(df_ml[col])
        encoders[col] = le
    
    # Features y target
    features = ['Rooms', 'Bathroom', 'Landsize', 'BuildingArea', 'YearBuilt', 'Car', 
                'Type_encoded', 'Method_encoded', 'Regionname_encoded']
    X = df_ml[features]
    y = df_ml['Price']
    
    # Dividir datos (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, features, encoders, df_ml

# Sidebar - Navegación
st.sidebar.title("📊 Navegación")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Selecciona una sección:",
    ["🏠 Inicio", "📈 Análisis Exploratorio", "🤖 Predicción de Precios"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.info("""
    **📚 Ciencia de Datos**
    
    Tecnologías utilizadas:
    - 🐼 Pandas
    - 🤖 Scikit-learn
    - 📊 Plotly
    - 🚀 Streamlit
""")

# Cargar datos
df_raw = load_data()
df = clean_data(df_raw)

# ========== PÁGINA: INICIO ==========
if page == "🏠 Inicio":
    st.markdown('<h2 class="sub-header">Bienvenido al Dashboard Interactivo</h2>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📊 Total de Registros",
            value=f"{len(df):,}",
            delta="Dataset completo"
        )
    
    with col2:
        st.metric(
            label="💰 Precio Promedio",
            value=f"A${df['Price'].mean():,.0f}",
            delta=f"±${df['Price'].std():,.0f}"
        )
    
    with col3:
        st.metric(
            label="📍 Regiones Analizadas",
            value=len(df['Regionname'].unique()),
            delta="Diferentes regiones"
        )
    
    with col4:
        st.metric(
            label="🏠 Tipos de Propiedad",
            value=len(df['Type'].unique()),
            delta="Casas, Apartamentos, etc."
        )
    
    st.markdown("---")
    
    # Vista previa de datos
    st.markdown("### 📋 Vista Previa de los Datos")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Información del dataset
    st.markdown("### ℹ️ Información del Dataset")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Columnas disponibles:**")
        for col in df.columns:
            st.write(f"- `{col}` ({df[col].dtype})")
    
    with col2:
        st.markdown("**Estadísticas básicas:**")
        st.dataframe(df.describe(), use_container_width=True)

# ========== PÁGINA: ANÁLISIS EXPLORATORIO ==========
elif page == "📈 Análisis Exploratorio":
    st.markdown('<h2 class="sub-header">Análisis Exploratorio de Datos</h2>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📊 Distribuciones", "🔍 Correlaciones", "📈 Tendencias"])
    
    with tab1:
        st.markdown("### Distribución de Variables")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribución de precios
            fig_price = px.histogram(
                df[df['Price'] < df['Price'].quantile(0.95)], # Filtrar outliers para mejor visualización
                x='Price', 
                nbins=50,
                title='Distribución de Precios de Propiedades',
                labels={'Price': 'Precio (AUD)'},
                color_discrete_sequence=['#1f77b4']
            )
            fig_price.update_layout(showlegend=False)
            st.plotly_chart(fig_price, use_container_width=True)
        
        with col2:
            # Distribución por combustible
            fuel_counts = df['Type'].value_counts()
            fig_type = px.pie(
                values=fuel_counts.values,
                names=fuel_counts.index,
                title='Distribución por Tipo de Propiedad (h: casa, u: unidad, t: townhouse)',
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig_type, use_container_width=True)
        
        col3, col4 = st.columns(2)
        
        with col3:
            # Distribución por transmisión
            state_counts = df['Regionname'].value_counts().head(10)
            fig_trans = px.bar(
                state_counts,
                title='Top 10 Regiones con Más Propiedades',
                labels={'x': 'Región', 'y': 'Cantidad'},
                color=state_counts.index,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            st.plotly_chart(fig_trans, use_container_width=True)
        
        with col4:
            # Distribución por número de cuartos
            year_counts = df['Rooms'].value_counts().sort_index()
            fig_year = px.line(
                x=year_counts.index,
                y=year_counts.values,
                title='Cantidad de Propiedades por # de Cuartos',
                labels={'x': '# de Cuartos', 'y': 'Cantidad de Propiedades'},
                markers=True
            )
            st.plotly_chart(fig_year, use_container_width=True)
    
    with tab2:
        st.markdown("### Análisis de Correlaciones")
        
        # Precio vs Tamaño del terreno
        df_sample = df[df['Landsize'] < df['Landsize'].quantile(0.95)].sample(1000, random_state=42)
        
        fig_land_price = px.scatter(
            df_sample,
            x='Landsize',
            y='Price',
            color='Type',
            size='Rooms',
            title='Relación entre Tamaño del Terreno y Precio',
            labels={'Landsize': 'Tamaño del Terreno (m²)', 'Price': 'Precio (AUD)'},
            opacity=0.6,
            hover_data=['Suburb', 'Rooms']
        )
        st.plotly_chart(fig_land_price, use_container_width=True)
        
        # Precio por tipo de propiedad
        fig_type_price = px.box(
            df[df['Price'] < df['Price'].quantile(0.95)],
            x='Type',
            y='Price',
            title='Distribución de Precios por Tipo de Propiedad',
            labels={'Type': 'Tipo de Propiedad', 'Price': 'Precio (AUD)'}
        )
        st.plotly_chart(fig_type_price, use_container_width=True)
    
    with tab3:
        st.markdown("### Tendencias de Mercado")
        
        # Convertir 'Date' a datetime y extraer el año
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
        df['SaleYear'] = df['Date'].dt.year
        
        # Precio promedio por año de venta
        avg_price_year = df.groupby('SaleYear')['Price'].mean().reset_index()
        fig_trend = px.line(
            avg_price_year,
            x='SaleYear',
            y='Price',
            title='Tendencia de Precio Promedio por Año de Venta',
            labels={'SaleYear': 'Año de Venta', 'Price': 'Precio Promedio (AUD)'},
            markers=True
        )
        fig_trend.update_traces(line_color='#ff7f0e', line_width=3)
        st.plotly_chart(fig_trend, use_container_width=True)
        
        # Ventas por mes
        df['SaleMonth'] = df['Date'].dt.month
        sales_by_month = df.groupby('SaleMonth').size().reset_index(name='count')
        sales_by_month['MonthName'] = sales_by_month['SaleMonth'].apply(lambda x: pd.to_datetime(str(x), format='%m').strftime('%B'))
        
        fig_month = px.bar(
            sales_by_month,
            x='MonthName',
            y='count',
            title='Ventas por Mes',
            labels={'MonthName': 'Mes', 'count': 'Cantidad de Ventas'},
            category_orders={"MonthName": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]}
        )
        st.plotly_chart(fig_month, use_container_width=True)

# ========== PÁGINA: PREDICCIÓN DE PRECIOS ==========
elif page == "🤖 Predicción de Precios":
    st.markdown('<h2 class="sub-header">Predicción de Precios con Machine Learning</h2>', unsafe_allow_html=True)
    
    st.info("🤖 Sistema de predicción de precios de propiedades usando Scikit-learn.")
    
    # Preparación de datos
    st.markdown("### 📊 Preparación de Datos")
    
    X_train, X_test, y_train, y_test, features, encoders, df_ml = prepare_data_for_ml(df)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("📚 Datos de Entrenamiento", f"{len(X_train):,} registros", delta="80%")
    with col2:
        st.metric("🧪 Datos de Prueba", f"{len(X_test):,} registros", delta="20%")
        
    st.markdown("---")
    
    # Interfaz de usuario para predicción
    st.markdown("### 🏡 Realiza una Predicción")
    
    with st.expander("Selecciona las características de la propiedad:", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            rooms = st.slider("Número de Cuartos", int(df['Rooms'].min()), int(df['Rooms'].max()), 3)
            bathroom = st.slider("Número de Baños", int(df['Bathroom'].min()), int(df['Bathroom'].max()), 1)
            car = st.slider("Espacios de Estacionamiento", 0, int(df['Car'].max()), 1)
        with col2:
            landsize = st.number_input("Tamaño del Terreno (m²)", value=int(df['Landsize'].median()))
            building_area = st.number_input("Área Construida (m²)", value=int(df['BuildingArea'].median()))
            year_built = st.slider("Año de Construcción", int(df['YearBuilt'].min()), int(df['YearBuilt'].max()), 1970)
        with col3:
            prop_type = st.selectbox("Tipo de Propiedad", df['Type'].unique())
            method = st.selectbox("Método de Venta", df['Method'].unique())
            region = st.selectbox("Región", df['Regionname'].unique())

    # Selección de modelo y entrenamiento
    st.markdown("### 🎯 Entrenamiento del Modelo")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        model_type = st.selectbox(
            "Elige el algoritmo de Machine Learning:",
            ["Regresión Lineal", "Random Forest"],
            help="Regresión Lineal: Simple y rápido. Random Forest: Más preciso pero más lento."
        )

    if st.button("🚀 Entrenar Modelo", type="primary", use_container_width=True):
        with st.spinner("Entrenando modelo de Machine Learning..."):
            
            # Crear y entrenar modelo
            if model_type == "Regresión Lineal":
                model = LinearRegression()
            else:
                model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1
                )
            
            # Entrenar
            model.fit(X_train, y_train)
            
            # Predicciones
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Evaluación
            rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
            rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
            r2_train = r2_score(y_train, y_pred_train)
            r2_test = r2_score(y_test, y_pred_test)
            mae_test = mean_absolute_error(y_test, y_pred_test)
            
            st.success(f"✅ Modelo {model_type} entrenado exitosamente!")
            
            # Métricas
            st.markdown("### 📈 Métricas del Modelo")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("RMSE (Test)", f"A${rmse_test:,.0f}", 
                         delta=f"{((rmse_test-rmse_train)/rmse_train*100):.1f}%",
                         help="Root Mean Square Error - Menor es mejor")
            
            with col2:
                st.metric("R² Score (Test)", f"{r2_test:.4f}",
                         delta=f"{((r2_test-r2_train)*100):.1f}%",
                         help="Coeficiente de determinación - Más cercano a 1 es mejor")
            
            with col3:
                accuracy = r2_test * 100
                st.metric("Precisión", f"{accuracy:.2f}%",
                         help="Porcentaje de varianza explicada")
            
            with col4:
                st.metric("MAE (Test)", f"A${mae_test:,.0f}",
                         help="Mean Absolute Error - Error promedio absoluto")
            
            # Comparación Train vs Test
            st.markdown("### 📊 Comparación: Entrenamiento vs Prueba")
            comparison_df = pd.DataFrame({
                'Métrica': ['RMSE', 'R² Score', 'MAE'],
                'Entrenamiento': [f"${rmse_train:,.0f}", f"{r2_train:.4f}", f"${mean_absolute_error(y_train, y_pred_train):,.0f}"],
                'Prueba': [f"A${rmse_test:,.0f}", f"{r2_test:.4f}", f"A${mae_test:,.0f}"]
            })
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            
            # Visualización de predicciones
            st.markdown("### 🎯 Visualización de Predicciones")
            
            # Crear DataFrame con predicciones
            predictions_df = pd.DataFrame({
                'Real': y_test,
                'Predicho': y_pred_test
            })
            
            fig_pred = go.Figure()
            
            # Puntos de predicción
            fig_pred.add_trace(go.Scatter(
                x=predictions_df['Real'],
                y=predictions_df['Predicho'],
                mode='markers',
                marker=dict(
                    size=6,
                    color=predictions_df['Real'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Precio Real (AUD)"),
                    opacity=0.6
                ),
                name='Predicciones',
                hovertemplate='<b>Real:</b> A$ %{x:,.0f}<br><b>Predicho:</b> A$ %{y:,.0f}<extra></extra>'
            ))
            
            # Línea diagonal perfecta
            max_val = max(predictions_df['Real'].max(), predictions_df['Predicho'].max())
            min_val = min(predictions_df['Real'].min(), predictions_df['Predicho'].min())
            
            fig_pred.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                line=dict(color='red', dash='dash', width=2),
                name='Predicción Perfecta'
            ))
            
            fig_pred.update_layout(
                title='Valores Reales vs Predicciones',
                xaxis_title='Precio Real (AUD)',
                yaxis_title='Precio Predicho (AUD)',
                hovermode='closest',
                height=500
            )
            
            st.plotly_chart(fig_pred, use_container_width=True)
            
            # Importancia de features (solo para Random Forest)
            if model_type == "Random Forest":
                st.markdown("### 🎯 Importancia de Variables")
                
                feature_names = ['Cuartos', 'Baños', 'Terreno', 'Área Constr.', 'Año Constr.', 'Estac.', 'Tipo', 'Método', 'Región']
                feature_importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Importancia': model.feature_importances_
                }).sort_values('Importancia', ascending=False)
                
                fig_importance = px.bar(
                    feature_importance,
                    x='Importancia',
                    y='Feature',
                    orientation='h',
                    title='Importancia de Cada Variable en el Modelo',
                    color='Importancia',
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig_importance, use_container_width=True)
            # Predicción con los datos del usuario
            st.markdown("---")
            st.markdown("### 🔮 Resultado de la Predicción")
            
            # Convertir inputs a dataframe
            input_data = {
                'Rooms': rooms,
                'Bathroom': bathroom,
                'Landsize': landsize,
                'BuildingArea': building_area,
                'YearBuilt': year_built,
                'Car': car,
                'Type_encoded': encoders['Type'].transform([prop_type])[0],
                'Method_encoded': encoders['Method'].transform([method])[0],
                'Regionname_encoded': encoders['Regionname'].transform([region])[0]
            }
            
            input_df = pd.DataFrame([input_data])
            input_df = input_df[features] # Asegurar el orden de las columnas
            
            prediction = model.predict(input_df)[0]
            
            st.success(f"**El precio estimado de la propiedad es: A${prediction:,.0f}**")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>🎓 Proyecto Final de Ciencia de Datos | Análisis del Mercado Inmobiliario</p>
        <p>Desarrollado con <b>Streamlit</b> + <b>Pandas</b> + <b>Scikit-learn</b> + <b>Plotly</b></p>
    </div>
    """,
    unsafe_allow_html=True
)