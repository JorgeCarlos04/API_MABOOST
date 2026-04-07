# MaBoost Resiliencia

Sistema de detección de fugas en red hidráulica de Santiago de Cuba.

## 📋 Descripción

MaBoost es un sistema inteligente para la detección temprana de fugas en redes de distribución de agua, desarrollado específicamente para la infraestructura hidráulica de Santiago de Cuba. El sistema combina técnicas de aprendizaje automático de última generación:

- **XGBoost** (modelo binario) para clasificación de fugas (0 = sin fuga, 1 = fuga)
- **Mamba S6** para detección de anomalías temporales en señales de telemetría
- **Explicabilidad XAI** mediante SHAP y Partial Dependence Plots (PDP)
- **Índices de resiliencia** calculados por localidad

## 🛠️ Tecnologías Utilizadas

- **Backend**: FastAPI, Python 3.12+
- **Machine Learning**: XGBoost, PyTorch (Mamba), scikit-learn
- **Base de Datos**: Supabase (PostgreSQL)
- **Explicabilidad**: SHAP, PDP
- **Datos**: Pandas, NumPy
- **Frontend**: React (especificaciones en `Guia/ESPECIFICACIONES_FRONTEND_REACT.txt`)
- **Variables de Entorno**: python-dotenv

## 📂 Estructura del Proyecto

```
maboost_resiliencia/
├── main.py                  # API FastAPI principal
├── requeriments.txt         # Dependencias del proyecto
├── .env                     # Variables de entorno (no versionado)
│
├── services/                # Lógica de negocio
│   ├── motor_ia.py         # Motor IA (Mamba + XGBoost)
│   ├── xai_service.py      # Servicios de explicabilidad (XAI)
│   └── gemsyd_sim.py       # Generador de telemetría simulada
│
├── database/                # Capa de acceso a datos
│   ├── models.py           # Modelos de Supabase
│   └── session.py          # Gestión de conexión a Supabase
│
├── assets/                 # Modelos y archivos entrenados
│   ├── xgboost_hibrido_final.json  # Modelo XGBoost binario
│   └── mamba_resilience_v1.pth     # Modelo Mamba entrenado
│
├── 2018/                   # Datos históricos SCADA
│   ├── 2018_SCADA_Levels.csv
│   ├── 2018_SCADA_Flows.csv
│   └── 2018_Leakages.csv
│
└── Guia/                   # Documentación interna de desarrollo
    ├── CONTEXTO_MABOOST.txt
    ├── GUIA_DESARROLLO.txt
    ├── DOCUMENTACION_DEBUG.txt
    ├── Script_Base_Datos.txt
    ├── GUIA_TESTING.txt
    └── ESPECIFICACIONES_FRONTEND_REACT.txt
```

## 🚀 Instalación y Ejecución

### Prerrequisitos
- Python 3.12 o superior
- Cuenta en Supabase (URL y clave de API)
- Variables de configuración en archivo `.env`

### Pasos

1. **Clonar el repositorio**
   ```bash
   git clone <url-del-repositorio>
   cd maboost_resiliencia
   ```

2. **Crear entorno virtual** (recomendado)
   ```bash
   python -m venv venv
   source venv/bin/activate  # En Windows: venv\Scripts\activate
   ```

3. **Instalar dependencias**
   ```bash
   pip install -r requeriments.txt
   ```

4. **Configurar variables de entorno**
   Crear archivo `.env` en la raíz del proyecto:
   ```env
   SUPABASE_URL=tu_url_de_supabase
   SUPABASE_KEY=tu_anon_key_de_supabase
   ```

5. **Ejecutar la API**
   ```bash
   python main.py
   ```
   La API estará disponible en `http://localhost:8000`

6. **Documentación interactiva**
   Visitar `http://localhost:8000/docs` para ver la interfaz Swagger UI

## 🔌 Endpoints de la API

### Gestión de Tramos
- `POST /setup-tramos/{id_macro}` - Insertar tramos a un macro-nodo

### Telemetría y Simulación
- `POST /ejecutar-telemetria-red` - Generar telemetría para toda la red y ejecutar análisis IA
- `GET /debug/tramos-nivel-fallas` - Ver nivel de fallas por tramo (debug)
- `GET /debug/predicciones-raw` - Ver predicciones binarias crudas del modelo XGBoost
- `GET /debug/alertas-xai` - Ver alertas XAI generadas
- `GET /debug/modelo-status` - Ver estado de los modelos cargados
- `GET /debug/resiliencia` - Ver índices de resiliencia por localidad

## 🧠 Modelo de IA

### Arquitectura Híbrida
1. **Preprocesamiento**: Normalización de señales de telemetría (presión, flujo)
2. **Mamba S6**: Extrae características temporales y detecta anomalías en secuencias
3. **XGBoost Binario**: Clasifica si hay fuga (1) o no hay fuga (0) basado en:
   - p227: Presión de entrada máxima (PSI)
   - p235: Presión de retorno mínima (PSI)
   - PUMP_1: Caudal promedio (m³/h)
   - mamba_score: Score de anomalía del módulo Mamba

### Salida
- Predicción binaria: 0 (normal) o 1 (fuga detectada)
- Sin umbrales arbitrarios - el modelo decide directamente
- Explicabilidad mediante PDP y SHAP para entender factores contribuyentes

## 📊 Explicabilidad (XAI)

El sistema incluye capacidades de explicabilidad para entender por qué se detectó una fuga:

1. **SHAP Values**: Contribución de cada feature a la predicción individual
2. **Partial Dependence Plots (PDP)**: Efecto marginal de cada feature sobre la probabilidad de fuga
3. **Narrativa cualitativa**: Descripción legible de los factores que contribuyeron a la alerta

### Ejemplo de salida XAI:
```
[ALERTA] La localidad Centro tiene fuga en Tramo #3.

Análisis PDP (efecto marginal sobre predicción):
- Presión entrada: 53.2 PSI | Efecto: 0.82 (promedio: 0.45) | ALTO
- Mamba score: 2.1 | Efecto: 0.78 (promedio: 0.30) | ALTO
- Presión retorno: 45.0 PSI | Efecto: 0.55 (promedio: 0.50) | NORMAL
- Caudal: 42.0 m3/h | Efecto: 0.45 (promedio: 0.48) | NORMAL

Causa principal: Presión de entrada anormalmente alta e inestabilidad temporal.
Recomendación: Inspeccionar válvula de control.
```

## 📁 Datos de Entrada

El sistema utiliza datos históricos SCADA de 2018 para calibración y pruebas:

- `2018_SCADA_Levels.csv`: Niveles de presión y reservorios
- `2018_SCADA_Flows.csv`: Caudales en puntos clave de la red
- `2018_Leakages.csv`: Registros históricos de fugas conocidas

## 🧪 Pruebas y Validación

1. **Endpoint de telemetría**: `/ejecutar-telemetria-red` genera datos simulados y ejecuta el análisis completo
2. **Endpoints de debug**: Permiten verificar el estado interno del sistema:
   - Predicciones crudas
   - Alertas generadas
   - Estado de los modelos
   - Índices de resiliencia
3. **Telemetría histórica**: Los datos de 2018 pueden usarse para validación retrospectiva

## 🤝 Contribución

1. Fork el repositorio
2. Crear una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abrir un Pull Request

## 📜 Licencia

Este proyecto está bajo licencia MIT - ver archivo [LICENSE](LICENSE) para detalles.

## 👥 Créditos

Desarrollado para la Practica Laboral en el contexto de resiliencia de infraestructuras críticas.

---

*Documentación generada automáticamente basada en el análisis del código fuente*