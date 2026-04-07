import numpy as np
import pandas as pd
import xgboost as xgb
FEATURE_NAMES = {
    "p227": "Presión de entrada (p227)",
    "p235": "Presión de retorno (p235)",
    "PUMP_1": "Caudal de bombeo",
    "mamba_score": "Inestabilidad temporal (Mamba)"
}
class PDPExplainer:
    def __init__(self, modelo_xgb, features):
        self.modelo = modelo_xgb
        self.features = features
        self._datos_cache = None
    
    def generar_datos_referencia(self, db, n_bloques=100):
        """Usa datos de Gemsyd (telemetria_hormiga) para calcular curvas PDP."""
        res = db.table("telemetria_hormiga").select("*").execute()
        if not res.data:
            return None
        
        df = pd.DataFrame(res.data)
        
        if len(df) < 20:
            return None
        
        datos = []
        paso = max(1, len(df) // (n_bloques * 20))
        
        for i in range(0, len(df) - 20, paso * 20):
            bloque = df.iloc[i:min(i + 20, len(df))]
            datos.append({
                "p227": float(bloque['presion_psi'].max()),
                "p235": float(bloque['presion_psi'].min()),
                "PUMP_1": float(bloque['flujo_m3h'].mean()),
                "mamba_score": 0.5
            })
        
        if len(datos) < 10:
            return None
        
        self._datos_cache = pd.DataFrame(datos)
        return self._datos_cache
    
    def calcular_curva_pdp(self, feature_name, datos_referencia, n_puntos=20):
        """Calcula curva PDP para una feature."""
        valores = np.linspace(
            datos_referencia[feature_name].min(),
            datos_referencia[feature_name].max(),
            n_puntos
        )
        
        efectos = []
        for val in valores:
            df_temp = datos_referencia.copy()
            df_temp[feature_name] = val
            dmat = xgb.DMatrix(df_temp[self.features])
            pred = float(self.modelo.predict(dmat)[0])
            efectos.append(pred)
        
        return valores, np.array(efectos)
    
    def explicar_prediccion(self, datos_dict, datos_referencia):
        """Compara valor real vs curva PDP."""
        explicaciones = []
        
        for feature in self.features:
            valores_curva, efectos_curva = self.calcular_curva_pdp(
                feature, datos_referencia
            )
            
            valor_real = datos_dict[feature]
            idx = np.argmin(np.abs(valores_curva - valor_real))
            efecto_real = float(efectos_curva[idx])
            efecto_promedio = float(efectos_curva.mean())
            
            desviacion = efecto_real - efecto_promedio
            if desviacion > 0.15:
                nivel = "ALTO"
            elif desviacion < -0.15:
                nivel = "BAJO"
            else:
                nivel = "NORMAL"
            
            explicaciones.append({
                "feature": feature,
                "feature_nombre": FEATURE_NAMES.get(feature, feature),
                "valor_real": float(valor_real),
                "efecto_prediccion": efecto_real,
                "efecto_promedio": efecto_promedio,
                "desviacion": desviacion,
                "nivel": nivel
            })
        
        return sorted(explicaciones, key=lambda x: abs(x['desviacion']), reverse=True)
class GestorXAI:
    @staticmethod
    def generar_narrativa_pdp_tramo(explicaciones, localidad, id_tramo):
        """Genera narrativa cualitativa basada en analisis PDP real."""
        
        narrativa = f"[ALERTA] La localidad {localidad} tiene fuga detectada en el Tramo #{id_tramo}.\n\n"
        narrativa += "Análisis PDP (efecto marginal sobre predicción):\n"
        narrativa += "-" * 70 + "\n"
        
        for exp in explicaciones:
            nombre = exp['feature_nombre']
            valor = exp['valor_real']
            efecto = exp['efecto_prediccion']
            promedio = exp['efecto_promedio']
            nivel = exp['nivel']
            
            if exp['feature'] in ['p227', 'p235']:
                valor_str = f"{valor:.1f} PSI"
            elif exp['feature'] == 'PUMP_1':
                valor_str = f"{valor:.1f} m³/h"
            else:
                valor_str = f"{valor:.2f}"
            
            narrativa += f"• {nombre}: {valor_str}\n"
            narrativa += f"  Efecto: {efecto:.3f} (promedio: {promedio:.3f}) | {nivel}\n"
        
        narrativa += "-" * 70 + "\n\n"
        
        altos = [e for e in explicaciones if e['nivel'] == 'ALTO']
        if altos:
            causas = []
            for e in altos:
                if e['feature'] == 'p227':
                    causas.append("presión de entrada anómala")
                elif e['feature'] == 'p235':
                    causas.append("presión de retorno anómala")
                elif e['feature'] == 'PUMP_1':
                    causas.append("caudal de bombeo irregular")
                elif e['feature'] == 'mamba_score':
                    causas.append("alta inestabilidad temporal")
            
            narrativa += f"Causa(s) principal(es): {', '.join(causas)}.\n"
        else:
            narrativa += "Causa: El modelo detectó patrón anómalo en los datos.\n"
        
        narrativa += "Recomendación: Inspeccionar válvula de control y sector afectado."
        
        return narrativa
    
    @staticmethod
    def generar_narrativa_pdp_localidad(explicaciones, localidad):
        """Genera narrativa PDP a nivel de localidad."""
        
        narrativa = f"[ALERTA] La localidad {localidad} presenta anomalías en el análisis global.\n\n"
        narrativa += "Análisis PDP:\n"
        
        for exp in explicaciones:
            nombre = exp['feature_nombre']
            valor = exp['valor_real']
            efecto = exp['efecto_prediccion']
            promedio = exp['efecto_promedio']
            nivel = exp['nivel']
            
            narrativa += f"- {nombre}: {valor:.2f} | Efecto: {efecto:.3f} | {nivel}\n"
        
        return narrativa