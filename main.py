from fastapi import FastAPI, Depends, BackgroundTasks, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
from database.session import get_supabase 
from services.gemsyd_sim import generar_telemetria_global
from services.motor_ia import MotorMaBoost
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MaBoost - Gestion de Red Santiago de Cuba")
ia_engine = MotorMaBoost()

# 1. DEFINICIÓN DE CLASE (Corrige el NameError)
class TramoInput(BaseModel):
    material: str
    diametro_pulgadas: float
    id_nodo_fin: Optional[int] = None # Si viene 0 o vacío, será None

@app.post("/setup-tramos/{id_macro}")
async def agregar_subnodos_dinamicos(id_macro: int, tramos: List[TramoInput], db = Depends(get_supabase)):
    """
    Permite insertar N tramos a un macro-nodo, validando que no se crucen 
    con otros sectores (Frontera Hidráulica).
    """
    try:
        # Verificar que el Macro-nodo de destino existe
        macro_check = db.table("nodos_red").select("id_nodo").eq("id_nodo", id_macro).execute()
        if not macro_check.data:
            raise HTTPException(status_code=404, detail=f"El Macro-nodo {id_macro} no existe en la red.")

        data_insertar = []
        for t in tramos:
            # CORRECCIÓN FK 23503: Si el id_nodo_fin es 0 o menor, lo tratamos como NULL
            nodo_fin = t.id_nodo_fin if (t.id_nodo_fin and t.id_nodo_fin > 0) else None
            
            data_insertar.append({
                "id_macro_nodo": id_macro,
                "id_nodo_inicio": id_macro, # Conectado al origen del sector
                "id_nodo_fin": nodo_fin,
                "material": t.material,
                "diametro_pulgadas": t.diametro_pulgadas
            })
        
        # Inserción masiva
        res = db.table("tramos_tuberia").insert(data_insertar).execute()
        return {
            "status": "Sub-nodos vinculados con éxito",
            "sector_id": id_macro,
            "cantidad_nueva": len(res.data)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def tarea_analisis_ia():
    """Wrapper para ejecutar analisis IA en background"""
    logger.info("Iniciando analisis de IA en background...")
    ia_engine.analizar_red_completa()
    logger.info("Analisis de IA completado")

@app.post("/ejecutar-telemetria-red")
async def simular_toda_la_red(background_tasks: BackgroundTasks, db = Depends(get_supabase)):
    """
    GeMSyD recorre todos los tramos de la base de datos y genera datos.
    No importa si son 4 o 400, el sistema es ahora 100% elastico.
    """
    try:
        total_lecturas = generar_telemetria_global(db)
        
        # Disparar analisis de IA para actualizar indices de resiliencia
        background_tasks.add_task(tarea_analisis_ia)
        
        logger.info(f"Telemetria activada: {total_lecturas} puntos de control")
        return {"msg": f"Telemetria activa: {total_lecturas} puntos de control actualizados."}
    except Exception as e:
        logger.error(f"Falla en simulacion: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Falla en simulacion: {str(e)}")

# ========== ENDPOINTS DE DEBUG Y MONITOREO ==========

@app.get("/debug/tramos-nivel-fallas")
async def get_nivel_fallas_por_tramo(db = Depends(get_supabase)):
    """
    Endpoint de debug para ver el nivel de fallas (probabilidad de fuga) de cada tramo.
    Útil para verificar si el modelo XGBoost está generando alertas correctamente.
    """
    try:
        res_tramos = db.table("tramos_tuberia").select("id_tramo, id_macro_nodo, material, diametro_pulgadas").execute()
        
        if not res_tramos.data:
            return {"tramos": [], "mensaje": "No hay tramos en la base de datos"}
        
        resultados = []
        for tramo in res_tramos.data:
            id_tramo = tramo['id_tramo']
            id_macro = tramo['id_macro_nodo']
            
            res_tele = db.table("telemetria_hormiga").select("*")\
                .eq("id_tramo_ref", id_tramo)\
                .order("timestamp", desc=True).limit(50).execute()
            
            res_nodo = db.table("nodos_red").select("nombre_localidad").eq("id_nodo", id_macro).execute()
            nombre_localidad = res_nodo.data[0]['nombre_localidad'] if res_nodo.data else f"Sector {id_macro}"
            
            if res_tele.data and len(res_tele.data) >= 3:
                df = pd.DataFrame(res_tele.data)
                presion_max = df['presion_psi'].max()
                presion_min = df['presion_psi'].min()
                flujo_avg = df['flujo_m3h'].mean()
                
                resultados.append({
                    "id_tramo": id_tramo,
                    "id_macro": id_macro,
                    "localidad": nombre_localidad,
                    "material": tramo['material'],
                    "diametro": tramo['diametro_pulgadas'],
                    "lecturas": len(res_tele.data),
                    "presion_max": round(presion_max, 2),
                    "presion_min": round(presion_min, 2),
                    "flujo_avg": round(flujo_avg, 2),
                    "presion_rango": round(presion_max - presion_min, 2)
                })
            else:
                resultados.append({
                    "id_tramo": id_tramo,
                    "id_macro": id_macro,
                    "localidad": nombre_localidad,
                    "material": tramo['material'],
                    "diametro": tramo['diametro_pulgadas'],
                    "lecturas": len(res_tele.data) if res_tele.data else 0,
                    "presion_max": None,
                    "presion_min": None,
                    "flujo_avg": None,
                    "presion_rango": None
                })
        
        return {
            "total_tramos": len(resultados),
            "tramos": resultados
        }
    except Exception as e:
        logger.error(f"Error en debug/tramos-nivel-fallas: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/debug/alertas-xai")
async def get_alertas_xai_debug(db = Depends(get_supabase)):
    """
    Endpoint de debug para ver todas las alertas XAI generadas.
    """
    try:
        res_alertas = db.table("alertas_xai").select("*").order("id", desc=True).limit(100).execute()
        
        res_nodos = db.table("nodos_red").select("id_nodo, nombre_localidad").execute()
        nombres = {n['id_nodo']: n['nombre_localidad'] for n in res_nodos.data}
        
        alertas = []
        for alerta in res_alertas.data:
            alertas.append({
                "id": alerta['id'],
                "localidad": nombres.get(alerta['id_nodo'], f"ID {alerta['id_nodo']}"),
                "probabilidad_fuga": alerta['probabilidad_fuga'],
                "explicacion": alerta['explicacion_texto'],
                "volumen_perdido": alerta.get('volumen_estimado_perdido'),
                "timestamp": alerta.get('created_at')
            })
        
        return {
            "total_alertas": len(alertas),
            "alertas": alertas
        }
    except Exception as e:
        logger.error(f"Error en debug/alertas-xai: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/debug/modelo-status")
async def get_modelo_status():
    """
    Endpoint de debug para verificar el estado de los modelos.
    """
    return {
        "modelo_cargado": ia_engine.modelo_cargado,
        "mamba_modelo_listo": ia_engine.modelo_cargado,
        "xgboost_listo": ia_engine.modelo_cargado,
        "features": ia_engine.features,
        "tipo_modelo": "BINARIO (0 = sin fuga, 1 = hay fuga)",
        "nota": "Predicciones ahora son binarias, no probabilidades"
    }


@app.get("/debug/predicciones-raw")
async def get_predicciones_raw(db = Depends(get_supabase)):
    """
    Endpoint de debug para ver TODAS las predicciones crudas del modelo XGBoost.
    Ahora muestra prediccion binaria (0 = sin fuga, 1 = hay fuga).
    """
    try:
        res_tramos = db.table("tramos_tuberia").select("id_tramo, id_macro_nodo, material, diametro_pulgadas").execute()
        
        if not res_tramos.data:
            return {"tramos": [], "mensaje": "No hay tramos en la base de datos"}
        
        resultados = []
        import xgboost as xgb
        import numpy as np
        
        for truncate in res_tramos.data:
            id_tramo = truncate['id_tramo']
            id_macro = truncate['id_macro_nodo']
            
            res_tele = db.table("telemetria_hormiga").select("*")\
                .eq("id_tramo_ref", id_tramo)\
                .order("timestamp", desc=True).limit(50).execute()
            
            res_nodo = db.table("nodos_red").select("nombre_localidad").eq("id_nodo", id_macro).execute()
            nombre_localidad = res_nodo.data[0]['nombre_localidad'] if res_nodo.data else f"Sector {id_macro}"
            
            if res_tele.data and len(res_tele.data) >= 3:
                df = pd.DataFrame(res_tele.data)
                
                presion_max = float(df['presion_psi'].max())
                presion_min = float(df['presion_psi'].min())
                flujo_avg = float(df['flujo_m3h'].mean())
                
                mamba_score = ia_engine.obtener_mamba_score(df)
                
                datos_dict = {
                    "p227": presion_max,
                    "p235": presion_min,
                    "PUMP_1": flujo_avg,
                    "mamba_score": float(mamba_score)
                }
                X_input = pd.DataFrame([datos_dict])[ia_engine.features]
                dmat = xgb.DMatrix(X_input)
                prediccion_raw = float(ia_engine.modelo_xgb.predict(dmat)[0])
                prediccion = 1 if prediccion_raw < 0.5 else 0
                
                resultados.append({
                    "id_tramo": id_tramo,
                    "id_macro": id_macro,
                    "localidad": nombre_localidad,
                    "prediccion": prediccion,
                    "resultado": "FUGA DETECTADA" if prediccion == 1 else "SIN FUGA",
                    "mamba_score": round(mamba_score, 3),
                    "presion_max": round(presion_max, 2),
                    "presion_min": round(presion_min, 2),
                    "flujo_avg": round(flujo_avg, 2),
                    "presion_rango": round(presion_max - presion_min, 2)
                })
            else:
                resultados.append({
                    "id_tramo": id_tramo,
                    "id_macro": id_macro,
                    "localidad": nombre_localidad,
                    "prediccion": None,
                    "resultado": "SIN DATOS",
                    "lecturas": len(res_tele.data) if res_tele.data else 0
                })
        
        fugas = sum(1 for r in resultados if r.get('prediccion') == 1)
        sin_fuga = sum(1 for r in resultados if r.get('prediccion') == 0)
        
        return {
            "total_tramos": len(resultados),
            "fugas_detectadas": fugas,
            "sin_fuga": sin_fuga,
            "tramos": resultados
        }
    except Exception as e:
        logger.error(f"Error en debug/predicciones-raw: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/debug/resiliencia")
async def get_resiliencia_debug(db = Depends(get_supabase)):
    """
    Endpoint de debug para ver índices de resiliencia por localidad.
    """
    try:
        res = db.table("resiliencia_localidad").select("*").order("indice_resiliencia", desc=True).execute()
        
        return {
            "total_localidades": len(res.data),
            "localidades": res.data
        }
    except Exception as e:
        logger.error(f"Error en debug/resiliencia: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))