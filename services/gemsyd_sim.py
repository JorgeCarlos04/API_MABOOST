import pandas as pd
import numpy as np
import random
from datetime import datetime, timezone
P227_MIN, P227_MAX = 53.0, 78.0
P235_MIN, P235_MAX = 59.0, 84.0
PUMP_MIN, PUMP_MAX = 15.0, 65.0
PRESION_MIN, PRESION_MAX = 28.0, 56.0
CSV_FLOWS_PATH = "2018/2018_SCADA_Flows.csv"
CSV_LEVELS_PATH = "2018/2018_SCADA_Levels.csv"
CSV_LEAKAGES_PATH = "2018/2018_Leakages.csv"
_cached_flows = None
_cached_levels = None
_cached_leakages = None
def _load_csv_data():
    global _cached_flows, _cached_levels, _cached_leakages
    
    if _cached_flows is None:
        try:
            _cached_flows = pd.read_csv(CSV_FLOWS_PATH, sep=';', decimal=',')
            _cached_flows['Timestamp'] = pd.to_datetime(_cached_flows['Timestamp'])
        except Exception as e:
            print(f"Error cargando flows: {e}")
            _cached_flows = pd.DataFrame()
    
    if _cached_levels is None:
        try:
            _cached_levels = pd.read_csv(CSV_LEVELS_PATH, sep=';', decimal=',')
            _cached_levels['Timestamp'] = pd.to_datetime(_cached_levels['Timestamp'])
        except Exception as e:
            print(f"Error cargando levels: {e}")
            _cached_levels = pd.DataFrame()
    
    if _cached_leakages is None:
        try:
            _cached_leakages = pd.read_csv(CSV_LEAKAGES_PATH, sep=';', decimal=',')
            _cached_leakages['Timestamp'] = pd.to_datetime(_cached_leakages['Timestamp'])
        except Exception as e:
            print(f"Error cargando leakages: {e}")
            _cached_leakages = pd.DataFrame()
    
    return _cached_flows, _cached_levels, _cached_leakages
def _obtener_leakage_score(leakages_df, idx):
    """Calcula score de fuga basado en datos reales de sensores de leakage"""
    if leakages_df.empty or len(leakages_df.columns) < 2:
        return 0.0
    
    sensor_cols = [c for c in leakages_df.columns if c != 'Timestamp']
    if not sensor_cols:
        return 0.0
    
    row_idx = min(idx, len(leakages_df) - 1)
    valores = leakages_df.iloc[row_idx][sensor_cols].values
    return float(sum(valores) / len(valores)) if len(valores) > 0 else 0.0
def _calcular_factor_diametro(diametro_pulgadas):
    """El flujo es proporcional al area de la seccion transversal del tubo"""
    if diametro_pulgadas <= 0:
        return 1.0
    radio_m = (diametro_pulgadas * 0.0254) / 2
    area = np.pi * radio_m ** 2
    area_ref = np.pi * (0.1016 / 2) ** 2
    return area / area_ref
def _calcular_factor_material(material):
    """Coeficiente de rugosidad que afecta la perdida de carga"""
    factores = {
        "pvc": 1.10,
        "hierro fundido": 0.85,
        "acero": 0.95,
        "cobre": 1.05,
        "concreto": 0.80,
        "fibrocemento": 0.90,
    }
    return factores.get(material.lower().strip(), 0.95)
def generar_telemetria_global(db):
    """
    Genera telemetria basada en datos REALES de 2018 (SCADA Flows/Levels/Leakages).
    Genera UNA lectura POR CADA TRAMO en la base de datos.
    Cada tramo tiene valores unicos basados en su diametro, material y posicion.
    """
    nodos = db.table("nodos_red").select("id_nodo, nombre_localidad").execute()
    if not nodos.data: return 0
    
    tramos_raw = db.table("tramos_tuberia").select("id_tramo, id_macro_nodo, material, diametro_pulgadas").execute()
    if not tramos_raw.data: return 0
    flows_df, levels_df, leakages_df = _load_csv_data()
    
    print(f"=== GENERANDO TELEMETRIA: {len(tramos_raw.data)} TRAMOS ===")
    
    nuevas_lecturas = []
    idx_base = random.randint(0, max(0, len(flows_df) - len(tramos_raw.data)))
    leakage_idx = random.randint(0, max(0, len(leakages_df) - 1))
    
    for i, tramo in enumerate(tramos_raw.data):
        id_nodo = tramo['id_macro_nodo']
        id_tramo = tramo['id_tramo']
        material = tramo.get('material', 'hierro fundido')
        diametro = tramo.get('diametro_pulgadas', 4.0)
        
        leakage_score = _obtener_leakage_score(leakages_df, leakage_idx)
        
        factor_diam = _calcular_factor_diametro(diametro)
        factor_mat = _calcular_factor_material(material)
        
        variacion_tramo = (hash(id_tramo) % 20 - 10) / 100.0
        variacion_temporal = np.random.normal(0, 0.08)
        
        if not flows_df.empty and idx_base < len(flows_df):
            row = flows_df.iloc[idx_base]
            pump_base = float(row['PUMP_1'])
        else:
            pump_base = random.uniform(30.0, 55.0)
        
        pump = pump_base * factor_diam * factor_mat * (1 + variacion_temporal)
        
        if not levels_df.empty and idx_base < len(levels_df):
            presion_base = float(levels_df.iloc[idx_base]['T1']) * 10
        else:
            presion_base = random.uniform(PRESION_MIN, PRESION_MAX)
        
        presion = presion_base * (1 + variacion_tramo) * factor_mat * (1 + variacion_temporal * 0.5)
        
        hay_falla = leakage_score > 0.15 or (random.random() < 0.04 and leakage_score > 0.05)
        
        if hay_falla:
            severidad = random.uniform(0.08, 0.22)
            presion = presion * (1 - severidad)
            pump = pump * (1 - severidad * 0.6)
        
        # Simular fugas reales: ~15% de los tramos tendran fuga
        # Condiciones: presion muy baja (5-15 PSI) y flujo alto (50-100 m3/h)
        if random.random() < 0.15:
            presion = random.uniform(5.0, 15.0)  # Presion muy baja (simula fuga)
            pump = random.uniform(50.0, 100.0)   # Flujo alto
            print(f"    [FUGA SIMULADA] Tramo {id_tramo}: presion={presion:.1f}, flujo={pump:.1f}")
        
        pump = np.clip(pump, 5.0, 80.0)
        presion = np.clip(presion, 5.0, 65.0)  # Permitir presiones muy bajas para fugas
        
        nuevas_lecturas.append({
            "id_nodo": id_nodo,
            "id_tramo_ref": id_tramo,
            "presion_psi": round(float(presion), 2),
            "flujo_m3h": round(float(pump), 2),
            "timestamp": datetime.now(timezone.utc).isoformat()
        })
        
        print(f"Tramo {id_tramo} -> Nodo {id_nodo}: presion={presion:.1f}, flujo={pump:.1f} (diam={diametro}\", mat={material})")
        
        idx_base += 1
        leakage_idx += 1
    db.table("telemetria_hormiga").insert(nuevas_lecturas).execute()
    print(f"=== GENERADAS {len(nuevas_lecturas)} LECTURAS ===")
    return len(nuevas_lecturas)
def _generar_telemetria_simulada(db, nodos, tramos):
    """Fallback cuando no hay datos CSV disponibles"""
    nuevas_lecturas = []
    for nodo in nodos.data:
        id_nodo = nodo['id_nodo']
        id_tramo_default = 1
        
        p227 = random.uniform(P227_MIN, P227_MAX)
        p235 = random.uniform(P235_MIN, P235_MAX)
        pump = random.uniform(PUMP_MIN, PUMP_MAX)
        presion = random.uniform(PRESION_MIN, PRESION_MAX)
        
        nuevas_lecturas.append({
            "id_nodo": id_nodo,
            "id_tramo_ref": id_tramo_default,
            "presion_psi": round(p227, 2),
            "flujo_m3h": round(pump, 2),
            "timestamp": datetime.now(timezone.utc).isoformat()
        })
    
    db.table("telemetria_hormiga").insert(nuevas_lecturas).execute()
    return len(nuevas_lecturas)