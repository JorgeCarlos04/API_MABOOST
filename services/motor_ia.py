import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
import pandas as pd
import numpy as np
import random
import shap
import logging
from datetime import datetime, timezone
from database.session import get_supabase
from services.xai_service import GestorXAI, PDPExplainer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 4, dt_rank: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        
        d_inner = int(expand * d_model)
        
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=True)
        
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner,
            bias=True
        )
        
        self.x_proj = nn.Linear(d_inner, dt_rank + d_state * 2, bias=True)
        
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        
        self.A_log = nn.Parameter(torch.zeros(d_inner, d_state))
        self.D = nn.Parameter(torch.ones(d_inner))
        
        self.out_proj = nn.Linear(d_inner, d_model, bias=True)

    def selective_scan(self, x, dt, A, B, C, D):
        b, l, d_inner = x.shape
        d_state = B.shape[-1]
        
        A = torch.tanh(A.float())
        dt = torch.sigmoid(dt)
        
        h = torch.zeros(b, d_inner, d_state, device=x.device)
        ys = []
        
        for i in range(l):
            dA_i = torch.clamp(A * dt[:, i, :].unsqueeze(-1), -3, 3)
            dB_i = B[:, i, :].unsqueeze(1)
            
            h = torch.tanh(h * (1 - dA_i) + x[:, i, :].unsqueeze(-1) * dB_i)
            y = (h * C[:, i, :].unsqueeze(1)).sum(dim=2)
            ys.append(y)
        
        y = torch.stack(ys, dim=1)
        return y

    def forward(self, x):
        b, l, d = x.shape
        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)
        
        x_conv = self.conv1d(x_inner.transpose(1, 2))[..., :l].transpose(1, 2)
        x_conv = F.softplus(x_conv)
        
        x_dbl = self.x_proj(x_conv)
        dt, B, C = x_dbl.split([4, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt).softmax(dim=1)
        
        A = -torch.exp(self.A_log.float())
        y = self.selective_scan(x_conv, dt, A, B, C, self.D)
        
        y = y * torch.sigmoid(z)
        return self.out_proj(y)


class MambaEncoder(nn.Module):
    def __init__(self, input_dim=2, d_model=64, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.mamba_block = MambaBlock(d_model, d_state, d_conv, expand)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = self.mamba_block(x)
        return x


class MotorMaBoost:
    def __init__(self):
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.mamba_model = MambaEncoder(input_dim=2, d_model=64, d_state=16, d_conv=4, expand=2).to(self.device)
            
            checkpoint = torch.load("assets/mamba_resilience_v1.pth", map_location="cpu", weights_only=True)
            self.mamba_model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            self.mamba_model.eval()

            self.modelo_xgb = xgb.Booster()
            self.modelo_xgb.load_model("assets/xgboost_hibrido_final.json")
            self.features = ["p227", "p235", "PUMP_1", "mamba_score"]
            self.explainer = shap.TreeExplainer(self.modelo_xgb)
            self.pdp_explainer = PDPExplainer(self.modelo_xgb, self.features)
            self._resultados_por_tramo = []
            
            self.modelo_cargado = True
            logger.info(f"MaBoost: Mamba S6 Real (d_model=64, d_state=16) + XGBoost vinculados.")
        except Exception as e:
            print(f"Error: {e}")
            self.modelo_cargado = False

    def obtener_mamba_score(self, df_ventana):
        secuencia = df_ventana[['presion_psi', 'flujo_m3h']].values.astype(np.float32).copy()
        
        if len(secuencia) < 3:
            logger.warning(f"Sequence too short ({len(secuencia)}), padding to 3")
            padding = np.zeros((3 - len(secuencia), 2), dtype=np.float32)
            secuencia = np.vstack([secuencia, padding])
        
        presion = secuencia[:, 0]
        flujo = secuencia[:, 1]
        
        coef_var_p = np.std(presion) / (np.mean(presion) + 1e-6)
        coef_var_f = np.std(flujo) / (np.mean(flujo) + 1e-6)
        
        tendencia_presion = np.polyfit(range(len(presion)), presion, 1)[0]
        tendencia_flujo = np.polyfit(range(len(flujo)), flujo, 1)[0]
        
        input_tensor = torch.from_numpy(secuencia).unsqueeze(0).to(self.device)

        with torch.no_grad():
            mamba_out = self.mamba_model(input_tensor)
            mamba_out = torch.clamp(mamba_out, -5, 5)
            score_raw = torch.mean(torch.abs(mamba_out)).item()
        
        score_anomalia = (coef_var_p + coef_var_f) * 2.0
        score_tendencia = abs(tendencia_presion) * 0.5 + abs(tendencia_flujo) * 0.1
        
        score_final = (score_raw * 0.4 + score_anomalia * 0.3 + score_tendencia * 0.3)
        
        return min(score_final, 5.0)

    def _limpiar_alertas_anteriores(self, db=None):
        if db is None:
            db = get_supabase()
        
        try:
            res = db.table("alertas_xai").delete().neq("id", 0).execute()
            print(f"Alertas anteriores limpiadas ({len(res.data) if res.data else 'todas'})")
        except Exception as e:
            print(f"   (No se pudieron limpiar alertas anteriores: {e})")

    def _analizar_historico_localidad(self, id_macro: int, id_tramo: int, db=None):
        """
        Analiza TODOS los valores historicos de TODOS los tramos de una localidad.
        Mamba recibe la secuencia temporal completa para detectar patrones a largo plazo.
        """
        if db is None:
            db = get_supabase()
        
        res_nodo = db.table("nodos_red").select("nombre_localidad").eq("id_nodo", id_macro).execute()
        nombre_localidad = res_nodo.data[0]['nombre_localidad'] if res_nodo.data else f"Sector {id_macro}"

        res_tramos_localidad = db.table("tramos_tuberia").select("id_tramo").eq("id_macro_nodo", id_macro).execute()
        
        if not res_tramos_localidad.data:
            logger.warning(f"No hay tramos para macro-nodo {id_macro}")
            return None, None
        
        todas_lecturas = []
        for tramo in res_tramos_localidad.data:
            res_tele = db.table("telemetria_hormiga").select("*")\
                    .eq("id_tramo_ref", tramo['id_tramo'])\
                    .order("timestamp", desc=True).execute()
            if res_tele.data:
                todas_lecturas.extend(res_tele.data)
        
        if len(todas_lecturas) < 3:
            logger.warning(f"Localidad {nombre_localidad}: Insuficientes lecturas historicas ({len(todas_lecturas)})")
            return None, None
        
        df_historico = pd.DataFrame(todas_lecturas)
        df_historico = df_historico.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Localidad {nombre_localidad}: Analizando {len(df_historico)} registros historicos de {len(res_tramos_localidad.data)} tramos")
        
        mamba_score = self.obtener_mamba_score(df_historico)

        datos_dict = {
            "p227": float(df_historico['presion_psi'].max()),
            "p235": float(df_historico['presion_psi'].min()),
            "PUMP_1": float(df_historico['flujo_m3h'].mean()),
            "mamba_score": float(mamba_score)
        }
        X_input = pd.DataFrame([datos_dict])[self.features]
        dmat = xgb.DMatrix(X_input)
        prediccion_raw = float(self.modelo_xgb.predict(dmat)[0])
        prediccion = 1 if prediccion_raw < 0.5 else 0
        logger.info(f"[DEBUG] _analizar_historico_localidad: prediccion_raw={prediccion_raw:.4f}, prediccion={prediccion}")
        
        presion_media = df_historico['presion_psi'].mean()
        flujo_std = df_historico['flujo_m3h'].std()
        proporcion_baja = len(df_historico[df_historico['presion_psi'] < 25]) / len(df_historico)
        
        return {
            "id_macro": id_macro,
            "nombre_localidad": nombre_localidad,
            "prediccion": prediccion,
            "mamba_score": mamba_score,
            "total_lecturas": len(df_historico),
            "total_tramos": len(res_tramos_localidad.data),
            "presion_media": presion_media,
            "flujo_media": df_historico['flujo_m3h'].mean(),
            "flujo_std": flujo_std,
            "proporcion_baja": proporcion_baja,
            "df_historico": df_historico,
            "X_input": X_input
        }

    def _ejecutar_inferencia_tramo(self, id_tramo: int, id_macro: int, db=None):
        """
        Analiza un tramo especifico dentro del contexto de su localidad.
        Usa el analisis historico completo de la localidad.
        Modelo XGBoost binario: 0 = sin fuga, 1 = hay fuga.
        """
        if db is None:
            db = get_supabase()
        
        res_nodo = db.table("nodos_red").select("nombre_localidad").eq("id_nodo", id_macro).execute()
        nombre_localidad = res_nodo.data[0]['nombre_localidad'] if res_nodo.data else f"Sector {id_macro}"

        res_tele = db.table("telemetria_hormiga").select("*")\
                .eq("id_tramo_ref", id_tramo)\
                .order("timestamp", desc=True).execute()

        if len(res_tele.data) < 3:
            logger.warning(f"Tramo {id_tramo}: Insuficientes lecturas ({len(res_tele.data)})")
            return
        
        df = pd.DataFrame(res_tele.data)
        
        mamba_score = self.obtener_mamba_score(df)

        datos_dict = {
            "p227": float(df['presion_psi'].max()),
            "p235": float(df['presion_psi'].min()),
            "PUMP_1": float(df['flujo_m3h'].mean()),
            "mamba_score": float(mamba_score)
        }
        X_input = pd.DataFrame([datos_dict])[self.features]
        dmat = xgb.DMatrix(X_input)
        prediccion_raw = float(self.modelo_xgb.predict(dmat)[0])
        prediccion = 1 if prediccion_raw < 0.5 else 0
        
        logger.info(f"[DEBUG] Tramo {id_tramo}: prediccion_raw={prediccion_raw:.4f}, prediccion={prediccion}, mamba_score={round(mamba_score,2)}, features={datos_dict}")
        
        self._resultados_por_tramo.append({
            "id_tramo": id_tramo,
            "id_macro": id_macro,
            "nombre_localidad": nombre_localidad,
            "prediccion": prediccion,
            "mamba_score": mamba_score,
            "datos_dict": datos_dict
        })

        if prediccion == 1:
            # Generar datos de referencia para PDP
            datos_referencia = self.pdp_explainer.generar_datos_referencia(db)
            
            if datos_referencia is not None and len(datos_referencia) > 0:
                # Calcular explicaciones PDP reales
                explicaciones = self.pdp_explainer.explicar_prediccion(datos_dict, datos_referencia)
                # Generar narrativa basada en explicaciones PDP
                explicacion_pdp = GestorXAI.generar_narrativa_pdp_tramo(
                    explicaciones=explicaciones,
                    localidad=nombre_localidad,
                    id_tramo=id_tramo
                )
            else:
                # Fallback si no hay datos de referencia
                explicacion_pdp = GestorXAI.generar_narrativa_pdp_tramo(
                    explicaciones=[],  # Lista vacía como fallback
                    localidad=nombre_localidad,
                    id_tramo=id_tramo
                )
            volumen_estimado = round(df['flujo_m3h'].mean() * 0.15, 2)
            
            try:
                db.table("alertas_xai").insert({
                    "id_nodo": id_macro,
                    "probabilidad_fuga": 1.0,
                    "explicacion_texto": f"[Tramo #{id_tramo}] {explicacion_pdp}",
                    "volumen_estimado_perdido": volumen_estimado
                }).execute()
                logger.info(f"[ALERTA] Tramo #{id_tramo} de {nombre_localidad}: FUGA DETECTADA")
            except Exception as e:
                logger.error(f"Error insertando alerta tramo {id_tramo}: {e}")

    def _calcular_resiliencia_localidades(self, db=None):
        if db is None:
            db = get_supabase()
        
        from collections import defaultdict
        por_localidad = defaultdict(list)
        
        for r in self._resultados_por_tramo:
            por_localidad[r['id_macro']].append(r)
        
        res_nodos = db.table("nodos_red").select("id_nodo, nombre_localidad").execute()
        nombres = {n['id_nodo']: n['nombre_localidad'] for n in res_nodos.data}
        
        print("\n" + "="*70)
        print("                    RESUMEN DE ANALISIS POR TRAMO")
        print("="*70)
        
        total_alertas = 0
        total_ok = 0
        for id_macro, tramos_data in por_localidad.items():
            nombre = nombres.get(id_macro, f"Sector {id_macro}")
            total_tramos = len(tramos_data)
            
            if total_tramos == 0:
                continue
            
            tramos_con_fuga = sum(1 for t in tramos_data if t['prediccion'] == 1)
            tramos_sin_fuga = sum(1 for t in tramos_data if t['prediccion'] == 0)
            
            resiliencia = (tramos_sin_fuga / total_tramos) * 100
            
            db.table("resiliencia_localidad").insert({
                "nombre_barrio": nombre,
                "indice_resiliencia": round(resiliencia, 2)
            }).execute()
            
            print(f"\nLOCALIDAD: {nombre}")
            print(f"   |- Total tramos analizados: {total_tramos}")
            print(f"   |- Tramos OK (sin fuga): {tramos_sin_fuga}")
            print(f"   |- Tramos con FUGA detectada: {tramos_con_fuga}")
            print(f"   `- INDICE DE RESILIENCIA: {round(resiliencia, 2)}%")
            
            alertas_localidad = [t for t in tramos_data if t['prediccion'] == 1]
            if alertas_localidad:
                print(f"   ALERTAS GENERADAS:")
                for t in alertas_localidad:
                    print(f"      * Tramo #{t['id_tramo']}: FUGA DETECTADA (Mamba: {round(t['mamba_score'], 2)})")
                    total_alertas += 1
            
            ok_localidad = [t for t in tramos_data if t['prediccion'] == 0]
            if ok_localidad:
                total_ok += len(ok_localidad)
        
        print("\n" + "="*70)
        print(f"RESUMEN TOTAL: {total_alertas} fugas detectadas, {total_ok} tramos OK en este analisis")
        print("="*70 + "\n")
        
        logger.info(f"Analisis completado: {total_alertas} fugas, {total_ok} OK, {len(por_localidad)} localidades evaluadas")
        
        self._resultados_por_tramo = []

    def ejecutar_inferencia(self, id_macro: int, db=None):
        if db is None:
            db = get_supabase()
        
        res_nodo = db.table("nodos_red").select("nombre_localidad").eq("id_nodo", id_macro).execute()
        nombre_localidad = res_nodo.data[0]['nombre_localidad'] if res_nodo.data else f"Sector {id_macro}"
        
        print(f"\nAnalizando localidad: {nombre_localidad} (ID: {id_macro})")
        
        res_tramos = db.table("tramos_tuberia")\
                .select("id_tramo")\
                .eq("id_macro_nodo", id_macro).execute()
        
        if not res_tramos.data:
            logger.warning(f"No hay tramos para el macro-nodo {id_macro}")
            print(f"No se encontraron tramos para {nombre_localidad}")
            return
        
        print(f"Tramos encontrados: {len(res_tramos.data)}")
        
        analisis_historico = self._analizar_historico_localidad(id_macro, None, db)
        
        if analisis_historico:
            print(f"Analisis historico: {analisis_historico['total_lecturas']} registros de {analisis_historico['total_tramos']} tramos")
            print(f"Mamba Score global: {analisis_historico['mamba_score']:.2f}")
            print(f"Prediccion global: {'FUGA DETECTADA' if analisis_historico['prediccion'] == 1 else 'Sin fuga'}")
        
        for tramo in res_tramos.data:
            self._ejecutar_inferencia_tramo(tramo['id_tramo'], id_macro, db)
        
        self._calcular_resiliencia_localidades(db)

    def analizar_red_completa(self, db=None):
        if not self.modelo_cargado:
            logger.warning("Modelo no cargado, saltando analisis")
            return
        
        if db is None:
            db = get_supabase()
            logger.warning("Creando conexion DB dentro de analizar_red_completa")
        
        print("\n" + "="*70)
        print("              INICIANDO ANALISIS COMPLETO DE RED")
        print("="*70)
        
        res_nodos = db.table("nodos_red").select("id_nodo, nombre_localidad").execute()
        
        if not res_nodos.data:
            logger.info("No hay nodos en la base de datos")
            print("No se encontraron nodos en la base de datos")
            return
        
        print(f"Nodos detectados: {len(res_nodos.data)}")
        
        for nodo in res_nodos.data:
            id_macro = nodo['id_nodo']
            nombre = nodo['nombre_localidad']
            
            res_tramos = db.table("tramos_tuberia").select("id_tramo").eq("id_macro_nodo", id_macro).execute()
            
            if not res_tramos.data:
                print(f"   - {nombre}: Sin tramos, saltando")
                continue
            
            print(f"\n--- Analizando {nombre} ({len(res_tramos.data)} tramos) ---")
            
            analisis_historico = self._analizar_historico_localidad(id_macro, None, db)
            
            if analisis_historico:
                print(f"   Historico: {analisis_historico['total_lecturas']} registros de {analisis_historico['total_tramos']} tramos")
                print(f"   Mamba Score: {analisis_historico['mamba_score']:.2f} | Presion media: {analisis_historico['presion_media']:.1f} PSI | Flujo media: {analisis_historico['flujo_media']:.1f} m3/h")
            
            for tramo in res_tramos.data:
                self._ejecutar_inferencia_tramo(tramo['id_tramo'], id_macro, db)
        
        print("\n" + "-"*70)
        print("Analisis de tramos completado")
        
        self._calcular_resiliencia_localidades(db)
