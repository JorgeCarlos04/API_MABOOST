import os
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

# CORRECTO: Usamos el nombre de la clave definida en el archivo .env
# Si no encuentra la variable, usamos la cadena directa como respaldo
url: str = os.getenv("SUPABASE_URL", "https://davevgobiqaawtmkehos.supabase.co")
key: str = os.getenv("SUPABASE_KEY", "sb_publishable_W6YBo1u8Y4genvQ4ySrb2w_teH4Yg4v")

# Validación preventiva
if not url or not key:
    raise ValueError("Error: No se encontraron las credenciales de Supabase en el entorno.")

# Creamos el cliente
supabase: Client = create_client(url, key)

# Función para usar en FastAPI
def get_supabase():
    return supabase