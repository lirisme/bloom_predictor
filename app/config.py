import os

redis_host = os.getenv("REDIS_HOST", "localhost")
redis_port = int(os.getenv("REDIS_PORT", "6379"))
redis_db = int(os.getenv("REDIS_DB", 0))

celery_broker_url = f"redis://{redis_host}:{redis_port}/{redis_db}"
celery_result_backend = f"redis://{redis_host}:{redis_port}/{redis_db}"

model_path = os.getenv("MODEL_PATH", "app/iris_model.pkl")

app_name = "Bloom Predictor API"
debug = os.getenv("DEBUG", "False").lower() == "true"

DEBUG = debug
APP_NAME = app_name