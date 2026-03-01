import logging
from celery import Celery
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
import os
import io
from PIL import Image
import time

from .config import celery_broker_url, celery_result_backend, DEBUG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

celery_app = Celery(
    "ml_tasks",
    broker=celery_broker_url,
    backend=celery_result_backend,
    include=["app.tasks"]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Yekaterinburg",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=30,
    task_soft_time_limit=25,
    task_ignore_result=False,
)

_model = None

def get_model():
    global _model
    if _model is None:
        try:
            logger.info("загрузка модели MobileNetV2...")
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
            
            _model = MobileNetV2(
                weights='imagenet',
                input_shape=(224, 224, 3),
                classes=1000
            )
            
            logger.info("модель MobileNetV2 успешно загружена")
            
            if DEBUG:
                dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
                _model.predict(dummy_input)
                logger.info("пробный прогон модели выполнен")
                
        except Exception as e:
            logger.error(f"ошибка загрузки модели: {e}")
            raise
    return _model

def preprocess_image(image_bytes):
    from .image_utils import preprocess_image as prep
    return prep(image_bytes, target_size=(224, 224))

def decode_predictions(predictions, top=5):
    from tensorflow.keras.applications.mobilenet_v2 import decode_predictions as tf_decode
    decoded = tf_decode(predictions, top=top)
    results = []
    
    for item in decoded[0]:
        if len(item) == 3:
            class_id, class_name, probability = item
        elif len(item) == 2:
            class_name, probability = item
            class_id = "unknown"
        else:
            class_name = str(item[0])
            probability = float(item[1]) if len(item) > 1 else 0.0
            class_id = "unknown"
        
        results.append({
            "rank": len(results) + 1,
            "class_name": class_name,
            "probability": float(probability)
        })
    
    return results

@celery_app.task(name="tasks.predict_image", bind=True)
def predict_image(self, image_bytes):
    task_id = self.request.id
    logger.info(f"[{task_id}] запуск задачи predict_image")
    
    self.update_state(
        state="PROCESSING",
        meta={"stage": "loading_model", "progress": 0.3}
    )
    
    try:
        model = get_model()
        
        self.update_state(
            state="PROCESSING",
            meta={"stage": "preprocessing", "progress": 0.5}
        )
        
        logger.info(f"[{task_id}] предобработка изображения")
        input_tensor = preprocess_image(image_bytes)
        
        self.update_state(
            state="PROCESSING",
            meta={"stage": "inference", "progress": 0.7}
        )
        
        logger.info(f"[{task_id}] запуск инференса")
        start_time = time.time()
        predictions = model.predict(input_tensor, verbose=0)
        inference_time = time.time() - start_time
        
        self.update_state(
            state="PROCESSING",
            meta={"stage": "decoding", "progress": 0.9}
        )
        
        results = decode_predictions(predictions, top=5)
        
        result = {
            "task_id": task_id,
            "status": "success",
            "predictions": results,
            "inference_time_seconds": round(inference_time, 3),
            "model": "MobileNetV2",
            "input_shape": input_tensor.shape[1:]
        }
        
        logger.info(f"[{task_id}] инференс завершен за {inference_time:.3f} сек")
        return result
        
    except Exception as e:
        logger.error(f"[{task_id}] ошибка: {str(e)}")
        logger.exception(e)
        raise self.retry(exc=e, countdown=5, max_retries=3)