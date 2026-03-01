from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import logging
from celery.result import AsyncResult
import io
from datetime import datetime
from collections import deque

from .config import APP_NAME, DEBUG
from .tasks import celery_app, predict_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=APP_NAME,
    description="асинхронный ML сервис для классификации изображений",
    version="2.0.0",
    debug=DEBUG
)

task_history = deque(maxlen=10)

class TaskResponse(BaseModel):
    task_id: str
    status: str
    message: str = "задача поставлена в очередь. Используйте /status/{task_id} для получения результата"

class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

@app.get("/")
async def root():
    return {
        "message": "асинхронный ML API для классификации изображений",
        "version": "2.0.0",
        "endpoints": {
            "predict": "POST /predict - загрузить изображение",
            "status": "GET /status/{task_id} - проверить статус задачи",
            "health": "GET /health - проверка здоровья",
            "history": "GET /history - последние 10 задач"
        }
    }

@app.get("/health")
async def health_check():
    try:
        from .config import redis_host, redis_port
        import redis
        r = redis.Redis(host=redis_host, port=redis_port, socket_connect_timeout=2)
        r.ping()
        redis_status = "connected"
    except Exception as e:
        redis_status = f"disconnected: {e}"
    
    try:
        i = celery_app.control.inspect()
        stats = i.stats()
        workers = len(stats) if stats else 0
        celery_status = f"ok, {workers} workers"
    except Exception as e:
        celery_status = f"error: {e}"
    
    return {
        "status": "healthy",
        "service": APP_NAME,
        "redis": redis_status,
        "celery": celery_status,
        "timestamp": str(datetime.now())
    }

@app.post("/predict", response_model=TaskResponse, status_code=202)
async def predict(
    file: UploadFile = File(..., description="изображение для классификации")
):
    logger.info(f"получен файл: {file.filename}, content_type: {file.content_type}")
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail=f"файл должен быть изображением. Получен: {file.content_type}"
        )
    
    try:
        contents = await file.read()
        file_size = len(contents)
        logger.info(f"размер файла: {file_size} байт")
        
        if file_size > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="размер файла превышает 10 МБ"
            )
            
    except Exception as e:
        logger.error(f"ошибка чтения файла: {e}")
        raise HTTPException(status_code=400, detail="ошибка чтения файла")
    
    try:
        task = predict_image.delay(contents)
        logger.info(f"создана задача с ID: {task.id}")
        
        task_history.appendleft({
            "task_id": task.id,
            "filename": file.filename,
            "timestamp": datetime.now().isoformat(),
            "status": "processing"
        })
        
        return TaskResponse(
            task_id=task.id,
            status="processing"
        )
        
    except Exception as e:
        logger.error(f"ошибка при создании задачи: {e}")
        raise HTTPException(
            status_code=503,
            detail="сервис временно недоступен. попробуйте позже."
        )

@app.get("/status/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    logger.info(f"запрос статуса задачи: {task_id}")
    
    task_result = AsyncResult(task_id, app=celery_app)
    
    response = TaskStatusResponse(
        task_id=task_id,
        status=task_result.state
    )
    
    if task_result.state == "SUCCESS":
        response.result = task_result.result
        logger.info(f"задача {task_id} выполнена успешно")
    elif task_result.state == "FAILURE":
        error_info = str(task_result.info)
        response.error = error_info
        logger.error(f"задача {task_id} завершилась ошибкой: {error_info}")
    elif task_result.state == "PROCESSING" and task_result.info:
        response.result = task_result.info
    
    return response

@app.get("/status/{task_id}/wait")
async def wait_for_result(task_id: str, timeout: int = 30):
    import time
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        task_result = AsyncResult(task_id, app=celery_app)
        
        if task_result.state == "SUCCESS":
            return TaskStatusResponse(
                task_id=task_id,
                status="SUCCESS",
                result=task_result.result
            )
        elif task_result.state == "FAILURE":
            return TaskStatusResponse(
                task_id=task_id,
                status="FAILURE",
                error=str(task_result.info)
            )
        
        time.sleep(1)
    
    return TaskStatusResponse(
        task_id=task_id,
        status="PENDING",
        result={"message": "время ожидания истекло. проверьте статус позже."}
    )

@app.delete("/task/{task_id}")
async def revoke_task(task_id: str):
    task_result = AsyncResult(task_id, app=celery_app)
    
    if task_result.state in ["PENDING", "STARTED", "RETRY", "PROCESSING"]:
        celery_app.control.revoke(task_id, terminate=True, signal='SIGTERM')
        return {"message": f"задача {task_id} отменена", "status": "revoked"}
    else:
        return {
            "message": f"задача {task_id} уже завершена или не найдена",
            "status": task_result.state
        }

@app.get("/history", response_model=List[Dict[str, Any]])
async def get_history():
    """возвращает историю последних 10 задач"""
    return list(task_history)