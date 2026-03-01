import requests
import time
import sys
import json
from pathlib import Path

BASE_URL = "http://localhost:8000"

def test_health():
    print("\n1. проверка здоровья сервиса...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"  статус: {response.status_code}")
        print(f"  ответ: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        return response.status_code == 200
    except Exception as e:
        print(f"  ошибка: {e}")
        return False

def test_predict(image_path):
    print(f"\n2. отправка изображения {image_path}...")
    
    if not Path(image_path).exists():
        print(f"  файл {image_path} не найден!")
        return None
    
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        
        try:
            response = requests.post(f"{BASE_URL}/predict", files=files)
            print(f"  статус: {response.status_code}")
            
            if response.status_code == 202:
                data = response.json()
                print(f"  task_id: {data['task_id']}")
                print(f"  статус: {data['status']}")
                return data['task_id']
            else:
                print(f"ошибка: {response.text}")
                return None
                
        except Exception as e:
            print(f"ошибка: {e}")
            return None

def test_status(task_id, max_attempts=10):
    print(f"\n3.ожидание результата для задачи {task_id}...")
    
    for attempt in range(max_attempts):
        time.sleep(2)
        
        try:
            response = requests.get(f"{BASE_URL}/status/{task_id}")
            data = response.json()
            
            status = data['status']
            print(f"попытка {attempt + 1}: статус = {status}")
            
            if status == 'SUCCESS':
                print("\nзадача выполнена!")
                print("  результат:")
                result = data['result']
                
                print(f"  модель: {result.get('model', 'N/A')}")
                print(f"  время предсказания: {result.get('inference_time_seconds', 'N/A')} сек")
                print("\n  топ-5 предсказаний:")
                for pred in result.get('predictions', []):
                    prob = pred['probability'] * 100
                    print(f"    {pred['rank']}. {pred['class_name']}: {prob:.2f}%")
                
                return data
                
            elif status == 'FAILURE':
                print(f"\nошибка: {data.get('error', 'Unknown error')}")
                return data
                
        except Exception as e:
            print(f"ошибка при запросе: {e}")
    
    print("\nвремя ожидания истекло")
    return None

def main():
    if len(sys.argv) < 2:
        print("использование: python test_image_api.py <путь_к_изображению>")
        return
    
    image_path = sys.argv[1]
    
    if not test_health():
        print("сервис недоступен. запустите docker-compose up")
        return
    
    task_id = test_predict(image_path)
    if not task_id:
        return
    
    result = test_status(task_id)
    
    if result and result['status'] == 'SUCCESS':
        print("\nтест пройден успешно!")
    else:
        print("\nтеест не пройден")

if __name__ == "__main__":
    main()