import io
from PIL import Image
import numpy as np
import logging

logger = logging.getLogger(__name__)

def preprocess_image(image_bytes, target_size=(224, 224)):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        img_array = np.array(image, dtype=np.float32)
        img_array = (img_array / 127.5) - 1.0
        img_array = np.expand_dims(img_array, axis=0)
        
        logger.info(f"предобработка завершена, форма: {img_array.shape}")
        return img_array
    except Exception as e:
        logger.error(f"ошибка при обработке изображения: {e}")
        raise

def decode_predictions(predictions, top=5):
    imagenet_labels = load_imagenet_labels()
    top_indices = np.argsort(predictions[0])[-top:][::-1]
    
    results = []
    for idx in top_indices:
        results.append({
            "class_id": int(idx),
            "class_name": imagenet_labels.get(idx, f"class_{idx}"),
            "probability": float(predictions[0][idx])
        })
    
    return results

def load_imagenet_labels():
    return {
        0: 'tench', 207: 'golden retriever', 281: 'tabby cat',
        282: 'tiger cat', 283: 'Persian cat', 284: 'Siamese cat',
        285: 'Egyptian cat', 286: 'cougar', 287: 'lynx',
        288: 'leopard', 289: 'snow leopard', 290: 'jaguar',
        291: 'lion', 292: 'tiger', 293: 'cheetah',
    }