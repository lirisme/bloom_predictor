import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

print(" Обучаем модель на данных ирисов Фишера...")

# Загружаем данные
iris = load_iris()
X, y = iris.data, iris.target

# Обучаем модель
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Сохраняем модель
joblib.dump(model, 'app/iris_model.pkl')

print(" Модель успешно создана и сохранена!")
print(f" Файл сохранен как: app/iris_model.pkl")
print(f" Точность модели на обучающих данных: {model.score(X, y):.2%}")
