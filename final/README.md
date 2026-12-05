# Рекомендации товаров для видеоигр

Ноутбук [RecSys_HW3.ipynb](RecSys_HW3.ipynb) содержит полный эксперимент на [Amazon Reviews 2023, полная категория Video Games](https://amazon-reviews-2023.github.io/data_processing/0core.html). Хорошей считаем оценку от 4 звёзд. Popularity, iALS и двухбашенная нейросеть формируют кандидатов, а CatBoostRanker сортирует их по общему набору признаков. Для быстрого поиска iALS и нейросеть используют индекс USearch. В тесте отдельно показаны метрики для известных и холодных пользователей.

## Запуск

В PowerShell из корня репозитория подготовьте окружение Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r final/requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 final/RecSys_HW3.ipynb
```

Ноутбук скачивает архив рейтингов и метаданные товаров в `data/amazon_video_games`. Там же появляется `recommendations_full.csv.gz` с двадцатью товарами для каждого пользователя корпуса. Все рекомендации рассчитаны на первую дату после завершения корпуса.

Тестовые цели включают товары, неизвестные до начала теста, поэтому у полноты поиска кандидатов есть ограничение.
