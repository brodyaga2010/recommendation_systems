# Рекомендации товаров для видеоигр

Ноутбук [RecSys_HW3.ipynb](RecSys_HW3.ipynb) содержит эксперимент на [полной категории Video Games из Amazon Reviews 2023](https://amazon-reviews-2023.github.io/data_processing/0core.html). Хорошей считаем оценку от 4 звёзд. Каталог для поиска обновляется по известным на дату выдачи отзывам. Кандидатов формируют три окна популярности, граф похожих товаров, iALS и двухбашенная нейросеть. CatBoostRanker сортирует объединение.

В ноутбуке показаны полнота поиска при прежнем бюджете и при лимите 240 уникальных товаров, качество top-20 и результаты отдельно для известных и холодных пользователей. Метрики первой версии взяты из [коммита 7bb4b9f](https://github.com/brodyaga2010/recommendation_systems/commit/7bb4b9f18c56afc326b89aefff85d35638f6ffe1).

## Запуск

В PowerShell из корня репозитория подготовьте окружение Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r final/requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Для NVIDIA с поддержкой CUDA 13 можно установить GPU-сборку PyTorch в это окружение при его создании.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

Ноутбук выбирает точный поиск на CUDA по совпадению с CPU и времени контрольного прогона. Поиск USearch остаётся доступен при запуске на CPU.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 final/RecSys_HW3.ipynb
```

Исходные файлы скачиваются в `data/amazon_video_games`. Там же формируется `recommendations_improved.csv.gz` с двадцатью товарами для каждого пользователя корпуса на первую дату после завершения корпуса.

## Эксперимент с пулом из 160 товаров

[Budget160.ipynb](Budget160.ipynb) сравнивает три способа отбора из широкого пула. В итоговый ранкер передаётся до 160 уникальных товаров на пару пользователь–день. Выбор схемы происходит на валидации. Ноутбук загружает те же данные и сравнивает результаты с опубликованной версией f4cf68e на том же тестовом периоде. Запуск из PowerShell выполняется той же командой с путём `final/Budget160.ipynb`.
