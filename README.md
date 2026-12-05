# Рекомендательные системы

| Работа | Что внутри |
| --- | --- |
| [1. Метрики рекомендаций](lb1/webinar_1_hw.ipynb) | Hit Rate, Precision, Recall, денежные метрики, AP, MAP, NDCG и MRR |
| [2. Бейзлайны и EASE](lb2/RecSys_HW1.ipynb) | KION, популярность в окне, частотные фильтры, подбор регуляризации и рекомендации к фильмам |
| [3. Матричные факторизации](lb3/RecSys_HW2.ipynb) | MovieLens 1M, SVD, преобразования рейтингов, библиотечная и собственная iALS |
| [4. ALS и NCF](lb4/seminar4.ipynb) | KION, сравнение моделей по NDCG@50 и Recall@50 |
| [Финальный проект](final/README.md) | Amazon Video Games: модели первого уровня, признаки на каждый день, CatBoostRanker и top-20 для 2,77 млн пользователей |

## Запуск

В PowerShell из корня репозитория создайте окружение на Python 3.12 и установите зависимости.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

В VS Code выберите ядро из `.venv` и выполните ячейки сверху вниз. Ноутбуки также можно прогнать из PowerShell.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 lb1/webinar_1_hw.ipynb lb2/RecSys_HW1.ipynb lb3/RecSys_HW2.ipynb lb4/seminar4.ipynb
```

Данные [KION](https://ods.ai/competitions/competition-recsys-21/data) и [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) скачиваются в `data/` при первом запуске. Если архивы уже скачаны, положите `recsys_course.zip` и `ml-1m.zip` в `data/`. Папка с данными исключена из Git.

Ноутбуки содержат сохранённые результаты запуска на CPU. Время обучения и ранжирования зависит от компьютера.

Финальный проект использует другой датасет и свои зависимости, его запуск описан в [final/README.md](final/README.md).
