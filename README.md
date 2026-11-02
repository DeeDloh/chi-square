# Нечёткие величины χ² и кластерный анализ

Проект состоит из библиотеки `fuzzylib` и GUI на Tkinter.

- Вкладка **«Операции»** — часть A: работа с двумя величинами χ², арифметика и сравнение.
- Вкладка **«Генерация и кластеризация»** — часть B: генерация набора, метрики расстояния, K-Medoids, иерархическая кластеризация, подбор числа кластеров и экспорт результатов.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

На Fedora перед этим установите Tkinter:

```bash
sudo dnf install python3-tkinter
```

## Запуск

```bash
python -m app_gui.main
```

Или:

```bash
python main.py
```

## Демонстрационный сценарий

```bash
python -m examples.demo_clustering
```

Автоматический подбор числа кластеров: 

```bash
python -m examples.demo_clustering --selection auto --method hierarchical
```

Результаты CSV и JSON появятся в каталоге `results/`.

## Тесты

```bash
pytest -q
```

Подробное описание алгоритмов части B, метрик, ограничений и порядка работы: [`docs/part2_clustering_and_usage.md`](docs/part2_clustering_and_usage.md).
