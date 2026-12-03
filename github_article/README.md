# Устойчивость тематической кластеризации новостей при сокращении обучающей выборки

[Готовая статья в PDF](news-stability.pdf) · [Рукопись](article/news-stability.tex) · [Библиография](article/references.tex) · [Сборки Actions](https://github.com/MaksimShchetinin/misis-article-latex/actions/workflows/build.yml)

## Сборка

Из каталога `github_article` запустите XeLaTeX с Times New Roman, Courier New и пакетами из workflow. Опубликовать свежий артефакт можно коммитом или ручным запуском **Actions → Build → Run workflow**.

```sh
mkdir -p build/research
latexmk -xelatex -halt-on-error -interaction=nonstopmode -outdir=build/research article/news-stability.tex
```

Итог локальной сборки и одноимённый артефакт GitHub Actions — `news-stability.pdf`. Артефакты шаблона и примера также собираются существующим заданием. Постоянная копия PDF взята из [проверенной сборки статьи](https://github.com/MaksimShchetinin/misis-article-latex/actions/runs/47204032640) для коммита `e3ec31e`.

## Воспроизведение эксперимента

Использовался Python 3.12.14. Версии библиотек зафиксированы в `experiments/requirements.txt`. Команды выполняются из `github_article`. Скрипт загрузит указанный в коде снимок AG News, если файла нет по переданному пути. SHA-256 исходного CSV проверяется перед чтением. Полный текстовый корпус в репозиторий не включён.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r experiments/requirements.txt
python experiments/run_experiment.py --csv ../data/ag-news-train.csv --output-dir ../replay/baseline
python experiments/run_html_check.py --csv ../data/ag-news-train.csv --output-dir ../replay/html
python experiments/audit_results.py
python experiments/plot_article.py
```

`results/baseline/` содержит результаты первоначального эксперимента, исходное разбиение и списки удалённых индексов. `results/html/` содержит расчёты после очистки с теми же индексами и seed. Обе папки содержат несопоставленные и сопоставленные метки, размеры, признаки центров и матрицы переходов. `preprocessing.json` содержит число изменённых текстов и проверку совпадений после очистки. Воспроизведённые результаты лежат в `../replay/{baseline,html}/results` и их можно сравнить с контрольными CSV. Все номера строк отсчитываются с нуля. ARI рассчитан по несопоставленным меткам. Сопоставление служит для анализа переходов.

`audit_results.py` повторно рассчитывает ARI из меток, проверяет размеры и матрицы переходов, а также принадлежность удалений к обучающей части. `plot_article.py` строит две векторные иллюстрации статьи из сохранённых CSV. Проверка HTML составляет отдельное условие. Её значения ARI отсчитываются от модели, обученной на полном очищенном наборе.

## Классификационные рубрики

- ГРНТИ 16.31.21 — [Автоматическая обработка текста](https://grnti.ru/?p1=16&p2=31&p3=21).
- ASJC 1702 — [Artificial Intelligence](https://service.elsevier.com/app/answers/detail/a_id/21525/supporthub/evolve/).
- OECD FORD 1.2 — [Computer and information sciences, Frascati Manual, таблица 2.2](https://www.oecd.org/content/dam/oecd/en/publications/reports/2015/10/frascati-manual-2015_g1g57dcb/9789264239012-en.pdf).
