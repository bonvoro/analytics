# ЛР4. AI-асистент аналітика

**Виконав:** Бондар Олександр, ІП-34

Набір функцій на Python для Jupyter, які допомагають швидше розбиратися з даними: роблять первинний EDA, пропонують гіпотези, відповідають на питання до даних кодом pandas, пояснюють, чому змінилась метрика, і пишуть коротке summary. Текст пише LLM (Gemini), але всі числа рахуються в pandas, модель їх тільки пояснює. Після цього числа з її відповіді перевіряються функцією `check_numbers`.

Перевіряв на даних застосунку знайомств з ЛР3.

## Функції

- `auto_eda` - EDA таблиці (пропуски, розподіли, викиди, дні з дивною кількістю записів) і висновок від моделі
- `suggest_hypotheses` - гіпотези по фактах, які рахує `build_facts` (метрики по сегментах, p-value)
- `ask` - питання звичайною мовою -> код pandas -> результат. Якщо код падає, помилка йде назад моделі, до 3 спроб
- `explain_change` - чому метрика змінилась між двома періодами. Внесок кожного сегмента рахує `decompose_change`
- `executive_summary` - короткий текст для CEO по таблиці KPI
- `check_numbers` - своя функція, шукає числа з тексту моделі у вихідних даних

## Як запустити

1. `pip install -r requirements.txt`
2. Покласти CSV з ЛР3 у папку `data/`
3. Взяти ключ на https://aistudio.google.com (Get API key), скопіювати `.env.example` в `.env` і вставити ключ у `LLM_API_KEY`
4. Відкрити `demo.ipynb` і запустити всі комірки

Якщо модель перевантажена (помилка 503), код сам почекає і повторить запит.

Можна підключити й інший провайдер з OpenAI-сумісним API (OpenAI, Ollama), тоді в `.env` треба поміняти `LLM_BASE_URL` і `LLM_MODEL`.

## Приклад

```python
import ai_analyst as aa
import data_prep as dp

tables = dp.load_tables("data")
r = aa.ask("Покажи топ-10 країн за виручкою у травні", tables, context=dp.DATA_NOTES)
print(r["code"])
r["result"]
```

## Скріншоти

Повний прогін є в `demo.ipynb`, усі запити до моделі збережені в `outputs/llm_history.json`.

EDA таблиці sessions:

![](screenshots/eda_report.png)

Гіпотези:

![](screenshots/hypotheses.png)

Питання до даних:

![](screenshots/ask_top10.png)

Падіння DAU за 29.04-05.05. Майже все падіння дали користувачі, які зареєструвались до 19.04:

![](screenshots/dau_change.png)

![](screenshots/dau_explain.png)

Summary для CEO:

![](screenshots/summary.png)

## Технології

Python, pandas, numpy, matplotlib, Jupyter, openai, python-dotenv. Модель - gemini-3.8-flash.

Промпти і те, як я їх змінював, описані в `prompts.md`.
