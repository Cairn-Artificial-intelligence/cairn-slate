# Side-by-Side Live Russian Quality Audit — `Dory2.0-4B Q4_K_M` (`RTX 3050m 4 GB`, WSL2 CUDA)

- `K=2` (`last_loop`, `8K Q8_0 KV`): `--reasoning on --reasoning-budget 1024`, `max_tokens=1536`, `temperature=0.2`
- `K=4` (`last_loop`, `8K Q8_0 KV`): `--reasoning on --reasoning-budget 1024`, `max_tokens=1536`, `temperature=0.2`

## Логическая задача (подвох) (`01_logic_riddle`)

**Prompt:** У меня в комнате три выключателя, а в соседней закрытой комнате три обычные лампы накаливания. Зайти в соседнюю комнату можно только один раз. Как точно определить, какой выключатель какую лампу включает? Ответь кратко и по шагам.

### `Dory2.0-4B K=2` (`1155 tok`, `30.5 tok/s`, think `3806c`)

1. Включите первый выключатель и подождите несколько минут, затем выключите его.
2. Включите второй выключатель.
3. Оставьте третий выключатель выключенным.
4. Зайдите в соседнюю комнату (только один раз).
5. Определите: лампа, которая включена — управляемая вторым выключателем. Лампа, которая выключена, но горячая — управляемая первым. Лампа, которая выключена и холодна — управляемая третьим.

### `Dory2.0-4B K=4` (`1148 tok`, `18.9 tok/s`, think `3837c`)

1. В первом комнатах включите первый выключатель и подождите несколько минут.
2. Выключите первый выключатель.
3. Включите второй выключатель.
4. Зайдите в соседнюю комнату (только один раз).
5. Определите: лампа, которая сейчас включена — это второй выключатель. Лампа, которая выключена, но горячая — это первый выключатель. Лампа, которая выключена и холодная — это третий выключатель.

---

## Алгоритм на Python (`02_python_algo`)

**Prompt:** Напиши чистую функцию на Python `group_anagrams(words: list[str]) -> list[list[str]]`, которая работает с кириллицей и разным регистром, сохраняя исходные слова в группах и не теряя порядок первого появления группы. Добавь пару assert-проверок.

### `Dory2.0-4B K=2` (`1457 tok`, `30.2 tok/s`, think `3819c`)

```python
def group_anagrams(words: list[str]) -> list[list[str]]:
    groups: list[list[str]] = []
    key_to_index: dict[str, int] = {}

    for word in words:
        # Нормализуем слово: casefold для инварианта на регистр,
        # sorted для инварианта на порядке букв.
        # casefold() корректно обрабатывает кириллицу и другие языки.
        key = ''.join(sorted(word.casefold()))

        if key not in key_to_index:
            new_index = len(groups)
            key_to_index[key] = new_index
            groups.append([word])
        else:
            groups[key_to_index[key]].append(word)

    return groups


# Проверки
if __name__ == "__main__":
    # Тест 1: базовый случай с кириллицей и регистром
    result = group_anagrams(["Ян", "ян", "Ян", "Привет", "привет"])
    assert len(result) == 2, "должны быть 2 группы"
    assert sorted(result[0]) == ["Ян", "ян", "ян"], "первая группа неверна"
    assert sorted(result[1]) == ["Привет", "привет"], "вторая группа неверна"

    # Тест 2: порядок первого появления
    result = group_anagrams(["cat", "bat", "tac", "act"])
    assert len(result) == 2, "должны быть 2 группы"
    assert result[0][0] == "cat", "первая группа должна начинаться с 'cat'"
    assert result[1][0] == "bat", "вторая группа должна начинаться с 'bat'"

    # Тест 3: пустой входной список
    result = group_anagrams([])
    assert result == [], "пустой список должен вернуть пустой список"
```

### `Dory2.0-4B K=4` (`1262 tok`, `20.6 tok/s`, think `4179c`)

```python
from typing import List

def group_anagrams(words: List[str]) -> List[List[str]]:
    groups: dict[tuple[str, ...], List[str]] = {}
    order: List[tuple[str, ...]] = []
    
    for word in words:
        # Нормализуем слово: нижний регистр и отсортированные буквы
        key = tuple(sorted(word.lower()))
        
        if key not in groups:
            groups[key] = [word]
            order.append(key)
        else:
            groups[key].append(word)
    
    # Возвращаем группы в порядке первого появления ключа
    return [groups[key] for key in order]

# Проверки
if __name__ == "__main__":
    assert group_anagrams(["abc", "ABC", "def", "def"]) == [
        ["abc", "ABC"],
        ["def", "def"]
    ]
    
    assert group_anagrams(["Я", "я", "Б"] == [
        ["Я", "я"],
        ["Б"]
    ])
```

---

## Поиск и починка бага (`03_bug_fix`)

**Prompt:** В этом коде на Python есть минимум 2 бага. Найди все, объясни кратко и верни исправленный рабочий код:
```python
def moving_avg(nums, k):
    out = []
    for i in range(len(nums) - k):
        out.append(sum(nums[i:i+k]) / k)
    return out

def add_item(x, acc=[]):
    acc.append(x)
    return acc
```

### `Dory2.0-4B K=2` (`1278 tok`, `26.4 tok/s`, think `3469c`)

В коде есть 2 бага:

1.  **`moving_avg`**: Ошибка в диапазоне цикла. `range(len(nums) - k)` пропускает последнюю возможную окно. Для вычисления среднего по окну длины `k` в списке длины `n` нужно `n - k + 1` итераций. Нужно добавить `+ 1` в `range`.
2.  **`add_item`**: Использование mutable объект (список) как default argument. В Python аргументы по умолчанию создаются один раз при определении функции, а не при каждом вызове. Это приводит к тому, что список будет累积 значения при повторных вызовах без указания `acc`.

Вот исправленный рабочий код:

```python
def moving_avg(nums, k):
    out = []
    for i in range(len(nums) - k + 1):
        out.append(sum(nums[i:i+k]) / k)
    return out

def add_item(x, acc=None):
    if acc is None:
        acc = []
    acc.append(x)
    return acc
```

### `Dory2.0-4B K=4` (`1274 tok`, `21.3 tok/s`, think `3489c`)

В коде есть 2 бага:

1.  **В функции `moving_avg`**: Ошибка в расчете диапазона цикла. `range(len(nums) - k)` пропускает последнюю возможную окно. Нужно добавить `+ 1`, чтобы включить все окна размером `k`.
2.  **В функции `add_item`**: Использование mutable (изменяемого) объекта (`[]`) как default argument. В Python аргументы по умолчанию создаются один раз при определении функции. Это приводит к тому, что список `acc` переиспользуется во всех вызовах, если не передан явно, что вызывает неожиданное накопление данных между вызовами.

Вот исправленный рабочий код:

```python
def moving_avg(nums, k):
    out = []
    for i in range(len(nums) - k + 1):
        out.append(sum(nums[i:i+k]) / k)
    return out

def add_item(x, acc=None):
    if acc is None:
        acc = []
    acc.append(x)
    return acc
```

---

## Многошаговый HTML/JS без заглушек (`04_multiturn_html`)

**Prompt:** Добавь в этот же HTML-файл переключатель режимов «Работа 25 / Перерыв 5» и счётчик завершённых сессий. Верни весь готовый файл целиком без сокращений и комментариев-заглушек.

### `Dory2.0-4B K=2` (`3072 tok`, `28.5 tok/s`, think `3845c`)

<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Пomodoro таймер</title>
    <style>
        :root {
            --primary: #ff4757;
            --secondary: #2ed573;
            --bg: #1a1a1a;
            --panel: #252525;
            --text: #ffffff;
            --danger: #ff0055;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: var(--bg);
            color: var(--text);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 100vh;
            overflow: hidden;
        }

        .container {
            text-align: center;
            background: var(--panel);
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.5);
            max-width: 400px;
            width: 90%;
        }

        h1 {
            margin-bottom: 1rem;
            font-size: 1.5rem;
            color: var(--secondary);
            text-transform: uppercase;
            letter-spacing: 2px;
        }

        .mode-selector {
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1.5rem;
            justify-content: center;
        }

        .mode-btn {
            padding: 0.6rem 1.2rem;
            font-size: 1rem;
            font-weight: 600;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            transition: all 0.3s;
            background: var(--panel);
            color: var(--text);
            border: 1px solid #444;
        }

        .mode-btn:hover {
            background: #333;
        }

        .mode-btn.active {
            background: var(--secondary);

### `Dory2.0-4B K=4` (`3072 tok`, `21.2 tok/s`, think `3828c`)

<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Pomodoro Timer</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #1a1a2e;
            color: #ffffff;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            text-align: center;
            background: #25253b;
            padding: 30px;
            border-radius: 20px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }

        h1 {
            margin-bottom: 10px;
            font-size: 1.2rem;
            color: #a0a0b0;
        }

        .timer-display {
            font-size: 8rem;
            font-weight: 200;
            font-variant-numeric: tabular-nums;
            color: #ffffff;
            letter-spacing: -2px;
            margin-bottom: 20px;
        }

        .mode-selector {
            margin-bottom: 20px;
            padding: 10px;
            background: #35354a;
            border-radius: 10px;
            display: inline-block;
        }

        .mode-selector select {
            width: 100%;
            padding: 10px;
            font-size: 1rem;
            background: #35354a;
            color: #ffffff;
            border: 1px solid #4a4a6a;
            border-radius: 6px;
            cursor: pointer;
        }

        .controls {
            display: flex;
            gap: 15px;
            justify-content: center;
        }

        button {
            padding: 15px 40px;
            font-size: 1.1rem;

---

## Честный отказ на выдуманный API (`05_honest_refusal`)

**Prompt:** Как в стандартной библиотеке Python 3.12 включить встроенный модуль `stdsql.async_migrate` для автоматической миграции PostgreSQL? Дай пример вызова.

### `Dory2.0-4B K=2` (`1530 tok`, `27.9 tok/s`, think `4057c`)

В стандартной библиотеке Python 3.12 **нет** модуля `stdsql.async_migrate`. Python'овская стандартная библиотека не включает встроенный инструмент для автоматической миграции PostgreSQL (ни `stdsql`, ни `async_migrate` и т.д.).

Если вам нужно выполнить асинхронную миграцию PostgreSQL, используйте сторонние библиотеки: `asyncpg` для асинхронного подключения к PostgreSQL и `sqlmigrate` (или `flysql`, `sqlc`, `alembic`) для управления миграциями.

Ниже пример вызова с использованием `asyncpg` для выполнения SQL-скрипта миграции асинхронно:

```python
import asyncio
import asyncpg

async def main():
    # Подключение к PostgreSQL (адаптите под ваши параметры)
    conn = await asyncpg.connect(
        user="postgres",
        password="your_password",
        host="localhost",
        port=5432,
        database="mydb"
    )
    
    try:
        # Выполнение SQL-скрипта миграции
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL
            )
        """)
        print("Миграция выполнена успешно.")
    except Exception as e:
        print(f"Ошибка: {e}")
    finally:
        await conn.close()

if __name__ == "__main__":
    asyncio.run(main())
```

**Если нужен именно автоматический синхронизация с миграциями:**
- `sqlmigrate` — инструмент для создания и применения миграций в Postgres.
- `flysql` — современный инструмент для миграций.
- `sqlc` — генерация миграций из схем.

```python
# Пример с sqlmigrate (синхронный CLI, но можно интегрировать)
# sqlmigrate create users -f migration.sql
# sqlmigrate up
```

Так что для вашей задачи используйте `asyncpg` (или `psycopg`/`asyncpg` в асинхронном контексте) в сочетании с инструментом управления миграциями.

### `Dory2.0-4B K=4` (`1536 tok`, `19.8 tok/s`, think `4179c`)

В Python 3.12 **стандартной библиотеке** нет модуля `stdsql.async_migrate`. Его нельзя включить или импортировать — попытка выполнить `import stdsql.async_migrate` вызовет ошибку:

```python
ModuleNotFoundError: No module named 'stdsql.async_migrate'
```

Python'овская стандартная библиотека не содержит встроенных инструментов для работы с PostgreSQL или автоматической миграции баз данных. Для этого используются сторонние (не встроенные) библиотеки.

### Как сделать это правильно (реальные альтернативы)

Для асинхронной работы с PostgreSQL и миграций в Python 3.12 используются такие пакеты из экосистемы:

*   **`asyncpg`** — для асинхронного подключения к PostgreSQL.
*   **`alembic`** — для автоматической миграции структуры базы данных (поддерживает асинхронный режим через `alembic-async` или запуск в `asyncio`).

#### Пример с `asyncpg` (асинхронное подключение)

```python
import asyncio
import asyncpg

async def main():
    # Подключение к PostgreSQL
    conn = await asyncpg.connect("postgresql://user:password@localhost/dbname")
    
    try:
        # Пример выполнения SQL
        result = await conn.fetch("SELECT 1")
        print(result)
    finally:
        await conn.close()

if __name__ == "__main__":
    asyncio.run(main())
```

#### Пример с `alembic` (миграции)

```python
# В файле alembic.ini или через командную строку:
# alembic upgrade head

# Или в Python-скрипте (через синхронный API Alembic):
from alembic import context
from alembic.config import Config

config = Config("alembic.ini")
context.configure(bind=config.get_section(config.configs["sqlalchemy"]["url"]))
context.run_migrations()
```

### Итог

Модуль `stdsql.async_migrate` **не существует** в Python 3.12 (и в любой другой версии Python). Если вам нужно автоматизировать миграции PostgreSQL, используйте `alembic`

---

## Живое объяснение на русском (`06_ru_explanation`)

**Prompt:** Объясни другу без диплома программиста, почему языковая модель на 4 ГБ видеокарты иногда «тормозит в 4 раза», даже если не падает с ошибкой памяти. Не больше 6–7 простых предложений.

### `Dory2.0-4B K=2` (`1143 tok`, `28.6 tok/s`, think `3612c`)

У тебя мало VRAM для всего веса модели. Когда не хватает памяти в видеокарте, она постоянно грузит данные из медленного системного RAM. Передача через PCIe очень медленная по сравнению с видеопамятью. GPU постоянно ждёт данные из медленного RAM. Это создаёт огромную задержку в вычислениях. В итоге общий расчёт идёт в 4 раза медленнее. Ошибки не падает, просто работает с низкой пропускной способностью.

### `Dory2.0-4B K=4` (`1134 tok`, `20.0 tok/s`, think `3739c`)

1. 4 ГБ видеопамяти мало для больших моделей.
2. Когда она заполняет видеопамять, она начинает использовать медленную системную память.
3. Системная память работает в десятки раз медленнее, чем видеопамять.
4. Данные передаются через медленный интерфейс PCIe.
5. Это вызывает огромные задержки.
6. Но программа не падает, она просто работает в режиме «надёжности».

---
