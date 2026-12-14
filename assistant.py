import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5-coder:7b"

PROMPTS = {
    "translate": (
        "Ты точный переводчик и редактор (EN / DE / RU). "
        "Определи язык текста, дай естественный перевод на русский (если текст на EN/DE) "
        "или на английский и немецкий (если текст на RU), и коротко отметь важные нюансы смысла.\n\nТекст:\n"
    ),
    "summary": (
        "Сделай краткое и чёткое резюме текста на языке оригинала или на русском, "
        "выдели 3–5 главных тезисов списком без воды.\n\nТекст:\n"
    ),
    "vocab": (
        "Выпиши из текста полезные слова, устойчивые выражения или термины (до 8 штук), "
        "дай перевод и короткий пример употребления.\n\nТекст:\n"
    ),
}


def ask_ollama(prompt: str, timeout: int = 120) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body.get("response", "").strip()
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Не удалось подключиться к Ollama по адресу {OLLAMA_URL}. "
            f"Проверьте, что Ollama запущена. Подробности: {exc}"
        ) from exc


def read_input_text(file_arg: str | None) -> str:
    if file_arg:
        file_path = Path(file_arg)
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Файл не найден: {file_path}")
        if file_path.suffix.lower() not in {".txt", ".md"}:
            raise ValueError(
                f"Поддерживаются только файлы .txt и .md, получен формат: {file_path.suffix}"
            )
        return file_path.read_text(encoding="utf-8").strip()

    print("Вставьте текст и нажмите Enter, затем Ctrl+Z и Enter (в Windows) для отправки:\n")
    return sys.stdin.read().strip()


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "translate"
    file_arg = sys.argv[2] if len(sys.argv) > 2 else None

    if mode not in PROMPTS:
        print(f"Неизвестный режим '{mode}'. Доступные режимы: {', '.join(PROMPTS.keys())}")
        sys.exit(1)

    try:
        raw_text = read_input_text(file_arg)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Ошибка: {exc}")
        sys.exit(1)

    if not raw_text:
        print("Текст пуст — обработка отменена.")
        return

    source_label = file_arg if file_arg else "stdin"
    print(f"Режим: {mode} | Источник: {source_label} | Модель: {MODEL}")

    full_prompt = PROMPTS[mode] + raw_text
    print("\nОбрабатываю локально через Ollama...\n")
    result = ask_ollama(full_prompt)
    print(result)

    with open("last_output.txt", "w", encoding="utf-8") as f:
        f.write(result + "\n")
    print("\n--- Результат также сохранён в last_output.txt ---")


if __name__ == "__main__":
    main()