from openai import OpenAI
import os
import json
import re
from prompts import SYSTEM_PROMPT, CONSISTENCY_RULES

# Конфа
os.environ["MWS_API_KEY"] = "v1.a06i87ou6xAp34tVSxULpPZz7MDLGWSNLgMXvLOSROHQ4fO4O0t9-1jeTi2Q-W21NcxWBwDOn6pi2UQmtjY9Mmh5pyxY1JjlvTSw9whbfXRfU1KI0MRVgcVHPeKvhuCL"  # <-- замените
os.environ["MWS_BASE_URL"] = "https://gpt.mwsapis.ru/projects/master-klass/openai/v1"
os.environ["MWS_MODEL"] = "glm-4-6-357b"

MWS_API_KEY = os.getenv("MWS_API_KEY")
MWS_BASE_URL = os.getenv("MWS_BASE_URL")
MWS_MODEL = os.getenv("MWS_MODEL")

if not MWS_API_KEY:
    raise RuntimeError("Не найден MWS_API_KEY — заполните ячейку выше")
if not MWS_BASE_URL:
    raise RuntimeError("Не найден MWS_BASE_URL — заполните ячейку выше")
if not MWS_MODEL:
    raise RuntimeError("Не найден MWS_MODEL — заполните ячейку выше")

client = OpenAI(
    api_key=MWS_API_KEY,
    base_url=MWS_BASE_URL,
)


def validate_manipulation_with_tool(original_text: str, llm_json: dict) -> dict:
    """
    Инструмент-валидатор: проверяет гипотезу LLM на наличие объективных маркеров.
    Возвращает:
    - validated: bool (подтверждено ли инструментом)
    - warnings: список типов манипуляций без маркеров
    - missing_markers: детали
    """
    if not llm_json.get("has_manipulation"):
        return {
            "validated": True,
            "warnings": [],
            "missing_markers": None,
            "message": "Манипуляций нет — валидация не требуется"
        }

    manipulation_types = llm_json.get("manipulation_types", [])
    confidence = llm_json.get("confidence", 0.0)

    # Низкая уверенность — автоматически недостаточно данных
    if confidence < 0.6:
        return {
            "validated": False,
            "warnings": [],
            "missing_markers": None,
            "message": f"Уверенность LLM низкая ({confidence:.2f}) — нужен полный диалог"
        }

    missing_markers = []
    validated_types = []

    text_lower = original_text.lower()

    for m_type in manipulation_types:
        if m_type not in CONSISTENCY_RULES:
            # Неизвестный тип манипуляции — пропускаем
            validated_types.append(m_type)
            continue

        markers = CONSISTENCY_RULES[m_type]["маркеры"]
        found = any(marker.lower() in text_lower for marker in markers)

        if found:
            validated_types.append(m_type)
        else:
            missing_markers.append({
                "type": m_type,
                "message": f"Не найдено маркеров для '{m_type}': {CONSISTENCY_RULES[m_type]['маркеры']}"
            })

    # Если есть хоть один подтверждённый тип — ответ валиден
    if validated_types:
        return {
            "validated": True,
            "warnings": missing_markers,
            "validated_types": validated_types,
            "message": f"Подтверждено: {validated_types}" if validated_types else "Частичное подтверждение"
        }
    else:
        # Ни один тип не подтверждён маркерами
        return {
            "validated": False,
            "warnings": missing_markers,
            "missing_markers": missing_markers,
            "message": "Инструмент не нашёл объективных маркеров для подтверждения манипуляции"
        }


# Запрашивает LLM и возвращает структурированный JSON
def ask_llm_structured(user_message: str, system_prompt: str = SYSTEM_PROMPT) -> dict:
    response = client.chat.completions.create(
        model=MWS_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
    )
    raw_response = response.choices[0].message.content
    return extract_json_from_llm_response(raw_response)


# Извлекает JSON из ответа LLM (на случай, если обернула в markdown или добавила пояснения)
def extract_json_from_llm_response(response_text: str) -> dict:
    try:
        # Извлекаем JSON из ответа LLM
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        return {
            "has_manipulation": False,
            "manipulation_types": [],
            "confidence": 0.0,
            "neutral_translation": "Не удалось разобрать ответ",
            "explanation": f"Ошибка парсинга: {e}"
        }


# Форматирует финальный ответ для пользователя
def format_agent_response(original_text: str, llm_data: dict, validation_result: dict) -> str:
    if not validation_result.get("validated", False):
        # Случай: недостаточно данных
        return f"""
-- АНАЛИЗ МАНИПУЛЯЦИЙ:
{llm_data.get('explanation', 'Анализ выполнен')}

-- НЕДОСТАТОЧНО ДАННЫХ:
{validation_result.get('message', 'Требуется дополнительный контекст')}

-- НЕЙТРАЛЬНЫЙ ПЕРЕВОД:
{llm_data.get('neutral_translation', 'Перевод не доступен')}
"""

    # Случай: манипуляций нет
    if not llm_data.get("has_manipulation"):
        return f"""
-- АНАЛИЗ МАНИПУЛЯЦИЙ:
Манипуляций не обнаружено (уверенность: {llm_data.get('confidence', 0):.0%})

-- НЕЙТРАЛЬНЫЙ ПЕРЕВОД:
{llm_data.get('neutral_translation', 'Перевод не требуется')}

-- КОММЕНТАРИЙ:
{llm_data.get('explanation', 'Текст не содержит признаков манипуляции')}
"""

    # Случай: манипуляции обнаружены и подтверждены
    manipulation_list = "\n".join([f"• {m}" for m in llm_data.get("manipulation_types", [])])

    warnings_text = ""
    if validation_result.get("warnings"):
        warnings_text = f"\n⚠️ ВНИМАНИЕ: {len(validation_result['warnings'])} тип(ов) манипуляции не имел явных маркеров в тексте. Анализ основан на контексте."

    return f"""
-- АНАЛИЗ МАНИПУЛЯЦИЙ:
{manipulation_list}

-- ВЕРИФИКАЦИЯ ИНСТРУМЕНТА:
Подтверждено инструментом-валидатором {warnings_text}

-- НЕЙТРАЛЬНЫЙ ПЕРЕВОД:
{llm_data.get('neutral_translation', 'Перевод не доступен')}

-- ПОЧЕМУ ТАКОЙ ВЫВОД:
{llm_data.get('explanation', 'Анализ выполнен на основе контекста')}
"""


# Основная функция
def safe_talk_agent(user_input: str) -> str:

    print(f"Получен запрос: {user_input} \n")

    # Анализ от LLM
    ai_analys = ask_llm_structured(user_input)

    # Валидация
    validation = validate_manipulation_with_tool(user_input, ai_analys)

    # Финальный ответ пользователю
    response = format_agent_response(user_input, ai_analys, validation)

    return response


if __name__ == '__main__':
    while True:
        user_input = input("Вы: ").strip()

        if not user_input:
            continue

        if user_input.lower() in {"выход", "exit", "quit"}:
            print("Завершение работы.")
            break

        answer = safe_talk_agent(user_input)

        print("\nАгент:")
        print(answer)
        print("-" * 60)
