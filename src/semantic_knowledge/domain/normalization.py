"""Общая нормализация текста и имён для сравнения и поиска.

Нормализация не меняет исходные данные: значения сохраняются в моделях и DOT
в исходном написании, а сравнение выполняется по результату функций модуля.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")


def _normalize(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} должен быть строкой: {value!r}")
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return _WHITESPACE.sub(" ", normalized).strip()


def normalize_text(value: str) -> str:
    """Привести текст к виду для поиска: NFKC, casefold и пробелы."""

    return _normalize(value, "текст")


def normalize_name(value: str) -> str:
    """Нормализовать имя сущности или алиас для сравнения."""

    return _normalize(value, "имя")
