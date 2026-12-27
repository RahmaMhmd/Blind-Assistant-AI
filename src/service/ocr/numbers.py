"""a wrong number can hurt so each one needs two readers"""

import re

WESTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
MAX_NAMED = 3
SOME = "خلي بالك، الأرقام دي مش متأكد منها: {numbers}."
MANY = "خلي بالك، فيه أرقام كتير هنا مش متأكد منها."
BETWEEN = "، "


def numbers(text: str) -> list[str]:
    return NUMBER.findall(text.translate(WESTERN))


def warning(text: str, checked: frozenset[str]) -> str:
    """what the person hears before the page or nothing when all numbers are sure"""
    doubt = [number for number in dict.fromkeys(numbers(text)) if number not in checked]

    if not doubt:
        return ""

    return MANY if len(doubt) > MAX_NAMED else SOME.format(numbers=BETWEEN.join(doubt))
