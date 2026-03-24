def detect_language(text: str) -> str:
    has_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in text)
    has_latin = any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in text)

    if has_tamil and has_latin:
        return "mixed"
    if has_tamil:
        return "ta"
    return "en"
