import re
from typing import List, Dict

Q_PAT = re.compile(r"^(?:Q(?:uestion)?)[\s]*\d*[\s\.\)\:\-]*", re.IGNORECASE)
A_PAT = re.compile(r"^(?:A(?:nswer)?)[\s]*\d*[\s\.\)\:\-]*", re.IGNORECASE)


def extract_qa_pairs(text: str) -> List[Dict[str, str]]:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    pairs: List[Dict[str, str]] = []
    current_q = None
    current_a: List[str] = []
    mode = None

    for line in lines:
        if Q_PAT.match(line):
            if current_q and current_a:
                pairs.append({
                    "question": current_q.strip(),
                    "answer": " ".join(current_a).strip(),
                })
            current_q = Q_PAT.sub("", line).strip()
            current_a = []
            mode = "q"
            continue

        if A_PAT.match(line):
            mode = "a"
            a_line = A_PAT.sub("", line).strip()
            if a_line:
                current_a.append(a_line)
            continue

        if mode == "q" and current_q is not None:
            if current_q.rstrip().endswith("?"):
                mode = "a"
                current_a.append(line)
            else:
                current_q += " " + line
        elif mode == "a":
            current_a.append(line)

    if current_q and current_a:
        pairs.append({
            "question": current_q.strip(),
            "answer": " ".join(current_a).strip(),
        })

    return pairs


def chunk_paragraphs(text: str, max_chars: int = 1200) -> List[str]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf = ""

    for p in paras:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = (buf + "\n\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p

    if buf:
        chunks.append(buf)

    return chunks
