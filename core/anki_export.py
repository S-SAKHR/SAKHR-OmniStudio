import csv
import io
import re


def flashcards_to_csv(text: str) -> str:
    pattern = re.compile(
        r"(?:\*\*)?Q(?:\d+)?:\s*(?:\*\*)?(.*?)\s*(?:\*\*)?A(?:\d+)?:\s*(?:\*\*)?(.*?)(?=(?:\n\s*(?:\*\*)?Q(?:\d+)?:)|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    matches = pattern.findall(text)

    output = io.StringIO()
    writer = csv.writer(output)
    for q, a in matches:
        clean_q = " ".join(q.strip().split())
        clean_a = " ".join(a.strip().split())
        if clean_q and clean_a:
            writer.writerow([clean_q, clean_a])

    return output.getvalue()
