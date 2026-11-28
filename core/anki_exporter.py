import hashlib
import io
import os
import tempfile
import genanki


def _stable_id(seed: str) -> int:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return 10**9 + (int(digest[:12], 16) % (9 * 10**9))


def build_anki_apkg_bytes(
    deck_title: str,
    cards: list[dict[str, str]],
    tag: str = "SAKHR-OmniStudio",
) -> bytes:
    cleaned_title = (deck_title or "SAKHR Study Deck").strip()
    model_id = _stable_id(f"model:{cleaned_title}")
    deck_id = _stable_id(f"deck:{cleaned_title}")

    card_model = genanki.Model(
        model_id,
        "SAKHR Basic Card",
        fields=[
            {"name": "Front"},
            {"name": "Back"},
        ],
        templates=[
            {
                "name": "Card 1",
                "qfmt": '<div style="font-size:18px;font-weight:600;">{{Front}}</div>',
                "afmt": (
                    '{{FrontSide}}<hr id="answer">'
                    '<div style="font-size:16px;line-height:1.5;">{{Back}}</div>'
                ),
            }
        ],
        css=".card { font-family: system-ui, sans-serif; padding: 16px; }",
    )

    deck = genanki.Deck(deck_id, cleaned_title)
    clean_tag = (tag or "SAKHR-OmniStudio").strip().replace(" ", "_")

    for item in cards:
        front = (item.get("front") or "").strip()
        back = (item.get("back") or "").strip()
        if not front or not back:
            continue
        note = genanki.Note(
            model=card_model,
            fields=[front, back],
            tags=[clean_tag] if clean_tag else [],
        )
        deck.add_note(note)

    if not deck.notes:
        raise ValueError("No valid flashcards to export.")

    package = genanki.Package(deck)
    with tempfile.NamedTemporaryFile(suffix=".apkg", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        package.write_to_file(tmp_path)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
