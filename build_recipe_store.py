import ast
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def parse_json_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (ValueError, SyntaxError, TypeError):
            continue
    return []


def normalize_tag(tag: str) -> str:
    tag = re.sub(r"[^a-z0-9\s-]", "", tag.lower().strip())
    return re.sub(r"\s+", " ", tag).strip()


def make_recipe_id(title: str, ingredients: list[str], link: str) -> str:
    payload = f"{title.lower().strip()}|{'||'.join(ingredients)}|{link.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def image_link(image_name: str) -> str:
    image_name = image_name.strip()
    if not image_name:
        return ""
    return (
        "https://firebasestorage.googleapis.com/v0/b/nomnomicon-6fb2f.firebasestorage.app/o/explore%2F"
        f"{quote(image_name, safe='')}.jpg?alt=media"
    )


def build_embedding_text(
    title: str, ingredients: list[str], ner_tags: list[str], directions: list[str]
) -> str:
    return (
        f"Title: {title}\n"
        f"Ingredients: {', '.join(ingredients[:25])}\n"
        f"Key items: {', '.join(ner_tags[:20])}\n"
        f"Summary: {' '.join(directions[:3])[:400]}"
    ).strip()


def reservoir_sample_recipes(
    csv_path: str,
    sample_size: int | None = None,
    seed: int = 42,
    chunksize: int = 25_000,
) -> list[dict[str, Any]]:
    if sample_size is not None and sample_size <= 0:
        raise ValueError("sample_size must be greater than zero")
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    row_count = 0

    reader = pd.read_csv(
        csv_path,
        chunksize=chunksize,
        dtype=str,
        keep_default_na=False,
        on_bad_lines="error",
    )

    for chunk in reader:
        required_columns = {"Title", "Ingredients", "Instructions", "Cleaned_Ingredients", "Image_Name"}
        missing_columns = required_columns - set(chunk.columns)
        if missing_columns:
            raise ValueError(f"Missing dataset columns: {', '.join(sorted(missing_columns))}")
        for row in chunk.itertuples(index=False):
            row_count += 1
            title = row.Title.strip()
            ingredients = parse_json_list(row.Ingredients)
            directions = [line.strip() for line in row.Instructions.splitlines() if line.strip()]
            raw_ner = parse_json_list(row.Cleaned_Ingredients)
            image_name = row.Image_Name.strip()

            recipe_id = make_recipe_id(title, ingredients, "")
            duplicate_number = 0
            while recipe_id in seen_ids:
                duplicate_number += 1
                recipe_id = make_recipe_id(title, ingredients, f"row:{row_count}:{duplicate_number}")
            seen_ids.add(recipe_id)

            ner_tags = sorted({tag for tag in (normalize_tag(item) for item in raw_ner) if tag})
            record = {
                "recipe_id": recipe_id,
                "title": title,
                "ingredients": ingredients,
                "ingredient_count": len(ingredients),
                "ner_tags": ner_tags,
                "directions": directions,
                "step_count": len(directions),
                "source": "",
                "link": image_link(image_name),
                "image_name": image_name,
                "embedding_text": build_embedding_text(title, ingredients, ner_tags, directions),
            }

            if sample_size is None or len(reservoir) < sample_size:
                reservoir.append(record)
            else:
                index = rng.randrange(row_count)
                if index < sample_size:
                    reservoir[index] = record

    print(f"Scanned {row_count} recipe rows -> indexed {len(reservoir)} rows (seed={seed}).")
    return reservoir


def build_local_store(
    csv_path: str,
    out_dir: str,
    sample_size: int | None = None,
    seed: int = 42,
    model_name: str = "all-MiniLM-L6-v2",
) -> None:
    recipes = reservoir_sample_recipes(csv_path=csv_path, sample_size=sample_size, seed=seed)
    if not recipes:
        raise ValueError("No recipes found in the input CSV")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        [recipe["embedding_text"] for recipe in recipes],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    np.savez_compressed(out_path / "sample_index.npz", embeddings=embeddings)
    with (out_path / "sample_recipes.json").open("w", encoding="utf-8") as file:
        json.dump(recipes, file, ensure_ascii=False)

    print(f"Saved {embeddings.shape} embeddings and {len(recipes)} recipes to {out_path}")


if __name__ == "__main__":
    build_local_store(
        csv_path=os.getenv("INPUT_CSV", str(Path.home() / "Downloads/archive/recipes_dataset.csv")),
        out_dir=os.getenv("LOCAL_STORE_DIR", "./data/local_sample"),
        sample_size=int(os.environ["SAMPLE_SIZE"]) if "SAMPLE_SIZE" in os.environ else None,
        seed=int(os.getenv("SAMPLE_SEED", "42")),
        model_name=os.getenv("LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2"),
    )