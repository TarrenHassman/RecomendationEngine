import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

STORE_DIR = Path(os.getenv("LOCAL_STORE_DIR", "./data/local_sample"))
MODEL_NAME = os.getenv("LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2")

app = FastAPI(title="Local Recipe Recommender Test Server", version="0.1.0")

model: SentenceTransformer
embeddings: np.ndarray
recipes: list[dict[str, Any]]
id_to_idx: dict[str, int]


class IngredientQueryRequest(BaseModel):
    ingredients: list[str] = Field(..., min_length=1, examples=[["chicken thigh", "garlic", "lemon", "rosemary"]])
    exclude_ingredients: list[str] = Field(default_factory=list, examples=[["peanuts"]])
    max_ingredients: int | None = Field(default=None, ge=1, le=100)
    top_k: int = Field(default=10, ge=1, le=50)


@app.on_event("startup")
def load_index() -> None:
    global model, embeddings, recipes, id_to_idx
    npz_path = STORE_DIR / "sample_index.npz"
    json_path = STORE_DIR / "sample_recipes.json"
    if not npz_path.exists() or not json_path.exists():
        raise RuntimeError(f"Missing sample index in {STORE_DIR}. Run build_recipe_store.py first.")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = np.load(npz_path)["embeddings"].astype(np.float32)
    with json_path.open("r", encoding="utf-8") as f:
        recipes = json.load(f)
    id_to_idx = {r["recipe_id"]: i for i, r in enumerate(recipes)}


def _passes_filters(
    recipe: dict[str, Any],
    excluded_terms: set[str],
    max_ingredients: int | None,
) -> bool:
    if max_ingredients is not None and recipe["ingredient_count"] > max_ingredients:
        return False
    if excluded_terms:
        haystack = " ".join(recipe["ingredients"]).lower() + " " + " ".join(recipe["ner_tags"]).lower()
        if any(term in haystack for term in excluded_terms):
            return False
    return True


def _matched_terms(recipe: dict[str, Any], query_terms: set[str]) -> list[str]:
    recipe_terms = set(recipe["ner_tags"]) | {ing.lower() for ing in recipe["ingredients"]}
    return sorted(term for term in query_terms if any(term in item for item in recipe_terms))


def _format_hit(recipe: dict[str, Any], score: float, query_terms: set[str] | None = None) -> dict[str, Any]:
    matched_tags = _matched_terms(recipe, query_terms) if query_terms else []
    return {
        **{key: value for key, value in recipe.items() if key != "embedding_text"},
        "score": round(float(score), 4),
        "matched_terms": matched_tags,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "indexed_recipes": len(recipes), "model": MODEL_NAME}


@app.get("/recipes/{recipe_id}")
def get_recipe(recipe_id: str) -> dict[str, Any]:
    idx = id_to_idx.get(recipe_id)
    if idx is None:
        raise HTTPException(status_code=404, detail="Recipe not found in sample")
    return recipes[idx]


@app.get("/recommendations/similar/{recipe_id}")
def recommend_similar(
    recipe_id: str,
    top_k: int = Query(default=10, ge=1, le=50),
    max_ingredients: int | None = Query(default=None, ge=1, le=100),
) -> dict[str, Any]:
    idx = id_to_idx.get(recipe_id)
    if idx is None:
        raise HTTPException(status_code=404, detail="Recipe not found in sample")

    scores = embeddings @ embeddings[idx]
    order = np.argsort(-scores)

    results: list[dict[str, Any]] = []
    for cand_idx in order:
        if int(cand_idx) == idx:
            continue
        cand = recipes[int(cand_idx)]
        if not _passes_filters(cand, set(), max_ingredients):
            continue
        results.append(_format_hit(cand, float(scores[int(cand_idx)])))
        if len(results) >= top_k:
            break

    return {
        "seed_recipe_id": recipe_id,
        "seed_title": recipes[idx]["title"],
        "results": results,
    }


@app.post("/recommendations/by-ingredients")
def recommend_by_ingredients(req: IngredientQueryRequest) -> list[dict[str, Any]]:
    cleaned_ings = [i.strip().lower() for i in req.ingredients if i.strip()]
    if not cleaned_ings:
        raise HTTPException(status_code=400, detail="At least one non-empty ingredient is required")

    query_text = f"Ingredients: {', '.join(cleaned_ings)}"
    q_vec = model.encode([query_text], normalize_embeddings=True)[0].astype(np.float32)

    scores = embeddings @ q_vec
    excluded = {e.strip().lower() for e in req.exclude_ingredients if e.strip()}
    query_set = set(cleaned_ings)
    candidates = [
        idx for idx, recipe in enumerate(recipes)
        if _passes_filters(recipe, excluded, req.max_ingredients)
    ]
    candidates.sort(
        key=lambda idx: (len(_matched_terms(recipes[idx], query_set)), float(scores[idx])),
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for cand_idx in candidates[:req.top_k]:
        cand = recipes[cand_idx]
        results.append(_format_hit(cand, float(scores[cand_idx]), query_terms=query_set))

    return results