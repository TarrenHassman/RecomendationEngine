import os
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

import server


class RouteIntegrationTests(unittest.TestCase):
    def test_api_prefix_preserves_existing_routes(self):
        recipe = {
            "recipe_id": "recipe-1",
            "title": "Garlic rice",
            "ingredients": ["garlic", "rice"],
            "ingredient_count": 2,
            "ner_tags": ["garlic", "rice"],
            "image_name": "garlic-rice",
            "link": "https://firebasestorage.googleapis.com/v0/b/nomnomicon-6fb2f.firebasestorage.app/o/explore%2Fgarlic-rice.jpg?alt=media",
            "embedding_text": "Ingredients: garlic, rice",
        }
        with patch.object(server, "recipes", [recipe], create=True), \
             patch.object(server, "id_to_idx", {"recipe-1": 0}, create=True), \
             patch.object(server, "embeddings", np.array([[1.0, 0.0]]), create=True), \
               patch.object(server, "recipe_search_data", server._prepare_recipe_search_data([recipe]), create=True), \
             patch.object(server, "model", create=True) as model:
            model.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
            client = TestClient(server.app)
            for path in ("/health", "/recipes/recipe-1", "/recommendations/similar/recipe-1"):
                with self.subTest(path=path):
                    self.assertEqual(client.get(path).json(), client.get("/api" + path).json())
            response = client.post("/api/recommendations/by-ingredients", json={"ingredients": ["garlic"]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), client.post(
                "/recommendations/by-ingredients", json={"ingredients": ["garlic"]}
            ).json())
            self.assertEqual(response.json()[0]["matched_terms"], ["garlic"])
            self.assertEqual(response.json()[0]["link"], recipe["link"])
            self.assertEqual(client.get("/api/recipes/recipe-1").json()["link"], recipe["link"])
            self.assertEqual(client.post("/api/recommendations/by-ingredients", json={"ingredients": []}).status_code, 422)
            self.assertEqual(client.get("/api/recipes/missing").status_code, 404)

    def test_ingredient_ranking_matches_full_stable_sort(self):
        recipes = [
            {"recipe_id": "first", "ingredients": ["Garlic rice"], "ingredient_count": 1, "ner_tags": []},
            {"recipe_id": "second", "ingredients": ["garlic rice"], "ingredient_count": 1, "ner_tags": []},
            {"recipe_id": "third", "ingredients": ["rice", "GARLIC", "peanuts"], "ingredient_count": 3, "ner_tags": []},
            {"recipe_id": "fourth", "ingredients": ["rice"], "ingredient_count": 1, "ner_tags": ["Garlic"]},
            {"recipe_id": "fifth", "ingredients": ["bread"], "ingredient_count": 1, "ner_tags": ["rice"]},
        ]
        embeddings = np.array([[0.5], [0.5], [0.9], [0.8], [1.0]], dtype=np.float32)
        requests = [
            server.IngredientQueryRequest(ingredients=[" garlic ", "RICE"], top_k=2),
            server.IngredientQueryRequest(ingredients=["garlic", "rice"], exclude_ingredients=[" NUT "], top_k=5),
            server.IngredientQueryRequest(ingredients=["garlic", "rice"], max_ingredients=1, top_k=5),
            server.IngredientQueryRequest(ingredients=["bread"], top_k=5),
        ]
        with patch.object(server, "recipes", recipes, create=True), \
             patch.object(server, "embeddings", embeddings, create=True), \
             patch.object(server, "recipe_search_data", server._prepare_recipe_search_data(recipes), create=True), \
             patch.object(server, "model", create=True) as model:
            model.encode.return_value = np.array([[1.0]], dtype=np.float32)
            for request in requests:
                with self.subTest(request=request):
                    terms = {item.strip().lower() for item in request.ingredients if item.strip()}
                    excluded = {item.strip().lower() for item in request.exclude_ingredients if item.strip()}
                    scores = embeddings[:, 0]
                    candidates = [idx for idx, recipe in enumerate(recipes)
                                  if server._passes_filters(recipe, excluded, request.max_ingredients)]
                    candidates.sort(key=lambda idx: (len(server._matched_terms(recipes[idx], terms)),
                                                     float(scores[idx])), reverse=True)
                    expected = [server._format_hit(recipes[idx], float(scores[idx]), terms)
                                for idx in candidates[:request.top_k]]
                    self.assertEqual(server.recommend_by_ingredients(request), expected)


@unittest.skipUnless(os.getenv("LIVE_API_BASE_URL"), "Set LIVE_API_BASE_URL to run live tests")
class LiveServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = httpx.Client(base_url=os.environ["LIVE_API_BASE_URL"].rstrip("/") + "/", timeout=60)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_health(self):
        response = self.client.get("health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertGreater(response.json()["indexed_recipes"], 0)
        self.assertTrue(response.json()["model"])

    def test_recommendations_and_recipe_lookup(self):
        response = self.client.post(
            "recommendations/by-ingredients", json={"ingredients": ["garlic", "rice"], "top_k": 1}
        )
        self.assertEqual(response.status_code, 200)
        recipes = response.json()
        self.assertEqual(len(recipes), 1)
        self.assertIn("score", recipes[0])
        self.assertIn("matched_terms", recipes[0])
        self.assertNotIn("embedding_text", recipes[0])
        recipe = self.client.get(f"recipes/{recipes[0]['recipe_id']}")
        self.assertEqual(recipe.status_code, 200)
        self.assertEqual(recipe.json()["recipe_id"], recipes[0]["recipe_id"])

    def test_invalid_requests(self):
        self.assertEqual(self.client.post(
            "recommendations/by-ingredients", json={"ingredients": []}
        ).status_code, 422)
        self.assertEqual(self.client.get("recipes/nonexistent-recipe").status_code, 404)


if __name__ == "__main__":
    unittest.main()