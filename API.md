# Ingredient Recommendation API

When deployed through Firebase Hosting, prefix the paths in this document with
`/api` (for example, `POST /api/recommendations/by-ingredients`). Direct
requests to the FastAPI server continue to support the original paths as well.
`GET /api/health` reports the number of indexed recipes and the model name.

The recipe index is built from `~/Downloads/archive/recipes_dataset.csv` by
running `python build_recipe_store.py`. Set `INPUT_CSV` to use a different
location, `LOCAL_STORE_DIR` to change the output directory, or `SAMPLE_SIZE`
to limit the index to a sample. By default, every CSV row is indexed, including
duplicates and incomplete records; missing fields remain empty. Rebuild and redeploy the Cloud Run
image after changing the index. The dataset contains image names but no source
URLs, so `source` is empty and `link` is a Firebase Storage image URL derived
from `image_name` with a `.jpg` suffix. If the image name is empty, `link` is also empty. Constructed
URLs are not checked for object existence or public access.
The link-sorting script requires a separate CSV with a `link` column; it cannot
determine link availability from this dataset.

To run the live integration tests against Firebase Hosting, install `httpx`
in the Python environment and run from this directory:

```bash
LIVE_API_BASE_URL=https://nomnomicon-6fb2f.web.app/api python -m unittest -v test_server.LiveServerTests
```

The live tests are skipped unless `LIVE_API_BASE_URL` is set. They make real
requests and may incur Cloud Run charges.

## `POST /recommendations/by-ingredients`

Returns up to `top_k` recipe recommendations as a JSON array. Each array item is a recipe object with its recipe data plus a similarity `score` and the input `matched_terms`. The response is an array directly, not an object containing a `results` property. The internal `embedding_text` field is omitted.

### Request

Send `Content-Type: application/json` with a JSON object:

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `ingredients` | string array | Yes | None | Ingredients to search for. Must contain at least one entry; blank entries are ignored. |
| `exclude_ingredients` | string array | No | `[]` | Excludes recipes whose ingredient text or NER tags contain any supplied term. Matching is case-insensitive substring matching. |
| `max_ingredients` | integer or `null` | No | `null` | Excludes recipes with more ingredients than this value. Allowed range: 1-100. |
| `top_k` | integer | No | `10` | Maximum number of recipes returned. Allowed range: 1-50. |

Example:

```json
{
  "ingredients": ["chicken", "rice", "broccoli"],
  "exclude_ingredients": ["peanuts"],
  "max_ingredients": 12,
  "top_k": 10
}
```

Example `curl` request (replace the base URL with the API host reachable by your client):

```bash
curl -X POST "https://api.example.com/recommendations/by-ingredients" \
  -H "Content-Type: application/json" \
  -d '{"ingredients":["chicken","rice","broccoli"],"exclude_ingredients":["peanuts"],"max_ingredients":12,"top_k":10}'
```

### Response

A successful request returns `200 OK` and a JSON array. Each item contains the recipe fields `recipe_id`, `title`, `ingredients`, `ingredient_count`, `ner_tags`, `directions`, `step_count`, `source`, `link`, and `image_name`, followed by:

| Field | Type | Description |
| --- | --- | --- |
| `score` | number | Cosine similarity between the query embedding and the recipe embedding, rounded to four decimal places. |
| `matched_terms` | string array | Input ingredient terms found by substring matching against the recipe's ingredient text or NER tags. |

Recommendations are ordered first by the number of matched terms (most first), then by embedding similarity (highest first). This means a recipe can still be recommended when it does not contain every requested ingredient.

See [sample_recommendations.json](sample_recommendations.json) for a complete example response item.

### Errors

- `400 Bad Request`: The request contains no non-blank ingredient after trimming (for example, `"ingredients": [" "]`).
- `422 Unprocessable Entity`: The JSON body is invalid, `ingredients` is missing or empty, a field has the wrong type, or a numeric value is outside its allowed range.

### Safety note

`exclude_ingredients` uses simple substring matching and is not an allergy-safety guarantee. The source dataset does not provide verified nutrition or allergen data; clients should not present recommendations as nutrition- or allergy-validated.
