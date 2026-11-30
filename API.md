# Ingredient Recommendation API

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

A successful request returns `200 OK` and a JSON array. Each item contains the recipe fields `recipe_id`, `title`, `ingredients`, `ingredient_count`, `ner_tags`, `directions`, `step_count`, `source`, and `link`, followed by:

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
