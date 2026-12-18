import csv
import tempfile
import unittest
from pathlib import Path

from build_recipe_store import image_link, make_recipe_id, reservoir_sample_recipes


class RecipeDatasetTests(unittest.TestCase):
    def test_dataset_schema_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipes_dataset.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["", "Title", "Ingredients", "Instructions", "Image_Name", "Cleaned_Ingredients"])
                writer.writerow(["0", "Garlic rice", "['rice', 'garlic']", "Cook rice.\nAdd garlic.", "garlic-rice", "['rice', 'garlic']"])
                writer.writerow(["1", "Incomplete", "['rice']", "Cook rice.", "", "['rice']"])
                writer.writerow(["2", "Garlic rice", "['rice', 'garlic']", "Cook rice.", "other-image", "['rice', 'garlic']"])
                writer.writerow(["3", "", "[]", "", "", "[]"])
            recipes = reservoir_sample_recipes(str(path), sample_size=None, chunksize=2)

        self.assertEqual(len(recipes), 4)
        self.assertEqual(len({recipe["recipe_id"] for recipe in recipes}), 4)
        recipe = recipes[0]
        self.assertEqual(recipe["title"], "Garlic rice")
        self.assertEqual(recipe["ingredients"], ["rice", "garlic"])
        self.assertEqual(recipe["directions"], ["Cook rice.", "Add garlic."])
        self.assertEqual(recipe["ner_tags"], ["garlic", "rice"])
        self.assertEqual(recipe["image_name"], "garlic-rice")
        self.assertEqual(
            recipe["link"],
            "https://firebasestorage.googleapis.com/v0/b/nomnomicon-6fb2f.firebasestorage.app/o/explore%2Fgarlic-rice.jpg?alt=media",
        )
        self.assertEqual(recipe["recipe_id"], make_recipe_id("Garlic rice", ["rice", "garlic"], ""))
        self.assertEqual(recipe["source"], "")
        self.assertEqual(recipes[1]["ingredients"], ["rice"])
        self.assertEqual(recipes[3]["title"], "")
        self.assertEqual(recipes[3]["directions"], [])

    def test_image_link_encodes_names_and_handles_missing(self):
        self.assertEqual(image_link(" "), "")
        self.assertTrue(image_link("folder/a & b").endswith("explore%2Ffolder%2Fa%20%26%20b.jpg?alt=media"))


if __name__ == "__main__":
    unittest.main()