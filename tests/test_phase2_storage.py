import os
import tempfile
import unittest
import phase2_storage


class SnapshotStorageTests(unittest.TestCase):
    def test_snapshot_round_trip_preserves_product_ids_and_stock(self):
        with tempfile.TemporaryDirectory() as folder:
            original = phase2_storage.DB_PATH
            try:
                phase2_storage.DB_PATH = os.path.join(folder, "marketplace.db")
                records = [{"id": 101, "title": "Test item", "stock": 4}]
                sid = phase2_storage.save_catalogue_snapshot("V1", [4, 8, 12], [101, 102, 103], records)
                rows = phase2_storage.get_catalogue_snapshots()
                loaded = phase2_storage.load_catalogue_snapshot(sid)
                self.assertEqual(rows[0]["label"], "V1")
                self.assertEqual(loaded["product_ids"], [101, 102, 103])
                self.assertEqual(loaded["stock_values"], [4, 8, 12])
                self.assertEqual(loaded["catalogue"], records)
            finally:
                phase2_storage.DB_PATH = original


if __name__ == "__main__":
    unittest.main()
