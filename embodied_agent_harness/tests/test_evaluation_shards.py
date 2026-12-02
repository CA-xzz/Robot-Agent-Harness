import unittest

from embodied_agent_harness.evaluation.evaluate import evaluation_seeds


class EvaluationShardTests(unittest.TestCase):
    def test_shards_cover_declared_range_exactly_once(self):
        seeds = evaluation_seeds(1000, 10)
        shards = [evaluation_seeds(1000, 10, seeds[index::3]) for index in range(3)]
        self.assertEqual(sorted(seed for shard in shards for seed in shard), seeds)

    def test_duplicate_or_out_of_range_seeds_are_rejected(self):
        for seeds in ([], [1000, 1000], [999], [1010]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                evaluation_seeds(1000, 10, seeds)

    def test_subset_does_not_renumber_seed_order(self):
        self.assertEqual(evaluation_seeds(1000, 10, [1009, 1002]), [1002, 1009])


if __name__ == "__main__":
    unittest.main()
