import hashlib
import json
import unittest

from research.policy_data import DATA, read_cases, rule_controller, score


class PolicyBenchmarkTests(unittest.TestCase):
    def test_frozen_dataset_hashes(self):
        manifest = json.loads((DATA / "manifest.json").read_text())
        for split, spec in manifest["splits"].items():
            actual = hashlib.sha256((DATA / f"{split}.cases.jsonl").read_bytes()).hexdigest()
            self.assertEqual(spec["sha256"], actual)

    def test_no_identical_prompts_across_splits(self):
        seen = set()
        for split in ["train", "valid", "distill", "test"]:
            prompts = {json.dumps(case["messages"], sort_keys=True) for case in read_cases(split)}
            self.assertFalse(seen & prompts, split)
            seen |= prompts

    def test_rule_baseline_sees_only_public_state_and_solves_generated_cases(self):
        for case in read_cases("train") + read_cases("test") + read_cases("citation_permutation"):
            output = json.dumps(rule_controller(case["state"]))
            self.assertTrue(score(output, case["target"])["correct"], case["id"])

    def test_strict_scoring_does_not_reward_target_words_in_incorrect_output(self):
        target = {"action": "search", "input": "Tern voltage"}
        self.assertFalse(score('Tern voltage', target)["correct"])
        self.assertFalse(score('{"action":"answer","input":"Tern voltage"}', target)["correct"])
        self.assertFalse(score('{"action":"search","input":"Tern voltage","extra":1}', target)["valid_json"])
        self.assertTrue(score('{"action":"search","input":"  TERN voltage  "}', target)["correct"])


if __name__ == "__main__":
    unittest.main()
