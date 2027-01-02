"""The chat must stay the one that llama.cpp answered."""
from hashlib import sha256
from pathlib import Path
import unittest

CHAT = Path(__file__).resolve().parents[1] / "runtime/intel/prompts/chat-ids.txt"


class ChatPromptTest(unittest.TestCase):
    def test_token_ids_are_the_compared_ones(self):
        self.assertEqual(sha256(CHAT.read_bytes()).hexdigest(),
                         "1f096d51fb3b124654256cdf8f19bd0e98df3120c6be3a8a92e5bbe39b074afe")


if __name__ == "__main__":
    unittest.main()
