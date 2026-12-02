import os
import unittest
from davidkhala.llm.cf import Client

class ModelTestCase(unittest.TestCase):
    def setUp(self):
        api_token = os.environ.get('CLOUDFLARE_API_TOKEN')
        self.client = Client(CLOUDFLARE_API_TOKEN=api_token)
    def test_chat(self):
        self.client.as_chat("@cf/openai/gpt-oss-120b")
        r = self.client.chat("reply pong")
        self.assertEqual(1, len(r))
        self.assertIn('pong', r[0])

    def test_n(self):
        self.client.as_chat("@cf/openai/gpt-oss-120b")
        self.client.n = 2
        r = self.client.chat("reply pong")
        self.assertEqual(2, len(r))



if __name__ == '__main__':
    unittest.main()
