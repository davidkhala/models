import os
import unittest
from pathlib import Path

from davidkhala.llm.model.prompt.param import File
from davidkhala.llm.vercel.aio import Client


class VercelTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        api_key = (
            os.environ.get("AI_GATEWAY_API_KEY")
        )
        self.client = Client(api_key)

    async def asyncTearDown(self):
        await self.client.close()

    async def test_connect(self):
        self.assertTrue(await self.client.connect())

    async def test_models(self):
        self.assertIn("openai/gpt-5", await self.client.list_models())

    async def test_chat(self):
        self.client.as_chat(
            "openai/gpt-5-mini", sys_prompt="You are a shiny girl today"
        )
        print(await self.client.chat("Hello!"))
        print(await self.client.chat("What did I just say?"))

    async def test_local_pdf(self):
        self.client.as_chat("openai/gpt-5-mini")
        print(
            await self.client.chat(
                "Summerize this pdf",
                File(path=Path(__file__).parent / "fixtures" / "bitcoin.pdf"),
            )
        )

    async def test_embed(self):
        self.client.as_embeddings("alibaba/qwen3-embedding-0.6b")
        r = await self.client.encode("apple", "banana")
        self.assertEqual(2, len(r))


if __name__ == "__main__":
    unittest.main()
