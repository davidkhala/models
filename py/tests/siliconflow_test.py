import os
import unittest
from unittest import skipIf

from davidkhala.llm.openai.siliconflow import Global, Client


class FIMTestCase(unittest.TestCase):
    """
    FIM (Fill In the Middle)
    https://docs.siliconflow.com/cn/userguide/guides/fim#3-支持模型列表
    - deepseek-ai/DeepSeek-V3
    - deepseek-ai/DeepSeek-R1
    """
    _: Client

    @skipIf(os.environ.get('CI'), "paid model")
    def test_FIM(self):
        self._.as_chat('deepseek-ai/DeepSeek-V3')

        r = self._.chat('answer with one word', prefix="Apple weights", suffix="than cherry")
        print(r)  # performance is very bad


class GlobalTest(FIMTestCase):
    def setUp(self):
        api_key = os.environ.get('API_KEY')
        self._ = Global(api_key)


if __name__ == '__main__':
    unittest.main()
