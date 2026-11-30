from openai import OpenAI
from openai.types.chat import ChatCompletion

from davidkhala.llm.openai.classic import Client as ClassicClient


class Client(ClassicClient):
    def chat(self, *user_prompt, prefix=None, suffix=None, **kwargs):
        response: ChatCompletion = self.chat_create(*user_prompt,
                                                    extra_body={
                                                        'prefix': prefix or None,
                                                        'suffix': suffix or None,
                                                    }, **kwargs)
        return self.on_response(response)


class Global(Client):
    def __init__(self, api_key):
        super().__init__(OpenAI(
            api_key=api_key,
            base_url="https://api.siliconflow.com/v1",
        ))


class CN(Client):
    def __init__(self, api_key):
        super().__init__(OpenAI(
            api_key=api_key,
            base_url="https://api.siliconflow.cn/v1",
        ))
