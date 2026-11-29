from together import Together

from davidkhala.llm.model.chat import ChoicesChat


class Client(ChoicesChat):
    def __init__(self, TOGETHER_API_KEY:str):
        super().__init__()
        self.client = Together(
            api_key=TOGETHER_API_KEY
        )

    def chat(self, *user_prompt, **kwargs):
        r = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages_from(*user_prompt),
        )
        return self.on_response(r)
