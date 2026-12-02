from abc import ABC

from davidkhala.utils.http_request import Request
from davidkhala.utils.typed import IDDict

from davidkhala.llm.model.chat import ChatAware, Prompt, ChoicesAware, ChoicesChat
from davidkhala.llm.model.embed import EmbeddingAware
from davidkhala.llm.model.garden import GardenAlike


class API(Request):
    def __init__(self, api_key: str, base_url: str):
        super().__init__({
            "bearer": api_key
        })
        self.base_url = base_url + '/v1'


class ChatAPI(API, ChatAware, ABC):
    def chat_create(self, *user_prompt, **kwargs) -> dict:
        json = {
            "messages": self.messages_from(*user_prompt),
            **kwargs,
        }

        return self.request(f"{self.base_url}/chat/completions", "POST", json=json)


class ChoicesChatAPI(ChatAPI, ChoicesChat):

    def chat(self, *user_prompt: Prompt, **kwargs):
        response = self.chat_create(*user_prompt, **kwargs)
        r_object = ChoicesAware.model_validate(response)

        return {
            "data": self.on_response(r_object),
            'annotations': [choice.message.annotations for choice in r_object.choices if choice.message.annotations],
        }


class EmbeddingAPI(API, EmbeddingAware):
    def encode(self, *_input: str) -> list[list[float]]:
        response = self.request(f"{self.base_url}/embeddings", "POST", json={
            'input': _input,
            'model': self.model
        })
        return [_['embedding'] for _ in response['data']]


class GardenAPI(API, GardenAlike, ABC):
    def list_models(self) -> list[IDDict]:
        response = self.request(f"{self.base_url}/models", "GET")
        return response['data']
