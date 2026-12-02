import httpx
from davidkhala.cf import Client as CFClient

from davidkhala.llm.model.chat import ChoicesChat, ChoicesAware


def _unescape_model_slash(request: httpx.Request):
    """
    Known issue: https://github.com/cloudflare/cloudflare-python/issues/2718
    cloudflare SDK percent-encodes the `/` inside model names (`@cf/openai/gpt-oss-120b` -> `@cf%2Fopenai%2Fgpt-oss-120b`),
    which the Workers AI API cannot route (code 7000 "No route for that URI").
    """
    if '/ai/run/' in request.url.path:
        request.url = request.url.copy_with(raw_path=request.url.raw_path.replace(b'%2F', b'/'))


class Client(ChoicesChat, CFClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.client._client.event_hooks['request'].append(_unescape_model_slash)

    def chat(self, *user_prompt, account_id=None):
        if not account_id:
            account_id = self.account
        r: dict = self.client.ai.run(self.model,
                                     account_id=account_id,
                                     messages=self.messages_from(*user_prompt),
                                     extra_body={'n': self.n},
                                     )
        return self.on_response(ChoicesAware.model_validate(r))