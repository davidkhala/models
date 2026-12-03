import ai

from davidkhala.llm.model.chat import ChatAware
from davidkhala.llm.model.embed import EmbeddingAware
from davidkhala.llm.model.prompt.param import Prompt, Image, File
from davidkhala.llm.vercel import PROBE_MODEL, get_provider, file_part


class Client(ChatAware, EmbeddingAware):
    """
    Use it as an async context manager, or `await close()` explicitly, to release the connection pool.
    """

    def __init__(self, api_key: str):
        super().__init__()
        self.provider = get_provider(api_key)

    async def __aenter__(self):
        assert await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    def _model(self, model: str | None = None) -> ai.Model:
        return ai.Model(id=model or self.model, provider=self.provider)

    async def connect(self) -> bool:
        try:
            await ai.probe(self._model(getattr(self, 'model', None) or PROBE_MODEL))
            return True
        except ai.ProviderAuthenticationError:
            return False

    async def close(self):
        await self.provider.aclose()

    async def list_models(self) -> list[str]:
        return await self.provider.list_models()

    def as_chat(self, model: str, sys_prompt: str | None = None):
        self.model = model
        if sys_prompt is not None:
            self.messages = [ai.system_message(sys_prompt)]

    async def chat(self, *user_prompt: Prompt, **kwargs) -> str:
        """
        :param kwargs: forwarded to `ai.generate`, e.g. `params=ai.InferenceRequestParams(...)`
        """
        output: ai.messages.Message = await ai.generate(self._model(), self.messages_from(*user_prompt), **kwargs)
        self.messages.append(output)
        return output.text

    def messages_from(self, *user_prompt: Prompt) -> list[ai.messages.Message]:
        content = []
        for _ in user_prompt:
            match _:
                case str():
                    content.append(_)
                case Image() | File():
                    content.append(file_part(_))
        self.messages.append(ai.user_message(*content))
        return self.messages

    async def encode(self, *_input: str) -> list[list[float]]:
        return (await ai.ops.embed(self._model(), list(_input))).value
