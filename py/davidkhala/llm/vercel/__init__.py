import mimetypes

import ai
from ai.providers import GatewayProvider

from davidkhala.llm.model.prompt.param import Image, File

PROBE_MODEL = 'openai/gpt-5'
"""fallback model for connectivity probing when no model is selected"""


def get_provider(api_key: str) -> GatewayProvider:
    """
    AI Gateway provider of `AI SDK for Python` (https://ai-python.dev).
    The SDK is async-only, see `davidkhala.llm.vercel.aio` for the client.
    """
    return ai.get_provider('gateway', api_key=api_key)


def file_part(prompt: Image | File) -> ai.messages.FilePart:
    if prompt.path:
        return ai.file_part(
            prompt.path.read_bytes(),
            media_type=mimetypes.guess_type(prompt.path)[0],
            filename=prompt.path.name,
        )
    return ai.file_part(prompt.url)
