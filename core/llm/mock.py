import asyncio

from core.interfaces import Capabilities


class MockLLM:
    capabilities = Capabilities(incremental_text=True, cancel=True)

    def __init__(
        self,
        response: str = "Four. Is there anything else you would like to know?",
        delay_s: float = 0.01,
    ):
        self.response = response
        self.delay_s = delay_s
        self.cancelled: set[int] = set()

    async def start(self):
        pass

    async def stream(self, messages, gen_id, max_tokens):
        for word in self.response.split()[:max_tokens]:
            await asyncio.sleep(self.delay_s)
            if gen_id in self.cancelled:
                break
            yield word + " "

    async def cancel(self, gen_id):
        self.cancelled.add(gen_id)
        if len(self.cancelled) > 128:
            self.cancelled.remove(min(self.cancelled))

    async def close(self):
        pass
