import asyncio

import numpy as np

from core.interfaces import Capabilities


class MockTTS:
    """Audible tone chunks for timing tests; does not synthesize speech."""

    capabilities = Capabilities(cancel=True)
    sample_rate = 24000

    def __init__(self):
        self.cancelled: set[int] = set()

    async def start(self):
        pass

    async def stream(self, phrase, gen_id):
        samples = max(480, round(len(phrase.split()) / 3 * self.sample_rate))
        for start in range(0, samples, 480):
            await asyncio.sleep(0)
            if gen_id in self.cancelled:
                break
            t = np.arange(start, min(start + 480, samples)) / self.sample_rate
            yield (0.06 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)

    async def cancel(self, gen_id):
        self.cancelled.add(gen_id)
        if len(self.cancelled) > 128:
            self.cancelled.remove(min(self.cancelled))

    async def close(self):
        pass
