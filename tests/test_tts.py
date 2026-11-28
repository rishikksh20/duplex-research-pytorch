import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core.config import TTSConfig
from core.tts.pocket import PocketTTS
from script.prepare_pocket import preset_only_config


def test_preset_checkpoint_is_selected_explicitly_and_disables_fallback():
    config = {"weights_path": "gated", "weights_path_without_voice_cloning": "public"}
    selected = preset_only_config(config)
    assert selected["weights_path"] == "public"
    assert selected["weights_path_without_voice_cloning"] is None
    assert config["weights_path"] == "gated"
    with pytest.raises(ValueError, match="does not declare"):
        preset_only_config({})


def test_pocket_rejects_upstream_checkpoint_substitution(monkeypatch):
    class Model:
        has_voice_cloning = False

        def eval(self):
            return self

        def requires_grad_(self, value):
            return self

    package = SimpleNamespace(TTSModel=SimpleNamespace(load_model=lambda **kwargs: Model()))
    monkeypatch.setitem(sys.modules, "pocket_tts", package)
    with pytest.raises(RuntimeError, match="automatic fallback"):
        PocketTTS(TTSConfig())._load()


async def test_pocket_caches_can_be_mutated_by_backend_thread():
    torch = pytest.importorskip("torch")

    class ThreadedModel:
        def generate_audio_stream(self, voice, phrase):
            cache = torch.zeros(4)
            errors = []

            def generate():
                try:
                    with torch.no_grad():
                        cache.add_(1)
                        voice["state"].add_(1)
                except Exception as exc:
                    errors.append(exc)

            thread = threading.Thread(target=generate)
            thread.start()
            thread.join(timeout=2)
            assert not thread.is_alive()
            if errors:
                raise errors[0]
            yield cache

    adapter = PocketTTS(TTSConfig())
    adapter.model = ThreadedModel()
    adapter.voice = {"state": torch.zeros(1)}
    try:
        for gen_id in (1, 2):
            chunks = [chunk async for chunk in adapter.stream("Hello.", gen_id)]
            np.testing.assert_array_equal(chunks[0], np.ones(4))
        assert adapter.voice["state"].item() == 0
    finally:
        await adapter.close()


async def test_pocket_cancel_drains_old_backend_before_reusing_the_model():
    torch = pytest.importorskip("torch")

    class NonThreadSafeModel:
        busy = False
        completed = 0

        def generate_audio_stream(self, voice, phrase):
            assert not self.busy, "Previous backend generation is still running"
            self.busy = True
            for _ in range(4):
                time.sleep(0.01)
                yield torch.zeros(480)
            self.busy = False
            self.completed += 1

    adapter = PocketTTS(TTSConfig())
    model = adapter.model = NonThreadSafeModel()
    adapter.voice = {}
    try:
        first = []
        async for pcm in adapter.stream("Old answer.", 1):
            first.append(pcm)
            await adapter.cancel(1)
        assert len(first) == 1 and model.completed == 1 and not model.busy
        second = [pcm async for pcm in adapter.stream("Corrected answer.", 2)]
        assert len(second) == 4 and model.completed == 2
    finally:
        await adapter.close()
