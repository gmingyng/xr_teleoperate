"""Nonblocking G1 recording prompts, shared by capture entry points."""
from queue import SimpleQueue
import threading

import logging_mp

logger_mp = logging_mp.getLogger(__name__)


class RecordingVoice:
    def __init__(self):
        self.voice_queue = SimpleQueue()
        self.thread = threading.Thread(target=self._play_prompts, name="recording-voice", daemon=True)
        self.thread.start()

    def writer_hooks(self, *, include_saving):
        hooks = dict(on_episode_started=self.started, on_episode_saved=self.saved)
        if include_saving:
            hooks["on_episode_saving"] = self.begin_saving
        return hooks

    def started(self):
        self.voice_queue.put("开始录制")

    def begin_saving(self):
        self.voice_queue.put("开始保存")

    def saved(self):
        self.voice_queue.put("已保存")

    def saving(self):
        self.voice_queue.put("正在保存")

    def close(self):
        self.voice_queue.put(None)
        self.thread.join(timeout=5.0)

    def _play_prompts(self):
        client = None
        while True:
            message = self.voice_queue.get()
            if message is None:
                return
            try:
                if client is None:
                    from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
                    client = AudioClient()
                    client.SetTimeout(2.0)
                    client.Init()
                    code = client.SetVolume(60)
                    if code != 0:
                        raise RuntimeError(f"SetVolume returned {code}")
                code = client.TtsMaker(message, 0)
                if code != 0:
                    raise RuntimeError(f"TtsMaker returned {code}")
            except Exception as exc:
                logger_mp.warning(f"Recording voice prompt failed: {exc}")
                client = None
