"""Run on CPU without XR, DDS, or robot hardware."""
import argparse
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .runtime import JOINTS, Session


def wait_for(predicate, timeout=20):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= end:
            raise TimeoutError("Empower background worker did not produce the expected result")
        time.sleep(.01)


def run(model):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "training"
        sess = Session(model, folder, 2, True, 1.)
        q = np.zeros(JOINTS)
        human = np.full(JOINTS, .02)
        picture = np.full((224, 224, 3), 100, dtype=np.uint8)

        def step():
            frame = SimpleNamespace(bgr=picture, received_monotonic_ns=time.monotonic_ns())
            return sess.step(frame, q, q, human, -np.ones(JOINTS), np.ones(JOINTS))

        try:
            step()
            wait_for(lambda: sess.vision.latest is not None)
            for ep in range(5):
                sess.begin()
                deadline = time.monotonic() + 12
                while len(sess.rows) < 7 and time.monotonic() < deadline:
                    np.testing.assert_array_equal(step(), human)
                    time.sleep(.015)
                assert len(sess.rows) >= 7, "camera did not supply consecutive fresh observations"
                sess.finish(int(ep % 2 == 0))
            wait_for(lambda: sess.trainer.snapshot is not None and sess.trainer.snapshot[0] >= 5)
            deadline = time.monotonic() + 12
            while len(sess.rows) < 5 and time.monotonic() < deadline:
                result = step()
                assert np.max(np.abs(result - human)) <= .038
                time.sleep(.03)
            sess.override = True
            np.testing.assert_array_equal(step(), human)
            time.sleep(.02)
            step()
            assert sess.rows[-1][-1].item() == 1
            sess.finish(1)
            wait_for(lambda: len(sess.trainer.replay.online) > 0)
        finally:
            sess.close()
        assert sess.trainer.error is None
        files = sorted(folder.glob("episode-*.npz"))
        assert len(files) == 6
        with np.load(files[0]) as data:
            assert data["field4"][-1].item() == data["field6"][-1].item() == 1
        assert torch.load(folder / "policies.pt", map_location="cpu")["updates"] > 0
        print("PASS: frozen DINOv2, warm-up, two SAC updates, replay mixing, veto, labels and checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    run(parser.parse_args().model)
