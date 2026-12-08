"""Encode the most recent submitted BGR frame off the control thread."""
import logging
import threading

import cv2
import numpy as np
import torch


class Vision:
    def __init__(self, path):
        self.model = torch.jit.load(str(path), map_location="cpu").eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.pending = None
        self.latest = None
        self.error = None
        self.condition = threading.Condition()
        self.stopped = False
        self.thread = threading.Thread(target=self.run, daemon=True, name="empower-vision")
        self.thread.start()

    def submit(self, bgr, stamp):
        with self.condition:
            self.pending = (bgr, stamp)
            self.condition.notify()

    @torch.inference_mode()
    def run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                    if self.stopped:
                        return
                    bgr, stamp = self.pending
                    self.pending = None
                rgb = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255
                x = (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor([.229, .224, .225])[:, None, None]
                feature = self.model(x.unsqueeze(0))[0].numpy()
                if feature.shape != (384,) or not np.isfinite(feature).all():
                    raise ValueError("Expected finite 384-D DINOv2-small CLS features")
                self.latest = (stamp, feature)
        except Exception as exc:
            self.error = exc
            logging.exception("Empower vision stopped")

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        self.thread.join()
