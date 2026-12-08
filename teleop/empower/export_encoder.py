"""Export facebook/dinov2-small for a fixed 112x112 input in the collection environment."""
import argparse
from pathlib import Path

import torch
from transformers import Dinov2Model


class CLS(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.model = Dinov2Model.from_pretrained(source, attn_implementation="eager")

    def forward(self, image):
        return self.model(image, return_dict=False)[0][:, 0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = CLS(args.source).eval().requires_grad_(False)
    with torch.no_grad():
        image = torch.zeros(1, 3, 112, 112)
        traced = torch.jit.trace(model, image)
        torch.testing.assert_close(traced(image), model(image))
        traced.save(str(args.destination))
