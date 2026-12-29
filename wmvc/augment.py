"""Random visual changes used to train the repair of V.

These are generic changes, NOT the test changes of Tang et al. (2020):
  colour: a random 3 x 3 colour-mixing matrix and offset for the whole image (sometimes greyscale)
  rect:   1-3 rectangles of random size, position and colour (black in 30 % of cases)
"""
import torch

KINDS = ("both", "colour", "rect")


def augment(x: torch.Tensor, gen: torch.Generator, kinds: str = "both") -> torch.Tensor:
    """x: (B, 3, 64, 64) in [0, 1]. Changes are drawn independently for each image.

    kinds: 'both' (the repair), 'colour' or 'rect' (the leave-one-kind-out repairs).
    """
    assert kinds in KINDS, kinds
    b, dev = x.shape[0], x.device

    def rand(*shape):
        return torch.rand(*shape, generator=gen, device=dev)

    if kinds != "rect":
        use = (rand(b, 1, 1, 1) < 0.8).float()
        mix = torch.eye(3, device=dev) + 0.2 * torch.randn(b, 3, 3, generator=gen, device=dev)
        offset = (rand(b, 3, 1, 1) - 0.5) * 0.4
        coloured = (torch.einsum("bij,bjhw->bihw", mix, x) + offset).clamp(0, 1)
        grey = (rand(b, 1, 1, 1) < 0.15).float()
        coloured = grey * coloured.mean(1, keepdim=True).expand_as(coloured) + (1 - grey) * coloured
        x = use * coloured + (1 - use) * x

    if kinds != "colour":
        rows = torch.arange(64, device=dev).view(1, 64, 1)
        cols = torch.arange(64, device=dev).view(1, 1, 64)
        for k in range(3):
            use = (rand(b) < (0.7 if k == 0 else 0.35)).view(b, 1, 1)
            w = 2 + (rand(b) * 22).long()
            h = 4 + (rand(b) * 61).long()
            x0 = (rand(b) * (64 - w + 1).float()).long()
            y0 = (rand(b) * (64 - h + 1).float()).long()
            mask = ((rows >= y0.view(b, 1, 1)) & (rows < (y0 + h).view(b, 1, 1)) &
                    (cols >= x0.view(b, 1, 1)) & (cols < (x0 + w).view(b, 1, 1)) & use)
            colour = rand(b, 3, 1, 1) * (rand(b, 1, 1, 1) > 0.3).float()
            x = torch.where(mask.unsqueeze(1), colour.expand_as(x), x)
    return x
