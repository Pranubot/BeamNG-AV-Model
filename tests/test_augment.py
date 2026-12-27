import torch

from avtrain.augment import vary


def test_varied_pictures_stay_pictures_and_mark_what_is_hidden():
    torch.manual_seed(0)
    img = torch.rand(3, 168, 224)
    before, seen_hidden = img.clone(), 0
    for _ in range(60):
        out, hidden = vary(img)
        assert out.shape == img.shape and 0 <= out.min() and out.max() <= 1 and torch.isfinite(out).all()
        assert not torch.equal(out, img)
        assert hidden.float().mean() < 0.25  # most of the view is always left
        seen_hidden += bool(hidden.any())
    assert 15 < seen_hidden < 45
    assert torch.equal(img, before)  # the frame cache must not change
