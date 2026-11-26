import torch

from avtrain.model import DrivingNet, driving_loss


def batch(b=4, hw=(168, 224)):
    return {"image": torch.rand(b, 3, *hw), "command": torch.tensor([0, 1, 2, 3])[:b],
            "speed": torch.full((b,), 0.8), "target": torch.zeros(b, 2),
            "depth": torch.full((b, hw[0] // 4, hw[1] // 4), 0.1), "depth_mask": torch.ones(b, hw[0] // 4, hw[1] // 4, dtype=torch.bool)}


def test_outputs_have_control_and_quarter_resolution_depth():
    net = DrivingNet(pretrained=False).eval()
    b = batch()
    out = net(b["image"], b["command"], b["speed"])
    assert out["control"].shape == (4, 2) and out["depth"].shape == (4, 42, 56)
    assert (out["depth"] >= 0).all()  # inverse depth is non-negative


def test_each_command_uses_its_own_branch():
    net = DrivingNet(pretrained=False).eval()
    img, speed = torch.rand(1, 3, 168, 224).repeat(4, 1, 1, 1), torch.full((4,), 0.8)
    with torch.no_grad():
        ctl = net(img, torch.tensor([0, 1, 2, 3]), speed)["control"]
    assert len({tuple(c.tolist()) for c in ctl.round(decimals=6)}) == 4  # same image, four different heads


def test_depth_weight_zero_gives_no_depth_gradient():
    torch.manual_seed(0)
    net = DrivingNet(pretrained=False)
    b = batch(2)
    loss, parts = driving_loss(net(b["image"], b["command"], b["speed"]), b, depth_weight=0.0)
    loss.backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in net.depth_head.parameters())
    assert set(parts) == {"steer", "accel", "depth", "total"}


def test_training_step_reduces_the_loss_on_a_fixed_batch():
    torch.manual_seed(0)
    net = DrivingNet(pretrained=False)
    b = batch(4, (64, 96))
    b["target"] = torch.tensor([[0.1, 0.3], [-0.2, 0.2], [0.3, 0.0], [0.0, 0.4]])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    losses = []
    for _ in range(15):
        loss, _ = driving_loss(net(b["image"], b["command"], b["speed"]), b, depth_weight=0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
