import numpy as np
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


def path_batch(b=4, hw=(64, 96), k=10):
    base = batch(b, hw)
    base["path"] = torch.stack([torch.stack([torch.arange(2.0, 21.0, 2.0), torch.zeros(k)], 1)] * b)
    base["target_speed"] = torch.full((b,), 8.0)
    return base


def test_path_head_outputs_a_path_and_a_speed_without_a_speed_input():
    from avtrain.pathing import PATH_DISTANCES
    net = DrivingNet(pretrained=False, head="path", use_speed=False).eval()
    b = path_batch()
    out = net(b["image"], b["command"])
    assert out["path"].shape == (4, len(PATH_DISTANCES), 2) and out["speed"].shape == (4,)
    assert (out["speed"] >= 0).all() and "control" not in out


def test_path_model_ignores_the_speed_input_when_told_to():
    net = DrivingNet(pretrained=False, head="path", use_speed=False).eval()
    b = path_batch()
    with torch.no_grad():
        a = net(b["image"], b["command"], torch.zeros(4))["path"]
        c = net(b["image"], b["command"], torch.full((4,), 5.0))["path"]
    assert torch.equal(a, c)


def test_path_training_step_reduces_the_loss():
    from avtrain.model import path_loss
    torch.manual_seed(0)
    net = DrivingNet(pretrained=False, head="path", use_speed=False)
    b = path_batch()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    losses = []
    for _ in range(20):
        loss, parts = path_loss(net(b["image"], b["command"]), b, depth_weight=0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0] and set(parts) == {"path", "speed", "depth", "total"}


def test_route_input_changes_the_path_only_when_used():
    b = path_batch()
    torch.manual_seed(0)
    net = DrivingNet(pretrained=False, head="path", use_speed=False, use_route=True).eval()
    with torch.no_grad():
        near = net(b["image"], b["command"], route=torch.zeros(4))["path"]
        far = net(b["image"], b["command"], route=torch.full((4,), 3.0))["path"]
    assert not torch.allclose(near, far)
    plain = DrivingNet(pretrained=False, head="path", use_speed=False).eval()
    with torch.no_grad():
        assert torch.equal(plain(b["image"], b["command"], route=torch.zeros(4))["path"],
                           plain(b["image"], b["command"], route=torch.full((4,), 3.0))["path"])


def test_lateral_weight_scales_only_the_sideways_path_error():
    from avtrain.model import path_loss
    b = path_batch()
    off_x, off_y = {"path": b["path"] + torch.tensor([1.0, 0.0])}, {"path": b["path"] + torch.tensor([0.0, 1.0])}
    for out in (off_x, off_y):
        out.update(speed=b["target_speed"], depth=b["depth"])
    loss = lambda out, w: path_loss(out, b, depth_weight=0, lateral_weight=w)[0].item()
    assert loss(off_x, 1.0) == loss(off_y, 1.0) == 0.5   # default: x and y count the same (mean over both)
    assert loss(off_x, 4.0) == 0.5 and loss(off_y, 4.0) == 2.0


def test_spatial_model_tells_mirrored_feature_maps_apart_and_the_average_does_not():
    cmd = torch.zeros(1, dtype=torch.long)
    img = torch.zeros(1, 3, 168, 224)
    for hw, differs in ((None, False), ((168, 224), True)):
        torch.manual_seed(0)
        net = DrivingNet(pretrained=False, head="path", use_speed=False, spatial_hw=hw).eval()
        fmap = torch.rand(1, 512, 6, 7)
        out = []
        for f in (fmap, fmap.flip(3)):
            net.encoder.forward = lambda x, f=f: f
            out.append(net(img, cmd)["path"])
        assert (not torch.allclose(out[0], out[1], atol=1e-4)) == differs


def test_policy_loads_a_spatial_checkpoint(tmp_path):
    from avtrain.policy import Policy
    net = DrivingNet(pretrained=False, head="path", use_speed=False, spatial_hw=(168, 224)).eval()
    torch.save({"model": net.state_dict(), "epoch": 1,
                "config": {"target": "path", "use_speed": False, "spatial": True}}, tmp_path / "m.pt")
    policy = Policy(tmp_path / "m.pt", device="cpu")
    path, _ = policy.predict_path(np.zeros((900, 1200, 3), np.uint8), "left")
    assert path.shape == (10, 2) and policy.net.squeeze is not None
