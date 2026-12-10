"""A multi-hour CPU run must survive a machine restart, and ImageNet weights
must load from a local file when torchvision's server cannot be reached.

Both were added on 18 Nov 2026 for the run on the real FracAtlas release in an
environment that restarted twice that day and blocks download.pytorch.org.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import models

from src.config import Config
from src.models import build_model


def _data(tmp_path, n=64):
    rng = np.random.default_rng(20)
    rows = []
    for i in range(n):
        y = i % 2
        a = (rng.random((40, 40)) * 120 + 60 * y).astype(np.uint8)
        Image.fromarray(a).save(tmp_path / f"{i}.png")
        rows.append({"filepath": f"{i}.png", "label": y, "patient_id": i})
    return pd.DataFrame(rows)


def _cfg(tmp_path, staged=True):
    cfg = Config()
    cfg.data.image_size = 32
    cfg.model.architecture = "smallcnn"; cfg.model.pretrained = staged
    cfg.train.epochs = 6; cfg.train.head_only_epochs = 2 if staged else 0
    cfg.train.early_stopping_patience = 50
    cfg.train.batch_size = 8; cfg.train.num_workers = 0
    return cfg


@pytest.mark.parametrize("cut", [1, 2, 4])
def test_interrupted_and_resumed_run_equals_an_uninterrupted_run(tmp_path, cut):
    """Cut inside the head-only stage (1), at the unfreeze boundary (2) and
    during fine-tuning (4): same history, same predictions, to the last bit."""
    from src.train import train
    man = _data(tmp_path)
    full = train(_cfg(tmp_path), man, tmp_path, tmp_path / "full")
    part = train(_cfg(tmp_path), man, tmp_path, tmp_path / "cut", stop_after_epochs=cut)
    assert part.get("paused") is True
    assert not (tmp_path / "cut" / "metrics" / "smallcnn_training.json").exists()
    res = train(_cfg(tmp_path), man, tmp_path, tmp_path / "cut", resume=True)
    a, b = full["summary"], res["summary"]
    assert [h["val_auc"] for h in a["history"]] == [h["val_auc"] for h in b["history"]]
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]
    pa = pd.read_csv(tmp_path / "full" / "predictions" / "smallcnn.csv")
    pb = pd.read_csv(tmp_path / "cut" / "predictions" / "smallcnn.csv")
    assert np.array_equal(pa.y_prob.to_numpy(), pb.y_prob.to_numpy())
    assert b["resumed_at_epochs"] == [cut] and a["resumed_at_epochs"] == []


def test_resume_after_early_stopping_does_not_train_further(tmp_path):
    from src.train import train
    man = _data(tmp_path)
    cfg = _cfg(tmp_path, staged=False); cfg.train.early_stopping_patience = 1
    first = train(cfg, man, tmp_path, tmp_path / "o")
    n = first["summary"]["epochs_run"]
    assert n < cfg.train.epochs, "premise: the run stopped early"
    again = train(cfg, man, tmp_path, tmp_path / "o", resume=True)
    assert again["summary"]["epochs_run"] == n


def test_resume_refuses_a_checkpoint_of_another_run(tmp_path):
    from src.train import train
    man = _data(tmp_path)
    train(_cfg(tmp_path), man, tmp_path, tmp_path / "o", stop_after_epochs=1)
    with pytest.raises(RuntimeError, match="another run"):
        train(_cfg(tmp_path), man, tmp_path, tmp_path / "o", resume=True, train_seed=7)


def test_local_imagenet_weights_are_loaded_completely(tmp_path):
    ref = models.resnet50(weights=None)
    sd = {k: v for k, v in ref.state_dict().items() if not k.endswith("num_batches_tracked")}
    torch.save(sd, tmp_path / "w.pth")
    net = build_model("resnet50", pretrained=True, weights_path=str(tmp_path / "w.pth"))
    assert torch.equal(net.conv1.weight, ref.conv1.weight)
    assert torch.equal(net.layer4[2].bn3.running_var, ref.layer4[2].bn3.running_var)
    fresh = build_model("resnet50", pretrained=False)
    assert not torch.equal(fresh.conv1.weight, ref.conv1.weight)


def test_a_weights_file_that_does_not_fit_is_refused(tmp_path):
    sd = models.resnet50(weights=None).state_dict()
    sd.pop("layer4.2.conv3.weight")                      # one tensor short
    torch.save(sd, tmp_path / "short.pth")
    with pytest.raises(ValueError, match="does not fit"):
        build_model("resnet50", pretrained=True, weights_path=str(tmp_path / "short.pth"))
    torch.save(models.efficientnet_b0(weights=None).state_dict(), tmp_path / "eff.pth")
    with pytest.raises(ValueError, match="does not fit"):
        build_model("resnet50", pretrained=True, weights_path=str(tmp_path / "eff.pth"))


def test_training_record_names_the_weights_and_their_hash(tmp_path):
    from src.train import train
    import hashlib
    ref = models.efficientnet_b0(weights=None)
    torch.save(ref.state_dict(), tmp_path / "eff.pth")
    cfg = _cfg(tmp_path, staged=False)
    cfg.model.architecture = "efficientnet_b0"; cfg.model.pretrained = True
    cfg.model.weights_path = str(tmp_path / "eff.pth"); cfg.train.epochs = 1
    res = train(cfg, _data(tmp_path, 32), tmp_path, tmp_path / "o")
    w = res["summary"]["pretrained_weights"]
    assert w["source"] == str(tmp_path / "eff.pth")
    assert w["sha256"] == hashlib.sha256((tmp_path / "eff.pth").read_bytes()).hexdigest()


# ---- 19 Nov 2026: a run of several days on a laptop must survive a hard stop ----
def test_a_checkpoint_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    """A stop while the file is being written must leave the previous file
    readable: the new bytes go to another name first."""
    from src import train as T
    target = tmp_path / "m_last.pt"
    T.save_atomic({"epoch": 1}, target)
    assert torch.load(target, weights_only=False) == {"epoch": 1}

    def stop_half_way(obj, fh):
        fh.write(b"half a file")
        raise KeyboardInterrupt
    monkeypatch.setattr(T.torch, "save", stop_half_way)
    with pytest.raises(KeyboardInterrupt):
        T.save_atomic({"epoch": 2}, target)
    monkeypatch.undo()
    assert torch.load(target, weights_only=False) == {"epoch": 1}     # the old state survived


def test_checkpoint_write_waits_when_another_program_holds_the_file(tmp_path, monkeypatch):
    """On Windows an antivirus scan can hold the target for a moment."""
    from src import train as T
    calls = {"n": 0}
    real = T.os.replace

    def busy_twice(a, b):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("[WinError 32] file in use")
        return real(a, b)
    monkeypatch.setattr(T.os, "replace", busy_twice)
    monkeypatch.setattr(T.time, "sleep", lambda s: None)
    T.save_atomic({"epoch": 3}, tmp_path / "x.pt")
    assert calls["n"] == 3 and torch.load(tmp_path / "x.pt", weights_only=False) == {"epoch": 3}
    monkeypatch.setattr(T.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError("held")))
    with pytest.raises(PermissionError):                              # never silently gives up
        T.save_atomic({"epoch": 4}, tmp_path / "y.pt", attempts=3)


def test_damaged_resume_file_restarts_and_gives_the_uninterrupted_result(tmp_path, caplog):
    from src.train import train
    man = _data(tmp_path)
    whole = train(_cfg(tmp_path), man, tmp_path, tmp_path / "whole")["summary"]
    train(_cfg(tmp_path), man, tmp_path, tmp_path / "cut", stop_after_epochs=3)
    last = tmp_path / "cut" / "smallcnn_last.pt"
    last.write_bytes(last.read_bytes()[:1000])                        # power cut during the write
    with caplog.at_level("WARNING"):
        res = train(_cfg(tmp_path), man, tmp_path, tmp_path / "cut", resume=True)["summary"]
    assert (tmp_path / "cut" / "smallcnn_last_unreadable.pt").exists()
    assert res["resumed_at_epochs"] == []                             # it is a run from the first epoch
    assert [h["val_auc"] for h in res["history"]] == [h["val_auc"] for h in whole["history"]]
    assert res["best_epoch"] == whole["best_epoch"] and res["best_val_auc"] == whole["best_val_auc"]
    assert "could not be read" in caplog.text and "starts again from epoch 0" in caplog.text
