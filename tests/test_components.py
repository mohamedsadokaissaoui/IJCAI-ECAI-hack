import json
from pathlib import Path

import numpy as np
import pytest
import torch

from freuid.attacks import DEFAULT_GENERATORS, AttackFactory, erase_retype, portrait_swap, print_capture, text_copy_move
from freuid.forensic import ForensicStem
from freuid.fusion import Fuser
from freuid.lora import LoRALinear, inject_lora, trainable_parameters
from freuid.metric import apcer_at_bpcer, audet, freuid_score, harmonic
from freuid.templates import Field, TemplateBank

from conftest import CARD, FIELDS, fake_card

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- metric
def test_metric_perfect_and_reversed():
    y = np.array([0] * 100 + [1] * 20)
    s = np.r_[np.zeros(100), np.ones(20)]
    assert freuid_score(y, s)["score"] == 0.0
    assert audet(y, -s) == pytest.approx(1.0)
    assert apcer_at_bpcer(y, -s) == 1.0


def test_metric_random_is_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20000)
    assert audet(y, rng.random(20000)) == pytest.approx(0.5, abs=0.02)


def test_apcer_at_bpcer_threshold():
    # 100 bona fide at 0..99, 1% BPCER allows exactly one bona fide (99) above threshold
    y = np.r_[np.zeros(100), np.ones(4)]
    s = np.r_[np.arange(100), [98.5, 98.0, 99.5, 120]]
    # threshold just above 98 -> attacks 98.5, 99.5, 120 caught, 98.0 missed
    assert apcer_at_bpcer(y, s, 0.01) == pytest.approx(0.25)
    assert harmonic(0.0, 0.3) == 0.0


# ---------------------------------------------------------------- templates
def test_real_annotation_file():
    bank = TemplateBank(ROOT / "annotations" / "type_fields.json")
    assert bank.match(1585, 1000) == "MAURITIUS/ID"
    assert bank.match(1600, 900) is None
    fields = bank.fields("MAURITIUS/ID", 1585 // 2, 500)
    assert {f.kind for f in fields} == {"face", "text"}
    portrait = next(f for f in fields if f.name == "portrait")
    assert portrait.box[0] == pytest.approx(74 / 2, abs=1)


def test_template_validation():
    with pytest.raises(ValueError):
        TemplateBank(groups={"X": {"size": [100, 100], "fields": [{"name": "a", "kind": "face", "box": [0, 0, 200, 50]}]}})
    with pytest.raises(ValueError):
        TemplateBank(groups={"X": {"size": [100, 100], "fields": [{"name": "a", "kind": "logo", "box": [0, 0, 20, 20]}]}})


# ---------------------------------------------------------------- attacks
@pytest.fixture()
def card():
    rng = np.random.default_rng(1)
    img = fake_card(rng)
    fields = [Field(f["name"], f["kind"], tuple(map(float, f["box"]))) for f in FIELDS]
    return img, fields, rng


@pytest.mark.parametrize("gen", DEFAULT_GENERATORS["portrait_swap"])
def test_portrait_swap_stays_in_box(card, gen):
    img, fields, rng = card
    donor = fake_card(np.random.default_rng(7))[40:150, 15:95]
    r = portrait_swap(img, fields[0], rng, donor, gen)
    x1, y1, x2, y2 = (int(v) for v in fields[0].box)
    outside = np.ones(img.shape[:2], bool)
    outside[y1:y2, x1:x2] = False
    assert r.mask.any() and not r.mask[outside].any()
    assert np.array_equal(r.image[outside], img[outside])


@pytest.mark.parametrize("fn,gens", [(text_copy_move, DEFAULT_GENERATORS["text_edit"]),
                                     (erase_retype, DEFAULT_GENERATORS["erase_retype"])])
def test_text_attacks_only_touch_mask(card, fn, gens):
    img, fields, rng = card
    for gen in gens:
        r = fn(img, fields[1], rng, gen)
        changed = (r.image != img).any(-1)
        assert r.mask.any()
        assert not (changed & (r.mask == 0)).any(), gen
        assert r.meta["field"] == "name"


@pytest.mark.parametrize("gen", DEFAULT_GENERATORS["print_capture"])
def test_print_capture(card, gen):
    img, _, rng = card
    r = print_capture(img, rng, gen)
    assert r.image.shape == img.shape and r.mask.all()


def test_factory_exclude_and_only(card):
    img, fields, _ = card
    donor = img[40:150, 15:95]
    f = AttackFactory(exclude={"portrait_swap/poisson", "print_capture/moire"}, seed=0)
    seen = {f"{r.meta['family']}/{r.meta['generator']}" for r in (f(img, fields, donor) for _ in range(150))}
    assert "portrait_swap/poisson" not in seen and "print_capture/moire" not in seen
    assert len(seen) >= 6
    only = AttackFactory(only={"text_edit/swap"}, seed=0)
    assert {only(img, fields, donor).meta["generator"] for _ in range(10)} == {"swap"}
    # unknown template: only the global family is possible
    g = AttackFactory(seed=0)
    assert {g(img, [], None).meta["family"] for _ in range(10)} == {"print_capture"}


def test_factory_register(card):
    img, fields, _ = card
    from freuid.attacks import AttackResult

    f = AttackFactory(families={"erase_retype": 1.0}, only={"erase_retype/custom"}, seed=0)
    f.register("erase_retype", "custom", lambda im, fld, rng: AttackResult(im, np.ones(im.shape[:2], np.uint8),
                                                                           {"family": "erase_retype", "generator": "custom", "field": fld.name}))
    assert f(img, fields).meta["generator"] == "custom"


# ---------------------------------------------------------------- forensic + lora + fusion
def test_forensic_stem():
    x = torch.rand(2, 3, 50, 77)
    y = ForensicStem()(x)
    assert y.shape == (2, 5, 50, 77) and torch.isfinite(y).all()


def test_lora_zero_init_and_freeze():
    base = torch.nn.Linear(16, 48)
    l = LoRALinear(base, r=4)
    x = torch.randn(3, 16)
    assert torch.allclose(l(x), base(x))
    m = torch.nn.Sequential()
    m.add_module("qkv", torch.nn.Linear(16, 48))
    m.add_module("proj", torch.nn.Linear(48, 16))
    assert inject_lora(m, ("qkv",), r=4) == 1
    assert trainable_parameters(m) == 4 * 16 + 48 * 4


def test_fuser_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = {"a": y + rng.normal(0, 1, 300), "b": y + rng.normal(0, 2, 300)}
    f = Fuser(["a", "b"]).fit(s, y)
    f.save(tmp_path / "f.json")
    g = Fuser.load(tmp_path / "f.json")
    assert np.allclose(f(s), g(s))
    assert freuid_score(y, f(s))["audet"] <= freuid_score(y, s["b"])["audet"]
    assert Fuser(["a", "b"])(s).shape == (300,)  # rank-average fallback


# ---------------------------------------------------------------- vlm judge (no model needed)
def test_vlm_targets_and_parse():
    from freuid.vlm_judge import parse, target_for

    t = target_for({"family": "portrait_swap", "generator": "poisson", "field": "portrait"}, 1)
    assert t["verdict"] == "forged" and "portrait" in t["evidence"]
    assert target_for({"family": "none"}, 0)["verdict"] == "genuine"
    r = parse('sure: {"verdict": "forged", "confidence": 0.8, "region": "names", "evidence": "x"}')
    assert r["p_forged"] == pytest.approx(0.8) and r["region"] == "names"
    assert parse("no json here")["p_forged"] == pytest.approx(0.5)
