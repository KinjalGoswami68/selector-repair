"""Tuned-model evaluation on Kaggle: adapter tar checks, packaging, and the notebook staying identical to the
untuned run except for the adapter. No model, no torch, no network."""

import glob
import io
import json
import os
import struct
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from kaggle_eval_adapter import check_adapter_tar, package, safetensors_keys  # noqa: E402
from make_kaggle_notebook import CELLS as UNTUNED  # noqa: E402
from make_kaggle_tuned_notebook import ADAPTER_CELL, EDITS, HEADER, tuned_cells  # noqa: E402

CFG = {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3.5-4B", "r": 16,
       "target_modules": ["q_proj", "v_proj"]}


def fake_safetensors(names=("base_model.model.layers.0.q_proj.lora_A.weight",
                            "base_model.model.layers.0.q_proj.lora_B.weight")) -> bytes:
    header, off = {}, 0
    for n in names:
        header[n] = {"dtype": "F32", "shape": [1, 1], "data_offsets": [off, off + 4]}
        off += 4
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + b"\0" * off


def make_tar(path: Path, members: dict) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def good_members(prefix="adapter/"):
    return {prefix + "adapter_config.json": json.dumps(CFG).encode(),
            prefix + "adapter_model.safetensors": fake_safetensors(), prefix + "README.md": b"x"}


def test_good_tar_passes_and_is_packaged(tmp_path):
    files = check_adapter_tar(make_tar(tmp_path / "a.tgz", good_members()))
    assert set(files) == {"adapter_config.json", "adapter_model.safetensors"}
    cfg = package(files, "qwen35_4b_lora_v1", "a.tgz", out=tmp_path / "pkg")
    assert cfg["run"] == "qwen35_4b_lora_v1" and len(cfg["sha256"]["adapter_model.safetensors"]) == 64
    meta = json.loads((tmp_path / "pkg" / "dataset-metadata.json").read_text())
    assert meta["id"].endswith("/selector-repair-adapter-v1")
    assert sorted(os.listdir(tmp_path / "pkg")) == ["adapter_config.json", "adapter_model.safetensors",
                                                    "dataset-metadata.json", "eval_config.json"]


@pytest.mark.parametrize("change, why", [
    (lambda m: m.pop("adapter/adapter_model.safetensors"), "exactly one adapter_model"),
    (lambda m: m.pop("adapter/adapter_config.json"), "exactly one adapter_config"),
    (lambda m: m.update({"other/adapter_config.json": json.dumps(CFG).encode()}), "exactly one adapter_config"),
    (lambda m: m.update({"adapter/adapter_config.json": b"{not json"}), "not JSON"),
    (lambda m: m.update({"adapter/adapter_config.json": json.dumps({**CFG, "peft_type": "IA3"}).encode()}),
     "expected LORA"),
    (lambda m: m.update({"adapter/adapter_config.json": json.dumps(
        {**CFG, "base_model_name_or_path": "Qwen/Qwen3.5-9B"}).encode()}), "is not Qwen/Qwen3.5-4B"),
    (lambda m: m.update({"adapter/adapter_model.safetensors": fake_safetensors(("model.embed.weight",))}),
     "no lora_A/lora_B"),
    (lambda m: m.update({"adapter/adapter_model.safetensors": b"\xff" * 4}), "too short"),
])
def test_bad_tars_are_refused_with_the_reason(tmp_path, change, why):
    m = good_members()
    change(m)
    with pytest.raises(SystemExit, match=why):
        check_adapter_tar(make_tar(tmp_path / "a.tgz", m))


def test_not_a_tar_is_refused(tmp_path):
    p = tmp_path / "x.tgz"
    p.write_bytes(b"hello")
    with pytest.raises(SystemExit, match="not a readable tar"):
        check_adapter_tar(p)


def test_safetensors_header_reader():
    assert safetensors_keys(fake_safetensors(("a.lora_A", "a.lora_B"))) == ["a.lora_A", "a.lora_B"]


def test_tuned_notebook_equals_untuned_except_the_adapter():
    """Undo the listed edits and drop the adapter cell: the untuned cells must come back exactly."""
    tuned = [list(c) for c in tuned_cells()]
    assert tuned.pop(3) == ["code", ADAPTER_CELL]
    assert tuned[0][1] == HEADER
    tuned[0][1] = UNTUNED[0][1]
    for i, old, new in EDITS:
        assert tuned[i][1].count(new) == 1
        tuned[i][1] = tuned[i][1].replace(new, old)
    assert [tuple(c) for c in tuned] == list(UNTUNED)
    text = "\n".join(src for _, src in tuned_cells())
    for same in ("MAX_NEW_TOKENS = 128", "BATCH = 4", "do_sample=False", "enable_thinking", "torch.float16",
                 "SETS = ('val_real_v1', 'val_swde_v1', 'test_real_v1', 'test_swde_v1')",
                 "transformers==5.27.0", "PeftModel.from_pretrained(model, ADAPTER)"):
        assert same in text, same


def run_adapter_cell(root: Path) -> dict:
    g = {"glob": glob, "os": os, "json": json, "MODEL": "Qwen/Qwen3.5-4B"}
    exec(ADAPTER_CELL.replace("INPUT = '/kaggle/input'", f"INPUT = {str(root)!r}"), g)
    return g


def write_adapter(folder: Path, cfg=CFG):
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps(cfg))
    (folder / "adapter_model.safetensors").write_bytes(fake_safetensors())
    (folder / "eval_config.json").write_text(json.dumps({"run": "qwen35_4b_lora_v1"}))


def test_notebook_adapter_cell_on_a_fake_kaggle_input(tmp_path):
    (tmp_path / "eval" / "selector-repair-eval-v1").mkdir(parents=True)
    write_adapter(tmp_path / "adapter" / "deep" / "v1")
    g = run_adapter_cell(tmp_path)
    assert g["RUN"] == "qwen35_4b_lora_v1" and g["ADAPTER"].endswith("v1")
    write_adapter(tmp_path / "second")
    with pytest.raises(SystemExit, match="exactly one adapter_config.json"):
        run_adapter_cell(tmp_path)


def test_notebook_adapter_cell_refuses_another_base_model(tmp_path):
    write_adapter(tmp_path / "a", {**CFG, "base_model_name_or_path": "Qwen/Qwen3-4B-Base"})
    with pytest.raises(SystemExit, match="is not Qwen/Qwen3.5-4B"):
        run_adapter_cell(tmp_path)
