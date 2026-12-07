"""Unit tests for the inventory, on a TINY FIXTURE: a few small images generated in a temp folder.

No real X-ray is needed or committed (brief, adjustment 5).
"""

from PIL import Image

from src.data.inventory import build_inventory

LABELS = ["NORMAL", "PNEUMONIA"]


def make_fixture(root):
    """Mimic the real layout: one copy, splits, labels, an RGB image, a duplicate, macOS junk."""
    base = root / "chest_xray"
    (base / "train/NORMAL").mkdir(parents=True)
    (base / "train/PNEUMONIA").mkdir(parents=True)
    (base / "test/NORMAL").mkdir(parents=True)
    (base / "__MACOSX").mkdir()
    Image.new("L", (40, 30), 100).save(base / "train/NORMAL/IM-0001-0001.jpeg")
    Image.new("RGB", (20, 10), (90, 90, 90)).save(base / "train/PNEUMONIA/person1_virus_1.jpeg")
    Image.new("L", (40, 30), 100).save(base / "test/NORMAL/IM-0001-0001.jpeg")  # identical bytes
    (base / "__MACOSX" / "._junk.jpeg").write_bytes(b"\x00\x05\x16\x07")
    return root


def test_inventory_reads_layout_sizes_modes_and_junk(tmp_path):
    inv = build_inventory(make_fixture(tmp_path), LABELS).set_index("rel_path")
    normal = inv.loc["chest_xray/train/NORMAL/IM-0001-0001.jpeg"]
    assert (normal["copy"], normal["split"], normal["label"]) == ("chest_xray", "train", "NORMAL")
    assert (normal["width"], normal["height"], normal["mode"]) == (40, 30, "L")
    assert inv.loc["chest_xray/train/PNEUMONIA/person1_virus_1.jpeg", "mode"] == "RGB"
    assert bool(inv.loc["chest_xray/__MACOSX/._junk.jpeg", "is_macos_junk"])


def test_identical_files_get_the_same_md5(tmp_path):
    inv = build_inventory(make_fixture(tmp_path), LABELS).set_index("rel_path")
    assert (
        inv.loc["chest_xray/train/NORMAL/IM-0001-0001.jpeg", "md5"]
        == inv.loc["chest_xray/test/NORMAL/IM-0001-0001.jpeg", "md5"]
    )
    assert (
        inv.loc["chest_xray/train/NORMAL/IM-0001-0001.jpeg", "md5"]
        != inv.loc["chest_xray/train/PNEUMONIA/person1_virus_1.jpeg", "md5"]
    )
