import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    import make_synthetic_data as msd
    d = tmp_path_factory.mktemp("synth")
    msd.build(d)
    tiny = msd.build_tiny_backbone(d / "tiny_bert", d)
    return {"dir": d, "tiny": tiny}


@pytest.fixture(scope="session")
def tokenizer(synth):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(synth["tiny"])
