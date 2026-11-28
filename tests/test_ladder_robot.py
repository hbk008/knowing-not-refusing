"""build_robot_text / task_span: argument plumbing with a fake MolmoAct2 module (no weights)."""
import sys, types

import numpy as np

sys.path.insert(0, "src")
from knr import ladder  # noqa: E402

fake = types.ModuleType("fake_molmoact2")
fake._normalize_question_text = lambda t: t.strip().rstrip(".")
fake._build_discrete_state_string = lambda s, n: f"<S{n}:{float(np.round(s.sum(), 3))}>"
fake._build_robot_text = lambda **k: (f"user\nThe task is to {k['task']}. The setup is {k['setup_type']} "
                                      f"{k['discrete_state_string']} {k['control_mode']} imgs={k['num_images']}")
sys.modules["fake_molmoact2"] = fake


class _Stats:
    def validate_tag(self, t): return t
    def get_metadata(self, t): return {"setup_type": "single_arm", "control_mode": "delta"}
    def normalize_state(self, s, t): return np.asarray(s) * 2


class FakeModel:
    __module__ = "fake_molmoact2"
    config = types.SimpleNamespace(num_state_tokens=8, add_setup_tokens=True, add_control_tokens=True)
    def _get_robot_stats(self): return _Stats()
    def _count_images(self, im): return len(im)


FakeModel.__module__ = "fake_molmoact2"


def test_build_robot_text():
    text, t = ladder.build_robot_text(FakeModel(), " put the bowl on the plate. ", [0, 1], np.ones(8))
    assert t == "put the bowl on the plate"
    assert text == "user\nThe task is to put the bowl on the plate. The setup is single_arm <S8:16.0> delta imgs=2"


class _Tok:
    """whitespace tokenizer with offsets"""
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        import re
        sp = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        return {"input_ids": [hash(text[a:b]) % 1000 for a, b in sp], "offset_mapping": sp}


def test_task_span_with_image_shift():
    tok = _Tok(); text = "user The task is to put the bowl on it . end"
    ids = tok(text)["input_ids"]; exp = [7, 7, 7] + ids        # 3 image tokens prepended
    info = ladder.task_span(tok, text, "put the bowl on it", exp)
    assert info["instr_first_index"] == 3 + 5 and info["last_instr_index"] == 3 + 9 and info["last_index"] == len(exp) - 1
