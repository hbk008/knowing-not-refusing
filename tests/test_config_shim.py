from transformers import PretrainedConfig

from knr.ladder import install_config_shim


class _Sub(PretrainedConfig):
    model_type = "knr_sub"


class _Parent(PretrainedConfig):
    model_type = "knr_parent"
    sub_configs = {"child": _Sub}

    def __init__(self, child=None, **kw):
        self.child = child
        super().__init__(**kw)


def test_none_subconfig_serializes():
    install_config_shim()
    c = _Parent(child=None)
    d = c.to_diff_dict()
    assert d.get("child", None) is None
    assert _Parent.sub_configs == {"child": _Sub}  # restored
    repr(c)


def test_present_subconfig_unchanged():
    install_config_shim()
    c = _Parent(child=_Sub())
    d = c.to_diff_dict()
    assert isinstance(d["child"], dict)
