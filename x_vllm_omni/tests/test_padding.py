import pytest

from x_vllm_omni.padding import sp8_padded_length


@pytest.mark.parametrize(("length", "padded"), [
    (4095, None),
    (4096, 4096),
    (4097, 6144),
    (48957, 49152),
    (84633, 86016),
    (54027, 55296),
    (69147, 69632),
    (262144, 262144),
    (262145, None),
])
def test_sp8_attention_padding(length, padded):
    assert sp8_padded_length(length) == padded
