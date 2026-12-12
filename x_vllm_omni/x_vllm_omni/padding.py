"""Sequence layout contract for the MiniMax-H3 SP8 backend."""


def sp8_padded_length(length: int) -> int | None:
    # Match xGen's _split_sequence_for_sp. VcLaser independently pads K/V
    # to groups of 4096 inside the unpack kernels, after the exchange.
    if not 4096 <= length <= 262144:
        return None
    alignment = 8 * 256
    return (length + alignment - 1) // alignment * alignment
