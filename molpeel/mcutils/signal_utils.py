
"""Binary-string utility helpers for the MolPeel pipeline.

This module contains lightweight validation and conversion helpers together
with the preamble generator shared by simulation and decoding code.
"""

from ..config import Settings

class BinaryUtils:
    """Validate and convert binary data used across the package.

    This helper class keeps binary-string validation and conversion logic in a
    single place so that simulation, coding, and decoding components use the
    same conventions.
    """

    @staticmethod
    def validate_binary_string(input_str):
        """Validate a binary string.

        Args:
            input_str (object): Candidate value to validate.

        Returns:
            bool: True if the value is a string made only of `0` and `1`.
        """
        if not isinstance(input_str, str):
            return False
        return all(char in '01' for char in input_str)

    @staticmethod
    def validate_binary_list(input_list):
        """Validate a list of binary integers.

        Args:
            input_list (object): Candidate value to validate.

        Returns:
            bool: True if the value is a list of integers containing only 0 and
            1.
        """
        if not isinstance(input_list, list):
            return False
        return all(isinstance(item, int) and item in (0, 1) for item in input_list)

    @staticmethod
    def binary_string_to_list(input_str):
        """Convert a binary string into a list of integer bits.

        Args:
            input_str (str): Input binary string.

        Returns:
            list[int]: Converted bit list.

        Raises:
            ValueError: If `input_str` is not a valid binary string.
        """
        if not BinaryUtils.validate_binary_string(input_str):
            raise ValueError("Input string is not a valid binary string.")
        return [int(char) for char in input_str]

    @staticmethod
    def list_to_binary_string(input_list):
        """Convert a list of integer bits into a binary string.

        Args:
            input_list (list[int]): Input bit list.

        Returns:
            str: Converted binary string.

        Raises:
            ValueError: If `input_list` is not a valid binary list.
        """
        if not BinaryUtils.validate_binary_list(input_list):
            raise ValueError("Input list is not a valid binary list.")
        return ''.join(str(item) for item in input_list)

def validate_preamble_bits(bits):
    """Validate and normalize an exact preamble bit string."""
    if bits is None:
        return None
    if not BinaryUtils.validate_binary_string(bits):
        raise ValueError("PREAMBLE_BITS must be a binary string.")
    if len(bits) == 0:
        raise ValueError("PREAMBLE_BITS must not be empty.")
    if "1" not in bits:
        raise ValueError("PREAMBLE_BITS must contain at least one '1'.")
    if bits[0] != "1":
        raise ValueError(
            "PREAMBLE_BITS must start with '1' for current channel fitting."
        )
    return bits


def _generate_legacy_preamble_bits(n):
    """Generate the historical triangular-spacing preamble."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a natural number.")
    if n < 1:
        return [1]
    bits = [1, 1]
    for i in range(2, n + 1):
        bits += [0] * (i - 1) + [1]
    return BinaryUtils.list_to_binary_string(bits)


def generate_preamble_bits(n=None):
    """Return the active preamble bit string.

    When ``Settings.PREAMBLE_BITS`` is set, that exact sequence is returned
    and ``n`` is ignored.  Otherwise the historical triangular-spacing
    preamble generated from ``n`` is used.
    """
    custom_bits = validate_preamble_bits(Settings.PREAMBLE_BITS)
    if custom_bits is not None:
        return custom_bits
    if n is None:
        n = Settings.PREAMBLE_NUM
    return _generate_legacy_preamble_bits(n)


def get_preamble_peak_offsets(n=None):
    """Return ideal symbol-index offsets of preamble peaks.

    The legacy mode keeps the original triangular peak schedule used by the
    channel estimator.  Exact custom preambles use the positions of all ``1``
    bits, which makes arbitrary preamble lengths and patterns measurable.
    """
    custom_bits = validate_preamble_bits(Settings.PREAMBLE_BITS)
    if custom_bits is not None:
        return [idx for idx, bit in enumerate(custom_bits) if bit == "1"]

    if n is None:
        n = Settings.PREAMBLE_NUM
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a natural number.")
    if n < 1:
        return [0]
    return [i * (i + 1) // 2 for i in range(n + 1)]


def get_preamble_peak_count(n=None):
    """Return the expected number of preamble peaks."""
    return len(get_preamble_peak_offsets(n))
