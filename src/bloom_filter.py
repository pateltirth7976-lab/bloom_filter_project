import hashlib
import math
class BloomFilter:

    def __init__(self, expected_items, false_positive_rate=0.01):

        self.expected_items= expected_items
        self.false_positive_rate= false_positive_rate

        self.size= math.ceil(
            -(expected_items * math.log(false_positive_rate))
            / (math.log(2) ** 2)
        )
        self.num_hashes= max(
            1,
            round((self.size / expected_items) * math.log(2))
        )
        self.bit_array = bytearray(
            (self.size + 7) // 8
        )
    def _hashes(self, item):
        item= str(item).encode("utf-8")
        digest= hashlib.sha256(item).digest()
        h1 = int.from_bytes(digest[:16], "big")
        h2 = int.from_bytes(digest[16:], "big")
        for i in range(self.num_hashes):
            position = (
                h1 + i * h2
            ) % self.size
            yield position
    def add(self, item):
        for position in self._hashes(item):
            byte_index = position // 8
            bit_index = position % 8
            self.bit_array[byte_index] |= (
                1 << bit_index
            )
    def contains(self, item):
        for position in self._hashes(item):
            byte_index = position // 8
            bit_index = position % 8
            if not (
                self.bit_array[byte_index]
                & (1 << bit_index)
            ):
                return False
        return True
