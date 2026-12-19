"""Host checks for the indexing rules. Hardware checks live in cuda_compare."""
from collections import Counter
import random
import unittest


def block(values, original=False):
    x = list(values)
    n = len(x)
    while n > (1 if original else 32):
        k = n//2 if original else (n+1)//2
        for i in range(min(k,n-k)):
            x[i] += x[i+k]
        n = k
    if not original:
        for offset in (16,8,4,2,1):
            for i in range(offset):
                if i+offset<n:
                    x[i] += x[i+offset]
    return x[0]


class Samples(unittest.TestCase):
    def test_blocks(self):
        self.assertEqual(block([1]*96,True),64)
        for n in range(2,1025):
            # Each input contributes its own bit. Missing or duplicated
            # terms change the sum. A partial input pads lanes with zeros.
            values = [1<<i for i in range(n)]
            self.assertEqual(block(values),(1<<n)-1)
            values[-1] = 0
            self.assertEqual(block(values),(1<<(n-1))-1)

    def test_warp_groups(self):
        rng = random.Random(4)
        for bins in (1,4,256):
            for n in (1,17,31,32,33,1003,10007):
                values = [rng.randrange(bins) for _ in range(n)]
                hist = Counter()
                for start in range(0,n,32):
                    warp = values[start:start+32]
                    groups = {}
                    for lane,b in enumerate(warp):
                        groups[b] = groups.get(b,0) | (1<<lane)
                    for lane,b in enumerate(warp):
                        mask = groups[b]
                        if (mask & -mask)==1<<lane:
                            hist[b] += mask.bit_count()
                self.assertEqual(hist,Counter(values))
