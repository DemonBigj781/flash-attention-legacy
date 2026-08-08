import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMMON_HEADER = ROOT / "csrc" / "include" / "flash_attn_common.h"
VOLTA_KERNEL = ROOT / "csrc" / "kernels" / "flash_attn_fwd_volta.cu"


class TestXavierKernelDesign(unittest.TestCase):
    def test_volta_tiles_fit_conservative_xavier_shared_memory_budget(self):
        source = COMMON_HEADER.read_text(encoding="utf-8")
        tile_pattern = re.compile(r"struct TileVolta_d\d+\s*\{(?P<body>.*?)\};", re.DOTALL)
        value_pattern = re.compile(
            r"static constexpr int (?P<name>Br|Bc|d|kNumWarps)\s*=\s*(?P<value>\d+)"
        )

        tiles = []
        for match in tile_pattern.finditer(source):
            values = {
                value.group("name"): int(value.group("value"))
                for value in value_pattern.finditer(match.group("body"))
            }
            if values:
                tiles.append(values)

        self.assertEqual(len(tiles), 5)
        for tile in tiles:
            br = tile["Br"]
            bc = tile["Bc"]
            head_dim = tile["d"]
            warps = tile["kNumWarps"]
            shared_bytes = (
                (br * head_dim + 2 * bc * head_dim) * 2
                + br * bc * 4
                + br * bc * 2
            )

            self.assertEqual(br, warps * 32)
            score_column_tiles = bc // 16
            score_tiles_per_warp = ((br // 16) * score_column_tiles) // warps
            self.assertEqual(score_tiles_per_warp % score_column_tiles, 0)
            self.assertLessEqual(
                shared_bytes,
                48 * 1024,
                f"head_dim={head_dim} uses {shared_bytes} bytes of dynamic shared memory",
            )

    def test_wmma_tiles_are_partitioned_by_query_rows(self):
        source = VOLTA_KERNEL.read_text(encoding="utf-8")
        split_q_mapping = "int tile_idx = warp_id * tiles_per_warp + t;"

        self.assertEqual(source.count(split_q_mapping), 2)


if __name__ == "__main__":
    unittest.main()
