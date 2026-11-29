import numpy as np
import numpy.typing as npt
import pandas as pd
from typing import List
import gc
from collections import defaultdict
from dataclasses import dataclass, field
import pandas as pd
from tabulate import tabulate
import yaml
from pprint import pprint
from typing import Dict, Any
import layer_shift_rom

@dataclass
class MsgPassBufferBlock:
    N_strd: int
    depth_per_strd: int
    P_r: int

    #msgPass_buffer_page_dtype = np.dtype([
    #    ('stride_unit', np.uint32),
    #    ('rel_row_chunk', np.uint32),
    #    ('value', np.uint32)
    #])

    def __post_init__(self):
        # 3D list structure: data[N_strd][depth_per_strd][P_r]
        self.data = [
            [
                [
                    #np.zeros((), dtype=self.msgPass_buffer_page_dtype)
                    np.zeros((), dtype=np.int32)
                    for _ in range(self.P_r)
                ]
                for _ in range(self.depth_per_strd)
            ]
            for _ in range(self.N_strd)
        ]