import math
import numpy as np
import numpy.typing as npt
import pandas as pd
from typing import List
import gc
from collections import defaultdict
from dbm import error
from dataclasses import dataclass, field
import importlib
import stride_sched_utils

importlib.reload(stride_sched_utils)
from stride_sched_utils import *

global DEBUG_VERBOSE_LEVEL_0
global DEBUG_VERBOSE_LEVEL_1
DEBUG_VERBOSE_LEVEL_0 = False
DEBUG_VERBOSE_LEVEL_1 = False

code = 2

if code == 1:
    deg_chk_max = 10
    deg_var_max = 3
    baseMatrix_row_num = deg_var_max
    baseMatrix_col_num = deg_chk_max

    Z = 765
    W_s = 5
    P_r = 51
    P_c = 2

    S_i_j = np.array([
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 656, 76, 132, 184, 233, 216, 490, 714, 715],
        [0, 22, 650, 359, 587, 65, 463, 635, 91, 100],
    ], dtype=np.int32)

else:
    deg_chk_max = 2
    deg_var_max = 2
    baseMatrix_row_num = deg_var_max
    baseMatrix_col_num = deg_chk_max

    Z = 16
    W_s = 4
    P_r = 2
    P_c = 1

    S_i_j = np.array([
        [0, 2],
        [7, 7]
    ], dtype=np.int32)


msgPassEnv = msgPass_env(
    S_i_j=S_i_j,
    msgPass_sched="stride_sched",
    baseMatrix_row_num=baseMatrix_row_num,
    baseMatrix_col_num=baseMatrix_row_num,
    Z=Z,
    W_s=W_s,
    P_c=P_c,
    P_r=P_r,
    depth_per_strd=2
)

msgPassEnv.msg_segment_config()
msgPassEnv.pack_bm_segment_alloc()
msgPassEnv.bm_segment_alloc_dump()

# Test L1BS shamt
msgPassEnv.l1bs_shamt_gen()
msgPassEnv.pack_l1bs_shamt()
for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
    for layer_id in range(msgPassEnv.layer_num):
        msgPassEnv.l1bs_shamt_dump(layer_id=layer_id, bm_col_idx=bm_col_idx, fold_en=True)


# Test L2BS ctrl
for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
    for layer_id in range(msgPassEnv.layer_num):
      msgPassEnv.l2bs_ctrl_gen(layer_id=layer_id, bm_col_idx=bm_col_idx)

for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
    for layer_id in range(msgPassEnv.layer_num):
        msgPassEnv.l2bs_ctrl_dump(layer_id=layer_id, bm_col_idx=bm_col_idx)
        print("")
        pass
