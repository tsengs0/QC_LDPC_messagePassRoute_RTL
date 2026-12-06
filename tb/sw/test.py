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
import copy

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
    deg_var_max = 3
    baseMatrix_row_num = deg_var_max
    baseMatrix_col_num = deg_chk_max

    Z = 16
    W_s = 4
    P_r = 2
    P_c = 2

    S_i_j = np.array([
        [0, 0],
        [7, 2],
        [15, 7]
    ], dtype=np.int32)


msgPassEnv = msgPass_env(
    S_i_j=S_i_j,
    msgPass_sched="stride_sched",
    baseMatrix_row_num=baseMatrix_row_num,
    baseMatrix_col_num=baseMatrix_row_num,
    Z=Z,
    W_s=W_s,
    P_c=P_c,
    P_r=P_r
)

msgPassEnv.msg_segment_config()
msgPassEnv.pack_bm_segment_alloc()
msgPassEnv.bm_segment_alloc_dump()

# Test L1BS shamt
msgPassEnv.l1bs_shamt_gen()
msgPassEnv.pack_l1bs_shamt()
for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
    for layer_id in range(msgPassEnv.layer_num):
        #msgPassEnv.l1bs_shamt_dump(layer_id=layer_id, bm_col_idx=bm_col_idx, fold_en=True)
        pass


# Test L2BS ctrl
for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
    for layer_id in range(msgPassEnv.layer_num):
      msgPassEnv.l2bs_ctrl_gen(layer_id=layer_id, bm_col_idx=bm_col_idx)

for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
    for layer_id in range(msgPassEnv.layer_num):
        #msgPassEnv.l2bs_ctrl_dump(layer_id=layer_id, bm_col_idx=bm_col_idx)
        #print("")
        pass

# --------------------------------------------------------------------------
# Test Layer-Shift ROM
# --------------------------------------------------------------------------
print("\n" + "=" * 120)
print("Layer-Shift ROM Preload")
print("=" * 120)

msgPassEnv.laySh_rom_preload()
msgPassEnv.layer_shift_rom.print_hw_spec()

print("\n" + "=" * 120)
print("Layer-Shift ROM Contents")
print("=" * 120)
for pc_idx in range(msgPassEnv.P_c):
    for rrc_idx in range(msgPassEnv.W_s):
        print(
            f"\nRelative base-matrix column: {pc_idx}, "
            f"Memory block (relative row chunk ID): {rrc_idx}"
        )

        rows = []
        for bm_col_region_idx in range(msgPassEnv.bm_col_region_num):
            for layer_id in range(msgPassEnv.layer_num):
                for strideUnit_idx in range(msgPassEnv.N_strd):

                    entry = msgPassEnv.layer_shift_rom.read(
                        pc_idx=pc_idx,
                        rel_row_chunk_idx=rrc_idx,
                        bm_col_region_idx=bm_col_region_idx,
                        layer_id=layer_id,
                        strideUnit_idx=strideUnit_idx
                    )

                    rows.append({
                        "Region": bm_col_region_idx,
                        "Layer": layer_id,
                        "Strd": strideUnit_idx,
                        "ROM Addr": msgPassEnv.layer_shift_rom.rom_addr_gen(
                            bm_col_region_idx=bm_col_region_idx,
                            layer_id=layer_id,
                            strideUnit_idx=strideUnit_idx
                        ),
                        "L1BS": int(entry["l1bs_shamt"]),
                        "L2BS": int(entry["l2bs_sel"]),
                        "Write-Back Addr": int(entry["write_back_addr"])
                    })

        print(
            tabulate(
                pd.DataFrame(rows),
                headers="keys",
                tablefmt="heavy_grid",
                showindex=False
            )
        )

# --------------------------------------------------------------------------
# Layer-Shift ROM Consistency Check
# --------------------------------------------------------------------------
print("\n" + "=" * 120)
print("Layer-Shift ROM Consistency Check")
print("=" * 120)

error_cnt = 0
for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
    pc_idx = msgPassEnv.pc_idx_gen(bm_col_idx)
    bm_col_region_idx = ( msgPassEnv.bm_col_region_idx_gen(bm_col_idx) )

    for layer_id in range(msgPassEnv.layer_num):
        for strideUnit_idx in range(msgPassEnv.N_strd):
            for rrc_idx in range(msgPassEnv.W_s):

                rom_entry = msgPassEnv.layer_shift_rom.read(
                    pc_idx=pc_idx,
                    rel_row_chunk_idx=rrc_idx,
                    bm_col_region_idx=bm_col_region_idx,
                    layer_id=layer_id,
                    strideUnit_idx=strideUnit_idx
                )

                exp_l1bs = int(
                    msgPassEnv.l1bs_shamt_list_packed
                    [layer_id][bm_col_idx]
                    [strideUnit_idx][rrc_idx]
                )

                exp_l2bs = int(
                    msgPassEnv.l2bs_ctrl_list_packed
                    [layer_id][bm_col_idx]
                    [strideUnit_idx][rrc_idx]
                )

                exp_write_back_addr = int(
                    msgPassEnv.msgPass_waddr_list_packed
                    [layer_id][bm_col_idx]
                    [strideUnit_idx][rrc_idx]
                )

                act_l1bs = int(rom_entry["l1bs_shamt"])
                act_l2bs = int(rom_entry["l2bs_sel"])
                act_write_back_addr = int(
                    rom_entry["write_back_addr"]
                )

                if (
                    act_l1bs != exp_l1bs or
                    act_l2bs != exp_l2bs or
                    act_write_back_addr != exp_write_back_addr
                ):

                    error_cnt += 1

                    print(
                        f"[ERROR] "
                        f"BM_COL={bm_col_idx} "
                        f"PC={pc_idx} "
                        f"REG={bm_col_region_idx} "
                        f"L={layer_id} "
                        f"STRD={strideUnit_idx} "
                        f"RRC={rrc_idx}"
                    )

                    print(
                        f"Expected="
                        f"({exp_l1bs},{exp_l2bs},{exp_write_back_addr}) "
                        f"Actual="
                        f"({act_l1bs},{act_l2bs},{act_write_back_addr})"
                    )

if error_cnt == 0:
    print("[PASS] Layer-Shift ROM consistency check passed.")
else:
    print(
        f"[FAIL] Layer-Shift ROM consistency check failed "
        f"({error_cnt} mismatches)."
    )

msgPassEnv.layer_shift_rom.export_hw_spec()

# --------------------------------------------------------------------------
# Preload the message-pass buffers with a deterministic test pattern,
# where each stored value is equal to its original message index.
#
# The test assumes that all circulant submatrices in the first base-matrix
# row are Z-by-Z identity matrices (i.e., zero cyclic shift). Under this
# assumption, the first decoding layer introduces no message permutation.
#
# Consequently, after traversing all decoding layers and completing the
# associated message-routing operations, the message ordering is expected
# to return to the same permutation at the beginning of the next decoding
# iteration. This property allows the correctness of the message-routing
# network, Layer-Shift ROM, and message-pass-buffer addressing scheme to
# be verified by tracking the message indices through the decoding process.
# --------------------------------------------------------------------------
# Step 1.1: Preload the test pattern to the message-pass buffer wrapper
# Step 1.2: Self check the preloaded data
# Step 1.3: Print/demonstrate the buffer contents
msgPassEnv.preload_testPattern_msgPass_buffer(read_page=0)
msgPassEnv.self_check_preloaded_msgPass_buffer()
msgPassEnv.dump_msgPass_buffer()
msgPass_buffer_wrapper_baseline = copy.deepcopy(msgPassEnv.msgPass_buffer_wrapper)

# --------------------------------------------------------------------------
# Step 2: Message-Passing Emulation
#
# Purpose:
#   Verify routing controlled by the Layer-Shift ROM.
#
# Flow:
#   MsgPass Buffer Read(Page0)
#        ↓
#       L2BS
#        ↓
#   VNU/CNU Bypass
#        ↓
#       L1BS
#        ↓
#   MsgPass Buffer Write(Page1)
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Step 2: Message-Passing Emulation
#
# Purpose:
#   Verify routing controlled by the Layer-Shift ROM across multiple
#   decoding iterations using ping-pong buffering.
#
# Special handling:
#   - Iteration 0 / Layer 0:
#         Bypass L2BS because messages come directly from the
#         preloaded test pattern.
#
#   - All subsequent layers:
#         L2BS is enabled normally.
#
# Buffering:
#   - read_page  = current decoding image
#   - write_page = next decoding image
#
#   Pages are swapped after every decoding layer.
# --------------------------------------------------------------------------

iteration_num = 10
read_page_list = np.zeros(shape=(msgPassEnv.baseMatrix_col_num), dtype=np.uint32)
write_page_list = np.ones(shape=(msgPassEnv.baseMatrix_col_num), dtype=np.uint32)

print("\n" + "=" * 120)
print("Message-Passing Emulation")
print("=" * 120)

for iter_idx in range(iteration_num):
    print("\n" + "=" * 120)
    print(f"Iteration {iter_idx}")
    print("=" * 120)

    for bm_col_idx in range(msgPassEnv.baseMatrix_col_num):
        pc_idx = msgPassEnv.pc_idx_gen(bm_col_idx)
        bm_col_region_idx = msgPassEnv.bm_col_region_idx_gen(bm_col_idx)

        print(
            f"\nIter-{iter_idx} "
            f"BM_COL={bm_col_idx} "
            f"(PC={pc_idx}, REGION={bm_col_region_idx})"
        )

        for layer_id in range(msgPassEnv.layer_num):
            print(f"\nBM[{bm_col_idx}], Iteration-{iter_idx}, Layer-{layer_id}")
            rows = []
            for strideUnit_idx in range(msgPassEnv.N_strd):
                for rrc_idx in range(msgPassEnv.W_s):

                    # Step 2.1: Read Layer-Shift ROM entry
                    rom_entry = msgPassEnv.layer_shift_rom.read(
                        pc_idx=pc_idx,
                        rel_row_chunk_idx=rrc_idx,
                        bm_col_region_idx=bm_col_region_idx,
                        layer_id=layer_id,
                        strideUnit_idx=strideUnit_idx
                    )

                    l1bs_shamt = int(rom_entry["l1bs_shamt"])
                    l2bs_sel = int(rom_entry["l2bs_sel"])
                    write_back_addr = int(rom_entry["write_back_addr"])

                    # Step 2.2: Select source row chunk (L2BS selector)
                    #
                    # Iteration 0 / Layer 0:
                    #     bypass L2BS
                    #
                    if iter_idx == 0 and layer_id == 0:
                        src_rrc_idx = rrc_idx
                    else:
                        src_rrc_idx = l2bs_sel

                    # Step 2.3: Read source row chunk, i.e. L2BS emulation
                    src_word = [
                        int(
                            msgPassEnv
                            .msgPass_buffer_wrapper
                            [pc_idx]
                            [bm_col_region_idx]
                            [src_rrc_idx]
                            .data
                            [strideUnit_idx]
                            [ read_page_list[bm_col_idx] ]
                            [wa]
                        )
                        for wa in range(msgPassEnv.P_r)
                    ]

                    # Self sheck
                    if layer_id==0:
                        # FIXME: Used for debugging during the development phase only. It can be deprecated once getting released
                        #if bm_col_idx==0 and iter_idx==0:
                        #     print(f"read_page: {read_page_list[bm_col_idx]}, write_page: {write_page_list[bm_col_idx]}")

                        for wa in range(msgPassEnv.P_r):
                            expected_word_val = msgPass_buffer_wrapper_baseline[pc_idx][bm_col_region_idx][rrc_idx].data[strideUnit_idx][0][wa]
                            if expected_word_val != src_word[wa]:
                                raise ValueError(f"Expected read data for Iter-{iter_idx}, layer-{layer_id}, Rel-BM-col[{pc_idx}][region-{bm_col_region_idx}], strideUnit-{strideUnit_idx}, rrc-{rrc_idx} is {expected_word_val} but actual read data is {src_word[wa]} (L2BS-sel: {src_rrc_idx})")
                                #print(f"\t-->Fail: Expected read data for Iter-{iter_idx}, layer-{layer_id}, Rel-BM-col[{pc_idx}][region-{bm_col_region_idx}], strideUnit-{strideUnit_idx}, rrc-{rrc_idx} is {expected_word_val} but actual read data is {src_word[wa]} (L2BS-sel: {src_rrc_idx})")
                            else:
                                print(f"\t--> Pass: Expected read data for Iter-{iter_idx}, layer-{layer_id}, Rel-BM-col[{pc_idx}][region-{bm_col_region_idx}], strideUnit-{strideUnit_idx}, rrc-{rrc_idx} is {expected_word_val}, and actual read data is {src_word[wa]} (L2BS-sel: {src_rrc_idx})")

                    # Step 2.4: VNU/CNU bypass
                    msg_word = src_word.copy()

                    # Step 2.5: L1BS permutation
                    perm_word = (
                        msg_word[-l1bs_shamt:] +
                        msg_word[:-l1bs_shamt]
                    ) if l1bs_shamt > 0 else msg_word.copy()

                    # Step 2.6: Write back                   
                    for wa in range(msgPassEnv.P_r):
                        msgPassEnv.msgPass_buffer_wrapper[pc_idx][bm_col_region_idx][rrc_idx].data[write_back_addr][ write_page_list[bm_col_idx] ][wa] = perm_word[wa]

                    #if bm_col_idx==0 and layer_id==2 and iter_idx==0:
                    #    print(f"Write back -> BM[{bm_col_idx}], layer-{layer_id}, Iter-{iter_idx}, STRD[{strideUnit_idx}], RRC[{rrc_idx}], write_back_addr: {write_back_addr}, Write-back data: {perm_word}")
                    #    msgPassEnv.dump_msgPass_buffer_blk(pc_idx=pc_idx, bm_col_region_idx=bm_col_region_idx, rrc_idx=rrc_idx, read_page=write_page_list[bm_col_idx])

                    rows.append({
                        "Stride unit": strideUnit_idx,
                        "Relative row chunk": rrc_idx,
                        "Src RRC": src_rrc_idx,
                        "L2BS": l2bs_sel,
                        "WB": write_back_addr,
                        "L1BS": l1bs_shamt,
                        "Read": list(reversed(src_word)),
                        "Permuted messages (to be written back)":
                            list(reversed(perm_word))
                    })

            print(
                tabulate(
                    pd.DataFrame(rows),
                    headers="keys",
                    tablefmt="heavy_grid",
                    showindex=False
                )
            )

            # Step 2.7: Dump current write page
            print(
                f"\nWrite-Back Image "
                f"(bm_{bm_col_idx}, "
                f"Iter={iter_idx}, "
                f"Layer={layer_id}, "
                f"Page={write_page_list[bm_col_idx]})"
            )

            for rrc_idx in range(msgPassEnv.W_s):
                cur_buf = (
                    msgPassEnv.msgPass_buffer_wrapper
                    [pc_idx]
                    [bm_col_region_idx]
                    [rrc_idx]
                )

                dump_rows = []

                for strideUnit_idx in range(msgPassEnv.N_strd):

                    word = [
                        int(
                            cur_buf.data
                            [strideUnit_idx]
                            [write_page_list[bm_col_idx]]
                            [wa]
                        )
                        for wa in range(msgPassEnv.P_r)
                    ]

                    dump_rows.append({
                        "STRD": strideUnit_idx,
                        f"page{write_page_list[bm_col_idx]}[{msgPassEnv.P_r-1}:0]":
                            list(reversed(word))
                    })

                print(
                    f"\nRRC={rrc_idx}"
                )

                print(
                    tabulate(
                        pd.DataFrame(dump_rows),
                        headers="keys",
                        tablefmt="heavy_grid",
                        showindex=False
                    )
                )

            # Step 2.8: Ping-pong page swap
            #print(
            #    f"BM[{bm_col_idx}] -> Ping-pong page swap between write and read for the subsequent layer's message-passing operation, "
            #    f"(read: page-{read_page_list[bm_col_idx]}, write: page-{write_page_list[bm_col_idx]}) -> "
            #    f"(read: page-{write_page_list[bm_col_idx]}, write: page-{read_page_list[bm_col_idx]})")
            read_page_list[bm_col_idx], write_page_list[bm_col_idx] = (
                write_page_list[bm_col_idx],
                read_page_list[bm_col_idx]
            )
