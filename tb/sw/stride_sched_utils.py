import math
import numpy as np
import numpy.typing as npt
import pandas as pd
from typing import List
import gc
from collections import defaultdict
from dataclasses import dataclass, field
import pandas as pd
from tabulate import tabulate

@dataclass
class MsgPassBufferBlock:
    N_strd: int
    depth_per_strd: int
    P_r: int

    msgPass_buffer_page_dtype = np.dtype([
        ('stride_unit', np.uint32),
        ('rel_row_chunk', np.uint32),
        ('value', np.uint32)
    ])

    def __post_init__(self):
        # 3D list structure: data[N_strd][depth_per_strd][P_r]
        self.data = [
            [
                [
                    np.zeros((), dtype=self.msgPass_buffer_page_dtype)
                    for _ in range(self.P_r)
                ]
                for _ in range(self.depth_per_strd)
            ]
            for _ in range(self.N_strd)
        ]


class msgPass_buffer_ctrl:

    I_row_t = None

    def __init__(
        self,
        msgPass_sched: str,
        baseMatrix_row_num: int,
        baseMatrix_col_num: int,
        Z: int,
        N_rc: int,
        W_s: int,
        P_c: int,
        P_r: int,
        # Fix 1: Correct 2D list type annotation
        msgPass_buffer_wrapper: list[list[MsgPassBufferBlock]]
    ):
        self.msgPass_sched = msgPass_sched
        self.baseMatrix_row_num = baseMatrix_row_num
        self.baseMatrix_col_num = baseMatrix_col_num
        self.Z = Z # Lifting degree of the underlying QC-LDPC code

        self.N_fg = P_r
        self.N_rc = math.ceil(Z / self.N_fg)
        self.W_s = W_s
        self.N_strd = math.ceil(Z / (P_r * W_s))
        self.P_c = P_c
        self.P_r = P_r

        # Reference pointer to the environment's 2D buffer wrapper
        self.msgPass_buffer_wrapper = msgPass_buffer_wrapper

        # Layer-Shift ROM
        layerSh_rom_page_dtype_1 = np.dtype([
            ('stride_unit', np.int32),
            ('rel_row_chunk', np.int32)
        ])

        self.memBlk_page_depth = math.ceil(self.baseMatrix_col_num / self.P_c) * self.N_strd

        self.layShift_rom = np.zeros(
            shape=(
                self.P_c,
                self.W_s,
                self.baseMatrix_row_num,
                self.memBlk_page_depth
            ),
            dtype=np.int32
        )

        self.page_waddr_vec = np.zeros(
            shape=(
                self.P_c,
                self.W_s,
                self.baseMatrix_row_num,
                self.memBlk_page_depth
            ),
            dtype=layerSh_rom_page_dtype_1
        )

class msgPass_env:

    def __init__(
        self,
        S_i_j: List[List[int]], # 2D list of shift values for each base-matrix entry
        msgPass_sched: str,
        baseMatrix_row_num: int,
        baseMatrix_col_num: int,
        Z: int,
        W_s: int,
        P_c: int,
        P_r: int,
        depth_per_strd: int
    ):

        self.msgPass_sched = msgPass_sched
        self.baseMatrix_row_num = baseMatrix_row_num
        self.baseMatrix_col_num = baseMatrix_col_num
        self.Z = Z
        self.W_s = W_s
        self.P_c = P_c
        self.P_r = P_r
        self.depth_per_strd = depth_per_strd
        self.S_i_j = S_i_j

        # Check the configuration
        self.layer_num = len(S_i_j)  # Number of layers (rows in the base matrix)
        if self.layer_num != self.baseMatrix_row_num:
            raise ValueError(f"The number of layers ({self.layer_num}) must be equal to the number of base-matrix rows ({self.baseMatrix_row_num})")

        self.baseMatrix_col_num = len(S_i_j[0]) if self.layer_num > 0 else 0  # Number of columns in the base matrix

        self.N_fg = P_r
        self.N_rc = math.ceil(Z / self.N_fg)
        self.N_strd = math.ceil(Z / (P_r * W_s))

        # Control signals for message-passing operations
        self.l1bs_shamt_list = np.empty(shape=(self.layer_num, self.baseMatrix_col_num, self.Z), dtype=np.uint32)
        self.l1bs_shamt_list_packed = np.empty(shape=(self.baseMatrix_row_num, self.baseMatrix_col_num, self.N_strd, self.W_s), dtype=np.uint32)
        self.l2bs_ctrl_list_packed = np.empty(shape=(self.baseMatrix_row_num, self.baseMatrix_col_num, self.N_strd, self.W_s), dtype=np.uint32)
        self.msgPass_raddr_list_packed = np.empty(shape=(self.baseMatrix_row_num, self.baseMatrix_col_num, self.N_strd, self.W_s), dtype=np.uint32)
        self.strideUnit_idx_list_packed = np.empty(shape=(self.baseMatrix_row_num, self.baseMatrix_col_num, self.N_strd, self.W_s), dtype=np.uint32)
        self.rrc_idx_list_packed = np.empty(shape=(self.baseMatrix_row_num, self.baseMatrix_col_num, self.N_strd, self.W_s), dtype=np.uint32)
        bs_segment_alloc_type = np.dtype([
            ('stride_unit', np.uint32),
            ('abs_row_chunk', np.uint32),
            ('rel_row_chunk', np.uint32),
            ('word_addr', np.uint32)
        ])

        msgPass_ctrl_trans = np.dtype([
            ('segment_alloc', bs_segment_alloc_type),
            ('l1bs_shamt', np.uint32),
            ('l2bs_shamt', np.uint32)
        ])

        self.baseMatrix_segment_alloc = np.empty(
            self.Z,
            dtype=bs_segment_alloc_type
        )

        # Paremeter check
        if self.N_strd*self.W_s != self.N_rc:
            raise ValueError(f"Number of stride units times number of relative row chunks must be equal to the number of absolute row chunks.\nActual settings: {self.N_strd}*{self.W_s}={self.N_strd*self.W_s}")
        else:
            self.baseMatrix_segment_alloc_packed = np.empty(shape=(self.N_strd, self.W_s, self.P_r), dtype=np.uint32)

#        self.msgPass_ctrl_rom = [
#            [
#                (
#                    self.baseMatrix_segment_alloc[t],
#                    self.l1bs_shamt_list[t],
#                    self.l2bs_shamt_list[t]
#                )
#                for t in range(self.W_s)
#            ]
#            for _ in range(self.P_c)
#        ]

        # Instantiate 2D array of MsgPassBufferBlock with Shape = (P_c, W_s)
        self.msgPass_buffer_wrapper = [
            [
                MsgPassBufferBlock(
                    N_strd=self.N_strd,
                    depth_per_strd=self.depth_per_strd,
                    P_r=self.P_r
                )
                for _ in range(self.W_s)
            ]
            for _ in range(self.P_c)
        ]

        # Pass the reference to msgPass_buffer_ctrl
        self.msgPass_buffer_ctrl = msgPass_buffer_ctrl(
            msgPass_sched=self.msgPass_sched,
            baseMatrix_row_num=self.baseMatrix_row_num,
            baseMatrix_col_num=self.baseMatrix_col_num,
            Z=self.Z,
            N_rc=self.N_rc,
            W_s=self.W_s,
            P_c=self.P_c,
            P_r=self.P_r,
            msgPass_buffer_wrapper=self.msgPass_buffer_wrapper
        )

    def abs_row_chunk_idx_gen(self, t: int) -> int:
        """Calculates the absolute row-chunk index I^{arc}_{t, i, j}."""
        if t >= self.Z:
            raise ValueError(f"The t: {t} >= Z: {self.Z}")

        if self.msgPass_sched == "stride_sched":
            I_arc = t % self.N_rc
            return I_arc
        else:
            raise ValueError("Unsupported message-passing scheduling scheme: " + self.msgPass_sched)

    def strd_idx_gen(self, abs_rc_idx: int) -> int:
        """Calculates the stride-unit index I^{strd}_{t, i, j}."""
        return math.floor(abs_rc_idx / self.W_s)

    def rel_row_chunk_idx_gen(self, abs_rc_idx: int) -> int:
        """Calculates the relative row-chunk index I^{rrc}_{t, i, j}."""
        return abs_rc_idx % self.W_s

    def word_addr_gen(self, t: int) -> int:
        """Calculates the intra-chunk offset / word address."""
        if t >= self.Z:
            raise ValueError(f"The t: {t} >= Z: {self.Z}")

        if self.msgPass_sched == "stride_sched":
            word_addr = math.floor(t / self.N_rc) % self.P_r
            if word_addr < 0 or word_addr >= self.P_r:
                raise ValueError(f"A valid word address must be within [0, {self.P_r - 1}]")
            else:
                return word_addr
        else:
            raise ValueError("Unsupported message-passing scheduling scheme: " + self.msgPass_sched)

    # To determine the mapping of every codebit to stride unit, row chunk, and order address
    def msg_segment_config(self):
        # Linearly label the codebit indices from 0 to Z-1
        # Note: The codebit labelled by 0, corresponds to the only nonzero element in the first row of the underlying submatrix
        codebit_idx_list = [t for t in range(self.Z)]

        for msg_idx, msg_val in enumerate(codebit_idx_list):
            abs_rc_idx = self.abs_row_chunk_idx_gen(t=msg_idx)
            stride_unit_idx = self.strd_idx_gen(abs_rc_idx=abs_rc_idx)
            rrc_idx = self.rel_row_chunk_idx_gen(abs_rc_idx=abs_rc_idx)
            w_addr = self.word_addr_gen(t=msg_idx)

            self.baseMatrix_segment_alloc[msg_idx] = (stride_unit_idx, abs_rc_idx, rrc_idx, w_addr)

    def find_next_layer_id(self, cur_layer_id, bm_col_idx):
        """
        Find the first non-"-1" entry in column bm_col_idx after layer_id,
        searching circularly through S_i_j.
    
        Raises:
            ValueError: If no non-zero entry is found before returning to layer_id.
        """
   
        next_idx = next(
            (
                (cur_layer_id + i) % self.layer_num
                for i in range(1, self.layer_num)
                if self.S_i_j[(cur_layer_id + i) % self.layer_num][bm_col_idx] != -1
            ),
            None,
        )
    
        if next_idx is None:
            raise ValueError(
                f"Invalid S_i_j configuration: no non-zero entry found in "
                f"column {bm_col_idx} after layer {cur_layer_id} before wrapping "
                f"back to itself."
            )
    
        return next_idx

    def l1bs_shamt_dump(
            self,
            layer_id:int,
            bm_col_idx: int,
            fold_en: bool = False # True: Fold all shamts of one row chunk into one line; False: Print shamt codebit by codebit
        ):

        if fold_en==True:
            rows = []
            for su_idx, stride_unit in enumerate(self.baseMatrix_segment_alloc_packed):
                for rrc_idx, word in enumerate(stride_unit):
                    l1bs_shamt = self.l1bs_shamt_list_packed[layer_id][bm_col_idx][su_idx][rrc_idx]
                    rows.append({
                        "Base-Matrix Column": bm_col_idx,
                        "Layer": layer_id,
                        "Stride Unit": su_idx,
                        "Relative Row Chunk": rrc_idx,
                        f"word[{self.P_r-1}:0]": list(reversed(word)),
                        f"L1BS shamt": l1bs_shamt
                    })

            df = pd.DataFrame(rows)
            print(
                tabulate(
                    df,
                    headers="keys",
                    tablefmt="heavy_grid",
                    showindex=True
                )
            )
        else:
            for codebit_idx in range(self.Z):
                arc_idx = self.arc_idx_list[layer_id][bm_col_idx][codebit_idx]
                rrc_idx = self.rrc_idx_list[layer_id][bm_col_idx][codebit_idx]
                l1bs_shamt = self.l1bs_shamt_list[layer_id][bm_col_idx][codebit_idx]
                print(f"codebit[{codebit_idx}]\t] @ base-matrix column {bm_col_idx}, layer {layer_id} -> Abs RC: {arc_idx},\tRel RC: {rrc_idx},\tL1BS shamt: {l1bs_shamt}")
    
    def pack_l1bs_shamt(self):
        """
        To pack the L1BS shamt parameters from a message-index-wise list to
        a layer-rrc-wise list
    
        Raises:
            None
        """
        for layer in range(self.layer_num):
            for bm_col in range(self.baseMatrix_col_num):
                for codebit_idx in range(self.N_rc):
                    strideUnit_idx = self.strideUnit_idx_list[layer][bm_col][codebit_idx]
                    rrc_idx = self.rrc_idx_list[layer][bm_col][codebit_idx]
                    
                    l1bs_shamt = self.l1bs_shamt_list[layer][bm_col][codebit_idx]
                    self.l1bs_shamt_list_packed[layer][bm_col][strideUnit_idx][rrc_idx] = l1bs_shamt

                    self.strideUnit_idx_list_packed[layer][bm_col][strideUnit_idx][rrc_idx] = strideUnit_idx
                    self.rrc_idx_list_packed[layer][bm_col][strideUnit_idx][rrc_idx] = rrc_idx
                                
    def l1bs_shamt_gen(self):
        self.arc_idx_list = np.empty(shape=(self.layer_num, self.baseMatrix_col_num, self.Z), dtype=np.uint32)
        self.strideUnit_idx_list =  np.empty(shape=(self.layer_num, self.baseMatrix_col_num, self.Z), dtype=np.uint32)
        self.rrc_idx_list = np.empty(shape=(self.layer_num, self.baseMatrix_col_num, self.Z), dtype=np.uint32)
        self.word_addr_list = np.empty(shape=(self.layer_num, self.baseMatrix_col_num, self.Z), dtype=np.uint32)
        for bm_col_idx in range(self.baseMatrix_col_num):
            #print(f"base-matrix column: {bm_col_idx}")

            for layer_id in range(self.layer_num):
                for codebit_idx in range(self.Z):
                    S_hat = self.Z-self.S_i_j[layer_id][bm_col_idx]
                    
                    # Calculate the absolute row-chunk ID of the codebit[ codebit_idx ] @ target base-matrix's row and column
                    arc_idx =(S_hat+codebit_idx) % self.N_rc
                    self.arc_idx_list[layer_id][bm_col_idx][codebit_idx] = arc_idx

                    # Calculate the stride unit ID of the codebit[ codebit_idx ] @ target base-matrix's row and column
                    strideUnit_idx = math.floor(arc_idx / self.W_s)
                    self.strideUnit_idx_list[layer_id][bm_col_idx][codebit_idx] = strideUnit_idx

                    # Calculate the relative row-chunk ID of the codebit[ codebit_idx ] @ target base-matrix's row and column
                    rrc_idx = arc_idx % self.W_s
                    self.rrc_idx_list[layer_id][bm_col_idx][codebit_idx] = rrc_idx

                    # Calculate the word address of the codebit [ codebit_idx ] @ target base-matrix's row and column
                    word_addr = math.floor(((S_hat+codebit_idx) / self.N_rc) % self.P_r)
                    self.word_addr_list[layer_id][bm_col_idx][codebit_idx] = word_addr

            for layer_id in range(self.layer_num):
                cur_arc_idx = None
                for codebit_idx in range(self.Z):
                    current_layer_id = layer_id
                    next_layer_id = self.find_next_layer_id(cur_layer_id=current_layer_id, bm_col_idx=bm_col_idx)
                    #print(f"cur_layer: {current_layer_id}, next_layer: {next_layer_id}, bm_col_idx: {bm_col_idx}, codebit_idx: {codebit_idx}")

                    current_word_idx = self.word_addr_list[current_layer_id][bm_col_idx][codebit_idx]
                    next_word_idx = self.word_addr_list[next_layer_id][bm_col_idx][codebit_idx]
                    word_addr_diff = np.int32(next_word_idx)-np.int32(current_word_idx)
                    l1bs_shamt =  word_addr_diff if word_addr_diff>=0 else self.P_r+word_addr_diff
                    self.l1bs_shamt_list[layer_id][bm_col_idx][codebit_idx] = l1bs_shamt                    

        # Sanity check: Ensure that all messages within a absolute row chunk (arc_idx) have the same L1BS shift amount
        for bm_col_idx in range(self.baseMatrix_col_num):
            for layer_id in range(self.layer_num):
                for arc_idx in range(self.N_rc):
                    l1bs_shamt_set = set()
                    for codebit_idx in range(self.Z):
                        if self.arc_idx_list[layer_id][bm_col_idx][codebit_idx] == arc_idx:
                            l1bs_shamt_set.add(self.l1bs_shamt_list[layer_id][bm_col_idx][codebit_idx])

                    if len(l1bs_shamt_set) > 1:
                        raise ValueError(
                            f"Inconsistent L1BS shift amounts found in layer {layer_id}, "
                            f"base-matrix column {bm_col_idx}, absolute row chunk {arc_idx}: "
                            f"{l1bs_shamt_set}. All messages within a row chunk must have the same shift amount."
                        )

    def l2bs_ctrl_gen(
        self,
        layer_id:int,
        bm_col_idx: int
    ):
        # To get the preceding layer index considering that the base matrix may not be a fully non-"-1" matrix
        base_matrix = self.S_i_j[:][bm_col_idx]
        found_prev_layer = False
        prev_layer_id = layer_id
        while found_prev_layer==False:
            if layer_id==0:
                prev_layer_id = self.layer_num-1
            else:
                prev_layer_id = layer_id-1

            if base_matrix[prev_layer_id] != -1:
                break
            else:
                pass

        is_matched = False
        for codebit_idx in range(self.N_rc):
            cur_strideUnit_idx = self.strideUnit_idx_list[layer_id][bm_col_idx][codebit_idx]
            cur_rrc_idx =  self.rrc_idx_list[layer_id][bm_col_idx][codebit_idx]

            # Cyclic-permuted (prev_strideUnit_idx, prev_rrc_idx)-th message set at previous layer is stored at
            # the memory-mapping location of (cur_strideUnit_idx, cur_rrc_idx) for the current layer to read
            prev_strideUnit_idx = self.strideUnit_idx_list[prev_layer_id][bm_col_idx][codebit_idx]
            prev_rrc_idx =  self.rrc_idx_list[prev_layer_id][bm_col_idx][codebit_idx]

            self.l2bs_ctrl_list_packed[layer_id][bm_col_idx][cur_strideUnit_idx][cur_rrc_idx] = prev_rrc_idx
            self.msgPass_raddr_list_packed[layer_id][bm_col_idx][cur_strideUnit_idx][cur_rrc_idx] = prev_strideUnit_idx

    def l2bs_ctrl_dump(
        self,
        layer_id: int,
        bm_col_idx: int
    ):
        """
        Dump L2BS control table.

        Entry format:
            (msgPass_raddr, l2bs_ctrl)

        where
            msgPass_raddr : Source stride-unit index
            l2bs_ctrl     : Source relative row-chunk index

        For a target destination location
            (strideUnit_idx, rrc_idx)

        the entry
            (src_strideUnit_idx, src_rrc_idx)

        indicates which message-pass buffer should be
        selected by the L2BS multiplexer.
        """

        rows = []
        for strideUnit_idx in range(self.N_strd):
            row = {}
            for rrc_idx in range(self.W_s):

                src_strideUnit_idx = (
                    self.msgPass_raddr_list_packed
                    [layer_id]
                    [bm_col_idx]
                    [strideUnit_idx]
                    [rrc_idx]
                )

                src_rrc_idx = (
                    self.l2bs_ctrl_list_packed
                    [layer_id]
                    [bm_col_idx]
                    [strideUnit_idx]
                    [rrc_idx]
                )

                row[f"Relative Row-Chunk Processing Block[{rrc_idx}]"] = (
                    f"({src_strideUnit_idx},{src_rrc_idx})"
                )

            rows.append(
                pd.Series(
                    row,
                    name=f"strd[{strideUnit_idx}]"
                )
            )

        df = pd.DataFrame(rows)
        print("=" * 120)
        print(
            f"L2BS Control Table "
            f"(Layer={layer_id}, BM_Col={bm_col_idx})"
        )
        print(
            "Entry = (msgPass_raddr, l2bs_ctrl)"
        )
        print(
            "      = (Source Stride Unit Index, Source Relative Row-Chunk Index)"
        )
        print(
            "Rows   : Schedule of the Stride Units"
        )
        print(
            "Columns: Relative Row-Chunk Processing Unit"
        )
        print("=" * 120)

        print(
            tabulate(
                df,
                headers="keys",
                showindex=True,
                tablefmt="grid"
            )
        )
        print("=" * 120)

    #---------------------------------------------------------------------------------------------------
    # For verification only
    #---------------------------------------------------------------------------------------------------
    def pack_bm_segment_alloc(self):
            """
            Fold message indices into words according to
            (stride_unit, abs_row_chunk, rel_row_chunk).
        
            Result (no return):
                self.baseMatrix_segment_alloc is packed to:
                self.baseMatrix_segment_alloc_packed[(su, rrc, wa)] = [msg_idx0, msg_idx1, ...]
            """
            for msg_idx in range(self.Z):
                seg = self.baseMatrix_segment_alloc[msg_idx]
                su  = int(seg['stride_unit'])
                #arc = int(seg['abs_row_chunk'])
                rrc = int(seg['rel_row_chunk'])
                wa = int(seg['word_addr'])
            
                self.baseMatrix_segment_alloc_packed[su][rrc][wa]=msg_idx

    def bm_segment_alloc_dump(self):
        rows = []

        for su_idx, stride_unit in enumerate(self.baseMatrix_segment_alloc_packed):
            for rrc_idx, word in enumerate(stride_unit):
                rows.append({
                    "Stride Unit": su_idx,
                    "Relative Row Chunk": rrc_idx,
                    f"word[{self.P_r-1}:0]": list(reversed(word))
                })

        df = pd.DataFrame(rows)
        print(
            tabulate(
                df,
                headers="keys",
                tablefmt="heavy_grid",
                showindex=True
            )
        )
                    
                        