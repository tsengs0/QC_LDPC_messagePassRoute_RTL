import math
import numpy as np
import yaml
from dataclasses import dataclass
from typing import Any


@dataclass
class layer_shift_rom:
    """
    Layer-Shift ROM

    Memory Organization
    -------------------

    mem_blk[pc_idx][rrc_idx][addr]

    where

        pc_idx :
            Parallel base-matrix-column processing engine.

        rrc_idx :
            Relative row chunk index.

        addr :
            Column-region/layer/stride-unit address.

    Address Mapping
    ----------------

    addr =
        bm_col_region_idx * layer_num * N_strd
      + layer_id         * N_strd
      + strideUnit_idx

    Example

        ROM Group pc_idx = 0

            Column Region 0
                Layer 0
                    Stride 0
                    Stride 1
                    ...
                Layer 1
                ...

            Column Region 1
                Layer 0
                Layer 1
                ...

        ROM Group pc_idx = 1
            ...
    """

    
    W_s: int
    baseMatrix_col_num: int
    P_c: int
    bm_col_region_num: int # Number of base-matrix-column regions
    N_strd: int
    layer_num: int

    l1bs_shamt_width: int
    l2bs_sel_width: int
    write_back_addr_width: int

    ROM_ENTRY_DTYPE = np.dtype([
        ("l1bs_shamt", np.uint32),
        ("l2bs_sel",   np.uint32),
        ("write_back_addr",      np.uint32)
    ])

    def __post_init__(self):
        #
        # Depth of each ROM bank
        #
        self.depth_per_bank = (
            self.bm_col_region_num *
            self.layer_num *
            self.N_strd
        )

        #
        # mem_blk[pc_idx][rrc_idx][addr]
        #
        self.mem_blk = [
            [
                np.zeros(
                    self.depth_per_bank,
                    dtype=self.ROM_ENTRY_DTYPE
                )
                for _ in range(self.W_s)
            ]
            for _ in range(self.P_c)
        ]

    # ------------------------------------------------------------------
    # Address Generation
    # ------------------------------------------------------------------

    def rom_addr_gen(
        self,
        bm_col_region_idx: int,
        layer_id: int,
        strideUnit_idx: int
    ) -> int:

        addr = (

            bm_col_region_idx *
            self.layer_num *
            self.N_strd

            +

            layer_id *
            self.N_strd

            +

            strideUnit_idx

        )

        return addr

    # ------------------------------------------------------------------
    # Data Access
    # ------------------------------------------------------------------

    def write(
        self,
        pc_idx: int,
        rel_row_chunk_idx: int,
        bm_col_region_idx: int,
        layer_id: int,
        strideUnit_idx: int,
        l1bs_shamt: int,
        l2bs_sel: int,
        write_back_addr: int
    ) -> None:

        addr = self.rom_addr_gen(
            bm_col_region_idx=bm_col_region_idx,
            layer_id=layer_id,
            strideUnit_idx=strideUnit_idx
        )

        self.mem_blk[pc_idx][rel_row_chunk_idx][addr][
            "l1bs_shamt"
        ] = l1bs_shamt

        self.mem_blk[pc_idx][rel_row_chunk_idx][addr][
            "l2bs_sel"
        ] = l2bs_sel

        self.mem_blk[pc_idx][rel_row_chunk_idx][addr][
            "write_back_addr"
        ] = write_back_addr

    def read(
        self,
        pc_idx: int,
        rel_row_chunk_idx: int,
        bm_col_region_idx: int,
        layer_id: int,
        strideUnit_idx: int
    ):

        addr = self.rom_addr_gen(
            bm_col_region_idx=bm_col_region_idx,
            layer_id=layer_id,
            strideUnit_idx=strideUnit_idx
        )

        return self.mem_blk[
            pc_idx
        ][
            rel_row_chunk_idx
        ][
            addr
        ]

    # ------------------------------------------------------------------
    # Specification Generation
    # ------------------------------------------------------------------

    def _field_layout(self):

        field_layout = [
            {
                "name": "l1bs_shamt",
                "width": self.l1bs_shamt_width
            },
            {
                "name": "l2bs_sel",
                "width": self.l2bs_sel_width
            },
            {
                "name": "write_back_addr",
                "width": self.write_back_addr_width
            }
        ]

        bit_hi = (
            self.l1bs_shamt_width +
            self.l2bs_sel_width +
            self.write_back_addr_width-1
        )

        for field in field_layout:

            width = field["width"]

            field["msb"] = bit_hi
            field["lsb"] = bit_hi - width + 1

            bit_hi -= width

        return field_layout

    def build_hw_spec(self) -> dict[str, Any]:

        addr_width = (
            self.depth_per_bank - 1
        ).bit_length()

        data_width = (
            self.l1bs_shamt_width +
            self.l2bs_sel_width +
            self.write_back_addr_width
        )

        return {

            "memory_type":
                "layer_shift_rom",

            #
            # Top level hierarchy
            #
            "num_pc_groups":
                self.P_c,

            "banks_per_group":
                self.W_s,

            #
            # Organization
            #
            "column_region_num":
                self.bm_col_region_num,

            "layer_num":
                self.layer_num,

            "stride_unit_num":
                self.N_strd,

            #
            # Bank Size
            #
            "depth_per_bank":
                self.depth_per_bank,

            #
            # Bus Widths
            #
            "address_width":
                addr_width,

            "data_width":
                data_width,

            #
            # Entry Layout
            #
            "fields":
                self._field_layout(),

            #
            # Address Mapping
            #
            "pc_group_select":
                "pc_idx",

            "bank_select":
                "I_rrc",

            "address_mapping":
                (
                    "bm_col_region_idx * layer_num * N_strd + "
                    "layer_id * N_strd + "
                    "strideUnit_idx"
                ),

            #
            # Hierarchy Description
            #
            "layout":
            {
                "group_dimension":
                    "pc_idx",

                "bank_dimension":
                    "relative_row_chunk",

                "region_dimension":
                    "base_matrix_column_region",

                "sub_region_dimension":
                    "layer",

                "entry_dimension":
                    "stride_unit"
            }
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def print_hw_spec(self):

        spec = self.build_hw_spec()

        print("\n" + "=" * 80)
        print("Layer Shift ROM Specification")
        print("=" * 80)

        print(f"Memory Type        : {spec['memory_type']}")
        print(f"P_c Groups         : {spec['num_pc_groups']}")
        print(f"Banks/Group        : {spec['banks_per_group']}")
        print(f"Column Regions     : {spec['column_region_num']}")
        print(f"Layers             : {spec['layer_num']}")
        print(f"Stride Units       : {spec['stride_unit_num']}")
        print(f"Depth/Bank         : {spec['depth_per_bank']}")
        print(f"Address Width      : {spec['address_width']} bits")
        print(f"Data Width         : {spec['data_width']} bits")

        print("\nField Layout (MSB -> LSB)")
        print("-" * 80)

        for field in spec["fields"]:

            print(
                f"[{field['msb']:>2}:{field['lsb']:>2}] "
                f"{field['name']} "
                f"({field['width']} bits)"
            )

    def export_hw_spec(
        self,
        prj_name: str = "ieee_1890_2018"
    ):

        spec = self.build_hw_spec()

        yaml_file = (
            f"{prj_name}_layerShift_rom_spec.yaml"
        )

        with open(yaml_file, "w") as fd:

            yaml.safe_dump(
                spec,
                fd,
                sort_keys=False,
                default_flow_style=False
            )

        return yaml_file

