"""Print the metrics we look at first from an Nsight Compute report.

    python scripts/ncu_summary.py profiles/gemm_kernels.ncu-rep

Needs `ncu` on PATH. Shows occupancy, memory throughput, shared-memory bank
conflicts and uncoalesced global accesses per kernel.
"""

import csv
import io
import subprocess
import sys

METRICS = {
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "SM %",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "DRAM %",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy %",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": "smem ld conflicts",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": "smem st conflicts",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct": "gld efficiency %",
    "launch__registers_per_thread": "regs/thread",
}


def main(path):
    out = subprocess.run(
        ["ncu", "--import", path, "--csv", "--page", "raw",
         "--metrics", ",".join(METRICS)],
        check=True, capture_output=True, text=True,
    ).stdout
    rows = list(csv.DictReader(io.StringIO(out)))
    for row in rows[1:]:  # first row holds units
        print(row.get("Kernel Name", "?")[:60])
        for key, label in METRICS.items():
            if key in row:
                print(f"  {label:<20} {row[key]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
