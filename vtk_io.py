"""ParaView output: VTK XML rectilinear-grid snapshots (.vtr) plus a .pvd
collection.

Two .vtr writers:
  * write_vtr        -- ASCII text (%.9g values, %.12g timestamps);
                        human-readable but slow for big grids.
  * write_vtr_binary -- VTK XML "appended raw" encoding, lossless float64,
                        ~100x faster to write and ~40% smaller; ParaView
                        opens both identically. Default for simulations.
"""
from __future__ import annotations

import os
import queue
import struct
import threading

import numpy as np


def write_vtr(path: str, e: np.ndarray, xc: np.ndarray, yc: np.ndarray):
    """e: (ny, nx) field slice; xc, yc: matching cell-center coordinates."""
    ny, nx = e.shape
    out = []
    out.append('<?xml version="1.0"?>\n')
    out.append('<VTKFile type="RectilinearGrid" version="0.1" '
               'byte_order="LittleEndian">\n')
    out.append(f'  <RectilinearGrid WholeExtent="0 {nx - 1} 0 {ny - 1} 0 0">\n')
    out.append(f'    <Piece Extent="0 {nx - 1} 0 {ny - 1} 0 0">\n')
    out.append('      <PointData Scalars="E">\n')
    out.append('        <DataArray type="Float64" Name="E" format="ascii">\n')
    for j in range(ny):  # VTK point order: x varies fastest
        out.append('          '
                   + ' '.join(f'{v:.9g}' for v in e[j]) + ' \n')
    out.append('        </DataArray>\n')
    out.append('      </PointData>\n')
    out.append('      <Coordinates>\n')
    out.append('        <DataArray type="Float64" Name="x" format="ascii">\n')
    out.append('          ' + ' '.join(f'{v:.9g}' for v in xc) + ' \n')
    out.append('        </DataArray>\n')
    out.append('        <DataArray type="Float64" Name="y" format="ascii">\n')
    out.append('          ' + ' '.join(f'{v:.9g}' for v in yc) + ' \n')
    out.append('        </DataArray>\n')
    out.append('        <DataArray type="Float64" Name="z" format="ascii">\n')
    out.append('          0\n')
    out.append('        </DataArray>\n')
    out.append('      </Coordinates>\n')
    out.append('    </Piece>\n')
    out.append('  </RectilinearGrid>\n')
    out.append('</VTKFile>\n')
    with open(path, 'w', newline='\n') as f:
        f.write(''.join(out))


def write_vtr_binary(path: str, e: np.ndarray, xc: np.ndarray,
                     yc: np.ndarray):
    """Same grid/field layout as write_vtr, but with the four data arrays
    stored as raw little-endian float64 blocks in an <AppendedData> section
    (each block prefixed by its UInt64 byte length, as VTK requires)."""
    ny, nx = e.shape
    blocks = [np.ascontiguousarray(a, dtype="<f8").tobytes()
              for a in (e, xc, yc, np.zeros(1))]
    offsets = []
    off = 0
    for b in blocks:
        offsets.append(off)
        off += 8 + len(b)

    head = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="RectilinearGrid" version="1.0" '
        'byte_order="LittleEndian" header_type="UInt64">\n'
        f'  <RectilinearGrid WholeExtent="0 {nx - 1} 0 {ny - 1} 0 0">\n'
        f'    <Piece Extent="0 {nx - 1} 0 {ny - 1} 0 0">\n'
        '      <PointData Scalars="E">\n'
        f'        <DataArray type="Float64" Name="E" format="appended" '
        f'offset="{offsets[0]}"/>\n'
        '      </PointData>\n'
        '      <Coordinates>\n'
        f'        <DataArray type="Float64" Name="x" format="appended" '
        f'offset="{offsets[1]}"/>\n'
        f'        <DataArray type="Float64" Name="y" format="appended" '
        f'offset="{offsets[2]}"/>\n'
        f'        <DataArray type="Float64" Name="z" format="appended" '
        f'offset="{offsets[3]}"/>\n'
        '      </Coordinates>\n'
        '    </Piece>\n'
        '  </RectilinearGrid>\n'
        '  <AppendedData encoding="raw">\n'
        '   _'
    )
    tail = '\n  </AppendedData>\n</VTKFile>\n'
    with open(path, 'wb') as f:
        f.write(head.encode('ascii'))
        for b in blocks:
            f.write(struct.pack('<Q', len(b)))
            f.write(b)
        f.write(tail.encode('ascii'))


class AsyncSnapshotWriter:
    """Overlaps snapshot output with GPU compute.

    submit() enqueues an async GPU->pinned-host copy plus a CUDA event and
    returns immediately; a background thread waits on the event and writes
    the file. The time loop only ever blocks in submit() when all `nslots`
    pinned buffers are still in flight (i.e. disk writing can't keep up).
    """

    def __init__(self, shape, writer, nslots: int = 4):
        import torch
        self._torch = torch
        self.writer = writer
        self.gpu_stage = torch.empty(shape, dtype=torch.float64,
                                     device="cuda")
        self.slots = [torch.empty(shape, dtype=torch.float64,
                                  pin_memory=True) for _ in range(nslots)]
        self.events = [torch.cuda.Event() for _ in range(nslots)]
        self.free: queue.Queue = queue.Queue()
        for i in range(nslots):
            self.free.put(i)
        self.work: queue.Queue = queue.Queue()
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, e_gpu, path: str, xc: np.ndarray, yc: np.ndarray):
        if self.error is not None:
            raise self.error
        i = self.free.get()
        # stage copy handles dtype cast and non-contiguous views on-GPU;
        # stream order makes reusing gpu_stage across snapshots safe
        self.gpu_stage.copy_(e_gpu, non_blocking=True)
        self.slots[i].copy_(self.gpu_stage, non_blocking=True)
        self.events[i].record()
        self.work.put((i, path, xc, yc))

    def _run(self):
        while True:
            item = self.work.get()
            if item is None:
                return
            i, path, xc, yc = item
            try:
                self.events[i].synchronize()
                self.writer(path, self.slots[i].numpy(), xc, yc)
            except Exception as exc:  # surface in the main thread
                self.error = exc
            self.free.put(i)

    def close(self):
        self.work.put(None)
        self.thread.join()
        if self.error is not None:
            raise self.error


def write_pvd(out_dir: str, snapshots: list[tuple[float, str]]):
    """snapshots: list of (physical time, .vtr file name)."""
    out = []
    out.append('<?xml version="1.0"?>\n')
    out.append('<VTKFile type="Collection" version="0.1" '
               'byte_order="LittleEndian">\n')
    out.append('  <Collection>\n')
    for t, name in snapshots:
        out.append(f'    <DataSet timestep="{t:.12g}" group="" part="0" '
                   f'file="{name}"/>\n')
    out.append('  </Collection>\n')
    out.append('</VTKFile>\n')
    with open(os.path.join(out_dir, 'E.pvd'), 'w', newline='\n') as f:
        f.write(''.join(out))
