"""
tsc_power.py -- GPU energy measurement through NVML.

  * a background thread samples power and utilisation; energy is the trapezoidal integral of the samples;
  * the hardware energy counter (nvmlDeviceGetTotalEnergyConsumption) is read at the start and end of every segment and
    is preferred when the GPU has one, because it does not depend on sampling gaps;
  * device_index is the CUDA index: with CUDA_VISIBLE_DEVICES set, the GPU of this job is measured and not GPU 0.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import pynvml


@dataclass
class PowerRecord:
    name: str
    energy_joules: float
    avg_power_watts: float
    duration_s: float
    num_tokens: int = 0
    energy_active_joules: float = 0.0
    energy_idle_joules: float = 0.0
    active_ratio: float = 0.0  # active_time / duration
    avg_util_gpu: float = 0.0  # time-weighted average util (%)
    util_threshold: float = 0.0
    energy_counter_joules: float = 0.0   # NVML hardware energy counter delta (0 if unsupported)
    gpu_uuid: str = ""
    gpu_pci_bus_id: str = ""


@dataclass
class SegmentRecord:
    name: str
    step_start: int
    step_end: int
    start_t: float
    end_t: float
    duration_s: float
    energy_j: float                        # trapezoidal integral over samples
    energy_counter_j: Optional[float]      # NVML counter delta (None if unsupported)
    avg_power_w: float
    num_tokens: int
    first_step_s: float                    # wall time of first opt step in segment
    meta: Optional[dict]


def _decode(s):
    return s.decode() if isinstance(s, bytes) else str(s)


def _torch_cuda_uuid(cuda_index: int) -> Optional[str]:
    """UUID of torch's cuda:<cuda_index>, if torch exposes it (>= 2.1)."""
    try:
        import torch  # local import: the monitor must not hard-depend on torch
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(cuda_index)
        u = getattr(props, "uuid", None)
        if u is None:
            return None
        u = str(u)
        return u if u.startswith("GPU-") else f"GPU-{u}"
    except Exception:
        return None


def resolve_nvml_handle(device_index: int = 0):
    """Return (handle, how) for CUDA device ``device_index``.

    Resolution order:
      1. torch's device UUID -> nvmlDeviceGetHandleByUUID (exact, independent of
         enumeration order)
      2. CUDA_VISIBLE_DEVICES entry ``device_index`` (integer -> physical index,
         'GPU-...'/'MIG-...' -> UUID)
      3. physical index ``device_index``
    """
    uuid = _torch_cuda_uuid(device_index)
    if uuid is not None:
        try:
            return pynvml.nvmlDeviceGetHandleByUUID(uuid.encode()), f"torch uuid {uuid}"
        except Exception:
            try:
                return pynvml.nvmlDeviceGetHandleByUUID(uuid), f"torch uuid {uuid}"
            except Exception:
                pass

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        entries = [e.strip() for e in cvd.split(",") if e.strip()]
        if device_index < len(entries):
            e = entries[device_index]
            try:
                if e.startswith(("GPU-", "MIG-")):
                    try:
                        return pynvml.nvmlDeviceGetHandleByUUID(e.encode()), f"CUDA_VISIBLE_DEVICES uuid {e}"
                    except Exception:
                        return pynvml.nvmlDeviceGetHandleByUUID(e), f"CUDA_VISIBLE_DEVICES uuid {e}"
                return pynvml.nvmlDeviceGetHandleByIndex(int(e)), f"CUDA_VISIBLE_DEVICES index {e}"
            except Exception:
                pass

    return pynvml.nvmlDeviceGetHandleByIndex(device_index), f"physical index {device_index} (fallback)"


class PowerMonitor:
    def __init__(self, device_index: int = 0, verbose: bool = True):
        self.device_index = device_index
        pynvml.nvmlInit()
        self.handle, how = resolve_nvml_handle(device_index)
        self.records: List[PowerRecord] = []
        self._segments: List[SegmentRecord] = []
        self._active_samples: List[Tuple[float, float, float]] = []
        # Current segment tracking
        self._seg_name: Optional[str] = None
        self._seg_step_start: int = 0
        self._seg_start_t: float = 0.0
        self._seg_counter_start: Optional[float] = None
        self._seg_first_step_done_t: Optional[float] = None
        self._seg_meta: Optional[dict] = None

        self.gpu_name = ""
        self.gpu_uuid = ""
        self.gpu_pci_bus_id = ""
        try:
            self.gpu_name = _decode(pynvml.nvmlDeviceGetName(self.handle))
            self.gpu_uuid = _decode(pynvml.nvmlDeviceGetUUID(self.handle))
            self.gpu_pci_bus_id = _decode(pynvml.nvmlDeviceGetPciInfo(self.handle).busId)
        except Exception:
            pass

        # Energy counter support probe
        self._counter_ok = True
        try:
            self._read_energy_counter_j()
        except Exception:
            self._counter_ok = False

        if verbose:
            print(f"[PowerMonitor] cuda:{device_index} -> {self.gpu_name} "
                  f"bus={self.gpu_pci_bus_id} uuid={self.gpu_uuid} (via {how}; "
                  f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}; "
                  f"energy counter {'yes' if self._counter_ok else 'no'})", flush=True)

    def _read_power(self) -> float:
        power_mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)  # mW
        return power_mw / 1000.0

    def _read_util_gpu(self) -> float:
        # Utilization rates are in %
        util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
        return float(util.gpu)

    def _read_energy_counter_j(self) -> float:
        # mJ since driver load (Volta+)
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0

    # ------------------------------------------------------------------ segment API
    def mark_segment_start(self, name: str, step: int, meta: Optional[dict] = None):
        """Start a new segment. Auto-closes any open segment first."""
        if self._seg_name is not None:
            self._close_segment(step, num_tokens=0)
        self._seg_name = name
        self._seg_step_start = step
        self._seg_start_t = time.time()
        self._seg_first_step_done_t = None
        self._seg_meta = meta
        self._seg_counter_start = None
        if self._counter_ok:
            try:
                self._seg_counter_start = self._read_energy_counter_j()
            except Exception:
                pass

    def mark_first_step_done(self):
        """Record the wall time of the first opt step in the current segment."""
        if self._seg_name is not None and self._seg_first_step_done_t is None:
            self._seg_first_step_done_t = time.time()

    def mark_segment_end(self, step: int, num_tokens: int = 0):
        """Close the current segment and append to _segments."""
        if self._seg_name is not None:
            self._close_segment(step, num_tokens)

    def _close_segment(self, step_end: int, num_tokens: int):
        end_t = time.time()
        start_t = self._seg_start_t
        duration = max(end_t - start_t, 1e-6)

        energy_j = self._integrate_samples(start_t, end_t)

        energy_counter_j: Optional[float] = None
        if self._seg_counter_start is not None:
            try:
                energy_counter_j = self._read_energy_counter_j() - self._seg_counter_start
            except Exception:
                pass

        avg_power = energy_j / duration if duration > 0 else 0.0

        first_step_s = 0.0
        if self._seg_first_step_done_t is not None:
            first_step_s = self._seg_first_step_done_t - start_t

        self._segments.append(SegmentRecord(
            name=self._seg_name,
            step_start=self._seg_step_start,
            step_end=step_end,
            start_t=start_t,
            end_t=end_t,
            duration_s=duration,
            energy_j=energy_j,
            energy_counter_j=energy_counter_j,
            avg_power_w=avg_power,
            num_tokens=num_tokens,
            first_step_s=first_step_s,
            meta=self._seg_meta,
        ))
        self._seg_name = None

    def _integrate_samples(self, t_start: float, t_end: float) -> float:
        """Trapezoidal integration of power samples in [t_start, t_end]."""
        energy = 0.0
        samples = self._active_samples
        n = len(samples)
        if n < 2:
            return energy
        # Find first sample >= t_start (binary search would be faster but
        # list.append is the bottleneck, not this)
        i0 = 0
        while i0 < n and samples[i0][0] < t_start:
            i0 += 1
        if i0 > 0:
            i0 -= 1  # include the sample just before t_start for interpolation
        for idx in range(i0, n - 1):
            t1, p1, _ = samples[idx]
            t2, p2, _ = samples[idx + 1]
            # Clip to [t_start, t_end]
            if t2 <= t_start:
                continue
            if t1 >= t_end:
                break
            t1c = max(t1, t_start)
            t2c = min(t2, t_end)
            dt = t2c - t1c
            if dt <= 0:
                continue
            # Linear interpolation for clipped boundaries
            span = t2 - t1
            if span > 0:
                frac1 = (t1c - t1) / span
                frac2 = (t2c - t1) / span
                p_at_t1c = p1 + (p2 - p1) * frac1
                p_at_t2c = p1 + (p2 - p1) * frac2
            else:
                p_at_t1c = p1
                p_at_t2c = p2
            energy += (p_at_t1c + p_at_t2c) * 0.5 * dt
        return energy

    @contextmanager
    def monitor_step(
            self,
            name: str,
            num_tokens: int = 0,
            interval_s: float = 0.01,
            util_threshold: float = 5.0,
    ):
        start_t = time.time()
        e_counter_start = self._read_energy_counter_j() if self._counter_ok else None
        # Samples go to the instance list so segments can access them
        samples_start_idx = len(self._active_samples)
        stop = threading.Event()

        def sampler():
            try:
                while not stop.is_set():
                    t = time.time()
                    p = self._read_power()
                    u = self._read_util_gpu()
                    self._active_samples.append((t, p, u))
                    stop.wait(interval_s)
            except Exception:
                pass

        th = threading.Thread(target=sampler, daemon=True)
        th.start()

        try:
            yield
        finally:
            # Auto-close any open segment
            if self._seg_name is not None:
                self._close_segment(self._seg_step_start, num_tokens=0)

            stop.set()
            th.join(timeout=1.0)

            end_t = time.time()
            e_counter = 0.0
            if e_counter_start is not None:
                try:
                    e_counter = self._read_energy_counter_j() - e_counter_start
                except Exception:
                    e_counter = 0.0

            samples = self._active_samples
            # ensure we have at least start/end points
            if len(samples) <= samples_start_idx:
                samples.append((start_t, self._read_power(), self._read_util_gpu()))
                samples.append((end_t, self._read_power(), self._read_util_gpu()))
            else:
                samples.append((end_t, self._read_power(), self._read_util_gpu()))

            # integrate (trapezoidal), split by utilization threshold
            energy_total_j = 0.0
            energy_active_j = 0.0
            energy_idle_j = 0.0
            active_time_s = 0.0
            util_time_sum = 0.0

            for i in range(samples_start_idx, len(samples) - 1):
                t1, p1, u1 = samples[i]
                t2, p2, u2 = samples[i + 1]
                dt = max(t2 - t1, 0.0)
                if dt <= 0.0:
                    continue

                p_avg = (p1 + p2) * 0.5
                u_avg = (u1 + u2) * 0.5

                e = p_avg * dt
                energy_total_j += e
                util_time_sum += u_avg * dt

                if u_avg >= util_threshold:
                    energy_active_j += e
                    active_time_s += dt
                else:
                    energy_idle_j += e

            duration_s = max(end_t - start_t, 1e-6)
            avg_power = energy_total_j / duration_s
            avg_util = util_time_sum / duration_s
            active_ratio = active_time_s / duration_s

            self.records.append(
                PowerRecord(
                    name=name,
                    energy_joules=energy_total_j,
                    avg_power_watts=avg_power,
                    duration_s=duration_s,
                    num_tokens=int(num_tokens),
                    energy_active_joules=energy_active_j,
                    energy_idle_joules=energy_idle_j,
                    active_ratio=active_ratio,
                    avg_util_gpu=avg_util,
                    util_threshold=float(util_threshold),
                    energy_counter_joules=float(e_counter),
                    gpu_uuid=self.gpu_uuid,
                    gpu_pci_bus_id=self.gpu_pci_bus_id,
                )
            )

    def _downsample_samples(self, target_interval: float = 0.1):
        """Downsample _active_samples to ~target_interval seconds."""
        if not self._active_samples:
            return []
        out = [self._active_samples[0]]
        last_t = self._active_samples[0][0]
        for s in self._active_samples[1:]:
            if s[0] - last_t >= target_interval:
                out.append(s)
                last_t = s[0]
        if out[-1] is not self._active_samples[-1]:
            out.append(self._active_samples[-1])
        return out

    def export_records(self, path: str):
        ds = self._downsample_samples(0.1)
        data = {
            "records": [asdict(r) for r in self.records],
            "segments": [asdict(s) for s in self._segments],
            "samples": [[round(t, 4), round(p, 1), round(u, 1)] for t, p, u in ds],
            "gpu_uuid": self.gpu_uuid,
            "gpu_pci_bus_id": self.gpu_pci_bus_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def __del__(self):
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def print_energy_segment(monitor):
    seg = monitor._segments[-1]
    j_per_step = seg.energy_j / max(seg.step_end - seg.step_start, 1)
    counter_str = f"{seg.energy_counter_j:.0f}" if seg.energy_counter_j is not None else "na"
    print(f"[Energy] seg={seg.name} steps={seg.step_start}-{seg.step_end} "
          f"J={seg.energy_j:.0f} J/step={j_per_step:.1f} avg_W={seg.avg_power_w:.1f} "
          f"counter_J={counter_str} first_step_s={seg.first_step_s:.1f}", flush=True)
