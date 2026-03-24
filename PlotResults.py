# -*- coding: utf-8 -*-
"""
Created on Tue Jul  2 09:49:29 2024

@author: sander
"""

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.dates as mdates
import json
import os


def _tail_time_axis(time_seq, n_expected, plot_data):
    """
    Match timestamps to plot_data rows (warm-up may advance time without logging rows).
    Returns (time_list, plot_data_array) with the same row count.
    """
    if plot_data is None or getattr(plot_data, 'size', 0) == 0:
        return [], plot_data
    tlist = list(time_seq) if time_seq is not None else []
    n_t = len(tlist)
    n_y = int(plot_data.shape[0])
    if n_y == 0:
        return [], plot_data
    if n_t >= n_y:
        return tlist[-n_y:], plot_data
    return tlist, plot_data[-n_t:, ...]


def _tail_match_1d(time_seq, y):
    """Align 1D samples y with the trailing part of time_seq (same logic as _tail_time_axis)."""
    y = np.asarray(y).ravel()
    n = int(y.size)
    if n == 0:
        return [], y
    tlist = list(time_seq) if time_seq is not None else []
    if len(tlist) >= n:
        return tlist[-n:], y
    return tlist, y[-len(tlist) :]


def _trim_hydraulic_overshoot(time_arr, plot_data, time_series, program_modes):
    """
    Dynamic quasi-steady: timestepDynamicHydraulic appends a stationary time even when it
    lands *after* ProgramModes.endTime if endTime is not aligned to stationaryTimeStep.
    That last snapshot uses loads/BCs for a clock time outside the intended horizon and
    often shows up as a spurious jump in m_i / p at the end of plots.
    Drop that trailing sample when plotting (does not change the simulation).
    """
    if getattr(program_modes, "TempratureCalculationMode", None) != "dynamic":
        return time_arr, plot_data
    end = getattr(program_modes, "endTime", None)
    dts = getattr(time_series, "datetimeStationary", None) or []
    if end is None or len(dts) == 0:
        return time_arr, plot_data
    if dts[-1] <= end:
        return time_arr, plot_data
    if len(time_arr) < 2 or plot_data is None or int(plot_data.shape[0]) < 2:
        return time_arr, plot_data
    return time_arr[:-1], plot_data[:-1, ...]


def _trim_1d_overshoot(time_arr, y, time_series, program_modes):
    """Same as _trim_hydraulic_overshoot for 1D series (e.g. HL1)."""
    if getattr(program_modes, "TempratureCalculationMode", None) != "dynamic":
        return time_arr, y
    end = getattr(program_modes, "endTime", None)
    dts = getattr(time_series, "datetimeStationary", None) or []
    if end is None or len(dts) == 0:
        return time_arr, y
    if dts[-1] <= end:
        return time_arr, y
    y = np.asarray(y).ravel()
    if len(time_arr) < 2 or y.size < 2:
        return time_arr, y
    return time_arr[:-1], y[:-1]


class PlotResult:
    
    def __init__(self,ProgramModes):
        self.T=[]
        self.m_i=[]
        self.m_consumer=[]
        self.p=[]
        self.T_s=[]
        self.HL1=[]
        self.HL2=[]
        self.PumpPower=[]
    def plotT(self, ax, TimeSeries, ProgramModes, node_indices=None, label_fn=None):
        """label_fn: optional callable(node_idx) -> str for legend entries."""
        arrayT = np.vstack(self.T)
        if node_indices is None or len(node_indices) == 0:
            node_indices = np.arange(arrayT.shape[1])
        
        plot_data = arrayT[:, node_indices]

        if ProgramModes.TempratureCalculationMode == 'default' or ProgramModes.TempratureCalculationMode == 'stationary':
            time_data, plot_data = _tail_time_axis(
                TimeSeries.datetimeStationary, arrayT.shape[0], plot_data
            )
        elif ProgramModes.TempratureCalculationMode == 'dynamic':
            # T is logged every dynamic step; warm-up may advance datetimeDynamic without logging T
            time_data, plot_data = _tail_time_axis(
                TimeSeries.datetimeDynamic, arrayT.shape[0], plot_data
            )
        else:
            time_data = []

        for i, node_idx in enumerate(node_indices):
            lbl = label_fn(node_idx) if label_fn is not None else f'Node {node_idx}'
            ax.plot(time_data, plot_data[:, i], label=lbl, drawstyle='steps-post')

        ax.set_title('Temperature Plot')
        ax.set_ylabel(r'Temperature in $°C$')
        ax.grid(True)
        
        if plot_data.size > 0:
            y_min, y_max = np.min(plot_data), np.max(plot_data)
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-9 else 0.1
            ax.set_ylim([y_min - padding, y_max + padding])

        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='x-small')

    def plotp(self, ax, TimeSeries, ProgramModes, node_indices=None, label_fn=None):
        arrayp = np.vstack(self.p)
        if node_indices is None or len(node_indices) == 0:
            node_indices = np.arange(arrayp.shape[1])
            
        plot_data = arrayp[:, node_indices]
        time_p, plot_data = _tail_time_axis(
            TimeSeries.datetimeStationary, arrayp.shape[0], plot_data
        )
        time_p, plot_data = _trim_hydraulic_overshoot(
            time_p, plot_data, TimeSeries, ProgramModes
        )
        for i, node_idx in enumerate(node_indices):
            lbl = label_fn(node_idx) if label_fn is not None else f'Node {node_idx}'
            ax.plot(time_p, plot_data[:, i], label=lbl, drawstyle='steps-post')

        ax.set_title('Pressure Plot')
        ax.set_ylabel(r'Pressure in $bar$')
        ax.grid(True)
        
        if plot_data.size > 0:
            y_min, y_max = np.min(plot_data), np.max(plot_data)
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-9 else 0.1
            ax.set_ylim([y_min - padding, y_max + padding])

        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='x-small')

    def plotm_i(self, ax, TimeSeries, ProgramModes, pipe_indices=None, label_fn=None):
        arraym_i = np.vstack(self.m_i)
        if pipe_indices is None or len(pipe_indices) == 0:
            pipe_indices = np.arange(arraym_i.shape[1])
            
        plot_data = arraym_i[:, pipe_indices]
        time_m, plot_data = _tail_time_axis(
            TimeSeries.datetimeStationary, arraym_i.shape[0], plot_data
        )
        time_m, plot_data = _trim_hydraulic_overshoot(
            time_m, plot_data, TimeSeries, ProgramModes
        )
        for i, pipe_idx in enumerate(pipe_indices):
            lbl = label_fn(pipe_idx) if label_fn is not None else f'Pipe {pipe_idx}'
            ax.plot(time_m, plot_data[:, i], label=lbl, drawstyle='steps-post')

        ax.set_title('Massflow Plot')
        ax.set_ylabel(r'Massflow in $\frac{kg}{s}$')
        ax.grid(True)

        if plot_data.size > 0:
            y_min, y_max = np.min(plot_data), np.max(plot_data)
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-9 else 0.1
            ax.set_ylim([y_min - padding, y_max + padding])

        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='x-small')
        
    def plotHeatLosses(self, ax, TimeSeries, ProgramModes):
        # Handle cases with no pumps or varying pump counts
        # HL1 contains the Total Heat Loss (sum of pipe heat losses)
        # PumpPower contains the vector of powers for each pump. If 0 pumps, it is empty.
        ts = TimeSeries.datetimeStationary

        if len(self.HL1) > 0:
            time_hl, hl_y = _tail_match_1d(ts, self.HL1)
            time_hl, hl_y = _trim_1d_overshoot(time_hl, hl_y, TimeSeries, ProgramModes)
            if len(time_hl) == len(hl_y):
                ax.plot(time_hl, hl_y, label='Total Heat Loss', drawstyle='steps-post', color='red')

        arrayPower = np.vstack(self.PumpPower) if len(self.PumpPower) > 0 else np.array([])
        n_hl = len(self.HL1)
        total_pump_power = np.zeros(n_hl)
        if arrayPower.size > 0 and arrayPower.shape[1] > 0:
            total_pump_power = np.sum(arrayPower, axis=1)
            time_pp, pp_y = _tail_match_1d(ts, total_pump_power)
            time_pp, pp_y = _trim_1d_overshoot(time_pp, pp_y, TimeSeries, ProgramModes)
            if len(time_pp) == len(pp_y):
                ax.plot(time_pp, pp_y, label='Total Pump Power', drawstyle='steps-post', color='green')
        elif n_hl > 0:
            time_z, z_y = _tail_match_1d(ts, total_pump_power)
            time_z, z_y = _trim_1d_overshoot(time_z, z_y, TimeSeries, ProgramModes)
            if len(time_z) == len(z_y):
                ax.plot(time_z, z_y, label='Total Pump Power (0)', drawstyle='steps-post', color='green')

        ax.set_title('Power & Heat Loss Plot')
        ax.set_ylabel(r'Power in $W$')
        ax.grid(True)
        # Auto-scale y-axis or set reasonable limits
        # ax.set_ylim(bottom=-50000, top=1000000) 
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='x-small')

    def plot_combined(self, TimeSeries, StaticData, ProgramModes, fom_key_data=None):
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(16, 9), constrained_layout=True)
        axes = axes.flatten()

        vor = np.atleast_1d(getattr(StaticData, 'vorlauf_SupplieNodes', np.array([], dtype=int))).astype(int).flatten()
        rue = np.atleast_1d(getattr(StaticData, 'ruecklauf_SupplieNodes', np.array([], dtype=int))).astype(int).flatten()
        sp = np.atleast_1d(getattr(StaticData, 'supply_pipes', np.array([], dtype=int))).astype(int).flatten()
        rp = np.atleast_1d(getattr(StaticData, 'return_pipes', np.array([], dtype=int))).astype(int).flatten()
        vor_s, rue_s, sp_s, rp_s = set(vor.tolist()), set(rue.tolist()), set(sp.tolist()), set(rp.tolist())

        # Always include supply / return station nodes, then legacy anchors + spread
        candidate_nodes = []
        candidate_nodes.extend([n for n in vor if 0 <= n < StaticData.nbNodes])
        candidate_nodes.extend([n for n in rue if 0 <= n < StaticData.nbNodes])
        candidate_nodes.extend([184, 185, 196])
        step = max(1, StaticData.nbNodes // 7)
        candidate_nodes.extend(list(range(0, StaticData.nbNodes, step)))

        valid_nodes = []
        seen = set()
        for n in candidate_nodes:
            if 0 <= n < StaticData.nbNodes and n not in seen:
                seen.add(n)
                valid_nodes.append(n)
        node_indices = np.array(valid_nodes[:14])

        # Pipes: include several supply- and return-net pipes, then a spread across the network
        candidate_pipes = []
        candidate_pipes.extend(sp[: min(5, len(sp))].tolist())
        candidate_pipes.extend(rp[: min(5, len(rp))].tolist())
        step_pipes = max(1, StaticData.nbPipes // 10)
        candidate_pipes.extend(np.arange(0, StaticData.nbPipes, step_pipes).tolist())
        pipe_seen = set()
        pipe_list = []
        for p in candidate_pipes:
            p = int(p)
            if 0 <= p < StaticData.nbPipes and p not in pipe_seen:
                pipe_seen.add(p)
                pipe_list.append(p)
        pipe_indices = np.array(pipe_list[:14])

        def node_label(n):
            if n in vor_s:
                return f'Node {n} (Vorlauf supply)'
            if n in rue_s:
                return f'Node {n} (Rücklauf return)'
            return f'Node {n}'

        def pipe_label(p):
            if p in sp_s:
                return f'Pipe {p} (supply net)'
            if p in rp_s:
                return f'Pipe {p} (return net)'
            return f'Pipe {p}'

        self.plotT(axes[0], TimeSeries, ProgramModes, node_indices=node_indices, label_fn=node_label)
        self.plotp(axes[1], TimeSeries, ProgramModes, node_indices=node_indices, label_fn=node_label)
        self.plotm_i(axes[2], TimeSeries, ProgramModes, pipe_indices=pipe_indices, label_fn=pipe_label)
        self.plotHeatLosses(axes[3], TimeSeries, ProgramModes)

        # Set xlabel only for the bottom row of subplots
        axes[2].set_xlabel('Time')
        axes[3].set_xlabel('Time')
        
        locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
        formatter = mdates.DateFormatter('%m-%d %H')
        for ax in axes:
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(formatter)

        fig.autofmt_xdate() # Rotates and aligns the x-axis labels
        plt.show()
    
    def plot_meas_sim(self,TimeSeries,LoadMeasValues,StaticData,ProgramModes,measType,no):
        plt.figure()
        if not LoadMeasValues.Data:
            print("No measurement data loaded to plot against.")
            return

        data_found = False
        target_akz = ""
        if measType == 'm':
            target_akz = StaticData.mMeasurements[no, 0] + 'XQ20'
            ValuesCalc = np.array([m[StaticData.mMeasurements[no, 1]] for m in self.m_i])
            TimeCalc = TimeSeries.datetimeStationary
        elif measType == 'T':
            target_akz = StaticData.TMeasurements[no, 0] + 'XQ01'
            ValuesCalc = np.array([T[StaticData.TMeasurements[no, 1]] for T in self.T])
            if ProgramModes.TempratureCalculationMode in ['default', 'stationary']:
                TimeCalc = TimeSeries.datetimeStationary
            else:
                TimeCalc = TimeSeries.datetimeDynamic
        elif measType == 'p':
            target_akz = StaticData.pMeasurements[no, 0] + 'XQ01'
            ValuesCalc = np.array([p[StaticData.pMeasurements[no, 1]] for p in self.p])
            TimeCalc = TimeSeries.datetimeStationary

        for data_set in LoadMeasValues.Data:
            for entry in data_set:
                if entry.get("AKZ") == target_akz:
                    ValuesMeas = entry['value']
                    TimeMeas = entry['time']
                    if measType == 'm':
                        ValuesMeas = ValuesMeas / 3.6
                    
                    plt.plot(TimeMeas, ValuesMeas, label=f'Measured ({target_akz})')
                    data_found = True
                    break
            if data_found:
                        break
                    
        if not data_found:
            print(f"Warning: No measurement data found for AKZ: {target_akz}")
            return
        
        plt.plot(TimeCalc, ValuesCalc, label=f'Calculated ({target_akz})')
        plt.xlabel('Datetime')
        plt.ylabel('Values')
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.show()
    