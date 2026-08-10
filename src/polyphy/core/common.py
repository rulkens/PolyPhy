# PolyPhy
# License: https://github.com/PolyPhyHub/PolyPhy/blob/main/LICENSE
# Author: Oskar Elek
# Maintainers:

import json
import os
from enum import IntEnum
import numpy as np
from numpy.random import default_rng
import taichi as ti

from utils.logger import Logger


def _to_jsonable(value):
    # PPConfig fields can be numpy scalars, IntEnums, or plain Python numbers.
    # json.dump rejects numpy scalars, so coerce to native types.
    if value is None:
        return None
    if isinstance(value, IntEnum):
        return int(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


class PPTypes:
    # TODO: impletement and test float 16 and 64
    # (int data don't occupy significant memory
    # so no need to optimize unless explicitly needed)
    FLOAT_CPU = np.float32
    FLOAT_GPU = ti.f32
    INT_CPU = np.int32
    INT_GPU = ti.i32

    VEC2i = ti.types.vector(2, INT_GPU)
    VEC3i = ti.types.vector(3, INT_GPU)
    VEC4i = ti.types.vector(4, INT_GPU)
    VEC2f = ti.types.vector(2, FLOAT_GPU)
    VEC3f = ti.types.vector(3, FLOAT_GPU)
    VEC4f = ti.types.vector(4, FLOAT_GPU)

    @staticmethod
    def set_precision(float_precision):
        if float_precision == "float64":
            PPTypes.FLOAT_CPU = np.float64
            PPTypes.FLOAT_GPU = ti.f64
        elif float_precision == "float32":
            PPTypes.FLOAT_CPU = np.float32
            PPTypes.FLOAT_GPU = ti.f32
        elif float_precision == "float16":
            PPTypes.FLOAT_CPU = np.float16
            PPTypes.FLOAT_GPU = ti.f16
        else:
            raise ValueError("Invalid float precision value. Supported values: float64, float32, float16")


class PPConfig:
    # TODO load trace resolution as argument
    # Distance sampling distribution for agents
    class EnumDistanceSamplingDistribution(IntEnum):
        CONSTANT = 0
        EXPONENTIAL = 1
        MAXWELL_BOLTZMANN = 2

    # Directional sampling distribution for agents
    class EnumDirectionalSamplingDistribution(IntEnum):
        DISCRETE = 0
        CONE = 1

    # Sampling strategy for directional agent mutation
    class EnumDirectionalMutationType(IntEnum):
        DETERMINISTIC = 0
        PROBABILISTIC = 1

    # Deposit fetching strategy
    class EnumDepositFetchingStrategy(IntEnum):
        NN = 0
        NN_PERTURBED = 1

    # Handling strategy for agents that leave domain boundary
    class EnumAgentBoundaryHandling(IntEnum):
        WRAP = 0
        REINIT_CENTER = 1
        REINIT_RANDOMLY = 2
        REINIT_AT_DATA = 3

    # State flags
    distance_sampling_distribution = EnumDistanceSamplingDistribution.MAXWELL_BOLTZMANN
    directional_sampling_distribution = EnumDirectionalSamplingDistribution.CONE
    directional_mutation_type = EnumDirectionalMutationType.PROBABILISTIC
    deposit_fetching_strategy = EnumDepositFetchingStrategy.NN_PERTURBED
    agent_boundary_handling = EnumAgentBoundaryHandling.WRAP

    # Simulation-wide constants and defaults
    N_DATA_DEFAULT = 1000
    N_AGENTS_DEFAULT = 1000000
    # Upper bound for runtime agent-count switching. Sized to fit Wilde et
    # al. 2023's 10M-agent SDSS reproduction. The GPU field is allocated at
    # this size so we never reallocate; kernels iterate only over the first
    # N_AGENTS_ACTIVE rows (see ppData.N_AGENTS_ACTIVE).
    N_AGENTS_MAX = 10000000
    DOMAIN_SIZE_DEFAULT = 100.0
    TRACE_RESOLUTION_MAX = 512
    DEPOSIT_DOWNSCALING_FACTOR = 1
    MAX_DEPOSIT = 10.0
    DOMAIN_MARGIN = 0.05
    RAY_EPSILON = 1.0e-3
    VIS_RESOLUTION = (1280, 720)

    # Input files
    input_file = ''

    # Simulation parameters
    sense_distance = 0.0
    sense_angle = 1.5
    steering_rate = 0.5
    step_size = 0.0
    sampling_exponent = 2.0
    deposit_attenuation = 0.9
    trace_attenuation = 0.96
    data_deposit = -1.0
    agent_deposit = -1.0
    deposit_vis = 0.1
    trace_vis = 1.0
    agent_vis = 0.0
    n_ray_steps = 50.0

    @staticmethod
    def set_value(constant_name, new_value):
        CONSTANT_VARS = ["N_DATA_DEFAULT", "N_AGENTS_DEFAULT", "DOMAIN_SIZE_DEFAULT"]
        if constant_name in CONSTANT_VARS:
            raise AssertionError("Changing const variables do not work!")
        if hasattr(PPConfig, constant_name):
            setattr(PPConfig, constant_name, new_value)
        else:
            raise AttributeError(f"'PPConfig' has no attribute '{constant_name}'")

    def setter(self, constant_name, new_value):
        if hasattr(self, constant_name):
            setattr(self, constant_name, new_value)
        else:
            raise AttributeError(f"'PPConfig' has no attribute '{constant_name}'")

    def register_data(self, ppData):
        pass

    def __init__(self):
        pass


class PPInputData:
    # Resolve to absolute path *at import time* — on macOS, Taichi's GGUI
    # window opening calls NSApplication which hijacks cwd into the Python.app
    # bundle, causing later relative writes (store_fit, store_params) to land
    # inside the bundle instead of the project. Resolving here freezes the
    # path while cwd is still correct.
    ROOT = os.path.abspath('../../') + os.sep
    input_file = ''

    def __load_from_file__(self):
        # Load from a file - parse file extension
        pass

    def __generate_test_data__(self, rng):
        # Load random data to test / simulation
        pass

    def __print_simulation_data_stats__(self):
        Logger.logToStdOut("info", 'Simulation domain min:', self.DOMAIN_MIN)
        Logger.logToStdOut("info", 'Simulation domain max:', self.DOMAIN_MAX)
        Logger.logToStdOut("info", 'Simulation domain size:', self.DOMAIN_SIZE)
        # Logger.logToStdOut("info", 'Data sample:', self.data[0, :])
        Logger.logToStdOut("info", 'Number of agents:', self.N_AGENTS)
        Logger.logToStdOut("info", 'Number of data points:', self.N_DATA)

    def __init__(self, input_file, rng=default_rng()):
        # Initialize data and agents
        self.data = None
        self.DOMAIN_MIN = None
        self.DOMAIN_MAX = None
        self.DOMAIN_SIZE = None
        self.N_DATA = None
        self.N_AGENTS = None
        self.AVG_WEIGHT = None
        self.input_file = input_file
        if len(self.input_file) > 0:
            self.__load_from_file__()
        else:
            self.__generate_test_data__(rng)
        self.__print_simulation_data_stats__()


class PPInternalData:
    def __init_internal_data__(self, kernels):
        pass

    def edit_data(self, edit_index: PPTypes.INT_CPU,
                  window: ti.ui.Window) -> PPTypes.INT_CPU:
        pass

    def store_fit(self):
        if not os.path.exists(self.ppConfig.ppData.ROOT + "data/fits/"):
            os.makedirs(self.ppConfig.ppData.ROOT + "data/fits/")
        current_stamp = Logger.stamp()
        Logger.logToStdOut("info", 'Storing solution data in data/fits/')
        deposit = self.deposit_field.to_numpy()
        np.save(self.ppConfig.ppData.ROOT + 'data/fits/deposit_' + current_stamp + '.npy', deposit)
        trace = self.trace_field.to_numpy()
        np.save(self.ppConfig.ppData.ROOT + 'data/fits/trace_' + current_stamp + '.npy', trace)
        self.__store_fit_sidecar__(current_stamp, trace)
        return current_stamp, deposit, trace

    def __store_fit_sidecar__(self, current_stamp, trace):
        # Geometry sidecar written alongside every trace/deposit pair. The
        # .npy alone doesn't say where the cube sits in space — downstream
        # consumers (skymap's .scfd importer) need the domain origin and
        # voxel size, which only the live config knows. Frame semantics
        # (equatorial vs supergalactic) are a property of the *input CSV*,
        # which PolyPhy can't know — the orchestrator layer adds that.
        cfg = self.ppConfig
        ppData = getattr(cfg, 'ppData', None)

        def vec(value):
            return None if value is None else _to_jsonable(np.asarray(value))

        domain_size = vec(getattr(ppData, 'DOMAIN_SIZE', None))
        trace_resolution = vec(getattr(cfg, 'TRACE_RESOLUTION', None))
        # Per-axis voxel size: PolyPhy rounds each grid dimension
        # independently, so the three values differ at the <1% level.
        # Consumers wanting a single cubic size decide their own tolerance.
        voxel_size = None
        if domain_size is not None and trace_resolution is not None:
            voxel_size = [s / r for s, r in zip(domain_size, trace_resolution)]
        sidecar = {
            'format': 'polyphy-fit',
            'version': 1,
            'trace_file': 'trace_' + current_stamp + '.npy',
            'deposit_file': 'deposit_' + current_stamp + '.npy',
            'trace_shape': vec(trace.shape),
            'domain_min': vec(getattr(ppData, 'DOMAIN_MIN', None)),
            'domain_max': vec(getattr(ppData, 'DOMAIN_MAX', None)),
            'domain_size': domain_size,
            'trace_resolution': trace_resolution,
            'deposit_resolution': vec(getattr(cfg, 'DEPOSIT_RESOLUTION', None)),
            'voxel_size': voxel_size,
            'n_data': _to_jsonable(getattr(ppData, 'N_DATA', None)),
            'n_agents_active': _to_jsonable(
                getattr(ppData, 'N_AGENTS_ACTIVE', None)),
            'input_file': getattr(ppData, 'input_file', None),
            'params': self.collect_params(),
        }
        path = cfg.ppData.ROOT + 'data/fits/fit_' + current_stamp + '.json'
        with open(path, 'w') as f:
            json.dump(sidecar, f, indent=2, sort_keys=True)
        Logger.logToStdOut("info", 'Stored fit sidecar in ' + path)

    def collect_params(self):
        # The live MCPM parameter snapshot shared by store_params() (the
        # GUI "Export settings" button) and the store_fit() sidecar.
        cfg = self.ppConfig
        # Floats exposed in gui_helper.py sliders, plus a few mutable scalars
        # that live in PPConfig but aren't UI-bound (steering_rate, n_ray_steps).
        scalar_fields = [
            'sense_distance', 'sense_angle', 'steering_rate', 'step_size',
            'sampling_exponent', 'data_deposit', 'agent_deposit',
            'deposit_attenuation', 'trace_attenuation',
            'deposit_vis', 'trace_vis', 'n_ray_steps',
        ]
        params = {name: _to_jsonable(getattr(cfg, name, None))
                  for name in scalar_fields}
        # Enum selectors: store both the human-readable member name and the
        # raw int, so downstream tooling can pick whichever is convenient.
        enum_fields = [
            'distance_sampling_distribution',
            'directional_sampling_distribution',
            'directional_mutation_type',
            'deposit_fetching_strategy',
            'agent_boundary_handling',
        ]
        for name in enum_fields:
            val = getattr(cfg, name, None)
            if isinstance(val, IntEnum):
                params[name] = {'name': val.name, 'value': int(val)}
            else:
                params[name] = _to_jsonable(val)
        # Domain context — useful when reproducing a run on different input data.
        # DOMAIN_SIZE_MAX / TRACE_RESOLUTION_MAX live on ppConfig; N_AGENTS /
        # N_DATA live on the nested ppData object.
        for name in ['DOMAIN_SIZE_MAX', 'TRACE_RESOLUTION_MAX']:
            params[name] = _to_jsonable(getattr(cfg, name, None))
        ppData = getattr(cfg, 'ppData', None)
        for name in ['N_AGENTS', 'N_AGENTS_ACTIVE', 'N_DATA']:
            params[name] = _to_jsonable(getattr(ppData, name, None))
        return params

    def store_params(self):
        # Snapshot the live MCPM parameters the GUI mutates, so the user can
        # capture the current slider/checkbox state mid-run without writing
        # the (large) deposit/trace cubes. Independent of store_fit().
        if not os.path.exists(self.ppConfig.ppData.ROOT + "data/fits/"):
            os.makedirs(self.ppConfig.ppData.ROOT + "data/fits/")
        current_stamp = Logger.stamp()
        path = self.ppConfig.ppData.ROOT + 'data/fits/params_' + current_stamp + '.json'
        Logger.logToStdOut("info", 'Storing parameters in ' + path)
        with open(path, 'w') as f:
            json.dump(self.collect_params(), f, indent=2, sort_keys=True)
        return current_stamp, path

    def __init__(self, rng, kernels, ppConfig):
        pass


class PPSimulation:
    def __drawGUI__(self, window, ppConfig):
        pass

    def __init__(self, ppInternalData, ppConfig, batch_mode, num_iterations):
        pass


class PPPostSimulation:
    def __init__(self, ppInternalData):
        pass
