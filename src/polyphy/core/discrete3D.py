# PolyPhy
# License: https://github.com/PolyPhyHub/PolyPhy/blob/main/LICENSE
# Author: Oskar Elek
# Maintainers:

import os
import numpy as np
import taichi as ti

from .common import PPTypes, PPConfig, PPInputData, PPInternalData
from .common import PPSimulation, PPPostSimulation
from utils.gui_helper import GuiHelper
from utils.logger import Logger


class PPConfig_3DDiscrete(PPConfig):
    def __init__(self):
        super()

    def register_data(self, ppData):
        self.ppData = ppData
        self.DATA_TO_AGENTS_RATIO = PPTypes.FLOAT_CPU(
            ppData.N_DATA) / PPTypes.FLOAT_CPU(ppData.N_AGENTS)
        self.DOMAIN_SIZE_MAX = np.max(
            [ppData.DOMAIN_SIZE[0], ppData.DOMAIN_SIZE[1], ppData.DOMAIN_SIZE[2]])
        self.TRACE_RESOLUTION = PPTypes.INT_CPU((
            PPTypes.FLOAT_CPU(self.TRACE_RESOLUTION_MAX) * ppData.DOMAIN_SIZE[0] / self.DOMAIN_SIZE_MAX,
            PPTypes.FLOAT_CPU(self.TRACE_RESOLUTION_MAX) * ppData.DOMAIN_SIZE[1] / self.DOMAIN_SIZE_MAX,
            PPTypes.FLOAT_CPU(self.TRACE_RESOLUTION_MAX) * ppData.DOMAIN_SIZE[2] / self.DOMAIN_SIZE_MAX
            ))
        self.DEPOSIT_RESOLUTION = (
            self.TRACE_RESOLUTION[0] // PPConfig.DEPOSIT_DOWNSCALING_FACTOR,
            self.TRACE_RESOLUTION[1] // PPConfig.DEPOSIT_DOWNSCALING_FACTOR,
            self.TRACE_RESOLUTION[2] // PPConfig.DEPOSIT_DOWNSCALING_FACTOR
            )

        # Check if these are set and if not give them decent initial estimates
        if self.sense_distance < 1.e-4:
            self.sense_distance = 0.005 * self.DOMAIN_SIZE_MAX
        if self.step_size < 1.e-5:
            self.step_size = 0.0005 * self.DOMAIN_SIZE_MAX
        if self.data_deposit < -1.e-4:
            self.data_deposit = 0.1 * PPConfig.MAX_DEPOSIT
        if self.agent_deposit < -1.e-5:
            self.agent_deposit = self.data_deposit * self.DATA_TO_AGENTS_RATIO
        self.input_file = ppData.input_file
        Logger.logToStdOut('info', 'Trace grid resolution:', self.TRACE_RESOLUTION)
        Logger.logToStdOut('info', 'Deposit grid resolution:', self.DEPOSIT_RESOLUTION)
        Logger.logToStdOut('info', 'Vis resolution:', self.VIS_RESOLUTION)


class PPInputData_3DDiscrete(PPInputData):
    # TODO: load datasets from specified file + type

    def __load_from_file__(self):
        Logger.logToStdOut("info", 'Loading input file... '
                           + self.ROOT + self.input_file, self.DOMAIN_MIN)
        self.data = np.loadtxt(
            self.ROOT + self.input_file, delimiter=",").astype(PPTypes.FLOAT_CPU)
        self.N_DATA = self.data.shape[0]
        # N_AGENTS is the FIELD CAPACITY (max); N_AGENTS_ACTIVE is how many
        # are actually iterated each frame. The GUI checkboxes switch between
        # 1M / 2M / 6M by mutating N_AGENTS_ACTIVE in place; the field stays
        # allocated at N_AGENTS_MAX so no reallocation is needed.
        self.N_AGENTS = PPConfig.N_AGENTS_MAX
        self.N_AGENTS_ACTIVE = PPConfig.N_AGENTS_DEFAULT
        self.domain_min = (
            np.min(self.data[:, 0]),
            np.min(self.data[:, 1]),
            np.min(self.data[:, 2]))
        self.domain_max = (
            np.max(self.data[:, 0]),
            np.max(self.data[:, 1]),
            np.max(self.data[:, 2]))
        self.domain_size = np.subtract(self.domain_max, self.domain_min)
        self.DOMAIN_MIN = (
            self.domain_min[0] - PPConfig.DOMAIN_MARGIN * self.domain_size[0],
            self.domain_min[1] - PPConfig.DOMAIN_MARGIN * self.domain_size[1],
            self.domain_min[2] - PPConfig.DOMAIN_MARGIN * self.domain_size[2])
        self.DOMAIN_MAX = (
            self.domain_max[0] + PPConfig.DOMAIN_MARGIN * self.domain_size[0],
            self.domain_max[1] + PPConfig.DOMAIN_MARGIN * self.domain_size[1],
            self.domain_max[2] + PPConfig.DOMAIN_MARGIN * self.domain_size[2])
        self.DOMAIN_CENTER = (
            0.5 * (self.DOMAIN_MIN[0] + self.DOMAIN_MAX[0]),
            0.5 * (self.DOMAIN_MIN[1] + self.DOMAIN_MAX[1]),
            0.5 * (self.DOMAIN_MIN[2] + self.DOMAIN_MAX[2]))
        self.DOMAIN_SIZE = np.subtract(self.DOMAIN_MAX, self.DOMAIN_MIN)
        self.AVG_WEIGHT = np.mean(self.data[:, 3])

    def __generate_test_data__(self, rng):
        Logger.logToStdOut("info", 'Generating synthetic testing dataset...')
        self.AVG_WEIGHT = 10.0
        self.N_DATA = PPConfig.N_DATA_DEFAULT
        self.N_AGENTS = PPConfig.N_AGENTS_MAX
        self.N_AGENTS_ACTIVE = PPConfig.N_AGENTS_DEFAULT
        self.DOMAIN_SIZE = (
            PPConfig.DOMAIN_SIZE_DEFAULT,
            PPConfig.DOMAIN_SIZE_DEFAULT,
            PPConfig.DOMAIN_SIZE_DEFAULT)
        self.DOMAIN_MIN = (0.0, 0.0, 0.0)
        self.DOMAIN_MAX = (
            PPConfig.DOMAIN_SIZE_DEFAULT,
            PPConfig.DOMAIN_SIZE_DEFAULT,
            PPConfig.DOMAIN_SIZE_DEFAULT)
        self.DOMAIN_CENTER = (
            0.5 * (self.DOMAIN_MIN[0] + self.DOMAIN_MAX[0]),
            0.5 * (self.DOMAIN_MIN[1] + self.DOMAIN_MAX[1]),
            0.5 * (self.DOMAIN_MIN[2] + self.DOMAIN_MAX[2]))
        self.data = np.zeros(
            shape=(self.N_DATA, 4),
            dtype=PPTypes.FLOAT_CPU)
        self.data[:, 0] = rng.normal(
            loc=self.DOMAIN_MIN[0] + 0.5 * self.DOMAIN_MAX[0],
            scale=0.15 * self.DOMAIN_SIZE[0],
            size=self.N_DATA)
        self.data[:, 1] = rng.normal(
            loc=self.DOMAIN_MIN[1] + 0.5 * self.DOMAIN_MAX[1],
            scale=0.15 * self.DOMAIN_SIZE[1],
            size=self.N_DATA)
        self.data[:, 2] = rng.normal(
            loc=self.DOMAIN_MIN[2] + 0.5 * self.DOMAIN_MAX[2],
            scale=0.15 * self.DOMAIN_SIZE[2],
            size=self.N_DATA)
        self.data[:, 3] = rng.normal(loc=self.AVG_WEIGHT, scale=0.5 * self.AVG_WEIGHT, size=self.N_DATA)


class PPInternalData_3DDiscrete(PPInternalData):
    def __init_internal_data__(self, ppKernels):
        # Initialize GPU fields
        self.data_field.from_numpy(self.ppConfig.ppData.data)
        self.agents_field.from_numpy(self.agents)
        ppKernels.zero_field(self.deposit_field)
        ppKernels.zero_field(self.trace_field)
        ppKernels.zero_field(self.agent_pos_field)
        ppKernels.zero_field(self.vis_field)

    def __generate_agents__(self, rng, ppConfig):
        # Spawn strategy honours agent_boundary_handling so the "Reset agents"
        # button matches the user's mental model:
        #   - WRAP / REINIT_RANDOMLY → uniform across the whole domain
        #     (original behaviour; reinit-randomly also reuses this rule when
        #     agents leave the box during simulation).
        #   - REINIT_CENTER         → tight Gaussian at the domain centre,
        #     mirroring what the kernel does when an agent escapes under that
        #     setting. The 1% sigma keeps agents inside the cube while giving
        #     enough spread that they don't pile into a single voxel on frame 0.
        # Orientations are always isotropic random (zenith via inverse-cdf of
        # sin(theta), azimuth uniform on [0, 2π)); weights are 1.0.
        # Allocate at field capacity so the GPU upload is a single from_numpy
        # call. Only the first N_AGENTS_ACTIVE rows get real positions; the
        # tail stays at zero (weight=0) and the kernels skip them via ndrange.
        N_max = ppConfig.ppData.N_AGENTS
        N = ppConfig.ppData.N_AGENTS_ACTIVE
        domain_min = ppConfig.ppData.DOMAIN_MIN
        domain_max = ppConfig.ppData.DOMAIN_MAX
        agents = np.zeros(shape=(N_max, 6), dtype=PPTypes.FLOAT_CPU)
        boundary = ppConfig.agent_boundary_handling
        if boundary == PPConfig.EnumAgentBoundaryHandling.REINIT_CENTER:
            for i in range(3):
                centre = 0.5 * (domain_min[i] + domain_max[i])
                sigma = 0.01 * (domain_max[i] - domain_min[i])
                agents[:N, i] = rng.normal(loc=centre, scale=sigma, size=N)
                np.clip(agents[:N, i],
                        domain_min[i] + 0.001,
                        domain_max[i] - 0.001,
                        out=agents[:N, i])
        elif boundary == PPConfig.EnumAgentBoundaryHandling.REINIT_AT_DATA:
            # Spawn each agent at a uniformly-chosen data point (with
            # replacement; N is typically >> N_DATA so we have to).
            # Guarantees every agent starts in deposit-rich territory and is
            # ready to entrain into a filament from frame 0. Filter out
            # near-zero-weight rows so bbox-anchor points (weight 1e-6 from
            # buildRhizomeInput) don't seed a beam of agents at a cube corner.
            data = ppConfig.ppData.data
            mask = data[:, 3] >= 0.5
            data_xyz = data[mask, 0:3]
            idx = rng.integers(low=0, high=data_xyz.shape[0], size=N)
            agents[:N, 0:3] = data_xyz[idx]
        else:
            for i in range(3):
                agents[:N, i] = rng.uniform(
                    low=domain_min[i] + 0.001,
                    high=domain_max[i] - 0.001,
                    size=N)
        agents[:N, 3] = np.arccos(2.0 * np.array(
            rng.uniform(low=0.0, high=1.0, size=N)) - 1.0)
        agents[:N, 4] = rng.uniform(low=0.0, high=2.0 * np.pi, size=N)
        agents[:N, 5] = 1.0
        return agents

    def reset_agents(self):
        # Re-seed agents and clear the deposit/trace fields so the simulation
        # restarts from scratch with the currently-set MCPM parameters. The
        # data field (galaxies) is preserved.
        self.agents = self.__generate_agents__(self.rng, self.ppConfig)
        self.agents_field.from_numpy(self.agents)
        self.ppKernels.zero_field(self.deposit_field)
        self.ppKernels.zero_field(self.trace_field)
        self.ppKernels.zero_field(self.agent_pos_field)
        self.ppKernels.zero_field(self.vis_field)
        Logger.logToStdOut("info", 'Reset agents and zeroed deposit/trace/vis')

    def __init__(self, rng, ppKernels, ppConfig):
        self.rng = rng
        self.agents = self.__generate_agents__(rng, ppConfig)
        Logger.logToStdOut("info", 'Agent sample:', self.agents[0, :])

        self.data_field = ti.Vector.field(
            n=4,
            dtype=PPTypes.FLOAT_GPU,
            shape=ppConfig.ppData.N_DATA)
        self.agents_field = ti.Vector.field(
            n=6,
            dtype=PPTypes.FLOAT_GPU,
            shape=ppConfig.ppData.N_AGENTS)
        self.deposit_field = ti.Vector.field(
            n=2,
            dtype=PPTypes.FLOAT_GPU,
            shape=ppConfig.DEPOSIT_RESOLUTION)
        self.trace_field = ti.Vector.field(
            n=1,
            dtype=PPTypes.FLOAT_GPU,
            shape=ppConfig.TRACE_RESOLUTION)
        # Live snapshot of agent positions, rebuilt every frame. Diagnostic
        # only — never decays, never gets exported, just helps visualise where
        # the swarm actually is right now (vs. trace_field which is the
        # historical density).
        self.agent_pos_field = ti.Vector.field(
            n=1,
            dtype=PPTypes.FLOAT_GPU,
            shape=ppConfig.TRACE_RESOLUTION)
        self.vis_field = ti.Vector.field(
            n=3,
            dtype=PPTypes.FLOAT_GPU,
            shape=ppConfig.VIS_RESOLUTION)
        Logger.logToStdOut(
            "info",
            'Total GPU memory allocated:', PPTypes.INT_CPU(
                4 * (self.data_field.shape[0] * 4 + self.agents_field.shape[0] * 6 + self.deposit_field.shape[0] * self.deposit_field.shape[1] * 2 + self.trace_field.shape[0] * self.trace_field.shape[1] * 1 + self.vis_field.shape[0] * self.vis_field.shape[1] * 3
                     ) / 2 ** 20), 'MB')
        self.ppConfig = ppConfig
        self.ppKernels = ppKernels
        self.__init_internal_data__(ppKernels)


class PPSimulation_3DDiscrete(PPSimulation):
    def __drawGUI__(self, window, ppConfig):
        GuiHelper.draw(self, window, ppConfig)

    def __init__(self,
                 ppInternalData,
                 ppConfig,
                 batch_mode=False,
                 num_iterations=-1):
        self.current_deposit_index = 0
        self.do_export = False
        self.do_export_params = False
        self.do_screenshot = False
        self.do_reset = False
        self.do_quit = False
        self.do_simulate = True
        self.hide_UI = False
        self.curr_iteration = 0

        camera_distance = 3.0 * ppConfig.DOMAIN_SIZE_MAX
        camera_polar = 0.5 * np.pi
        camera_azimuth = 0.0
        last_MMB = [-1.0, -1.0]
        last_RMB = [-1.0, -1.0]

        # Check if file exists
        if not os.path.exists("/tmp/flag"):
            if batch_mode is False:
                window = ti.ui.Window(
                    'PolyPhy',
                    (ppInternalData.vis_field.shape[0],
                     ppInternalData.vis_field.shape[1]),
                    show_window=True)
                window.show()
                canvas = window.get_canvas()

            # Main simulation and rendering loop
            while window.running if 'window' in locals() else True:
                if batch_mode is True:
                    # Handle progress monitor
                    self.curr_iteration += 1
                    if self.curr_iteration > num_iterations:
                        break
                    if (num_iterations % self.curr_iteration) == 0:
                        Logger.logToStdOut(
                            "info",
                            'Running MCPM... iteration',
                            self.curr_iteration,
                            '/',
                            num_iterations)
                else:
                    # batch_mode is False
                    # Handle controls
                    if window.get_event(ti.ui.PRESS):
                        if window.event.key == 'e':
                            self.do_export = True
                        if window.event.key == 'p':
                            self.do_export_params = True
                        if window.event.key == 's':
                            self.do_screenshot = True
                        if window.event.key == 'r':
                            self.do_reset = True
                        if window.event.key == 'h':
                            self.hide_UI = not self.hide_UI
                        if window.event.key in [ti.ui.ESCAPE]:
                            self.do_quit = True
                        # Handle keyboard controls
                        if window.event.key == ti.ui.UP:
                            camera_polar -= 0.1
                            camera_polar = max(0.01, min(np.pi - 0.01, camera_polar))
                        if window.event.key == ti.ui.DOWN:
                            camera_polar += 0.1
                            camera_polar = max(0.01, min(np.pi - 0.01, camera_polar))
                        if window.event.key == ti.ui.LEFT:
                            camera_azimuth -= 0.1
                        if window.event.key == ti.ui.RIGHT:
                            camera_azimuth += 0.1
                        if window.event.key == ti.ui.SHIFT:
                            camera_distance -= 0.1 * ppConfig.DOMAIN_SIZE_MAX
                            camera_distance = max(0.85 * ppConfig.DOMAIN_SIZE_MAX, camera_distance)
                        if window.event.key == ti.ui.CTRL:
                            camera_distance += 0.1 * ppConfig.DOMAIN_SIZE_MAX

                    # Handle camera control: rotation
                    mouse_pos = window.get_cursor_pos()
                    if window.is_pressed(ti.ui.RMB):
                        if last_RMB[0] < 0.0:
                            last_RMB = mouse_pos
                        else:
                            delta_RMB = np.subtract(mouse_pos, last_RMB)
                            last_RMB = mouse_pos
                            camera_azimuth -= 5.0 * delta_RMB[0]
                            camera_polar += 3.5 * delta_RMB[1]
                            camera_polar = np.min(
                                [np.max([1.0e-2, camera_polar]),
                                 np.pi-1.0e-2])
                    else:
                        last_RMB = [-1.0, -1.0]

                    # Handle camera control: zooming
                    if window.is_pressed(ti.ui.MMB):
                        if last_MMB[0] < 0.0:
                            last_MMB = mouse_pos
                        else:
                            delta_MMB = np.subtract(mouse_pos, last_MMB)
                            last_MMB = mouse_pos
                            camera_distance -= (
                                5.0 * ppConfig.DOMAIN_SIZE_MAX * delta_MMB[1])
                            camera_distance = np.max(
                                [camera_distance, 0.85 * ppConfig.DOMAIN_SIZE_MAX])
                    else:
                        last_MMB = [-1.0, -1.0]

                    if not self.hide_UI:
                        self.__drawGUI__(window, ppConfig)

                # Reset must run before the per-frame kernels so we don't
                # waste an integration step on stale agents that are about to
                # be wiped. Reset is the only path that touches curr_iteration
                # outside the normal increment.
                if self.do_reset:
                    ppInternalData.reset_agents()
                    self.curr_iteration = 0
                    self.do_reset = False

                # Main simulation sequence
                if self.do_simulate:
                    if batch_mode is False:
                        self.curr_iteration += 1
                    ppInternalData.ppKernels.data_step_3D_discrete(
                        ppConfig.data_deposit,
                        self.current_deposit_index,
                        ppConfig.ppData.DOMAIN_MIN,
                        ppConfig.ppData.DOMAIN_MAX,
                        ppConfig.DEPOSIT_RESOLUTION,
                        ppInternalData.data_field,
                        ppInternalData.deposit_field)
                    ppInternalData.ppKernels.agent_step_3D_discrete(
                        ppConfig.sense_distance,
                        ppConfig.sense_angle,
                        ppConfig.steering_rate,
                        ppConfig.sampling_exponent,
                        ppConfig.step_size,
                        ppConfig.agent_deposit,
                        self.current_deposit_index,
                        ppConfig.distance_sampling_distribution,
                        ppConfig.directional_sampling_distribution,
                        ppConfig.directional_mutation_type,
                        ppConfig.deposit_fetching_strategy,
                        ppConfig.agent_boundary_handling,
                        ppConfig.ppData.N_DATA,
                        ppConfig.ppData.N_AGENTS,
                        ppConfig.ppData.N_AGENTS_ACTIVE,
                        ppConfig.ppData.DOMAIN_SIZE,
                        ppConfig.ppData.DOMAIN_MIN,
                        ppConfig.ppData.DOMAIN_MAX,
                        ppConfig.TRACE_RESOLUTION,
                        ppConfig.DEPOSIT_RESOLUTION,
                        ppInternalData.agents_field,
                        ppInternalData.trace_field,
                        ppInternalData.deposit_field,
                        ppInternalData.data_field)
                    ppInternalData.ppKernels.deposit_relaxation_step_3D_discrete(
                        ppConfig.deposit_attenuation,
                        self.current_deposit_index,
                        ppConfig.DEPOSIT_RESOLUTION,
                        ppInternalData.deposit_field)
                    ppInternalData.ppKernels.trace_relaxation_step_3D_discrete(
                        ppConfig.trace_attenuation, ppInternalData.trace_field)
                    self.current_deposit_index = 1 - self.current_deposit_index

                # Refresh the live agent snapshot for the render pass. Zero
                # first so we never accumulate across frames — this is a
                # current-frame view, not a history.
                if ppConfig.agent_vis > 1.0e-5:
                    ppInternalData.ppKernels.zero_field(
                        ppInternalData.agent_pos_field)
                    ppInternalData.ppKernels.agent_position_splat_3D_discrete(
                        ppConfig.ppData.N_AGENTS_ACTIVE,
                        ppConfig.ppData.DOMAIN_MIN,
                        ppConfig.ppData.DOMAIN_MAX,
                        ppConfig.TRACE_RESOLUTION,
                        ppInternalData.agents_field,
                        ppInternalData.agent_pos_field)

                # Render visualization
                ppInternalData.ppKernels.render_visualization_3D_raymarched(
                    ppConfig.trace_vis,
                    ppConfig.deposit_vis,
                    ppConfig.agent_vis,
                    camera_distance,
                    camera_polar,
                    camera_azimuth,
                    ppConfig.n_ray_steps,
                    self.current_deposit_index,
                    ppConfig.TRACE_RESOLUTION,
                    ppConfig.DEPOSIT_RESOLUTION,
                    ppConfig.VIS_RESOLUTION,
                    ppConfig.DOMAIN_SIZE_MAX,
                    ppConfig.ppData.DOMAIN_MIN,
                    ppConfig.ppData.DOMAIN_MAX,
                    ppConfig.ppData.DOMAIN_CENTER,
                    ppConfig.RAY_EPSILON,
                    ppInternalData.deposit_field,
                    ppInternalData.trace_field,
                    ppInternalData.agent_pos_field,
                    ppInternalData.vis_field)

                if batch_mode is False:
                    canvas.set_image(ppInternalData.vis_field)
                    if self.do_screenshot:
                        window.save_image(
                            ppConfig.ppData.ROOT + 'capture/screenshot_'
                            + Logger.stamp() + '.png')
                        # Must appear before window.show() call
                        self.do_screenshot = False
                    window.show()
                if self.do_export:
                    ppInternalData.store_fit()
                    self.do_export = False
                if self.do_export_params:
                    ppInternalData.store_params()
                    self.do_export_params = False
                if self.do_quit:
                    break

            if not batch_mode:
                window.destroy()


class PPPostSimulation_3DDiscrete(PPPostSimulation):
    def __init__(self, ppInternalData):
        super().__init__(ppInternalData)
        ppInternalData.store_fit()
