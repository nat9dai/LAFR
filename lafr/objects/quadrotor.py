from functools import partial
import os
import yaml

import jax
import jax_dataclasses as jdc
from jax import numpy as jnp
import chex
from flax.core import FrozenDict

from lafr.modules.residual_module import ParallelResidualModuleMLP
from lafr.utils.pytrees import field_jnp, CustomPyTree
from lafr.objects.quadrotor_dynamics import (
    quadrotor_dyn_rk4 as lowfid_dynamics_rk4,
)


@jdc.pytree_dataclass
class QuadrotorState(CustomPyTree):
    p: jax.Array = field_jnp([0.0, 0.0, 0.0])
    R: jax.Array = field_jnp(jnp.eye(3))
    v: jax.Array = field_jnp([0.0, 0.0, 0.0])
    omega: jax.Array = field_jnp([0.0, 0.0, 0.0])
    domega: jax.Array = field_jnp([0.0, 0.0, 0.0])
    motor_omega: jax.Array = field_jnp([0.0, 0.0, 0.0, 0.0])
    acc: jax.Array = field_jnp([0.0, 0.0, 0.0])
    bfl_error_integral: jax.Array = field_jnp([0.0, 0.0, 0.0])
    bfl_gyro_lpf: jax.Array = field_jnp(jnp.zeros((3, 4)))
    bfl_dterm_lpf: jax.Array = field_jnp(jnp.zeros((3, 4)))
    quat_wxyz: jax.Array = field_jnp([1.0, 0.0, 0.0, 0.0])
    dr_key: chex.PRNGKey = field_jnp(jax.random.key(0))


###############################################################################################
class Quadrotor:
    """
    Full quadrotor model based on agilicious framework.
    Recommendation: Use from_yaml or from_name to create a quadrotor object.

    >>> quad = Quadrotor.from_name("kolibri")
    >>> state = quad.default_state()
    >>> state_new = quad.step(state, 9.81 * quad._mass,
    >>>                       jnp.array([0.0, 0.0, 0.0]), 0.01)
    """

    def __init__(
        self,
        *,
        drone_name="kolibri",
        mass=0.75,  # [kg]
        tbm_fr=jnp.array([0.075, -0.10, 0.0]),  # [m]
        tbm_bl=jnp.array([-0.075, 0.10, 0.0]),  # [m]
        tbm_br=jnp.array([-0.075, -0.10, 0.0]),  # [m]
        tbm_fl=jnp.array([0.075, 0.10, 0.0]),  # [m]
        inertia=jnp.array([0.002410, 0.001800, 0.003759]),  # [kgm^2]
        motor_omega_min=150.0,  # [rad/s]
        motor_omega_max=2800.0,  # [rad/s]
        motor_tau=0.033,  # [s]
        motor_inertia=5.64e-6,  # [kgm^2]
        omega_max=jnp.array([10.0, 10.0, 4.0]),  # [rad/s]
        thrust_map=jnp.array([1.562522e-6, 0.0, 0.0]),
        kappa=0.022,  # [Nm/N]
        thrust_min=0.0,  # [N]
        thrust_max=8.5,  # [N] per motor
        rotors_config="cross",
        dt_low_level=0.001,
        sim_dyn_config=None,            
    ):
        assert (
            rotors_config == "cross"
        ), "Only cross rotors configuration is supported"
        self._drone_name = drone_name
        self._mass = mass
        self._tbm_fr = tbm_fr
        self._tbm_bl = tbm_bl
        self._tbm_br = tbm_br
        self._tbm_fl = tbm_fl
        self._inertia = inertia
        self._motor_omega_min = motor_omega_min
        self._motor_omega_max = motor_omega_max
        self._motor_tau = motor_tau
        self._motor_inertia = motor_inertia
        self._omega_max = omega_max
        self._thrust_map = thrust_map
        self._kappa = kappa
        self._thrust_min = thrust_min
        if thrust_min <= 0.0:
            self._thrust_min += thrust_map[0] * motor_omega_min**2     # F_min = k * omega_min ^ 2
        self._thrust_max = thrust_max
        self._rotors_config = rotors_config
        self._dt_low_level = dt_low_level
        self._gravity = jnp.array([0, 0, -9.81])
        self._kp = jnp.array([40.0, 40.0, 30.0])
        self._ki = jnp.array([80.0, 80.0, 60.0])
        self._bfl_dshot_offset = 0.055

        if sim_dyn_config is None:
            sim_dyn_config = {
                "high_fidelity_forward": False,
                "forward_residual": False,
                "backprop_residual": False,
            }
        self.high_fidelity_forward = sim_dyn_config["high_fidelity_forward"]
        self.forward_residual = sim_dyn_config["forward_residual"]
        self.backprop_residual = sim_dyn_config["backprop_residual"]

    @classmethod
    def from_name(cls, name: str, dyn_config=None) -> "Quadrotor":
        files_dir = os.path.join(os.path.dirname(__file__), "quadrotor_files")
        filename = os.path.join(files_dir, f"{name}.yaml")
        if not os.path.isfile(filename):
            known = sorted(f[:-5] for f in os.listdir(files_dir) if f.endswith(".yaml"))
            raise ValueError(f"Unknown quadrotor name: {name}, available: {known}")
        return cls.from_yaml(filename, dyn_config)

    @classmethod
    def from_yaml(cls, path: str, dyn_config=None) -> "Quadrotor":
        with open(path) as stream:
            try:
                config = yaml.safe_load(stream)
                return cls.from_dict(config, dyn_config)
            except yaml.YAMLError as exc:
                raise exc
    
    @classmethod
    def from_dict(cls, config: dict, dyn_config=None) -> "Quadrotor":
        return cls(
            drone_name=config["name"],
            mass=config["mass"],
            tbm_fr=jnp.array(config["tbm_fr"]),
            tbm_bl=jnp.array(config["tbm_bl"]),
            tbm_br=jnp.array(config["tbm_br"]),
            tbm_fl=jnp.array(config["tbm_fl"]),
            inertia=jnp.array(config["inertia"]),
            motor_omega_min=config["motor_omega_min"],
            motor_omega_max=config["motor_omega_max"],
            motor_tau=config["motor_tau"],
            motor_inertia=config["motor_inertia"],
            omega_max=jnp.array(config["omega_max"]),
            thrust_map=jnp.array(config["thrust_map"]),
            kappa=config["kappa"],
            thrust_min=config["thrust_min"],
            thrust_max=config["thrust_max"],
            rotors_config=config["rotors_config"],
            sim_dyn_config=dyn_config,
        )        
    
    @classmethod
    def default_quadrotor(cls) -> "Quadrotor":
        return cls.from_name("kolibri") 
    
    @property
    def hovering_motor_speed(self) -> float:
        """
        Calculate each motor speed when hovering: 
        mg = 4kw^2 -> w = sqrt(mg/(4k))
        """
        return jnp.sqrt(self._mass * 9.81 / (4 * self._thrust_map[0]))

    def create_state(self, p, R, v, **kwargs):
        if "motor_omega" not in kwargs.keys():
            hovering_motor_speeds = jnp.ones(4) * self.hovering_motor_speed
            kwargs["motor_omega"] = hovering_motor_speeds
        
        return QuadrotorState(p, R, v, **kwargs)
    
    @property
    def allocation_matrix(self):
        """
        maps [f1, f2, f3, f4] to [f_T, tau_x, tau_y, tau_z]
        """        
        rotor_coordinates = jnp.stack(
            [self._tbm_fr, self._tbm_bl, self._tbm_br, self._tbm_fl]
        )
        x = rotor_coordinates[:, 0]
        y = rotor_coordinates[:, 1]

        return jnp.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                y,
                -x,
                self._kappa * jnp.array([-1.0, -1.0, 1.0, 1.0]),
            ],
            dtype=jnp.float32,
        )
    
    @property
    def inertial_matrix(self):
        return jnp.diag(self._inertia)
    
    #################################################################################
    def step(
        self,
        state: QuadrotorState,
        f_d: jax.Array,
        omega_d: jax.Array,
        dt: jax.Array,
        res_model_params: FrozenDict = None,
    ) -> QuadrotorState:
        """
        Perform one step forward for Quadrotor object

        Args:
            state (QuadrotorState): Quadrotor state
            f_d (jax.Array): Cumulative thrust [N] (NOT normalized by drone mass)
            omega_d (jax.Array): Commanded body rates [rad/s]
            dt (jax.Array): Time step length [s]
            res_model_params (FrozenDict) : Residual model parameters (MLP)
        
        Returns:
            QuadrotorState: Next state of the quadrotor
        """

        # round dt to 5 decimal places to avoid numerical issues
        # dt = np.round(dt, 5)
        # if dt <= 0.0:
        #     return state
        
        ################# HIGH-fidelity FORWARD + MEDIUM-fidelity BACKWARD ##
        if self.high_fidelity_forward:

            def _highfid_forward(state, f_d, omega_d, dt):
                """Run high-fid forward: LLC + motor at 500Hz."""
                n_sub = 10  # 500Hz
                dt_sub = dt / n_sub

                def control_fn(state, _):
                    motor_omega_d, err_int, gyro_lpf, dterm_lpf = self._llc_betaflight(
                        state, f_d, omega_d, dt_sub)
                    state_new = self.highfid_dynamics(
                        state, motor_omega_d, dt_sub, method="rk4")
                    state_new = state_new.replace(
                        bfl_error_integral=err_int,
                        bfl_gyro_lpf=gyro_lpf,
                        bfl_dterm_lpf=dterm_lpf)
                    return state_new, None

                state_new, _ = jax.lax.scan(control_fn, state, None, length=n_sub)
                return state_new

            @jax.custom_jvp
            def _highfid_step(state, f_d, omega_d, dt, res_model_params):
                dt_stopped = jax.lax.stop_gradient(dt)
                return _highfid_forward(state, f_d, omega_d, dt_stopped)

            @_highfid_step.defjvp
            def _highfid_step_jvp(primals, tangents):
                """Backward: medium-fid (lowfid + first-order body rate filter).

                The filter models the LLC's effective lag so gradients account
                for the delayed body rate response, without the expensive
                LLC/motor pipeline.
                """
                state, f_d, omega_d, dt, res_model_params = primals
                state_dot, f_d_dot, omega_d_dot, dt_dot, res_model_params_dot = tangents

                state_new = _highfid_step(state, f_d, omega_d, dt, res_model_params)

                p, R, v = state.p, state.R, state.v
                p_dot, R_dot, v_dot = state_dot.p, state_dot.R, state_dot.v

                # Medium-fid backward: lowfid dynamics with filtered omega
                # The LLC's effective time constant is ~motor_tau (0.033s)
                # First-order filter: omega_eff = alpha * omega_cmd + (1-alpha) * omega_actual
                # where alpha = dt / (tau + dt)
                tau_eff = self._motor_tau  # use motor tau as effective LLC lag
                alpha = dt / (tau_eff + dt)
                omega_eff = alpha * omega_d + (1.0 - alpha) * state.omega
                omega_eff_dot = alpha * omega_d_dot + (1.0 - alpha) * state_dot.omega

                primals_simple = (p, R, v, f_d/self._mass, omega_eff)
                tangents_simple = (p_dot, R_dot, v_dot, f_d_dot/self._mass, omega_eff_dot)

                lowfid_rk4_step = partial(self.lowfid_dynamics_simple, dt=dt)
                _, tan_out = jax.jvp(lowfid_rk4_step, primals_simple, tangents_simple)

                p_tan, R_tan, v_tan = tan_out
                state_dot_new = state_dot.replace(p=p_tan, R=R_tan, v=v_tan)

                return state_new, state_dot_new

            return _highfid_step(state, f_d, omega_d, dt, res_model_params)

        ################# LOW-fidelity forward simulation #################
        else:
            @jax.custom_jvp
            def _lowfid_step(state, f_d, omega_d, dt, res_model_params):
                
                dt_stopped = jax.lax.stop_gradient(dt)
                res_model_params_stopped = jax.lax.stop_gradient(res_model_params)

                if self.forward_residual:
                    if res_model_params is None:
                        raise ValueError('forward_residual is set "True" but no residual model params')
                    p_new, R_new, v_new = self.lowfid_dynamics_with_res(state.p, state.R, state.v, f_d / self._mass, omega_d, res_model_params_stopped, dt_stopped)
                else:
                    p_new, R_new, v_new = self.lowfid_dynamics_simple(state.p, state.R, state.v, f_d / self._mass, omega_d, dt_stopped)

                return state.replace(
                    p=p_new, R=R_new, v=v_new
                )
            
            @_lowfid_step.defjvp
            def _lowfid_step_jvp(primals, tangents):       
                
                state, f_d, omega_d, dt, res_model_params = primals
                state_dot, f_d_dot, omega_d_dot, dt_dot, res_model_params_dot = tangents
                p, R, v = state.p, state.R, state.v
                p_dot, R_dot, v_dot = state_dot.p, state_dot.R, state_dot.v

                state_new = _lowfid_step(state, f_d, omega_d, dt, res_model_params)

                primals_simple = (p, R, v, f_d/self._mass, omega_d)
                tangents_simple = (p_dot, R_dot, v_dot, f_d_dot/self._mass, omega_d_dot)

                if self.backprop_residual:
                    lowfid_rk4_step_res = partial(self.lowfid_dynamics_with_res, net_params=res_model_params, dt=dt)
                    _, tan_out = jax.jvp(lowfid_rk4_step_res, primals_simple, tangents_simple)
                else:
                    lowfid_rk4_step = partial(self.lowfid_dynamics_simple, dt=dt)
                    _, tan_out = jax.jvp(lowfid_rk4_step, primals_simple, tangents_simple)
                
                p_tan, R_tan, v_tan = tan_out

                state_dot_new = state_dot.replace(
                    p=p_tan, R=R_tan, v=v_tan
                )

                return state_new, state_dot_new
            
            return _lowfid_step(state, f_d, omega_d, dt, res_model_params)
 
    ####################### LOW-fidelity model + Residual MLP #######################
    @partial(jax.jit, static_argnums=(0,))
    def lowfid_dynamics_with_res(
        self,
        p: jax.Array,
        R: jax.Array,
        v: jax.Array,
        thrust: jax.Array,
        bodyrates: jax.Array,
        net_params: FrozenDict,
        dt: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Hybrid ODE: rigid-body + learned residual, integrated by Lie-group RK4.

        The residual MLP supplies (a_res, omega_res) at every RK4 stage, so the
        residual enters the continuous-time dynamics (paper Eq. 1-2) rather than
        being applied as a post-step correction.
        """
        leaves, _ = jax.tree_util.tree_flatten(net_params)
        num_models = leaves[0].shape[0]
        residualModule = ParallelResidualModuleMLP(num_models=num_models)
        residualModule.load_model_params_from_dict(net_params)

        def a_fn(p_s, R_s, v_s):
            a_res, _ = residualModule.compute_residual(p_s, R_s, v_s, thrust, bodyrates)
            return jnp.array([0., 0., -9.81]) + R_s @ jnp.array([0., 0., thrust]) + a_res

        def omega_fn(p_s, R_s, v_s):
            _, omega_res = residualModule.compute_residual(p_s, R_s, v_s, thrust, bodyrates)
            return bodyrates + omega_res

        return lowfid_dynamics_rk4(p, R, v, a_fn, omega_fn, dt)

    ####################### LOW-fidelity model without Residual MLP #######################
    @partial(jax.jit, static_argnums=(0,))
    def lowfid_dynamics_simple(
        self,
        p: jax.Array,
        R: jax.Array,
        v: jax.Array,
        a: jax.Array,
        omega: jax.Array,
        dt: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Rigid-body Lie-group RK4 step (no residual)."""
        def a_fn(p_s, R_s, v_s):
            return jnp.array([0., 0., -9.81]) + R_s @ jnp.array([0., 0., a])

        def omega_fn(p_s, R_s, v_s):
            return omega

        return lowfid_dynamics_rk4(p, R, v, a_fn, omega_fn, dt)


    ############################## HIGH-fidelity model ##############################

    @staticmethod
    def _quat_mul(q1, q2):
        """Hamilton quaternion multiplication q1*q2, [w,x,y,z] convention."""
        w1,x1,y1,z1 = q1; w2,x2,y2,z2 = q2
        return jnp.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                           w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])

    @staticmethod
    def _quat_to_R(q):
        """Quaternion [w,x,y,z] to rotation matrix."""
        w,x,y,z = q
        return jnp.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                           [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                           [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])

    def highfid_dynamics(self, state: QuadrotorState, motor_omega_d, dt, method):
        """
        High-fidelity quadrotor dynamics model.
        Integration with 4th-order Runge-Kutta method or forward Euler.

        Args:
            state (QuadrotorState): the input quadrotor state
            motor_omega_d (jax.Array): the desired four motor speeds

        Returns: 
            QuadrotorState: next quadrotor state
        """
        thrust_map_coeff = self._thrust_map[0]
        J = self.inertial_matrix
        J_inv = jnp.diag(1.0 / self._inertia)
        motor_dirs = jnp.array([-1.0, -1.0, 1.0, 1.0])

        def full_derivs(p, q, v, omega, mot):
            """Full derivative matching C++ pipeline: Init→Motor→Thrust→RigidBody."""
            R = self._quat_to_R(q)

            # ModelMotor
            d_mot = (motor_omega_d - mot) / self._motor_tau
            inertia_torque = jnp.array(
                [0.0, 0.0, (d_mot * motor_dirs).sum() * self._motor_inertia])

            # ModelThrustTorqueSimple
            thrusts = thrust_map_coeff * mot ** 2
            f_and_tau = self.allocation_matrix @ thrusts
            f_total, tau = f_and_tau[0], f_and_tau[1:]

            # ModelRigidBody
            d_p = v
            f_vec = jnp.array([0.0, 0.0, f_total])
            d_v = self._gravity + R @ f_vec / self._mass
            q_omega = jnp.array([0.0, omega[0], omega[1], omega[2]])
            d_q = 0.5 * self._quat_mul(q, q_omega)
            d_omega = J_inv @ (
                tau - jnp.cross(omega, J @ omega) + inertia_torque
            )

            return d_p, d_q, d_v, d_omega, d_mot

        p0, q0 = state.p, state.quat_wxyz
        v0, w0, m0 = state.v, state.omega, state.motor_omega

        if method == "rk4":
            k1_p, k1_q, k1_v, k1_w, k1_m = full_derivs(p0, q0, v0, w0, m0)
            k2_p, k2_q, k2_v, k2_w, k2_m = full_derivs(
                p0+.5*dt*k1_p, q0+.5*dt*k1_q, v0+.5*dt*k1_v, w0+.5*dt*k1_w, m0+.5*dt*k1_m)
            k3_p, k3_q, k3_v, k3_w, k3_m = full_derivs(
                p0+.5*dt*k2_p, q0+.5*dt*k2_q, v0+.5*dt*k2_v, w0+.5*dt*k2_w, m0+.5*dt*k2_m)
            k4_p, k4_q, k4_v, k4_w, k4_m = full_derivs(
                p0+dt*k3_p, q0+dt*k3_q, v0+dt*k3_v, w0+dt*k3_w, m0+dt*k3_m)
            s = dt / 6.0
            p_new = p0 + s*(k1_p + 2*k2_p + 2*k3_p + k4_p)
            q_new = q0 + s*(k1_q + 2*k2_q + 2*k3_q + k4_q)
            v_new = v0 + s*(k1_v + 2*k2_v + 2*k3_v + k4_v)
            w_new = w0 + s*(k1_w + 2*k2_w + 2*k3_w + k4_w)
            m_new = m0 + s*(k1_m + 2*k2_m + 2*k3_m + k4_m)
        elif method == "euler":
            k_p, k_q, k_v, k_w, k_m = full_derivs(p0, q0, v0, w0, m0)
            p_new = p0+dt*k_p; q_new = q0+dt*k_q; v_new = v0+dt*k_v
            w_new = w0+dt*k_w; m_new = m0+dt*k_m
        else:
            raise ValueError(f'Unknown method: {method}')

        q_new = q_new / jnp.linalg.norm(q_new)
        m_new = jnp.clip(m_new, self._motor_omega_min, self._motor_omega_max)
        R_new = self._quat_to_R(q_new)
        domega_new = full_derivs(p0, q0, v0, w0, m0)[3]

        return state.replace(
            p=p_new, R=R_new, v=v_new, omega=w_new,
            domega=domega_new, motor_omega=m_new, quat_wxyz=q_new,
            acc=v_new - state.v,
        )

    ############################# Low-level Controller #############################
    def _llc_betaflight(self, state: QuadrotorState, f_T, omega_cmd, dt):
        """Betaflight LLC — P+I only, matching reference/rpg_simulator."""
        P_GAIN_SCALING = 1.818e-3
        I_GAIN_SCALING = 12.5e-3
        I_GAIN_LIMIT = 0.5
        SBUS_MIN_VAL = 192; SBUS_VAL_RANGE = 1792 - 192

        omega = state.omega
        sbus = self._force_to_sbus(f_T)
        rel_thr = (sbus - SBUS_MIN_VAL) / SBUS_VAL_RANGE
        throttle = jnp.clip((rel_thr - self._bfl_dshot_offset) / (1.0 - self._bfl_dshot_offset), 0.0, 1.0)

        error = omega_cmd - omega
        error_integral = state.bfl_error_integral + error * dt
        error_integral = jnp.clip(error_integral, -I_GAIN_LIMIT, I_GAIN_LIMIT)

        body_torque = self._kp * error * P_GAIN_SCALING + self._ki * error_integral * I_GAIN_SCALING

        alpha = jnp.concatenate([throttle[None], body_torque])
        B_allocation = jnp.array([[1,-1,-1,-1],[1,1,1,-1],[1,-1,1,1],[1,1,-1,1]])
        motor_throttle = B_allocation @ alpha
        dshot = self._throttle_to_dshot(motor_throttle)
        motor_omega_d = self._dshot_to_motor_speeds(dshot)

        return motor_omega_d, error_integral, state.bfl_gyro_lpf, state.bfl_dterm_lpf

    def _force_to_sbus(self, force):
        """Map force → SBUS via Kolibri polynomial fit."""
        SBUS_MAX_VAL = 1792
        c = jnp.array([-770.16, 982.55, -149.59, 4.39])
        sbus = c[0] + c[1] * jnp.sqrt(force + 1) + c[2] * force + c[3] * force ** 2
        return jnp.clip(sbus, 0, SBUS_MAX_VAL)

    def _throttle_to_dshot(self, throttle):
        # values from kolibri_llc_betaflight.yaml
        bfl_min_throttle = 1025
        bfl_max_throttle = 2000
        bfl_dshot_offset = 0.055

        # constants
        PWM_MIN_VAL = 1000
        PWM_MAX_VAL = 2000
        PWM_RANGE = PWM_MAX_VAL - PWM_MIN_VAL
        DSHOT_MIN_VAL = 48
        DSHOT_MAX_VAL = 2048
        DSHOT_RANGE = DSHOT_MAX_VAL - DSHOT_MIN_VAL

        # Calculate the minimum and maximum throttle normalized values
        min_throttle = (bfl_min_throttle - PWM_MIN_VAL) / PWM_RANGE
        max_throttle = (bfl_max_throttle - PWM_MIN_VAL) / PWM_RANGE

        # Calculate DSHOT offset and slope
        dshot_offset = bfl_dshot_offset * DSHOT_RANGE
        dshot_slope = DSHOT_MAX_VAL - dshot_offset

        # Clamp the throttle values between min_throttle and max_throttle
        throttle = jnp.clip(throttle, min_throttle, max_throttle)

        # Return the DSHOT signal
        dshot = throttle * dshot_slope + dshot_offset
        dshot = jnp.maximum(dshot, 0)
        return dshot

    def _dshot_to_motor_speeds(self, dshot):
        # values from kolibri_llc_betaflight.yaml (4s battery, full voltage)
        omega_cmd_sqrt = 59.673
        omega_cmd_lin = 0.7595
        omega_volt = 78.325
        omega_offset = -1658.0
        voltage = 16.4

        motor_speeds = (
            omega_offset
            + omega_volt * voltage
            + omega_cmd_lin * dshot
            + omega_cmd_sqrt * jnp.sqrt(dshot)
        )
        # clip motor speeds to the valid range
        motor_speeds = jnp.clip(
            motor_speeds, self._motor_omega_min, self._motor_omega_max
        )
        return motor_speeds

