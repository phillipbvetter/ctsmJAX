
import jax
import jax.numpy as jnp
import diffrax as dx
# from jax import jacfwd

class ctsmjax:

    def __init__(self):
        self.fn_f = None
        self.fn_dfdx = None
        self.fn_g = None
        self.fn_h = None
        self.fn_dhdx = None
        self.fn_r = None

    def add_DriftTerm(self, fn):
        """Register drift function f(t, x, p, u)."""
        self.fn_f = fn
        self.fn_dfdx = jax.jacfwd(fn, argnums=1)

    def add_DiffusionTerm(self, fn):
        """Register diffusion function g(t, x, p, u)."""
        self.fn_g = fn

    def add_ObsTerm(self, fn):
        """Register observation function h(t, x, p, u)."""
        self.fn_h = fn
        self.fn_dhdx = jax.jacfwd(fn, argnums=1)

    def add_ObsVarTerm(self, fn):
        """Register observation variance function R(t, x, p, u)."""
        self.fn_hvar = fn

    def add_Data(self, data, obs_names, input_names):
        """Add observation and input data."""
        if "t" not in input_names:
            input_names.insert(0,"t")
        self.input_names = input_names
        self.obs_names = obs_names
        self.data = data


    def _check_ready(self):
        if any(fn is None for fn in [self.fn_f, self.fn_g, self.fn_h, self.fn_hvar]):
            raise ValueError("You must add drift, diffusion, observation and observation variance functions first.")
        
    def filter(self, data, ode_solver, initial_state):

        # extract observation and input matrices from data
        input_names = ["t"] + self.input_names
        inputArray  = jnp.array([data[k] for k in input_names]).T
        obsArray  = jnp.array([data[k] for k in self.obs_names]).T

        # Update Step
        inputVec = inputArray[0,:]        
        obsVec = obsArray[0,:]        

        if not any(jnp.isnan(obsVec)):
            2+2

        return 1.0



    # -----------------
    # Moment ODE integration (Diffrax-based)
    # -----------------
    def _moment_rhs(self, t, y, args):
        """
        Differential equations for EKF moments (mean and covariance).
        y = (x, P)
        """
        x, P = y

        f = drift_fn(x, parVec, inputVec)
        G = diffusion_fn(x, parVec, inputVec)
        F = jacfwd(lambda x_: drift_fn(x_, parVec, inputVec))(x)

        dxdt = f
        dPdt = F @ P @ F.T + G @ G.T
        return (dxdt, dPdt)

    def _integrate_moments(self, x0, P0, parVec, inputVec, t0, t1):
        """
        Integrate mean and covariance ODEs between times t0 and t1.
        """
        args = (parVec, inputVec, self.drift_fn, self.diffusion_fn)
        term = diffrax.ODETerm(self._moment_rhs)
        solver = diffrax.Dopri5()
        saveat = diffrax.SaveAt(t1=True)
        sol = diffrax.diffeqsolve(
            term, solver, t0=t0, t1=t1, dt0=1e-3,
            y0=(x0, P0), args=args, saveat=saveat
        )
        return sol.ys  # (x_t1, P_t1)

    # -----------------
    # EKF likelihood estimation
    # -----------------
    def _ekf(self, x0, P0, y_obs, parVec, inputSeq, Q=None, R=None, t_seq=None):
        self._check_ready()

        if t_seq is None:
            t_seq = jnp.arange(len(y_obs) + 1)  # e.g., [0,1,2,...]

        x = x0
        P = P0
        loglik = 0.0
        x_hist = [x]

        for k in range(len(y_obs)):
            t0, t1 = t_seq[k], t_seq[k+1]
            u = inputSeq[k]
            y = y_obs[k]

            # ---- Prediction: integrate moments over [t0, t1]
            x_pred, P_pred = self._integrate_moments(x, P, parVec, u, t0, t1)

            # ---- Update
            H = jacfwd(lambda x_: self.obs_fn(x_, parVec, u))(x_pred)
            y_pred = self.obs_fn(x_pred, parVec, u)
            R_t = R if R is not None else jnp.eye(y_pred.shape[0]) * 1e-3

            S = H @ P_pred @ H.T + R_t
            K = P_pred @ H.T @ jnp.linalg.inv(S)
            innov = y - y_pred

            x = x_pred + K @ innov
            P = (jnp.eye(P.shape[0]) - K @ H) @ P_pred

            # log-likelihood term
            detS = jnp.linalg.det(S)
            ll_t = -0.5 * (jnp.log(detS) + innov.T @ jnp.linalg.inv(S) @ innov)
            loglik += ll_t

            x_hist.append(x)

        return jnp.array(x_hist), loglik

    # -----------------
    # Public inference API
    # -----------------
    def estimate(self, x0, P0, y_obs, inputSeq, par_init, t_seq=None,
                 Q=None, R=None, optimize=False, lr=0.01, n_iter=100):
        """
        Estimate parameters or evaluate EKF log-likelihood.
        """
        def nll(parVec):
            _, ll = self._ekf(x0, P0, y_obs, parVec, inputSeq, Q, R, t_seq)
            return -ll

        if not optimize:
            return -nll(par_init)  # just compute log-likelihood

        # Simple gradient descent optimizer
        from jax import value_and_grad
        par = par_init
        for i in range(n_iter):
            val, grad_val = value_and_grad(nll)(par)
            par -= lr * grad_val
            if i % 10 == 0:
                print(f"Iter {i:03d}: NLL={val:.4f}")
        return par