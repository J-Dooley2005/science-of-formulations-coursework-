
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix
from initial_conditions import L, dL, N0, rho_c, kv, a, b

# Fitted kinetic parameters
k1 = 25.4139
k2 = 1.3195
A = 1.4e8
B = 10.0

# Reference parameters
m_solvent = 1.0       # Assumed solvent mass (kg)
t_max = 86400         # Simulation time (s)
n_bins = len(L)

# Initial seed mass
m0 = rho_c * kv * np.sum(N0 * L**3)

# Growth rate as a function of supersaturation
def growth_rate(S):
    if S <= 1:
        return 0.0
    return k1 * (S - 1)**k2

# Nucleation rate as a function of supersaturation
def nucleation_rate(S):
    if S <= 1:
        return 0.0
    return A * np.exp(-B / (np.log(S))**2)


# Jacobian sparsity pattern for BDF solver
jac_pattern = lil_matrix((n_bins + 1, n_bins + 1))

for i in range(n_bins):
    jac_pattern[i, i] = 1
    jac_pattern[i, -1] = 1
    if i > 0:
        jac_pattern[i, i - 1] = 1

jac_pattern[-1, :] = 1
jac_pattern = jac_pattern.tocsr()


# Run simulation for specified concentration and temperature
def run_simulation(c0, T):

    # Calculate solubility and initial supersaturation
    c_sat = a * np.exp(b * T)
    S0 = c0 / c_sat

    # Available additional mass at equilibrium
    available_mass = max((c0 - c_sat) * m_solvent, 0.0)

    # No growth or nucleation if initially undersaturated
    if S0 <= 1:
        return {
            'c0': c0,
            'T': T,
            'S0': S0,
            'mass': m0,
            'length': np.sum(N0 * L) / np.sum(N0),
            't95': np.nan,
            'productivity': 0.0,
            'final_concentration': c0,
            'N_final': N0.copy()
        }

    # Coupled population balance and liquid mass balance
    def pbe(t, y):

        N = y[:n_bins]
        c = y[-1]

        # Calculate current supersaturation
        S = c / c_sat

        # Calculate growth and nucleation rates
        G = growth_rate(S)
        J = nucleation_rate(S)

        # Population balance
        dNdt = np.zeros(n_bins)

        # Nucleation into first bin
        dNdt[0] = J * m_solvent - G * N[0] / dL

        # Growth between neighbouring bins
        dNdt[1:] = G * (N[:-1] - N[1:]) / dL

        # Liquid concentration mass balance
        dcdt = -rho_c * kv * np.sum(
            L**3 * dNdt
        ) / m_solvent

        return np.concatenate((dNdt, [dcdt]))

    # Initial conditions
    y0 = np.concatenate((N0, [c0]))

    # Concentration at 95% of available crystallisation yield
    c_target = c0 - 0.95 * available_mass / m_solvent

    def target_event(t, y):
        return y[-1] - c_target

    target_event.direction = -1
    target_event.terminal = False

    # Solve over 24 hours
    solution = solve_ivp(
        pbe,
        (0, t_max),
        y0,
        method='BDF',
        events=target_event,
        jac_sparsity=jac_pattern,
        rtol=1e-7,
        atol=1e-9
    )

    # Check solver success
    if not solution.success:
        raise RuntimeError(solution.message)

    # Extract final crystal distribution and concentration
    N_final = solution.y[:n_bins, -1]
    c_final = solution.y[-1, -1]

    # Calculate final crystal mass
    m_final = rho_c * kv * np.sum(N_final * L**3)

    # Calculate final mean crystal length
    L_final = np.sum(N_final * L) / np.sum(N_final)

    # Time to 95% yield and productivity
    if len(solution.t_events[0]) > 0:
        t95 = solution.t_events[0][0]
        productivity = 0.95 * available_mass / (t95 / 3600)
    else:
        t95 = np.nan
        productivity = np.nan

    return {
        'c0': c0,
        'T': T,
        'S0': S0,
        'mass': m_final,
        'length': L_final,
        't95': t95,
        'productivity': productivity,
        'final_concentration': c_final,
        'N_final': N_final
    }


# Initial concentration sensitivity
concentrations = [5, 6, 7, 8, 9, 10]
conc_results = []

print("\nINITIAL CONCENTRATION SENSITIVITY")

for c in concentrations:
    result = run_simulation(c, 15)
    conc_results.append(result)

    print(
        f"c0 = {c} g/kg, "
        f"S0 = {result['S0']:.3f}, "
        f"mass = {result['mass']:.3f} g, "
        f"length = {result['length']:.2f} um, "
        f"t95 = {result['t95']:.2f} s"
    )


# Temperature sensitivity
temperatures = [5, 10, 15, 20, 25]
temp_results = []

print("\nTEMPERATURE SENSITIVITY")

for T in temperatures:
    result = run_simulation(8, T)
    temp_results.append(result)

    print(
        f"T = {T} C, "
        f"S0 = {result['S0']:.3f}, "
        f"mass = {result['mass']:.3f} g, "
        f"length = {result['length']:.2f} um, "
        f"t95 = {result['t95']:.2f} s"
    )


# Plot final crystal size distributions
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Initial concentration sensitivity
for result in conc_results:

    N_final = result['N_final']

    # Normalise crystal population
    distribution = N_final / np.sum(N_final)

    ax[0].plot(
        L,
        distribution,
        label=f"{result['c0']} g/kg"
    )

ax[0].set_xlabel('Crystal length (μm)')
ax[0].set_ylabel('Fraction of crystals per size bin')
ax[0].set_title('Initial Concentration Sensitivity')
ax[0].set_xlim(50, 250)
ax[0].legend()
ax[0].grid(True)


# Temperature sensitivity
for result in temp_results:

    N_final = result['N_final']

    # Normalise crystal population
    distribution = N_final / np.sum(N_final)

    ax[1].plot(
        L,
        distribution,
        label=f"{result['T']}°C"
    )

ax[1].set_xlabel('Crystal length (μm)')
ax[1].set_ylabel('Fraction of crystals per size bin')
ax[1].set_title('Temperature Sensitivity')
ax[1].set_xlim(50, 250)
ax[1].legend()
ax[1].grid(True)

plt.tight_layout()
plt.show()
