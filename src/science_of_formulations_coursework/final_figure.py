
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from initial_conditions import L, dL, N0, rho_c, kv, a, b


# --------------------------------------------------
# 1. Model parameters
# --------------------------------------------------

# Fitted growth parameters
k1 = 25.4139
k2 = 1.3195

# Fitted nucleation parameters
A = 1.4e8
B = 10.0

# Reference conditions
T_ref = 15
c_ref = 8
m_solvent = 1.0       # Assumed solvent mass (kg)
t_max = 86400         # Full simulation time (24 hours)

# Time displayed in top plots
plot_end = 120        # seconds

n_bins = len(L)

# Initial seed mass
m0 = rho_c * kv * np.sum(N0 * L**3)


# --------------------------------------------------
# 2. Growth, nucleation and solubility
# --------------------------------------------------

def solubility(T):
    return a * np.exp(b * T)


def growth_rate(S):
    if S <= 1:
        return 0.0
    return k1 * (S - 1)**k2


def nucleation_rate(S):
    if S <= 1:
        return 0.0
    return A * np.exp(-B / (np.log(S))**2)


# --------------------------------------------------
# 3. Jacobian sparsity pattern
# --------------------------------------------------

jac_pattern = lil_matrix((n_bins + 1, n_bins + 1))

for i in range(n_bins):
    jac_pattern[i, i] = 1
    jac_pattern[i, -1] = 1

    if i > 0:
        jac_pattern[i, i - 1] = 1

jac_pattern[-1, :] = 1
jac_pattern = jac_pattern.tocsr()


# --------------------------------------------------
# 4. Population balance model
# --------------------------------------------------

def run_pbe(c_initial, T, time_points=None):

    c_sat = solubility(T)
    S_initial = c_initial / c_sat

    y0 = np.concatenate((N0, [c_initial]))

    # Undersaturated cases: no growth or dissolution
    if S_initial <= 1:

        if time_points is None:
            time = np.array([0, t_max])
        else:
            time = time_points

        return {
            'time': time,
            'N': np.repeat(
                N0[:, None], len(time), axis=1
            ),
            'c': np.full(len(time), c_initial)
        }

    # Coupled PBE and liquid mass balance
    def pbe(t, y):

        N = y[:n_bins]
        c = y[-1]

        S = c / c_sat
        G = growth_rate(S)
        J = nucleation_rate(S)

        dNdt = np.zeros(n_bins)

        # Nucleation into first bin
        dNdt[0] = J * m_solvent - G * N[0] / dL

        # Growth between neighbouring bins
        dNdt[1:] = G * (N[:-1] - N[1:]) / dL

        # Liquid-phase mass balance
        dcdt = -rho_c * kv * np.sum(
            L**3 * dNdt
        ) / m_solvent

        return np.concatenate((dNdt, [dcdt]))

    # Solve over 24 hours
    solution = solve_ivp(
        pbe,
        (0, t_max),
        y0,
        method='BDF',
        t_eval=time_points,
        jac_sparsity=jac_pattern,
        rtol=1e-7,
        atol=1e-9
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return {
        'time': solution.t,
        'N': solution.y[:n_bins, :],
        'c': solution.y[-1, :]
    }


# --------------------------------------------------
# 5. Method of Moments model
# --------------------------------------------------

mu0 = np.sum(N0)
mu1 = np.sum(N0 * L)
mu2 = np.sum(N0 * L**2)
mu3 = np.sum(N0 * L**3)


def run_mom(c_initial, T, time_points):

    c_sat = solubility(T)

    y0 = [mu0, mu1, mu2, mu3, c_initial]

    def moments_model(t, y):

        M0, M1, M2, M3, c = y

        S = c / c_sat
        G = growth_rate(S)
        J = nucleation_rate(S) * m_solvent

        dM0dt = J
        dM1dt = G * M0
        dM2dt = 2 * G * M1
        dM3dt = 3 * G * M2

        # Liquid concentration mass balance
        dcdt = -rho_c * kv * dM3dt / m_solvent

        return [dM0dt, dM1dt, dM2dt, dM3dt, dcdt]

    solution = solve_ivp(
        moments_model,
        (0, t_max),
        y0,
        method='BDF',
        t_eval=time_points,
        rtol=1e-7,
        atol=1e-9
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution


# --------------------------------------------------
# 6. Reference simulations
# --------------------------------------------------

print("Running reference PBE simulation")

# Detailed output during early crystallisation
time_points = np.concatenate((
    [0],
    np.geomspace(0.01, t_max, 450)
))

pbe_ref = run_pbe(c_ref, T_ref, time_points)

print("Running Method of Moments")

mom_ref = run_mom(c_ref, T_ref, time_points)

# Extract reference results
time = pbe_ref['time']
N_time = pbe_ref['N']
c_time = pbe_ref['c']

# Solid crystal mass over time
solid_mass = rho_c * kv * np.sum(
    N_time * L[:, None]**3,
    axis=0
)

# Mean crystal length from PBE
mean_length_pbe = (
    np.sum(N_time * L[:, None], axis=0)
    / np.sum(N_time, axis=0)
)

# Mean crystal length from Method of Moments
mean_length_mom = (
    mom_ref.y[1, :] / mom_ref.y[0, :]
)

# Time to 99% crystallisation
c_sat_ref = solubility(T_ref)

available_mass = (c_ref - c_sat_ref) * m_solvent
target_mass = m0 + 0.99 * available_mass

reached = np.where(solid_mass >= target_mass)[0]

if len(reached) > 0:
    t99 = time[reached[0]]
else:
    t99 = np.nan

print(f"99% crystallisation time = {t99:.2f} s")
print(f"Final crystal mass = {solid_mass[-1]:.4f} g")
print(
    f"Final mean length (PBE) = "
    f"{mean_length_pbe[-1]:.2f} um"
)
print(
    f"Final mean length (MoM) = "
    f"{mean_length_mom[-1]:.2f} um"
)


# --------------------------------------------------
# 7. Sensitivity simulations
# --------------------------------------------------

concentrations = [5, 6, 7, 8, 9, 10]
temperatures = [5, 10, 15, 20, 25]

conc_results = []
temp_results = []

print("\nRunning initial concentration sensitivity")

for c in concentrations:

    result = run_pbe(c, T_ref)
    N_final = result['N'][:, -1]

    final_length = np.sum(N_final * L) / np.sum(N_final)

    conc_results.append(N_final)

    print(
        f"{c} g/kg: final mean length = "
        f"{final_length:.2f} um"
    )


print("\nRunning temperature sensitivity")

for T in temperatures:

    result = run_pbe(c_ref, T)
    N_final = result['N'][:, -1]

    final_length = np.sum(N_final * L) / np.sum(N_final)

    temp_results.append(N_final)

    print(
        f"{T} C: final mean length = "
        f"{final_length:.2f} um"
    )


# --------------------------------------------------
# 8. Final four-subplot figure
# --------------------------------------------------

fig, ax = plt.subplots(2, 2, figsize=(7, 5))

solid_colour = 'tab:blue'
liquid_colour = 'tab:red'


# (a) Reference crystallisation
ax1 = ax[0, 0]
ax1_right = ax1.twinx()

line1, = ax1.plot(
    time,
    solid_mass,
    color=solid_colour,
    linewidth=1.5,
    label='Solid mass'
)

line2, = ax1_right.plot(
    time,
    c_time,
    color=liquid_colour,
    linestyle='--',
    linewidth=1.5,
    label='Liquid conc.'
)

ax1.set_xlim(0, plot_end)
ax1.set_xticks([0, 30, 60, 90, 120])

ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Solid mass (g)', color=solid_colour)
ax1_right.set_ylabel(
    'Liquid conc. (g/kg)',
    color=liquid_colour
)

ax1.tick_params(axis='y', labelcolor=solid_colour)
ax1_right.tick_params(axis='y', labelcolor=liquid_colour)

ax1.set_title('(a) Reference crystallisation')
ax1.grid(True, alpha=0.3)

# Legend in middle-right
ax1.legend(
    [line1, line2],
    ['Solid mass', 'Liquid conc.'],
    loc='center right',
    fontsize=7,
    framealpha=0.95,
    borderpad=0.3,
    labelspacing=0.3,
    handlelength=1.5
)


# (b) PBE vs Method of Moments
ax2 = ax[0, 1]

ax2.plot(
    time,
    mean_length_pbe,
    color='tab:blue',
    linewidth=1.7,
    label='PBE'
)

ax2.plot(
    time,
    mean_length_mom,
    color='tab:orange',
    linestyle='--',
    linewidth=1.4,
    label='MoM'
)

ax2.set_xlim(0, plot_end)
ax2.set_xticks([0, 30, 60, 90, 120])

ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Mean crystal length (μm)')
ax2.set_title('(b) PBE vs Method of Moments')

# Legend in middle-right
ax2.legend(
    fontsize=7,
    loc='center right',
    framealpha=0.95,
    borderpad=0.3,
    labelspacing=0.3,
    handlelength=1.5
)

ax2.grid(True, alpha=0.3)


# (c) Initial concentration sensitivity
ax3 = ax[1, 0]

for c, N_final in zip(concentrations, conc_results):

    N_plot = np.maximum(N_final, 0)
    distribution = N_plot / np.sum(N_plot)

    ax3.plot(
        L,
        distribution,
        linewidth=1.2,
        label=f'{c} g/kg'
    )

ax3.set_xlim(50, 250)

# No unnecessary extra vertical space
ax3.set_ylim(0, 0.0425)

ax3.set_xlabel('Crystal length (μm)')
ax3.set_ylabel('Fraction per bin')
ax3.set_title('(c) Initial concentration sensitivity')

# Larger single-column legend in top-right
# Away from the distribution peaks
ax3.legend(
    fontsize=7,
    ncol=1,
    loc='upper right',
    framealpha=0.95,
    labelspacing=0.25,
    handlelength=1.5,
    borderpad=0.3
)

ax3.grid(True, alpha=0.3)


# (d) Temperature sensitivity
ax4 = ax[1, 1]

for T, N_final in zip(temperatures, temp_results):

    N_plot = np.maximum(N_final, 0)
    distribution = N_plot / np.sum(N_plot)

    ax4.plot(
        L,
        distribution,
        linewidth=1.2,
        label=f'{T}°C'
    )

ax4.set_xlim(50, 250)

# No unnecessary extra vertical space
ax4.set_ylim(0, 0.0425)

ax4.set_xlabel('Crystal length (μm)')
ax4.set_ylabel('Fraction per bin')
ax4.set_title('(d) Temperature sensitivity')

# Larger single-column legend in top-right
# Away from the distribution peaks
ax4.legend(
    fontsize=7,
    ncol=1,
    loc='upper right',
    framealpha=0.95,
    labelspacing=0.25,
    handlelength=1.5,
    borderpad=0.3
)

ax4.grid(True, alpha=0.3)


# --------------------------------------------------
# 9. Figure formatting and export
# --------------------------------------------------

# Format axes and titles
for axis in ax.flat:
    axis.tick_params(labelsize=6.5)
    axis.xaxis.label.set_size(7.5)
    axis.yaxis.label.set_size(7.5)
    axis.title.set_size(8.5)

ax1_right.tick_params(labelsize=6.5)
ax1_right.yaxis.label.set_size(7.5)

# Tight layout without excessive white space
fig.subplots_adjust(
    left=0.09,
    right=0.91,
    bottom=0.09,
    top=0.94,
    wspace=0.43,
    hspace=0.32
)

# Export figure
fig.savefig('final_crystallisation_figure.pdf')
fig.savefig('final_crystallisation_figure.png', dpi=300)

plt.show()
