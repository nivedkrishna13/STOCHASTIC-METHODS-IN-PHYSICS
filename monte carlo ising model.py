import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ============================================================
# 2D ISING MODEL (your version, kept for comparison & 2D plots)
# ============================================================

def initialize_lattice_2d(L, mode="random"):
    if mode == "random":
        return np.random.choice([-1, 1], size=(L, L))
    elif mode == "up":
        return np.ones((L, L), dtype=int)
    else:
        raise ValueError("mode must be 'random' or 'up'")


def compute_total_energy_2d(spins, J=1.0):
    L = spins.shape[0]
    E = 0.0
    for i in range(L):
        for j in range(L):
            s = spins[i, j]
            s_right = spins[i, (j + 1) % L]
            s_down  = spins[(i + 1) % L, j]
            E += -J * s * (s_right + s_down)
    return E


def compute_total_magnetization_2d(spins):
    return np.sum(spins)


def metropolis_sweep_2d(spins, beta, J=1.0):
    L = spins.shape[0]
    N = L * L

    for _ in range(N):
        i = np.random.randint(0, L)
        j = np.random.randint(0, L)

        s_ij = spins[i, j]

        up    = spins[(i - 1) % L, j]
        down  = spins[(i + 1) % L, j]
        left  = spins[i, (j - 1) % L]
        right = spins[i, (j + 1) % L]

        neighbour_sum = up + down + left + right
        dE = 2.0 * J * s_ij * neighbour_sum

        if dE <= 0.0 or np.random.rand() < np.exp(-beta * dE):
            spins[i, j] = -s_ij

    return spins


def simulate_ising2d_vs_temperature(
    L=20,
    tau_list=None,
    n_eq_sweeps=100,
    n_meas_sweeps=200,
    init_mode="up"
):
    if tau_list is None:
        tau_list = np.linspace(1.0, 7.0, 25)

    e_list = []
    mabs_list = []
    C_list = []

    for tau in tau_list:
        T = tau          # J = k_B = 1
        beta = 1.0 / T

        print(f"[2D] τ = {tau:.3f} (T = {T:.3f}, β = {beta:.3f})")

        spins = initialize_lattice_2d(L, mode=init_mode)

        for _ in range(n_eq_sweeps):
            spins = metropolis_sweep_2d(spins, beta)

        N = L * L
        sum_E = 0.0
        sum_E2 = 0.0
        sum_Mabs = 0.0
        n_samples = 0

        for _ in range(n_meas_sweeps):
            spins = metropolis_sweep_2d(spins, beta)

            E = compute_total_energy_2d(spins)
            M = compute_total_magnetization_2d(spins)

            sum_E    += E
            sum_E2   += E * E
            sum_Mabs += abs(M)
            n_samples += 1

        E_mean    = sum_E / n_samples
        E2_mean   = sum_E2 / n_samples
        Mabs_mean = sum_Mabs / n_samples

        e_per_spin    = E_mean / N
        mabs_per_spin = Mabs_mean / N
        C = (E2_mean - E_mean**2) / (N * T**2)

        e_list.append(e_per_spin)
        mabs_list.append(mabs_per_spin)
        C_list.append(C)

        print(f"  [2D] ⟨e⟩ = {e_per_spin:.4f}, ⟨|m|⟩ = {mabs_per_spin:.4f}, C = {C:.4f}")

    return np.array(tau_list), np.array(e_list), np.array(mabs_list), np.array(C_list)


def animate_three_temperatures_2d(
    L=50,
    tau_values=(1.5, 2.3, 3.5),
    n_eq_sweeps=500,
    sweeps_per_frame=2,
    n_frames=300
):
    betas = [1.0 / tau for tau in tau_values]

    lattices = [initialize_lattice_2d(L, mode="random") for _ in tau_values]

    print("[2D] Equilibrating for animation...")
    for idx, beta in enumerate(betas):
        for _ in range(n_eq_sweeps):
            lattices[idx] = metropolis_sweep_2d(lattices[idx], beta)

    print("[2D] Starting 3-panel animation...")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    images = []

    for ax, tau, lattice in zip(axes, tau_values, lattices):
        im = ax.imshow(lattice, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"τ = {tau}")
        ax.set_xticks([])
        ax.set_yticks([])
        images.append(im)

    plt.tight_layout()

    def update(frame):
        for idx, beta in enumerate(betas):
            for _ in range(sweeps_per_frame):
                lattices[idx] = metropolis_sweep_2d(lattices[idx], beta)
            images[idx].set_data(lattices[idx])
            axes[idx].set_title(f"τ = {tau_values[idx]}, frame {frame}")
        return images

    anim = FuncAnimation(
        fig,
        update,
        frames=n_frames,
        interval=60,
        blit=True
    )

    plt.show()
    return anim


# ============================================================
# 3D ISING MODEL
# ============================================================

def initialize_lattice_3d(L, mode="random"):
    if mode == "random":
        return np.random.choice([-1, 1], size=(L, L, L))
    elif mode == "up":
        return np.ones((L, L, L), dtype=int)
    else:
        raise ValueError("mode must be 'random' or 'up'")


def compute_total_energy_3d(spins, J=1.0):
    """
    3D cubic lattice, periodic BCs.
    Each site interacts with +x, +y, +z to count each bond once.
    """
    L = spins.shape[0]
    E = 0.0
    for i in range(L):
        for j in range(L):
            for k in range(L):
                s = spins[i, j, k]
                sx = spins[(i + 1) % L, j, k]
                sy = spins[i, (j + 1) % L, k]
                sz = spins[i, j, (k + 1) % L]
                E += -J * s * (sx + sy + sz)
    return E


def compute_total_magnetization_3d(spins):
    return np.sum(spins)


def metropolis_sweep_3d(spins, beta, J=1.0):
    """
    One Metropolis sweep in 3D:
    - Try to flip each spin once on average (L^3 random trials).
    """
    L = spins.shape[0]
    N = L * L * L

    for _ in range(N):
        i = np.random.randint(0, L)
        j = np.random.randint(0, L)
        k = np.random.randint(0, L)

        s_ijk = spins[i, j, k]

        xm = spins[(i - 1) % L, j, k]
        xp = spins[(i + 1) % L, j, k]
        ym = spins[i, (j - 1) % L, k]
        yp = spins[i, (j + 1) % L, k]
        zm = spins[i, j, (k - 1) % L]
        zp = spins[i, j, (k + 1) % L]

        neighbour_sum = xm + xp + ym + yp + zm + zp
        dE = 2.0 * J * s_ijk * neighbour_sum

        if dE <= 0.0 or np.random.rand() < np.exp(-beta * dE):
            spins[i, j, k] = -s_ijk

    return spins


def simulate_ising3d_vs_temperature(
    L=10,
    tau_list=None,
    n_eq_sweeps=500,
    n_meas_sweeps=1000,
    init_mode="up"
):
    """
    3D Ising on an L x L x L cubic lattice.

    For each τ (= T in reduced units), measure:
      - mean energy per spin
      - mean |magnetisation| per spin
      - specific heat per spin (from energy fluctuations)
    """
    if tau_list is None:
        tau_list = np.linspace(3.0, 6.0, 20)  # Tc ~ 4.5

    e_list = []
    mabs_list = []
    C_list = []

    for tau in tau_list:
        T = tau
        beta = 1.0 / T

        print(f"[3D] τ = {tau:.3f} (T = {T:.3f}, β = {beta:.3f})")

        spins = initialize_lattice_3d(L, mode=init_mode)

        for _ in range(n_eq_sweeps):
            spins = metropolis_sweep_3d(spins, beta)

        N = L**3
        sum_E = 0.0
        sum_E2 = 0.0
        sum_Mabs = 0.0
        n_samples = 0

        for _ in range(n_meas_sweeps):
            spins = metropolis_sweep_3d(spins, beta)

            E = compute_total_energy_3d(spins)
            M = compute_total_magnetization_3d(spins)

            sum_E    += E
            sum_E2   += E * E
            sum_Mabs += abs(M)
            n_samples += 1

        E_mean    = sum_E / n_samples
        E2_mean   = sum_E2 / n_samples
        Mabs_mean = sum_Mabs / n_samples

        e_per_spin    = E_mean / N
        mabs_per_spin = Mabs_mean / N
        C = (E2_mean - E_mean**2) / (N * T**2)

        e_list.append(e_per_spin)
        mabs_list.append(mabs_per_spin)
        C_list.append(C)

        print(f"  [3D] ⟨e⟩ = {e_per_spin:.4f}, ⟨|m|⟩ = {mabs_per_spin:.4f}, C = {C:.4f}")

    return np.array(tau_list), np.array(e_list), np.array(mabs_list), np.array(C_list)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    # ----------------- 2D demo -----------------
    L2 = 20
    tau2_values = np.linspace(1.0, 7.0, 25)
    n_eq_2d   = 1000
    n_meas_2d = 2000

    tau2, e2, mabs2, C2 = simulate_ising2d_vs_temperature(
        L=L2,
        tau_list=tau2_values,
        n_eq_sweeps=n_eq_2d,
        n_meas_sweeps=n_meas_2d,
        init_mode="up"
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(tau2, C2, "o-")
    axes[0].set_xlabel("τ (2D)")
    axes[0].set_ylabel("C per spin")
    axes[0].set_title(f"2D specific heat, L = {L2}")
    axes[0].grid(True)

    axes[1].plot(tau2, mabs2, "s-")
    axes[1].set_xlabel("τ (2D)")
    axes[1].set_ylabel(r"$\langle |m| \rangle$")
    axes[1].set_title(f"2D magnetisation, L = {L2}")
    axes[1].grid(True)

    axes[2].plot(tau2, e2, "^-")
    axes[2].set_xlabel("τ (2D)")
    axes[2].set_ylabel(r"$\langle e \rangle$")
    axes[2].set_title(f"2D energy, L = {L2}")
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

    # 2D animation (optional)
    animate_2d = False
    if animate_2d:
        animate_three_temperatures_2d(
            L=50,
            tau_values=(1.5, 2.3, 3.5),
            n_eq_sweeps=500,
            sweeps_per_frame=2,
            n_frames=300
        )

    # ----------------- 3D demo -----------------
    L3 = 10              # keep small, cost ~ L^3
    tau3_values = np.linspace(3.0, 6.0, 16)  # around Tc ~ 4.5
    n_eq_3d   = 500
    n_meas_3d = 1000

    tau3, e3, mabs3, C3 = simulate_ising3d_vs_temperature(
        L=L3,
        tau_list=tau3_values,
        n_eq_sweeps=n_eq_3d,
        n_meas_sweeps=n_meas_3d,
        init_mode="up"
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(tau3, C3, "o-")
    axes[0].set_xlabel("τ (3D)")
    axes[0].set_ylabel("C per spin")
    axes[0].set_title(f"3D specific heat, L = {L3}")
    axes[0].grid(True)

    axes[1].plot(tau3, mabs3, "s-")
    axes[1].set_xlabel("τ (3D)")
    axes[1].set_ylabel(r"$\langle |m| \rangle$")
    axes[1].set_title(f"3D magnetisation, L = {L3}")
    axes[1].grid(True)

    axes[2].plot(tau3, e3, "^-")
    axes[2].set_xlabel("τ (3D)")
    axes[2].set_ylabel(r"$\langle e \rangle$")
    axes[2].set_title(f"3D energy, L = {L3}")
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()