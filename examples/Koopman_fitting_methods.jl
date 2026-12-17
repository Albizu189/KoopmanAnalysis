# ============================================================================
# Prediction accuracy comparison across Koopman fitting methods
# — multi-trajectory training + common random test starts —
# ============================================================================
# Training paradigm: multi-trajectory with perturbed initial conditions
#   (avoids the flat-line artefact from starting exactly at a silent fixed
#   point).  All methods that support multi-trajectory data use the same
#   pooled training set.  HAVOK keeps a single continuous orbit because the
#   continuous-time forcing model requires trajectory continuity.
#
# Test paradigm: one fresh continuous trajectory from a perturbed IC.
#   Test start indices are drawn ONCE and reused by every method so the
#   comparison is fair.
# ============================================================================

using KoopmanAnalysis
using KoopmanAnalysis.Systems
using KoopmanAnalysis.Config
using KoopmanAnalysis.Plotting
using KoopmanAnalysis.Figures
using KoopmanAnalysis.Regimes
using KoopmanAnalysis.Utils
using KoopmanAnalysis.Spectral
using KoopmanAnalysis.Dictionaries
using KoopmanAnalysis.EDMD
using KoopmanAnalysis.DataGeneration
using KoopmanAnalysis.Hankel

using LinearAlgebra: BLAS
BLAS.set_num_threads(1)   # critical when using Julia threads

using CairoMakie
using Statistics
using Random
using LinearAlgebra
using Printf
using JLD2
using LaTeXStrings
using Dates

CairoMakie.activate!(type="png")
set_koopman_theme!()

const SEED = 42
Random.seed!(SEED)

# ============================================================================
# DISK-BACKING UTILITIES
# ============================================================================

fmt_bytes(b::Integer) = b >= 1<<30 ? @sprintf("%.2f GiB", b/2^30) :
                        b >= 1<<20 ? @sprintf("%.2f MiB", b/2^20) :
                        @sprintf("%.2f KiB", b/2^10)

print_mem(tag::AbstractString) =
    @printf("%-55s free RAM: %.2f GiB\n", tag, Sys.free_memory()/2^30)

const HEAVY_RESULT_FIELDS = (:S, :ΨX, :ΨY, :X_r)

function offload_result!(f, res, mid; heavy_fields=HEAVY_RESULT_FIELDS)
    pairs  = Pair{Symbol,Any}[]
    stored = Dict{UInt,String}()
    for fname in fieldnames(typeof(res))
        val = getfield(res, fname)
        if fname in heavy_fields && val isa AbstractArray
            target = val isa SubArray ? parent(val) : val
            key = objectid(target)
            if haskey(stored, key)
                @printf("    %-8s shares storage with %s (view — not duplicated)\n",
                        String(fname), stored[key])
            else
                if target !== val
                    path = "fit/$mid/$(String(fname))_full"
                    f[path] = target
                    @printf("    offloaded %-8s -> %s (%s, shared parent of views)\n",
                            String(fname), path, fmt_bytes(sizeof(target)))
                else
                    path = "fit/$mid/$(String(fname))"
                    f[path] = target
                    @printf("    offloaded %-8s -> %s (%s)\n",
                            String(fname), path, fmt_bytes(sizeof(target)))
                end
                stored[key] = path
            end
            try
                setfield!(res, fname, nothing)
            catch
            end
            push!(pairs, fname => nothing)
        else
            push!(pairs, fname => val)
        end
    end
    return (; pairs...)
end

# ============================================================================
# GLOBAL CONFIGURATION
# ============================================================================

experiment_type = "HiddenDim-OldTest-multitraj-delays"
regime_system   = "FHN"
regime_name     = length(ARGS) > 0 ? ARGS[1] : "stable-limit-cycle"

showdim = [1]
n_show  = length(showdim)

# --- Local path configuration (see LocalPaths.jl.example) ---
const _LOCAL_PATHS = joinpath(@__DIR__, "LocalPaths.jl")
include(isfile(_LOCAL_PATHS) ? _LOCAL_PATHS : joinpath(@__DIR__, "LocalPaths.jl.example"))
import .LocalPaths: DATA_ROOT, RESULTS_ROOT

save_dir = default_save_dir(regime_system, regime_name;
                            base_dir=RESULTS_ROOT, subdir=experiment_type)
mkpath(save_dir)
println("Output directory: ", save_dir)

data_save_dir = default_save_dir(regime_system, regime_name;
                                 base_dir=DATA_ROOT, subdir=experiment_type)
mkpath(data_save_dir)

save_path = joinpath(data_save_dir,
                     "prediction_accuracy_results-$regime_system-$regime_name.jld2")
isfile(save_path) && rm(save_path)
println("Datasets directory: ", save_path)

print_mem("start")

# ============================================================================
# SYSTEM PARAMETERS
# ============================================================================

p_det = if regime_system == "VanderPol"
    vanderpol_parameters(regime_name; noise_type=:none, sigma=0.0, noise_mask=[1.0,0.0,0.0])
elseif regime_system == "Epileptor3D"
    epileptor3d_parameters(regime_name; noise_type=:none, sigma=0.0, noise_mask=[1.0,0.0,0.0])
elseif regime_system == "Lorenz"
    lorenz_parameters(regime_name; noise_type=:none, sigma=0.0, noise_mask=[1.0,1.0,1.0])
elseif regime_system == "FHN"
    fhn_parameters(regime_name; noise_type=:none, sigma=0.0, noise_mask=[1.0,0.0])
elseif regime_system == "Duffing"
    duffing_parameters(regime_name; noise_type=:none, sigma=0.0, noise_mask=[1.0,0.0])
elseif regime_system == "Rossler"
    rossler_parameters("stable-limit-cycle"; noise_type=:none, sigma=0.0, noise_mask=[1.0,0.0,0.0])
else
    error("Unknown regime_system: $regime_system")
end

f_det = if regime_system == "VanderPol"
    vanderpol_drift(p_det)
elseif regime_system == "Epileptor3D"
    epileptor3d_drift(p_det)
elseif regime_system == "Lorenz"
    lorenz_drift(p_det)
elseif regime_system == "FHN"
    fhn_drift(p_det)
elseif regime_system == "Duffing"
    duffing_drift(p_det)
elseif regime_system == "Rossler"
    rossler_drift(p_det)
end

a_param = if regime_system == "FHN"
    p_det.a
elseif regime_system == "VanderPol"
    p_det.mu
elseif regime_system == "Lorenz"
    p_det.σ
elseif regime_system == "Epileptor3D"
    p_det.c
elseif regime_system == "Duffing"
    p_det.delta
else
    0.0
end

b_param = if regime_system == "FHN"
    p_det.b
elseif regime_system == "Lorenz"
    p_det.ρ
elseif regime_system == "Epileptor3D"
    p_det.d_star
elseif regime_system == "Duffing"
    p_det.beta
else
    0.0
end

c_param = if regime_system == "FHN"
    p_det.epsilon
elseif regime_system == "Lorenz"
    p_det.β
elseif regime_system == "Epileptor3D"
    p_det.tau0
elseif regime_system == "Duffing"
    p_det.alpha
else
    0.0
end

d_param = if regime_system == "FHN"
    p_det.I_ext
else
    0.0
end

sys_param_str = if regime_system == "FHN"
    "FHN: a=$a_param, b=$b_param, ε=$c_param, I=$d_param"
elseif regime_system == "VanderPol"
    "VdP: μ=$a_param"
elseif regime_system == "Lorenz"
    "Lorenz: σ=$a_param, ρ=$b_param, β=$(round(c_param,digits=2))"
elseif regime_system == "Epileptor3D"
    "Epileptor3D: c=$a_param, d★=$b_param, τ₀=$c_param"
elseif regime_system == "Duffing"
    "Duffing: δ=$a_param, β=$b_param, α=$c_param"
else
    ""
end

println("Parameters: ", sys_param_str)

# ============================================================================
# TIME / DATA SIZE
# ============================================================================

dt_internal = 0.01
nLag        = 10
dt_eff      = dt_internal * nLag

n_train  = 1500000
n_pred   = 1000

m_embed   = 20
tau_delay = 1
max_lag   = (m_embed - 1) * tau_delay

burn_in  = 0   # discarded snapshots from the start of each trajectory

n_traj       = 2000
window_ic    = 1.0

# Length of each training trajectory (including lag buffer for delay embedding)
m_traj = div(n_train, n_traj) + max_lag + 1
n_pairs_per_traj = m_traj - max_lag

n_traj_test = 10
window_ic_test = 1.0

println("dt = ", dt_internal, " s  |  nLag = ", nLag, "  |  dt_eff = ", dt_eff, " s")
println("Embedding: m=$m_embed, tau=$tau_delay, max_lag=$max_lag")
println("Train: $n_train snapshots |  Predict: $n_pred steps")
println("Trajectories: $n_traj × $m_traj steps  ($n_pairs_per_traj pairs each)")

# ============================================================================
# FIXED POINTS
# ============================================================================

x0_silent = fixed_point(regime_system, p_det)
println("Silent-state fixed point: x0 = ", x0_silent)

# ============================================================================
# TRAINING DATA — multi-trajectory with perturbed ICs
# ============================================================================
println("\n" * "="^60)
println("Generating multi-trajectory training data ...")
println("="^60)

X_train_raw, Y_train_raw, _, _, _ = edmd_training_data(
    regime_system, regime_name;
    m_train        = m_traj,
    n_trajectories = n_traj,
    window         = window_ic,
    dt             = dt_internal,
    nLag           = nLag,
    center         = x0_silent
)

n_xy_total = size(X_train_raw, 2)
println("Raw training data: ", size(X_train_raw), "  (", n_xy_total, " snapshot pairs)")
print_mem("after multi-trajectory generation")

# `dim` is the ORIGINAL state dimension; fitting uses only showdim.
dim = size(X_train_raw, 1)
length(unique(showdim)) == n_show || error("showdim contains repeated indices")
all(d -> 1 <= d <= dim, showdim) || error("showdim must be a subset of 1:$dim")

X_train_show = X_train_raw[showdim, :]
Y_train_show = Y_train_raw[showdim, :]

# ---------------------------------------------------------------------------
# Figure 01 — Original training data (multi-trajectory pool)
# ---------------------------------------------------------------------------
fig = fig_training_data(X_train_raw;
    dim=2, projection_dims=(1, 2),
    title="Multi-trajectory training data pool",
    subtitle="$regime_system $regime_name | $n_traj trajectories × $m_traj steps",
    param_str="dt=$dt_internal, nLag=$nLag, window_ic=$window_ic")
save(joinpath(save_dir, "01_original_training_data.png"), fig)
println("Saved: 01_original_training_data.png")
fig = nothing; GC.gc()

# ============================================================================
# HAVOK training — single continuous trajectory (needs continuity for forcing)
# ============================================================================
println("\nGenerating single continuous trajectory for HAVOK ...")

x0_havok    = x0_silent .+ ones(length(x0_silent))
n_havok     = n_train + max_lag + n_pred + burn_in
X_havok_raw = rk4(f_det, x0_havok, dt_internal, n_havok; nLag=nLag)
energy_havok = 0.9999

# ============================================================================
# EXACT OLD-DATA COMPATIBILITY EXPERIMENT
# ============================================================================

const RUN_EXACT_OLD_DATA = true

const OLD_RESULTS_FILE = get(
    ENV,
    "KOOPMAN_OLD_RESULTS",
    "/data/sofia/Classical_Koopman/" *
    "HiddenDim-Large-multitraj-delays-highreg/" *
    "FHN-limit-cycle-regime/" *
    "state_space_multitraj_results-FHN-stable-limit-cycle-show1.jld2"
)

# ============================================================================
# EXACT OLD-DATA COMPATIBILITY HELPERS
# ============================================================================

function load_old_reference(path::AbstractString)
    isfile(path) || error(
        "Old reference file not found: $path\n" *
        "Set ENV[\"KOOPMAN_OLD_RESULTS\"] to its local path."
    )

    required = (
        "X_aug", "Y_aug",
        "dict_info", "K", "B_reduced", "lambda",
        "S_test", "test_starts", "n_pred",
        "X_true_delay", "X_pred_delay",
        "showdim", "m_embed_delay", "tau_delay",
        "n_traj", "m_traj", "n_state", "n_pairs_total",
        "dt_eff", "phys_idx", "P_plot",
    )

    return jldopen(path, "r") do f
        missing_keys = filter(k -> !haskey(f, k), required)
        isempty(missing_keys) || error(
            "The selected old file is missing required keys: " *
            join(missing_keys, ", ")
        )

        (
            X             = read(f, "X_aug"),
            Y             = read(f, "Y_aug"),
            dict_info     = read(f, "dict_info"),
            K             = read(f, "K"),
            B_reduced     = read(f, "B_reduced"),
            lambda        = read(f, "lambda"),
            S_test        = read(f, "S_test"),
            test_starts   = Int.(read(f, "test_starts")),
            n_pred        = Int(read(f, "n_pred")),
            X_true_delay  = read(f, "X_true_delay"),
            X_pred_delay  = read(f, "X_pred_delay"),
            showdim       = read(f, "showdim"),
            m_embed_delay = Int(read(f, "m_embed_delay")),
            tau_delay     = Int(read(f, "tau_delay")),
            n_traj        = Int(read(f, "n_traj")),
            m_traj        = Int(read(f, "m_traj")),
            n_state       = Int(read(f, "n_state")),
            n_pairs_total = Int(read(f, "n_pairs_total")),
            dt_eff        = read(f, "dt_eff"),
            phys_idx      = Int.(read(f, "phys_idx")),
            P_plot        = read(f, "P_plot"),
        )
    end
end

function pair_data_from_old_matrices(old_ref)
    X_old = old_ref.X
    Y_old = old_ref.Y

    size(X_old) == size(Y_old) ||
        error("Old X_aug and Y_aug have different sizes: " *
              "$(size(X_old)) versus $(size(Y_old))")

    n_state_old, n_pairs_total = size(X_old)
    n_state_old == old_ref.n_state ||
        error("Old X_aug has $n_state_old rows, but metadata says " *
              "n_state=$(old_ref.n_state)")

    n_pairs_total == old_ref.n_pairs_total ||
        error("Old X_aug has $n_pairs_total columns, but metadata says " *
              "n_pairs_total=$(old_ref.n_pairs_total)")

    n_trajectories = old_ref.n_traj
    n_pairs_total % n_trajectories == 0 ||
        error("Old pair count is not divisible by n_traj=$n_trajectories")

    n_pairs = div(n_pairs_total, n_trajectories)

    expected_pairs =
        old_ref.m_traj -
        (old_ref.m_embed_delay - 1) * old_ref.tau_delay

    n_pairs == expected_pairs ||
        error("Inferred $n_pairs pairs per trajectory; expected " *
              "$expected_pairs from the old embedding metadata")

    # Each trajectory has n_pairs X states and one additional terminal Y state.
    S_all = zeros(
        n_state_old,
        (n_pairs + 1) * n_trajectories
    )
    x_idx = Vector{Int}(undef, n_pairs_total)
    y_idx = Vector{Int}(undef, n_pairs_total)
    cols  = Vector{UnitRange{Int}}(undef, n_trajectories)

    for i in 1:n_trajectories
        src = ((i - 1) * n_pairs + 1):(i * n_pairs)
        dst = (i - 1) * (n_pairs + 1)

        # In the old materialised pairs, the next X state must be exactly
        # the preceding Y state within each trajectory.
        X_old[:, src[2:end]] == Y_old[:, src[1:end-1]] ||
            error("Old X/Y pairs are not consecutive in trajectory $i; " *
                  "they cannot be represented by one shared parent matrix")

        S_all[:, (dst + 1):(dst + n_pairs)] .= X_old[:, src]
        S_all[:, dst + n_pairs + 1] .= Y_old[:, last(src)]

        x_idx[src] .= (dst + 1):(dst + n_pairs)
        y_idx[src] .= (dst + 2):(dst + n_pairs + 1)

        cols[i] = (dst + 1):(dst + n_pairs + 1)
    end

    pd_old = (
        S       = S_all,
        x       = x_idx,
        y       = y_idx,
        cols    = cols,
        n_pairs = n_pairs,
        m_traj  = old_ref.m_traj,
    )

    # Verify that the reconstruction reproduces every saved old pair exactly.
    X_rec, Y_rec = pair_views(pd_old)
    X_rec == X_old || error("Reconstructed X pairs differ from X_aug")
    Y_rec == Y_old || error("Reconstructed Y pairs differ from Y_aug")

    println("  Reconstructed shared parent: ", size(pd_old.S))
    println("  Exact old pairs recovered:   ", n_pairs_total)
    println("  Pairs per trajectory:        ", n_pairs)

    return pd_old
end

relative_frobenius(A, B) =
    norm(A - B) / max(norm(B), eps(Float64))

# ============================================================================
# TRAINING DELAY MATRIX — built per-trajectory to avoid cross-boundary leakage
# ============================================================================
println("\nBuilding per-trajectory delay matrix from training pool ...")

n_pairs_per_traj = m_traj - max_lag
S_train_list = Matrix{Float64}[]
for t in 1:n_traj
    start_col = (t - 1) * m_traj + 1
    end_col   = t * m_traj
    X_traj    = X_train_show[:, start_col:end_col]
    S_traj    = build_hankel_multichannel(X_traj, m_embed, tau_delay)
    push!(S_train_list, S_traj)
end
S_train = hcat(S_train_list...)
println("S_train: ", size(S_train), "  (", n_traj, " trajectories × ", n_pairs_per_traj, " delay states)")

# ---------------------------------------------------------------------------
# POD of the SHOWN-ONLY delay matrix — visualization only, as in old script
# ---------------------------------------------------------------------------
n_state  = n_show * m_embed
n_hidden = dim - n_show
n_plot   = dim
phys_idx = [(j - 1) * m_embed + 1 for j in 1:n_show]

if n_hidden > 0
    # Memory-efficient POD: no n_state × n_snapshots Vt allocation.
    G_pod = S_train * S_train'
    E_pod = eigen(Symmetric(G_pod))
    p_pod = sortperm(E_pod.values; rev=true)

    U_pod = E_pod.vectors[:, p_pod]
    σ_pod = sqrt.(max.(E_pod.values[p_pod], 0.0))

    println("  POD singular values (first $(min(10, n_state))): ",
            round.(σ_pod[1:min(10, n_state)], digits=4))
else
    U_pod = Matrix{Float64}(I, n_state, n_state)
    σ_pod = ones(n_state)
end

# P_plot: shown physical coordinates + first (dim-n_show) POD directions.
P_plot = zeros(n_plot, n_state)
for j in 1:n_show
    P_plot[j, phys_idx[j]] = 1.0
end

plot_labels = vcat(
    ["x$(d)" for d in showdim],
    ["POD$h" for h in 1:n_hidden]
)

if n_hidden > 0
    n_plot = 2
    # P_plot[n_show+1:n_plot, :] = U_pod[:, 1:n_hidden]'
    P_plot = U_pod[:, 1:2]'
    plot_labels = ["POD1", "POD2"]
end
projection_title = n_hidden > 0 ? "first two POD modes" : "shown physical coordinates"

X_train_delay = P_plot * S_train

fig = fig_training_data(X_train_delay;
    dim=2,
    projection_dims=(1, 2),
    dim_labels=plot_labels,
    title="Training data — $projection_title",
    subtitle="$regime_system $regime_name",
    param_str="m_embed=$m_embed, tau_delay=$tau_delay, " *
              "n_pairs=$(size(S_train,2))"
)

save(joinpath(save_dir, "02_training_data_delay_conformed.png"), fig)
println("Saved: 02_training_data_delay_conformed.png")
fig = nothing
GC.gc()

# ============================================================================
# HAVOK RANK from energy threshold on the HAVOK delay matrix
# ============================================================================
println("\nComputing HAVOK energy-based rank ...")

H_havok = build_hankel_multichannel(X_havok_raw[showdim, :], m_embed, tau_delay)
F_havok = svd(H_havok)
Σ       = F_havok.S
total_energy = sum(Σ.^2)
cum_energy   = cumsum(Σ.^2)
r_havok      = findfirst(cum_energy .>= energy_havok * total_energy)
if isnothing(r_havok)
    r_havok = length(Σ)
end
println("  HAVOK singular values (first 10): ", round.(Σ[1:min(10,length(Σ))], digits=4))
println("  Energy threshold: 0.99  →  rank r = $r_havok  (captures " *
        "$(round(100*cum_energy[r_havok]/total_energy, digits=2))% of variance)")

# ============================================================================
# TEST DATA — multi-trajectory with perturbed ICs (same paradigm as training)
# ============================================================================
println("\nGenerating test data (multi-trajectory, perturbed ICs)...")

m_test = n_pred + max_lag + 1
X_test_raw, Y_test_raw, _, _, _ = edmd_training_data(
    regime_system, regime_name;
    m_train        = m_test,
    n_trajectories = n_traj_test,
    window         = window_ic_test,
    dt             = dt_internal,
    nLag           = nLag,
    center         = x0_silent
)

# Prediction receives only the shown delay state at the anchor.
# Future test values are retained exclusively as ground truth.
S0_test = zeros(n_state, n_traj_test)
X_true_all = zeros(n_show, n_pred + 1, n_traj_test)

for t in 1:n_traj_test
    start_col = (t - 1) * m_test + 1
    end_col   = t * m_test
    X_traj    = X_test_raw[showdim, start_col:end_col]

    anchor_raw_idx = max_lag + 1

    # Only the initial history constructs the delay-state initial condition.
    X_seed = X_traj[:, 1:anchor_raw_idx]
    S0_test[:, t] = build_hankel_multichannel(
        X_seed, m_embed, tau_delay)[:, 1]

    # Future values are used only for evaluating prediction error.
    X_true_all[:, :, t] =
        X_traj[:, anchor_raw_idx:(anchor_raw_idx + n_pred)]
end

println("  Test trajectories: $n_traj_test × $m_test steps")
println("  S0_test (delay ICs): $(size(S0_test))")

# ============================================================================
# STATE-SPACE DICTIONARY (RBF) — subsampled before clustering to avoid OOM
# ============================================================================
const RBF_DICT_PARAMS = (nRBF=1000, include_states=true,
                         kernel_type=:thinplate, seed=nothing,
                         max_points=nothing)

# ============================================================================
# METHOD CONFIGURATION
# ============================================================================

METHOD_CONFIGS = Dict(
    "DMD"           => (dict=:none, m_embed=1,       tau_delay=1,          rank=nothing, extra=(; use_svd=false, return_ψ=false)),
    "Hankel_DMD"    => (dict=:none, m_embed=m_embed, tau_delay=tau_delay,  rank=nothing, extra=(; use_svd=true,  return_ψ=false)),
    "HAVOK"         => (dict=:havok, m_embed=m_embed, tau_delay=tau_delay, rank=:havok,  extra=(; use_svd=true,  return_ψ=false)),
    "Hankel_DMD_r"  => (dict=:none, m_embed=m_embed, tau_delay=tau_delay,  rank=2,  extra=(; use_svd=true,  return_ψ=false)),
    "EDMD"          => (dict=:RBF,  m_embed=1,       tau_delay=1,          rank=nothing, extra=(; use_svd=false, return_ψ=true)),
    "Hankel_EDMD"   => (dict=:RBF,  m_embed=m_embed, tau_delay=tau_delay,  rank=nothing, extra=(; use_svd=false,  return_ψ=true)),
    "Hankel_EDMD_r" => (dict=:RBF,  m_embed=m_embed, tau_delay=tau_delay,  rank=2,  extra=(; use_svd=true,  return_ψ=true)),
)

function build_method_config(mid; dt, r_havok)
    haskey(METHOD_CONFIGS, mid) || error("Unknown method $mid")
    c = METHOD_CONFIGS[mid]
    r_use = (c.rank == :havok) ? r_havok : c.rank
    KoopmanConfig(;
        m_embed     = c.m_embed,
        tau_delay   = c.tau_delay,
        r           = r_use,
        use_svd     = c.extra.use_svd,
        dict_type   = c.dict,
        dict_params = (c.dict == :RBF) ? RBF_DICT_PARAMS : NamedTuple(),
        edmd_method = :ridge,
        edmd_alpha  = 1e-1,
        proj_alpha  = 1e-6,
        dt          = dt,
        return_ψ    = c.extra.return_ψ,
        verbose     = true,
    )
end

# ============================================================================
# PREDICTION HELPERS — explicit initial conditions from integrated sampling
# ============================================================================

function predict_dmd(K::AbstractMatrix, X_ics::AbstractMatrix, n_pred::Int)
    n_traj = size(X_ics, 2)
    n_state = size(X_ics, 1)
    X_pred = zeros(1, n_pred + 1, n_traj)
    x = Vector{Float64}(undef, n_state)
    for j in 1:n_traj
        @inbounds for i in 1:n_state
            x[i] = X_ics[i, j]
        end
        X_pred[1, 1, j] = x[1]
        @inbounds for k in 1:n_pred
            x .= K * x
            X_pred[1, k+1, j] = x[1]
        end
    end
    return X_pred
end

function predict_hankel_dmd(K::AbstractMatrix, S_ics::AbstractMatrix, n_pred::Int)
    n_traj = size(S_ics, 2)
    m = size(S_ics, 1)
    X_pred = zeros(1, n_pred + 1, n_traj)
    s = Vector{Float64}(undef, m)
    s_next = Vector{Float64}(undef, m)
    for j in 1:n_traj
        @inbounds for i in 1:m
            s[i] = S_ics[i, j]
        end
        X_pred[1, 1, j] = s[1]
        @inbounds for k in 1:n_pred
            s_next .= K * s
            s, s_next = s_next, s
            X_pred[1, k+1, j] = s[1]
        end
    end
    return X_pred
end

function predict_edmd_rbf(res, S_ics::AbstractMatrix, n_pred::Int)
    n_traj = size(S_ics, 2)
    n_state = size(S_ics, 1)
    nPsi = size(res.K, 1)
    X_pred = zeros(1, n_pred + 1, n_traj)

    s = Vector{Float64}(undef, n_state)
    s_next = Vector{Float64}(undef, n_state)
    n_reduced = isnothing(res.U_r) ? n_state : size(res.U_r, 2)
    x_r = Vector{Float64}(undef, n_reduced)
    ψ = Vector{Float64}(undef, nPsi)
    ψ_next = Vector{Float64}(undef, nPsi)

    for j in 1:n_traj
        @inbounds for i in 1:n_state
            s[i] = S_ics[i, j]
        end
        X_pred[1, 1, j] = s[1]

        if isnothing(res.U_r)
            x_r .= s
        else
            mul!(x_r, res.U_r', s)
        end
        ψ_tmp = lift_state(x_r, res.dict_info)
        ψ .= ψ_tmp

        @inbounds for k in 1:n_pred
            mul!(ψ_next, res.K', ψ)
            x_next = res.B_reduced * ψ_next
            if isnothing(res.U_r)
                s_next .= x_next
            else
                mul!(s_next, res.U_r, x_next)
            end
            X_pred[1, k+1, j] = s_next[1]
            s .= s_next
            ψ .= ψ_next
        end
    end
    return X_pred
end

function predict_havok_from_ics(res, S_ics::AbstractMatrix,
                                n_pred::Int; dt::Real)
    A = res.dict_info.A
    Bv = vec(res.dict_info.B)
    U_r = res.U_r

    r = size(U_r, 2)
    r_lin = r - 1
    n_traj = size(S_ics, 2)

    X_pred = zeros(1, n_pred + 1, n_traj)

    for j in 1:n_traj
        s0 = S_ics[:, j]
        v_full = U_r' * s0

        v = collect(v_full[1:r_lin])
        u = v_full[r]       # frozen initial forcing: no future information

        X_pred[1, 1, j] = s0[1]

        for k in 1:n_pred
            k1 = A * v                      .+ Bv .* u
            k2 = A * (v .+ 0.5 .* dt .* k1) .+ Bv .* u
            k3 = A * (v .+ 0.5 .* dt .* k2) .+ Bv .* u
            k4 = A * (v .+ dt .* k3)        .+ Bv .* u

            v .+= (dt / 6) .* (k1 .+ 2 .* (k2 .+ k3) .+ k4)

            s_next = U_r * vcat(v, u)
            X_pred[1, k+1, j] = s_next[1]
        end
    end

    return X_pred
end

function compute_rmse(X_true::AbstractArray, X_pred::AbstractArray)
    diff = X_true .- X_pred
    return sqrt(mean(diff .^ 2))
end

# ============================================================================
# FIT & PREDICT — method loop
# ============================================================================

method_list = [
#    ("DMD",           "DMD (no embedding)"),
#    ("Hankel_DMD",    "Hankel-DMD (full rank)"),
#    ("HAVOK",         "HAVOK (continuous, RK4)"),
#    ("Hankel_DMD_r",  "Hankel-DMD (r = $((METHOD_CONFIGS["Hankel_DMD_r"].rank == :havok) ? r_havok : METHOD_CONFIGS["Hankel_DMD_r"].rank))"),
#    ("EDMD",          "RBF-EDMD (no embedding)"),
    ("Hankel_EDMD",   "Hankel RBF-EDMD (full)"),
#    ("Hankel_EDMD_r", "Hankel RBF-EDMD (r = $((METHOD_CONFIGS["Hankel_EDMD_r"].rank == :havok) ? r_havok : METHOD_CONFIGS["Hankel_EDMD_r"].rank))"),
]

all_results = Dict{String,Any}()
K_mats      = Dict{String,AbstractMatrix}()
spectral_table = Dict{String, NamedTuple}()

for (mid, tag) in method_list
    println("\n", "="^70)
    println("Method: $mid  ($tag)")
    println("="^70)

    cfg = build_method_config(mid; dt=dt_eff, r_havok=r_havok)
    println(cfg)

    old_ref = (mid == "Hankel_EDMD" && RUN_EXACT_OLD_DATA
    ) ? load_old_reference(OLD_RESULTS_FILE) : nothing

    if old_ref !== nothing
        println("  Loaded exact old reference: ", OLD_RESULTS_FILE)

        old_ref.showdim == showdim ||
            error("Old file has showdim=$(old_ref.showdim), " *
                "but the current experiment has showdim=$showdim")

        old_ref.m_embed_delay == m_embed ||
            error("Old m_embed=$(old_ref.m_embed_delay), current m_embed=$m_embed")

        old_ref.tau_delay == tau_delay ||
            error("Old tau_delay=$(old_ref.tau_delay), " *
                "current tau_delay=$tau_delay")

        old_ref.n_traj == n_traj ||
            error("Old n_traj=$(old_ref.n_traj), current n_traj=$n_traj")

        old_ref.m_traj == m_traj ||
            error("Old m_traj=$(old_ref.m_traj), current m_traj=$m_traj")

        old_ref.n_state == n_state ||
            error("Old n_state=$(old_ref.n_state), current n_state=$n_state")

        old_ref.phys_idx == phys_idx ||
            error("Old phys_idx=$(old_ref.phys_idx), " *
                "current phys_idx=$phys_idx")

        old_ref.dt_eff == dt_eff ||
            error("Old dt_eff=$(old_ref.dt_eff), current dt_eff=$dt_eff")

        old_di = old_ref.dict_info

        get(old_di, :type, :rbf) == :rbf ||
            error("The old reference is not an RBF-EDMD result")

        size(old_di.centers, 1) == n_state ||
            error("Old centres have size $(size(old_di.centers)); " *
                "expected ($n_state, :)")

        get(old_di, :norm_stats, nothing) === nothing ||
            error("This compatibility patch expects the old unnormalised dictionary")
    end

    # -----------------------------------------------------------------------
    # Training data selection and fit
    # -----------------------------------------------------------------------
    if mid in ("DMD", "EDMD")
        # Unembedded methods: only the currently shown physical coordinates.
        X_fit = X_train_show
        Y_fit = Y_train_show
        println("  Using multi-trajectory shown-state pool: ", size(X_fit))
        res = state_analysis(X_fit, Y_fit, cfg)

    elseif mid == "HAVOK"
        # Continuous HAVOK trajectory, embedded only in the shown coordinates.
        S_havok = build_hankel_multichannel(
            X_havok_raw[showdim, :], m_embed, tau_delay)
        println("  Using single continuous shown trajectory for HAVOK: ",
                size(S_havok))
        res = hankel_analysis(S_havok, cfg)

    # else
    #     # Pair-based Hankel methods: embed ONLY the shown coordinates.
    #     pd = delay_embed_pairs(X_train_show, Y_train_show,
    #                            cfg.m_embed, cfg.tau_delay;
    #                            n_trajectories=n_traj)
    #     println("  Using shown delay-embedded pairs: ", size(pd.S))
    #     res = pair_analysis(pd, cfg)
    # end
    else
        if old_ref !== nothing
            # Exact old X_aug/Y_aug, represented as a shared-parent pair dataset.
            pd = pair_data_from_old_matrices(old_ref)
            old_di = old_ref.dict_info

            # These centres are consumed directly by _build_dict_and_project.
            # Therefore cluster_data/k-means is never called.
            dict_params_old = merge(
                cfg.dict_params,
                (
                    nRBF           = size(old_di.centers, 2),
                    include_states = old_di.include_states,
                    state_indices  = get(old_di, :state_indices, nothing),
                    kernel_type    = get(old_di, :kernel_type, :thinplate),
                    sigma          = get(old_di, :sigma, nothing),
                    normalize      = false,
                    centers        = old_di.centers,
                    seed           = nothing,
                    max_points     = nothing,
                )
            )

            # Match the legacy fitting configuration explicitly.
            cfg = KoopmanConfig(
                m_embed     = old_ref.n_state,  # legacy state_analysis setting
                tau_delay   = old_ref.tau_delay,
                r           = nothing,
                use_svd     = false,
                dict_type   = :RBF,
                dict_params = dict_params_old,
                edmd_method = :ridge,
                edmd_alpha  = 1e-1,
                proj_alpha  = 1e-6,
                dt          = old_ref.dt_eff,
                return_ψ    = true,
                verbose     = true,
            )

            println("  Fitting pair-based EDMD with exact old pairs and centres")
            println("  Supplied centres: ", size(old_di.centers))
            res = pair_analysis(pd, cfg)

            # ----------------------------------------------------------
            # OLD-FEATURE COMPARISON
            # ----------------------------------------------------------
            Psi_old_X = Psi_RBF(
                old_ref.X, old_di.centers;
                include_states = old_di.include_states,
                state_indices  = get(old_di, :state_indices, nothing),
                kernel_type    = get(old_di, :kernel_type, :thinplate),
                sigma          = get(old_di, :sigma, nothing),
            )

            Psi_old_Y = Psi_RBF(
                old_ref.Y, old_di.centers;
                include_states = old_di.include_states,
                state_indices  = get(old_di, :state_indices, nothing),
                kernel_type    = get(old_di, :kernel_type, :thinplate),
                sigma          = get(old_di, :sigma, nothing),
            )

            println("Old/new ΨX value-for-value equal: ",
                    Psi_old_X == res.ΨX)
            println("Old/new ΨY value-for-value equal: ",
                    Psi_old_Y == res.ΨY)

            # Release the two additional dense feature matrices.
            Psi_old_X = nothing
            Psi_old_Y = nothing
            GC.gc()

            # Baseline against the operator saved by the old computation.
            K_view = res.K

            println("  Saved old max|λ| = ",
                    maximum(abs, old_ref.lambda))
            println("  Relative Frobenius: view/old K = ",
                    relative_frobenius(K_view, old_ref.K))
            println("  Relative Frobenius: view/old B = ",
                    relative_frobenius(res.B_reduced, old_ref.B_reduced))
            println("  View K finite: ", all(isfinite, K_view))

            # Full-size dense-copy multiplication control.
            # These copies contain exactly the same binary64 values as the views.
            PXd = Matrix(res.ΨX)
            PYd = Matrix(res.ΨY)

            @assert PXd == res.ΨX
            @assert PYd == res.ΨY

            println("  Computing dense-copy EDMD control ...")
            K_dense = compute_koopman_operator(
                PXd, PYd;
                method = cfg.edmd_method,
                alpha  = cfg.edmd_alpha,
            )

            lambda_dense = eigvals(K_dense)

            println("  Dense-control max|λ| = ",
                    maximum(abs, lambda_dense))
            println("  Relative Frobenius: dense/view K = ",
                    relative_frobenius(K_dense, K_view))
            println("  Relative Frobenius: dense/old K = ",
                    relative_frobenius(K_dense, old_ref.K))
            println("  Dense K finite: ", all(isfinite, K_dense))

            # Continue the compatibility experiment using the dense-control operator.
            res.K = K_dense
            
            # Ensure spectrum is recomputed rather than read from a cached decomposition.
            res.λ = nothing
            res.Ξ = nothing

            # Release the two temporary dense feature matrices.
            PXd = nothing
            PYd = nothing
            GC.gc()

        else
            # Ordinary pair-based Hankel methods: embed ONLY shown coordinates.
            pd = delay_embed_pairs(
                X_train_show, Y_train_show,
                cfg.m_embed, cfg.tau_delay;
                n_trajectories=n_traj
            )
            println("  Using shown delay-embedded pairs: ", size(pd.S))
            res = pair_analysis(pd, cfg)
        end
    end
    println("  Koopman matrix size: $(size(res.K))")

    # ---- Spectrum (before offload) ----
    println("  Computing spectrum...")
    nK = size(res.K, 1)
    λ, Ξ = spectrum(res; howmany=min(1000, nK), krylovdim=min(nK, 1250))
    spectral_table[mid] = (λ=λ, Ξ=Ξ)
    println("  max|λ| = ", maximum(abs, λ))

    # -----------------------------------------------------------------------
    # Predictions (explicit ICs from window-integrated sampling)
    # -----------------------------------------------------------------------
    println("  Predicting from window-integrated test seeds ...")

    if mid == "DMD"
        # DMD: plain, no embedding — use physical anchors only
        X_ics = S0_test[phys_idx, :]   # n_show × n_traj_test
        X_pred = predict_dmd(res.K, X_ics, n_pred)
        X_true = reshape(X_true_all[1, :, :], 1, n_pred + 1, n_traj_test)

    elseif mid in ("Hankel_DMD", "Hankel_DMD_r")
        X_pred = predict_hankel_dmd(res.K, S0_test, n_pred)
        X_true = reshape(X_true_all[1, :, :], 1, n_pred + 1, n_traj_test)

    elseif mid == "HAVOK"
        X_pred = predict_havok_from_ics(
            res, S0_test, n_pred; dt=dt_eff)
        X_true = reshape(
            X_true_all[1, :, :], 1, n_pred + 1, n_traj_test)

    elseif mid == "EDMD"
        # EDMD: plain RBF, no embedding
        X_ics = S0_test[phys_idx, :]
        X_pred = predict_edmd_rbf(res, X_ics, n_pred)
        X_true = reshape(X_true_all[1, :, :], 1, n_pred + 1, n_traj_test)

    elseif mid in ("Hankel_EDMD", "Hankel_EDMD_r")
        X_pred = predict_edmd_rbf(res, S0_test, n_pred)
        X_true = reshape(X_true_all[1, :, :], 1, n_pred + 1, n_traj_test)
        if mid == "Hankel_EDMD"
            X_test_old_style = rk4(
                f_det, x0_silent .+ ones(dim), dt_internal,
                11000 + max_lag; nLag=nLag
            )

            S_test_old_style = build_hankel_multichannel(
                X_test_old_style[showdim, :], m_embed, tau_delay
            )

            old_style_starts = [1000, 2000, 3000, 4000, 5000]
            n_pred_old_style = 5000

            X_pred_old_style = predict_edmd_rbf(
                res, S_test_old_style[:, old_style_starts], n_pred_old_style
            )

            println("  Old-style ICs finite: ",
                    all(isfinite, X_pred_old_style))
            println("  Old-style ICs maximum |prediction|: ",
                    maximum(abs.(X_pred_old_style)))
            
            # Ground truth along the same old-style test windows.
            # predict_edmd_rbf returns the first shown coordinate, v for showdim=[1].
            maximum(old_style_starts) + n_pred_old_style <= size(S_test_old_style, 2) ||
                error("Old-style prediction windows exceed the generated test trajectory")

            n_old_style = length(old_style_starts)

            X_true_old_style = zeros(1, n_pred_old_style + 1, n_old_style)

            for (j, idx) in enumerate(old_style_starts)
                X_true_old_style[1, :, j] .=
                    S_test_old_style[phys_idx[1], idx:(idx + n_pred_old_style)]
            end

            println("  Old-style starts: ", old_style_starts)
            println("  Old-style RMSE: ",
                    compute_rmse(X_true_old_style, X_pred_old_style))

            # Rebuild the old Figure 04 layout using the NEW operator.
            fig_old_style = fig_prediction(
                X_true_old_style, X_pred_old_style;
                dt = dt_eff,
                dim_labels = ["v(t)"],
                title = "State-space prediction (L² projection, shown coords only)",
                subtitle = "$regime_system — $regime_name  |  " *
                        "old-style long-trajectory ICs  |  new $mid operator",
                param_str = "$sys_param_str  |  " *
                            "dt_eff=$(dt_eff)s, n_train=$n_train, " *
                            "nRBF=$(cfg.dict_params.nRBF), α=$(cfg.edmd_alpha), " *
                            "n_pred=$n_pred_old_style, n_show=$n_show/$dim",
                max_trajectories = n_old_style
            )

            save(
                joinpath(save_dir, "04_predictions_old_style_$(mid).png"),
                fig_old_style
            )
            println("  Saved: 04_predictions_old_style_$(mid).png")

            # Keep the diagnostic reproducible without affecting the main results.
            jldopen(save_path, "a+") do f
                f["results/$mid/old_style_test/starts"] = old_style_starts
                f["results/$mid/old_style_test/X_true"] = X_true_old_style
                f["results/$mid/old_style_test/X_pred"] = X_pred_old_style
            end

            fig_old_style = nothing
            GC.gc()
        end

    else
        error("Unknown method: $mid")
    end

    # -----------------------------------------------------------------------
    # Error metrics
    # -----------------------------------------------------------------------
    errs = abs.(X_true .- X_pred)
    max_err = maximum(errs)
    mean_err = mean(errs)
    rmse = compute_rmse(X_true, X_pred)
    println("  max error:  $(round(max_err, sigdigits=4))")
    println("  mean error: $(round(mean_err, sigdigits=4))")
    println("  RMSE:       $(round(rmse, sigdigits=4))")

    # -----------------------------------------------------------------------
    # Store
    # -----------------------------------------------------------------------
    all_results[mid] = Dict(
        "tag"      => tag,
        "X_true"   => X_true,
        "X_pred"   => X_pred,
        "rmse"     => rmse,
        "max_err"  => max_err,
        "mean_err" => mean_err,
        "res"      => res,
    )
    K_mats[mid] = res.K

    # -----------------------------------------------------------------------
    # Figure — individual method
    # -----------------------------------------------------------------------
    fig_title = "$tag | $sys_param_str"
    fig_sub   = "FHN $regime_name — $n_traj_test trajectories, $n_pred-step horizon"
    fig_par   = "dt=$(dt_eff)s, n_train=$n_train, m=$m_embed, τ=$tau_delay"

    fig = fig_prediction(X_true, X_pred;
        dt = dt_eff,
        dim_labels = ["v(t)"],
        title = fig_title,
        subtitle = fig_sub,
        param_str = fig_par,
        max_trajectories = n_traj_test
    )
    save(joinpath(save_dir, "pred_$(mid).png"), fig)
    println("  Saved: pred_$(mid).png")
    fig = nothing; GC.gc()

    # -----------------------------------------------------------------------
    # Save to JLD2
    # -----------------------------------------------------------------------
    jldopen(save_path, "a+") do f
        f["results/$mid/X_true"] = X_true
        f["results/$mid/X_pred"] = X_pred
        f["results/$mid/rmse"]   = rmse
        f["results/$mid/tag"]    = tag
    end

    # -----------------------------------------------------------------------
    # Offload heavy fields before next method
    # -----------------------------------------------------------------------
    jldopen(save_path, "a+") do f
        res_light = offload_result!(f, res, mid)
        f["results/$mid/res"] = res_light
    end
    GC.gc()
    print_mem("after $mid")
end

# ============================================================================
# FIGURE 10: TRAJECTORY COMPARISON + RMSE
# ============================================================================
# println("\nBuilding Figure 10: Prediction trajectory comparison...")

# X_true_ref = all_results[method_list[1][1]]["X_true"]

# fig1 = Figure(size=(1800, 200 + 500 * (ceil(Int, (length(method_list) + 1) / 2) + 1)))

# row_start = 0
# Label(fig1[row_start, :], "Prediction accuracy comparison — v(t) only",
#       fontsize=24, font=:bold, tellwidth=false, halign=:center)
# row_start += 1
# Label(fig1[row_start, :],
#       "$regime_system $regime_name — $n_traj_test trajectories, $n_pred-step horizon",
#       fontsize=20, tellwidth=false, halign=:center)
# row_start += 1

# ax_real = Axis(fig1[row_start, 1],
#     title="Real trajectories", xlabel="Step", ylabel="v(t)",
#     titlesize=20, titlefont=:bold)

# cols_real = blue_tones(n_traj_test)
# cols_pred = orange_tones(n_traj_test)
# for j in 1:n_traj_test
#     lines!(ax_real, 0:n_pred, X_true_ref[1, :, j], color=cols_real[j], linewidth=1.5)
# end

# n_method_rows = ceil(Int, (length(method_list) + 1) / 2)

# METHOD_PALETTE = Makie.wong_colors()
# method_colors = Dict(mid => METHOD_PALETTE[mod1(i, length(METHOD_PALETTE))]
#                      for (i, (mid, _)) in enumerate(method_list))

# for (i, (mid, tag)) in enumerate(method_list)
#     row = row_start + i ÷ 2
#     col = i % 2 + 1

#     cfg_mid = build_method_config(mid; dt=dt_eff, r_havok=r_havok)
#     sub = "m=$(cfg_mid.m_embed), τ=$(cfg_mid.tau_delay)"
#     if cfg_mid.dict_type == :none
#         sub *= ", linear"
#     elseif cfg_mid.dict_type == :havok
#         sub *= ", r=$r_havok"
#     elseif cfg_mid.dict_type == :RBF
#         sub *= ", $(cfg_mid.dict_params.nRBF) RBF"
#         if cfg_mid.use_svd && !isnothing(cfg_mid.r)
#             sub *= ", r=$(cfg_mid.r)"
#         end
#     end

#     ax = Axis(fig1[row, col], title="$mid: $tag | $sub",
#         xlabel="Step", ylabel="v(t)", titlesize=20, titlefont=:bold)

#     X_pred = all_results[mid]["X_pred"]
#     for j in 1:n_traj_test
#         lines!(ax, 0:n_pred, X_pred[1, :, j], color=cols_pred[j], linewidth=1.2)
#         lines!(ax, 0:n_pred, X_true_ref[1, :, j],
#                color=(cols_real[j], 0.5), linewidth=1.0, linestyle=:dash)
#     end
# end

# RMSE_CLIP_MAX = 10.0
# err_row = row_start + n_method_rows
# err_title = "Average RMSE — v(t)"
 
# ax_err = Axis(fig1[err_row, :], title=err_title,
#     xlabel="Step", ylabel="RMSE", titlesize=20, titlefont=:bold)

# # Per-method RMSE curves and per-method maximum displayed error:
# # each method's own peak, capped at RMSE_CLIP_MAX (variable per method,
# # at most RMSE_CLIP_MAX at any step)
# rmse_curves = Dict{String,Vector{Float64}}()
# err_max = Dict{String,Float64}()
# for (mid, _) in method_list
#     X_pred = all_results[mid]["X_pred"]
#     rmse_t = sqrt.(mean((X_true_ref .- X_pred).^2, dims=3))[1, :, 1]
#     rmse_curves[mid] = rmse_t
#     err_max[mid] = isnothing(RMSE_CLIP_MAX) ? maximum(rmse_t) :
#                    min(maximum(rmse_t), RMSE_CLIP_MAX)
# end

# # Common y-limit computed from all per-method maxima
# isnothing(RMSE_CLIP_MAX) || ylims!(ax_err, 0.0, maximum(values(err_max)))

# for (mid, _) in method_list
#     clipped = maximum(rmse_curves[mid]) > err_max[mid]
#     lines!(ax_err, 0:n_pred, min.(rmse_curves[mid], err_max[mid]),
#            label=clipped ? "$mid (clipped)" : mid,
#            color=method_colors[mid], linewidth=2,
#            linestyle=clipped ? :dash : :solid)
# end
# axislegend(ax_err, position=:rt, framevisible=true)

# save(joinpath(save_dir, "10_prediction_trajectory_comparison.png"), fig1)
# println("Saved: 10_prediction_trajectory_comparison.png")
# fig1 = nothing; GC.gc()

# ============================================================================
# FIGURE 11: SPECTRUM COMPARISON
# ============================================================================
println("\nBuilding Figure 11: Per-method spectrum comparison...")

n_methods = length(method_list)
link_spectrum_axes = true  # false: independently autoscale each method

fig_spec = Figure(size=(1800, 260 + 450 * n_methods))
Label(fig_spec[0, 1:2], "Koopman spectrum comparison — individual methods",
      fontsize=24, font=:bold, tellwidth=false, halign=:center)
Label(fig_spec[1, 1], "Discrete eigenvalues λ",
      fontsize=20, font=:bold, tellwidth=false)
Label(fig_spec[1, 2], "Continuous-time analogue μ = log(λ)/dt_eff",
      fontsize=20, font=:bold, tellwidth=false)

θ = range(0.0, 2π, length=300)
ax_disc = Axis[]
ax_cont = Axis[]

for (i, (mid, tag)) in enumerate(method_list)
    row = i + 1
    λ_all = spectral_table[mid].λ

    # Keep every finite eigenvalue for the discrete plot. Zero eigenvalues
    # remain there, but are excluded before taking the logarithm.
    λ = filter(z -> isfinite(real(z)) && isfinite(imag(z)), λ_all)
    μ = filter(z -> isfinite(real(z)) && isfinite(imag(z)),
               [log(z) / dt_eff for z in λ if z != 0])

    axλ = Axis(fig_spec[row, 1],
        title="$mid: $tag  |  $(length(λ)) eigenvalues",
        xlabel=i == n_methods ? "Re(λ)" : "",
        ylabel="Im(λ)",
        aspect=DataAspect(),
        titlesize=17, titlefont=:bold)

    axμ = Axis(fig_spec[row, 2],
        title="$mid — continuous spectrum",
        xlabel=i == n_methods ? "Re(μ) (growth rate, 1/s)" : "",
        ylabel="Im(μ) (rad/s)",
        titlesize=17, titlefont=:bold)

    push!(ax_disc, axλ)
    push!(ax_cont, axμ)

    lines!(axλ, cos.(θ), sin.(θ),
           color=(:black, 0.4), linewidth=1, linestyle=:dash)
    hlines!(axλ, 0.0, color=(:black, 0.2), linewidth=0.5)
    vlines!(axλ, 0.0, color=(:black, 0.2), linewidth=0.5)
    hlines!(axμ, 0.0, color=(:black, 0.2), linewidth=0.5)
    vlines!(axμ, 0.0, color=(:black, 0.4),
            linewidth=1, linestyle=:dash)

    if !isempty(λ)
        scatter!(axλ, real.(λ), imag.(λ),
                 color=(method_colors[mid], 0.75), markersize=5)
    end
    if !isempty(μ)
        scatter!(axμ, real.(μ), imag.(μ),
                 color=(method_colors[mid], 0.75), markersize=5)
    end
end

if link_spectrum_axes
    linkxaxes!(ax_disc...)
    linkyaxes!(ax_disc...)
    linkxaxes!(ax_cont...)
    linkyaxes!(ax_cont...)
end

colgap!(fig_spec.layout, 1, 25)
save(joinpath(save_dir, "11_spectrum_comparison_by_method.png"), fig_spec)
println("Saved: 11_spectrum_comparison_by_method.png")
fig_spec = nothing
GC.gc()

# ============================================================================
# FIGURE 12: RBF CENTRES per method
# ============================================================================
println("\nBuilding Figure 12: RBF centres...")

rbf_methods = [mid for (mid, _) in method_list
               if build_method_config(
                   mid; dt=dt_eff, r_havok=r_havok
               ).dict_type == :RBF]

n_bg = min(10000, size(X_train_delay, 2))
rng_bg = MersenneTwister(SEED)
idx_bg = rand(rng_bg, 1:size(X_train_delay, 2), n_bg)
bg_plot = X_train_delay[:, idx_bg]

for mid in rbf_methods
    res_l = all_results[mid]["res"]
    di = res_l.dict_info
    (!haskey(di, :centers)) && continue

    cd = di.centers

    if !isnothing(res_l.U_r)
        # Reduced Hankel-EDMD centres → shown delay coordinates.
        cd = res_l.U_r * cd
    end

    ktype = get(di, :kernel_type, :thinplate)

    if mid in ("Hankel_EDMD", "Hankel_EDMD_r")
        size(cd, 1) == n_state ||
            error("$mid centres have size $(size(cd)); " *
                  "expected ($n_state, :)")

        centres_plot = P_plot * cd

    else
        # Unembedded EDMD centres have no delay coordinates, so P_plot
        # cannot be applied to them under partial observation.
        if n_show != dim
            println("  Skipping $mid centres: unembedded centres do not " *
                    "live in the shown delay space")
            continue
        end

        centres_plot = cd
    end

    size(centres_plot, 1) == n_plot ||
        error("$mid plotting centres have size $(size(centres_plot))")

    local fig_rbf = fig_clusterized_data(
        bg_plot, centres_plot;
        dim=2,
        projection_dims=(1, 2),
        dim_labels=plot_labels,
        title="$mid — $(ktype) RBF centres ($projection_title)",
        subtitle="$regime_system $regime_name",
        param_str="nRBF=$(size(cd, 2)), n_state=$n_state"
    )

    save(joinpath(save_dir, "12_rbf_centers_$mid.png"), fig_rbf)
    println("Saved: 12_rbf_centers_$mid.png")
    fig_rbf = nothing
    GC.gc()
end

# ============================================================================
# AVERAGE RMSE SUMMARY
# ============================================================================
println("\n", "="^60)
println("Average RMSE summary")
println("="^60)

avg_rmse = Dict{String,Float64}()
for (mid, _) in method_list
    res_d = all_results[mid]
    X_true = res_d["X_true"]
    X_pred = res_d["X_pred"]
    n_t = size(X_true, 3)
    rmse_per_traj = [compute_rmse(X_true[:, :, j], X_pred[:, :, j]) for j in 1:n_t]
    avg_rmse[mid] = mean(rmse_per_traj)
    println("  $mid: ", round(avg_rmse[mid], sigdigits=4))
end

# ============================================================================
# SAVE METADATA
# ============================================================================
jldopen(save_path, "a+") do f
    # Run configuration
    f["metadata/sys_param_str"] = sys_param_str
    f["metadata/dt_internal"]   = dt_internal
    f["metadata/dt_eff"]        = dt_eff
    f["metadata/nLag"]          = nLag
    f["metadata/n_train"]       = n_train
    f["metadata/n_pred"]        = n_pred
    f["metadata/m_embed"]       = m_embed
    f["metadata/tau_delay"]     = tau_delay
    f["metadata/max_lag"]       = max_lag
    f["metadata/n_traj"]        = n_traj
    f["metadata/n_traj_test"]   = n_traj_test
    f["metadata/avg_rmse"]      = avg_rmse
    f["metadata/method_list"]   = [m for (m, _) in method_list]

    # Observation and delay-state layout
    f["metadata/showdim"]       = collect(showdim)
    f["metadata/n_show"]        = n_show
    f["metadata/dim"]           = dim
    f["metadata/n_hidden"]      = n_hidden
    f["metadata/n_state"]       = n_state
    f["metadata/phys_idx"]      = collect(phys_idx)

    # Exact plotting coordinates used in the fitting figures.
    # Materialise the adjoint returned by U_pod[:, 1:2]'.
    f["metadata/n_plot"]           = n_plot
    f["metadata/P_plot"]           = Matrix(P_plot)
    f["metadata/plot_labels"]      = String.(plot_labels)
    f["metadata/projection_title"] = projection_title

    # Postprocessing and reproducibility metadata
    f["metadata/r_havok"]        = r_havok
    f["metadata/window_ic"]      = window_ic
    f["metadata/window_ic_test"] = window_ic_test
    f["metadata/x0_silent"]      = collect(x0_silent)
    f["metadata/seed"]           = SEED
end

println("\nAll results saved to: $save_path")
println("Figures saved to:     $save_dir")
print_mem("done")