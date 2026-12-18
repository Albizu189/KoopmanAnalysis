# ============================================================================
# Koopman_eigenfunction_grid.jl
#
# Post-processing of Koopman_fitting_methods.jl for a fitting result whose
# eigenfunctions have a TWO-DIMENSIONAL INPUT STATE.
#
# Figures:
#   20 — all selected real eigenfunctions on a common 2-D grid, with φⱼ = 0
#   21 — progressive top-k sums Fₖ = Σⱼ φⱼ², with zero contours
#
# Place this file in examples/ and run, for example:
#   julia --project=. examples/Koopman_eigenfunction_grid.jl \
#       stable-limit-cycle Hankel_EDMD_r
#
# Set GRID_LIMITS below if the selected result has no saved coordinates from
# which limits can be inferred:
#   GRID_LIMITS = ((xmin, xmax), (ymin, ymax))
# ============================================================================

using KoopmanAnalysis
using KoopmanAnalysis.Dictionaries: Psi_slice
using KoopmanAnalysis.Plotting
using KoopmanAnalysis.Spectral: koopman_eigendecomposition
using KoopmanAnalysis.Utils: normalize_vector
using CairoMakie
using LinearAlgebra
using JLD2

CairoMakie.activate!(type="png")
set_koopman_theme!()

const TOL_IMAG_REAL = 1e-4
const TOL_UNITY     = 1e-4
const TOL_ZERO      = 1e-3

# Manual override: ((xmin, xmax), (ymin, ymax)), or nothing for automatic.
const GRID_LIMITS = nothing

const _LOCAL_PATHS = joinpath(@__DIR__, "LocalPaths.jl")
include(isfile(_LOCAL_PATHS) ? _LOCAL_PATHS : joinpath(@__DIR__, "LocalPaths.jl.example"))
import .LocalPaths: DATA_ROOT, RESULTS_ROOT

# ---------------------------------------------------------------------------
# Result conventions and dictionary lifting
# ---------------------------------------------------------------------------

function result_kind(res)
    isnothing(res.dict_info) && error("The selected result has no dict_info.")
    return Symbol(lowercase(String(get(res.dict_info, :type, :linear))))
end

function eigenfunction_state_dim(res, kind::Symbol)
    di = res.dict_info

    if kind == :rbf
        return size(di.centers, 1)
    elseif kind == :rff
        return size(di.basis.W, 2)
    elseif kind == :kernel
        return size(di.X_dict, 1)
    elseif kind == :hermite
        if !isnothing(res.B_reduced)
            return size(res.B_reduced, 1)
        elseif !isnothing(res.U_r)
            return size(res.U_r, 2)
        else
            error("Cannot infer Hermite input dimension: B_reduced and U_r are both nothing.")
        end
    elseif kind in (:linear, :havok)
        return size(res.K, 1)
    else
        error("Unsupported dictionary/result type :$kind.")
    end
end

function result_spectrum(res, kind::Symbol)
    # Explicit and kernel dictionaries in this package satisfy
    #     Ψ(x⁺) ≈ K' Ψ(x),
    # so right eigenvectors of K are the eigenfunction coefficients.
    #
    # Linear DMD and HAVOK instead store the state-transition map x⁺ = Kx.
    # Their coefficient map for linear observables is therefore K'. This
    # distinction changes eigenvectors, although it does not change eigenvalues.
    if kind in (:linear, :havok)
        return koopman_eigendecomposition(Matrix(res.K'))
    end

    # JLD2 may reconstruct AnalysisResult as a NamedTuple rather than as the
    # original mutable struct, so do not call spectrum(res) here. The fitting
    # script normally saves λ and Ξ directly in the result.
    if hasproperty(res, :λ) && hasproperty(res, :Ξ) &&
       !isnothing(res.λ) && !isnothing(res.Ξ)
        return res.λ, res.Ξ
    end

    return koopman_eigendecomposition(res.K)
end

function lift_points(X::AbstractMatrix, dict_info::NamedTuple, kind::Symbol)
    if kind in (:linear, :havok)
        return Matrix(X)
    elseif kind in (:rbf, :rff, :hermite)
        # Psi_slice also reapplies RBF normalization statistics. The grid is
        # therefore always supplied in the dictionary's original input coords.
        return Psi_slice(X, dict_info; full_dim=size(X, 1))
    elseif kind == :kernel
        X_dict = dict_info.X_dict
        sigma = float(dict_info.sigma)
        sigma > 0 || error("Kernel sigma must be positive, got $sigma.")
        size(X_dict, 1) == size(X, 1) ||
            error("Grid and kernel dictionary have incompatible input dimensions.")

        Ψ = Matrix{Float64}(undef, size(X_dict, 2), size(X, 2))
        @inbounds for q in axes(X, 2), l in axes(X_dict, 2)
            dist2 = 0.0
            for d in axes(X, 1)
                δ = X[d, q] - X_dict[d, l]
                dist2 += δ * δ
            end
            Ψ[l, q] = exp(-dist2 / (2 * sigma^2))
        end
        return Ψ
    else
        error("No grid lifting rule for result type :$kind.")
    end
end

function coordinate_labels(res, kind::Symbol)
    U = res.U_r
    if kind == :havok
        return ["POD₁", "POD₂"]
    elseif kind != :linear && !isnothing(U) && res.cfg.use_svd && size(U, 2) == 2
        return ["POD₁", "POD₂"]
    elseif res.cfg.m_embed == 1
        return ["x₁", "x₂"]
    else
        return ["s₁", "s₂"]
    end
end

# ---------------------------------------------------------------------------
# Recover coordinates for automatic grid limits
# ---------------------------------------------------------------------------

function read_first_existing(f, keys)
    for key in keys
        haskey(f, key) && return read(f, key)
    end
    return nothing
end

function reference_coordinates(f, res, method::String,
                               kind::Symbol, state_dim::Int)
    # Pair/EDMD X_r lives in exactly the coordinates accepted by dict_info.
    Xr = res.X_r
    if isnothing(Xr)
        Xr = read_first_existing(f,
            ["fit/$method/X_r_full", "fit/$method/X_r"])
    end
    if !isnothing(Xr) && size(Xr, 1) == state_dim
        return Xr
    end

    # Older or non-offloaded outputs may only retain S. Project it when the
    # dictionary was fitted in POD/reduced coordinates.
    S = res.S
    if isnothing(S)
        S = read_first_existing(f,
            ["fit/$method/S_full", "fit/$method/S"])
    end
    if !isnothing(S)
        U = res.U_r
        if !isnothing(U) && size(U, 2) == state_dim && size(U, 1) == size(S, 1)
            return U' * S
        elseif size(S, 1) == state_dim
            return S
        end
    end

    # State-space RBF fits have neither X_r nor S in the saved result. Their
    # centres still provide a useful fitting-domain estimate. Centres are
    # stored in normalized coordinates when norm_stats is present, whereas
    # Psi_slice expects original coordinates, so undo that transformation.
    di = res.dict_info
    if kind == :rbf
        C = di.centers
        norm_stats = get(di, :norm_stats, nothing)
        return isnothing(norm_stats) ? C : C .* norm_stats.std .+ norm_stats.mean
    elseif kind == :kernel
        return di.X_dict
    end

    return nothing
end

function checked_limits(limits)
    length(limits) == 2 ||
        error("GRID_LIMITS must be ((xmin, xmax), (ymin, ymax)).")
    (lo1, hi1), (lo2, hi2) = limits
    all(isfinite, (lo1, hi1, lo2, hi2)) ||
        error("Grid limits must be finite.")
    lo1 < hi1 || error("First grid axis has xmin >= xmax: $((lo1, hi1)).")
    lo2 < hi2 || error("Second grid axis has ymin >= ymax: $((lo2, hi2)).")
    return ((Float64(lo1), Float64(hi1)),
            (Float64(lo2), Float64(hi2)))
end

function limits_from_coordinates(X::AbstractMatrix)
    size(X, 1) == 2 ||
        error("Reference coordinates must have two rows, got size $(size(X)).")
    lo1, hi1 = extrema(X[1, :])
    lo2, hi2 = extrema(X[2, :])
    return checked_limits(((lo1, hi1), (lo2, hi2)))
end

# ---------------------------------------------------------------------------
# Main post-processing pipeline
# ---------------------------------------------------------------------------

function main()
    experiment_name = "HiddenDim-LargeExp-multitraj-delays"
    regime_system = "FHN"
    regime_name = length(ARGS) > 0 ? ARGS[1] : "stable-limit-cycle"
    spectral_method = length(ARGS) > 1 ? ARGS[2] : "Hankel_EDMD_r"

    ngrid = 101
    n_joint_modes_max = 7

    save_dir = default_save_dir(regime_system, regime_name;
        base_dir=RESULTS_ROOT, subdir=experiment_name)
    mkpath(save_dir)

    data_save_dir = default_save_dir(regime_system, regime_name;
        base_dir=DATA_ROOT, subdir=experiment_name)
    fit_filename = "prediction_accuracy_results-$regime_system-$regime_name.jld2"
    save_path_fit = joinpath(data_save_dir, fit_filename)

    if !isfile(save_path_fit)
        hits = String[]
        isdir(DATA_ROOT) && for (root, _, files) in walkdir(DATA_ROOT)
            fit_filename in files && push!(hits, joinpath(root, fit_filename))
        end
        isempty(hits) && error("Fitting output not found: $save_path_fit")
        save_path_fit = sort!(hits)[1]
        @warn "Using fitting output found at $save_path_fit"
    end
    println("Fitting output: $save_path_fit")
    println("Method:         $spectral_method")

    res = jldopen(save_path_fit, "r") do f
        key = "results/$spectral_method/res"
        haskey(f, key) || error("Missing result group: $key")
        read(f, key)
    end

    kind = result_kind(res)
    state_dim = eigenfunction_state_dim(res, kind)

    # This is deliberately a test of the eigenfunction DOMAIN, not size(K).
    # A two-dimensional RBF-EDMD state generally has a much larger lifted K.
    do_grid = (state_dim == 2)
    do_grid || error(
        "do_grid=false: method '$spectral_method' has eigenfunction input " *
        "dimension $state_dim, not 2 (size(K)=$(size(res.K))). " *
        "Select a result whose state/dictionary input is two-dimensional.")

    println("Result type:    $kind")
    println("Input state:    $state_dim (do_grid=$do_grid)")
    println("Operator size:  $(size(res.K))")
    if kind == :havok
        @warn "HAVOK K is the package's augmented, diagnostics-only flow map; " *
              "these are eigenfunctions of that augmented linear observable map."
    end

    λ, Ξ = result_spectrum(res, kind)
    size(Ξ, 1) == size(res.K, 1) ||
        error("Eigenvector and operator dimensions are inconsistent.")

    # Same real-mode filter as Koopman_spectral_analysis.jl.
    real_eig_indices = findall(x ->
        abs(imag(x)) < TOL_IMAG_REAL &&
        abs(real(x) - 1.0) > TOL_UNITY &&
        abs(real(x)) < 1.0 &&
        abs(real(x)) > TOL_ZERO, λ)

    isempty(real_eig_indices) &&
        error("No real eigenvalues passed the spectral filter; nothing to plot.")

    println("Real modes:     ", real_eig_indices)

    limits = GRID_LIMITS
    if isnothing(limits)
        X_ref = jldopen(save_path_fit, "r") do f
            reference_coordinates(f, res, spectral_method, kind, state_dim)
        end
        isnothing(X_ref) && error(
            "Cannot infer grid limits from this fitting output. Set " *
            "GRID_LIMITS = ((xmin, xmax), (ymin, ymax)) at the top of the script.")
        limits = limits_from_coordinates(X_ref)
    else
        limits = checked_limits(limits)
    end

    (lo1, hi1), (lo2, hi2) = limits
    println("Grid limits:    x₁=($lo1, $hi1), x₂=($lo2, $hi2)")
    println("Grid size:      $ngrid × $ngrid")

    g1 = range(lo1, hi1; length=ngrid)
    g2 = range(lo2, hi2; length=ngrid)

    # Rows index g1 and columns index g2, matching the uploaded do_grid block.
    Xg1 = repeat(reshape(g1, ngrid, 1), 1, ngrid)
    Xg2 = repeat(reshape(g2, 1, ngrid), ngrid, 1)

    sorted_js = sort(real_eig_indices; by=j -> abs(λ[j]))
    mode_position = Dict(j => idx for (idx, j) in enumerate(sorted_js))
    n_plots = length(sorted_js)
    φ_grid = Array{Float64}(undef, ngrid, ngrid, n_plots)

    # Evaluate one grid row at a time to avoid storing a large nPsi × ngrid²
    # lifted matrix. The same real(dot(ξ, Ψ)) convention is used by the ZLS
    # gradient-descent objective in the repository.
    for i in 1:ngrid
        points = vcat(permutedims(Xg1[i, :]), permutedims(Xg2[i, :]))
        Ψrow = lift_points(points, res.dict_info, kind)
        size(Ψrow, 1) == size(Ξ, 1) || error(
            "Dictionary returned $(size(Ψrow, 1)) features but Ξ has " *
            "$(size(Ξ, 1)) rows.")

        for (idx, j) in enumerate(sorted_js)
            values_j = real.(vec(Ξ[:, j]' * Ψrow))
            all(isfinite, values_j) ||
                error("Non-finite eigenfunction values for mode j=$j on grid row $i.")
            φ_grid[i, :, idx] .= values_j
        end
    end

    labels = coordinate_labels(res, kind)

    # -----------------------------------------------------------------------
    # Huge figure: real eigenfunctions and their zero contours
    # -----------------------------------------------------------------------
    n_cols = ceil(Int, sqrt(n_plots))
    n_rows = ceil(Int, n_plots / n_cols)
    fig = Figure(size=(n_cols * 450, n_rows * 450))
    Label(fig[0, 1:n_cols],
        "Real Koopman eigenfunctions — $spectral_method",
        fontsize=24, font=:bold)

    for (idx, j) in enumerate(sorted_js)
        row = ceil(Int, idx / n_cols)
        col = ((idx - 1) % n_cols) + 1
        ax = Axis(fig[row, col];
            title="j=$j, λ=$(round(real(λ[j]), digits=4))",
            xlabel=labels[1], ylabel=labels[2],
            aspect=DataAspect(), titlesize=14)

        values_j = @view φ_grid[:, :, idx]
        scatter!(ax, vec(Xg1), vec(Xg2);
            color=vec(normalize_vector(values_j)),
            colorrange=(0, 1), markersize=5, colormap=:thermal)
        contour!(ax, Xg1, Xg2, values_j;
            levels=[0.0], color=:white, linewidth=1.5)
    end

    path_all = joinpath(save_dir,
        "20_grid_real_eigenfunctions_$spectral_method.png")
    save(path_all, fig)
    println("Saved: $path_all")
    fig = nothing
    GC.gc()

    # -----------------------------------------------------------------------
    # Progressive joint intersections on the same grid
    # -----------------------------------------------------------------------
    real_js_sorted = sort(real_eig_indices; by=j -> abs(λ[j]), rev=true)
    n_joint_max = min(n_joint_modes_max, length(real_js_sorted))

    for k in 1:n_joint_max
        modes_k = real_js_sorted[1:k]

        # Exactly the objective used by find_zls_gradient_descent:
        #     Fₖ(x) = Σ_{j ∈ top-k} φⱼ(x)².
        F_k = zeros(Float64, ngrid, ngrid)
        for j in modes_k
            values_j = @view φ_grid[:, :, mode_position[j]]
            F_k .+= values_j .^ 2
        end

        modes_str = join(
            ["j=$j (λ=$(round(real(λ[j]), digits=4)))" for j in modes_k],
            ",\n")
        fig_k = Figure(size=(950, 750))
        ax = Axis(fig_k[1, 1];
            title="Progressive joint zero set — top-$k real modes\n$modes_str",
            xlabel=labels[1], ylabel=labels[2], aspect=DataAspect())

        hm = scatter!(ax, vec(Xg1), vec(Xg2);
            color=vec(normalize_vector(F_k)),
            colorrange=(0, 1), markersize=5, colormap=:thermal)
        Colorbar(fig_k[1, 2], hm; label="normalized Σ φⱼ²", width=14)

        # Fₖ ≥ 0, so its exact zero contour is visible only if sampled grid
        # cells reach zero. Also draw every constituent φⱼ = 0 (dashed white):
        # their common intersections are exactly Fₖ⁻¹(0), even when the direct
        # nonnegative contour is numerically empty.
        for j in modes_k
            values_j = @view φ_grid[:, :, mode_position[j]]
            contour!(ax, Xg1, Xg2, values_j;
                levels=[0.0], color=(:white, 0.60),
                linewidth=1.0, linestyle=:dash)
        end
        contour!(ax, Xg1, Xg2, F_k;
            levels=[0.0], color=:white, linewidth=2.5)

        path_k = joinpath(save_dir,
            "21_grid_joint_interception_top$(k)_$spectral_method.png")
        save(path_k, fig_k)
        println("Saved: $path_k  (modes $modes_k)")
        fig_k = nothing
        GC.gc()
    end

    println("\nGrid eigenfunction analysis complete.")
    println("Figures: $save_dir")
    return nothing
end

main()